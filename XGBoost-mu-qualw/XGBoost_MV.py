import pandas as pd
import numpy as np
import xgboost as xgb
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import warnings
import glob
import os

warnings.filterwarnings("ignore")

# Stock codes; we'll locate files by suffix to avoid编码问题
code_list = [
    ("600036", "招商银行"),
    ("600276", "恒瑞医药"),
    ("600030", "中信证券"),
    ("600519", "贵州茅台"),
    ("600887", "伊利股份"),
    ("688981", "中芯国际"),
    ("601899", "紫金矿业"),
    ("601318", "中国平安"),
    ("688008", "澜起科技"),
    ("601088", "中国神华"),
]

# Find actual file paths by matching code suffix
code_to_path = {}
for code, _ in code_list:
    candidates = [f for f in glob.glob(f"*{code}.csv") if f.endswith(f"{code}.csv")]
    if candidates:
        code_to_path[code] = candidates[0]
    else:
        print(f"Warning: file for code {code} not found in {os.getcwd()}")

# 1) Load and preprocess
dfs = []
for code, _ in code_list:
    if code not in code_to_path:
        continue
    file = code_to_path[code]
    try:
        df = pd.read_csv(file)
    except FileNotFoundError:
        print(f"File {file} not found, skip")
        continue
    df["TradingDate"] = pd.to_datetime(df["TradingDate"])
    df = df.sort_values("TradingDate")
    df["symbol"] = code
    df["return"] = np.log(df["ClosePrice"] / df["ClosePrice"].shift(1))
    df["vol_log"] = np.log(df["Volume"] + 1)
    df["amount_log"] = np.log(df["Amount"] + 1)
    df["turnover"] = df["TurnoverRate1"]
    dfs.append(df)

if not dfs:
    raise SystemExit("No data files loaded")

panel = pd.concat(dfs).sort_values(["symbol", "TradingDate"]).reset_index(drop=True)
print(f"Total rows: {len(panel)}")
print(f"Date range: {panel['TradingDate'].min()} - {panel['TradingDate'].max()}")

# 2) Feature engineering
lags = [1, 2, 3, 5, 10]
for lag in lags:
    panel[f"ret_lag{lag}"] = panel.groupby("symbol")["return"].shift(lag)
    panel[f"vol_lag{lag}"] = panel.groupby("symbol")["vol_log"].shift(lag)
    panel[f"amount_lag{lag}"] = panel.groupby("symbol")["amount_log"].shift(lag)
    panel[f"turnover_lag{lag}"] = panel.groupby("symbol")["turnover"].shift(lag)

panel["ret_ma5"] = panel.groupby("symbol")["return"].rolling(5).mean().reset_index(0, drop=True)
panel["ret_ma20"] = panel.groupby("symbol")["return"].rolling(20).mean().reset_index(0, drop=True)
panel["ret_vol20"] = panel.groupby("symbol")["return"].rolling(20).std().reset_index(0, drop=True)
panel["turnover_ma5"] = panel.groupby("symbol")["turnover"].rolling(5).mean().reset_index(0, drop=True)
panel["turnover_ma20"] = panel.groupby("symbol")["turnover"].rolling(20).mean().reset_index(0, drop=True)

panel["target"] = panel.groupby("symbol")["return"].shift(-1)

features = [
    "ret_lag1", "ret_lag2", "ret_lag3", "ret_lag5", "ret_lag10",
    "vol_lag1", "vol_lag2", "vol_lag3", "vol_lag5",
    "amount_lag1", "amount_lag2", "amount_lag3",
    "turnover_lag1", "turnover_lag2", "turnover_lag3", "turnover_lag5",
    "ret_ma5", "ret_ma20", "ret_vol20", "turnover_ma5", "turnover_ma20",
]

panel = panel.dropna(subset=features).reset_index(drop=True)
print(f"After feature engineering rows: {len(panel)}")

# 3) Rolling backtest: rebalance at previous month end, hold current month
panel["month"] = panel["TradingDate"].dt.to_period("M")

target_year = 2024
panel_2024 = panel[panel["TradingDate"].dt.year == target_year]
monthly_dates_2024 = sorted(panel_2024["month"].unique())
if not monthly_dates_2024:
    raise SystemExit("No enough data in 2024")

print(f"{target_year} months: {monthly_dates_2024[0]} - {monthly_dates_2024[-1]} (total {len(monthly_dates_2024)})")

all_months = set(panel["month"].unique())
holding_months = monthly_dates_2024
weights_records = []
weights_months = []
portfolio_returns = []
portfolio_return_months = []
all_symbols = panel["symbol"].unique()

print(f"Holding months: {holding_months}")

for hold_month in holding_months:
    rebalance_month = hold_month - 1  # rebalance at previous month end
    if rebalance_month not in all_months:
        print(f"Skip {hold_month}: missing prev month {rebalance_month}")
        continue

    train = panel[(panel["month"] < rebalance_month) & (panel["target"].notna())]
    pred_data = panel[panel["month"] == rebalance_month]
    hold_month_data = panel[panel["month"] == hold_month]

    if len(train) == 0 or len(pred_data) == 0 or len(hold_month_data) == 0:
        print(f"Skip {hold_month}: insufficient train/pred/hold data")
        continue

    models = {}
    for sym in train["symbol"].unique():
        train_sym = train[train["symbol"] == sym]
        if len(train_sym) < 200:
            continue
        X_train = train_sym[features]
        y_train = train_sym["target"]
        if X_train.empty or y_train.empty:
            continue
        model = xgb.XGBRegressor(
            n_estimators=200,
            learning_rate=0.01,
            max_depth=3,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
        )
        model.fit(X_train, y_train)
        models[sym] = model

    if not models:
        print(f"Skip {hold_month}: no models")
        continue

    last_day_data = pred_data.groupby("symbol").tail(1)
    pred_mu = {}
    for sym, model in models.items():
        X_pred = last_day_data[last_day_data["symbol"] == sym][features]
        if X_pred.empty:
            continue
        pred_mu[sym] = model.predict(X_pred)[0]

    if not pred_mu:
        print(f"Skip {hold_month}: no predictions")
        continue

    mu = pd.Series(pred_mu).sort_index()
    hist_returns = train.pivot(index="TradingDate", columns="symbol", values="return").sort_index()
    hist_returns = hist_returns.dropna(how="all")
    common_symbols = sorted(set(hist_returns.columns[hist_returns.notna().any()]) & set(mu.index))
    if not common_symbols:
        print(f"Skip {hold_month}: no overlap hist/pred")
        continue

    hist_returns_filtered = hist_returns[common_symbols].dropna(how="all")
    if hist_returns_filtered.empty or hist_returns_filtered.count().min() < 2:
        print(f"Skip {hold_month}: insufficient cov data")
        continue

    cov = hist_returns_filtered.cov(min_periods=2)
    cov = cov.dropna(how="all").dropna(axis=1, how="all")
    ordered_symbols = cov.index.tolist()
    if not ordered_symbols:
        print(f"Skip {hold_month}: empty covariance")
        continue

    mu_filtered = mu.reindex(ordered_symbols).fillna(0.0)

    def neg_sharpe(w, mu_vec, cov_mat):
        port_ret = np.dot(w, mu_vec)
        port_vol = np.sqrt(np.dot(w, np.dot(cov_mat, w)))
        if port_vol <= 1e-8 or np.isnan(port_ret) or np.isnan(port_vol):
            return np.inf
        return -port_ret / port_vol

    n = len(ordered_symbols)
    bounds = tuple((0, 1) for _ in range(n))
    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1},)
    initial_w = np.array([1 / n] * n)

    opt = minimize(
        neg_sharpe,
        initial_w,
        args=(mu_filtered.values, cov.values),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )

    if not opt.success:
        print(f"Skip {hold_month}: optimization failed {opt.message}")
        continue

    optimal_weights_full = pd.Series(0.0, index=all_symbols)
    optimal_weights = pd.Series(opt.x, index=ordered_symbols)
    optimal_weights_full.update(optimal_weights)
    weights_records.append(optimal_weights_full)
    weights_months.append(hold_month)

    month_returns_full = hold_month_data.pivot_table(
        index="TradingDate", columns="symbol", values="return", aggfunc="mean"
    ).sort_index()
    month_returns_full = month_returns_full.dropna(how="all")
    if month_returns_full.empty:
        print(f"Skip {hold_month}: no returns data")
        continue

    aligned_weights = optimal_weights_full.reindex(month_returns_full.columns).fillna(0.0)
    if aligned_weights.sum() == 0:
        print(f"Skip {hold_month}: no tradable weights")
        continue
    aligned_weights = aligned_weights / aligned_weights.sum()

    daily_port_returns = month_returns_full.mul(aligned_weights, axis=1).sum(axis=1).dropna()
    if daily_port_returns.empty:
        print(f"Skip {hold_month}: no daily portfolio returns")
        continue

    month_port_return = daily_port_returns.sum()
    portfolio_returns.append(month_port_return)
    portfolio_return_months.append(hold_month)

if not weights_records:
    raise SystemExit("No weights generated")

weights_df = pd.DataFrame(weights_records, index=weights_months)
print("Monthly optimal weights:")
print(weights_df)

if not portfolio_returns:
    raise SystemExit("No portfolio returns generated")

portfolio_returns_series = pd.Series(portfolio_returns, index=portfolio_return_months)
print("Holding months (for plot/performance):", list(portfolio_return_months))
cum_returns = np.exp(portfolio_returns_series.cumsum()) - 1
monthly_simple = np.exp(portfolio_returns_series) - 1

annual_return = (1 + monthly_simple).prod() ** (12 / len(monthly_simple)) - 1
monthly_vol = monthly_simple.std(ddof=0)
annual_vol = monthly_vol * np.sqrt(12)
sharpe_ratio = (monthly_simple.mean() * 12) / (monthly_vol * np.sqrt(12)) if monthly_vol > 0 else float("nan")

print(f"\n2024 annualized return: {annual_return * 100:.2f}%")
print(f"2024 volatility: {annual_vol * 100:.2f}%")
print(f"2024 Sharpe ratio: {sharpe_ratio:.2f}")

fig, ax = plt.subplots(figsize=(14, 8))
plot_dates = pd.PeriodIndex(portfolio_returns_series.index, freq="M").to_timestamp()
ax.plot(plot_dates, cum_returns.values, linewidth=2, color="blue", marker="o")
ax.set_xticks(plot_dates)
ax.set_xticklabels([d.strftime("%Y-%m") for d in plot_dates], rotation=45)
ax.set_title(
    "Cumulative Returns of Machine Learning + Markowitz Portfolio Strategy in 2024\n(Based on Log Returns)",
    fontsize=16,
    fontweight="bold",
    pad=20,
)
ax.set_xlabel("Time (Months)", fontsize=12, fontweight="bold")
ax.set_ylabel("Cumulative Returns", fontsize=12, fontweight="bold")
ax.grid(True, linestyle="--", alpha=0.7)
ax.set_facecolor("#f8f9fa")
fig.patch.set_facecolor("white")

if len(cum_returns) > 0:
    start_return = cum_returns.iloc[0]
    end_return = cum_returns.iloc[-1]
    ax.annotate(
        f"Start: {start_return:.2%}",
        xy=(plot_dates[0], start_return),
        xytext=(10, 0),
        textcoords="offset points",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.7),
        arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0"),
    )
    ax.annotate(
        f"End: {end_return:.2%}",
        xy=(plot_dates[-1], end_return),
        xytext=(-10, 10),
        textcoords="offset points",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7),
        arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0"),
    )

plt.tight_layout()
plt.show()

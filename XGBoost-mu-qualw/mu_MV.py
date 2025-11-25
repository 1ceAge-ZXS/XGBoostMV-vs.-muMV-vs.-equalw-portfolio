import pandas as pd
import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# 添加检查确保所有库正确导入
try:
    import pandas as pd
    import numpy as np
    from scipy.optimize import minimize
    import matplotlib.pyplot as plt
    import warnings
    warnings.filterwarnings('ignore')
except ImportError as e:
    print(f"缺少必要的库: {e}")
    print("请安装所需库: pip install pandas numpy scipy matplotlib")
    exit(1)

# ==================== 1. 文件列表 ====================
files = [
    '后复权_600036.csv',   # 招商银行
    '后复权_600276.csv',   # 恒瑞医药
    '后复权_600030.csv',   # 中信证券
    '后复权_600519.csv',   # 贵州茅台
    '后复权_600887.csv',   # 伊利股份
    '后复权_688981.csv',   # 中芯国际
    '后复权_601899.csv',   # 紫金矿业
    '后复权_601318.csv',   # 中国平安
    '后复权_688008.csv',   # 澜起科技
    '后复权_601088.csv'    # 中国神华
]

# ==================== 2. 读取并预处理所有股票数据 ====================
dfs = []
for file in files:
    try:
        df = pd.read_csv(file)
        df['TradingDate'] = pd.to_datetime(df['TradingDate'])
        df = df.sort_values('TradingDate')
        df['symbol'] = file[4:10]  # 提取股票代码
        
        # 计算对数收益率
        df['return'] = np.log(df['ClosePrice'] / df['ClosePrice'].shift(1))
        
        dfs.append(df)
    except FileNotFoundError:
        print(f"警告: 文件 {file} 未找到，跳过该文件")
        continue
    except Exception as e:
        print(f"处理文件 {file} 时出现错误: {e}")
        continue

if not dfs:
    print("错误: 没有成功加载任何数据文件，请检查文件路径和格式")
    exit(1)

print(f"成功加载 {len(dfs)} 个文件")

# 显示每个文件的数据量和时间范围
for i, df in enumerate(dfs):
    symbol = df['symbol'].iloc[0] if not df.empty else "Unknown"
    print(f"文件 {i+1} ({symbol}): {len(df)} 行数据, 时间范围 {df['TradingDate'].min()} 到 {df['TradingDate'].max()}")

# 合并成大面板
panel = pd.concat(dfs)
panel = panel.sort_values(['symbol', 'TradingDate']).reset_index(drop=True)

print(f"合并后总数据量: {len(panel)} 行")
print(f"时间范围: {panel['TradingDate'].min()} 到 {panel['TradingDate'].max()}")
print(f"涉及股票数量: {panel['symbol'].nunique()}")
print("各股票数据量:")
print(panel['symbol'].value_counts())

# 删除缺失值
panel = panel.dropna().reset_index(drop=True)

# ==================== 3. 传统马科维茨投资组合优化 ====================
# 按月取最后一天（调仓日）
panel['month'] = panel['TradingDate'].dt.to_period('M')

# 只关注2024年的回测表现
panel_2024 = panel[panel['TradingDate'].dt.year == 2024]
print(f"2024年数据量: {len(panel_2024)} 行")
print(f"2024年数据时间范围: {panel_2024['TradingDate'].min()} 至 {panel_2024['TradingDate'].max()}")

# 获取2024年的月份（按时间排序）
monthly_dates_2024 = sorted(panel_2024['month'].unique())
print(f"2024年可回测的月份数量: {len(monthly_dates_2024)}")
if len(monthly_dates_2024) > 0:
    print(f"2024年回测时间范围: {monthly_dates_2024[0]} 至 {monthly_dates_2024[-1]}")

if len(monthly_dates_2024) == 0:
    print('错误: 2024年没有足够的数据进行回测。')
    exit(1)

prev_year_data = panel[panel['TradingDate'].dt.year < 2024]
prev_year_last_month = prev_year_data['month'].max() if not prev_year_data.empty else pd.NaT
backtest_months = monthly_dates_2024.copy()
if pd.notna(prev_year_last_month):
    backtest_months = [prev_year_last_month] + backtest_months
    print(f"Use last month of previous year ({prev_year_last_month}) to compute 2024-01 holding return")
print(f"Backtest rebalance months count: {len(backtest_months)}")
print(f"Backtest rebalance months list: {backtest_months}")

all_months_available = set(panel['month'].unique())
weights_records = []     # 记录每月权重
weights_months = []      # 调仓月份
portfolio_returns = []   # 记录下一月组合对数收益
portfolio_return_months = []  # 对应收益所属月份
all_symbols = panel['symbol'].unique()

print("\n使用传统马科维茨模型进行2024年回测")

for date in backtest_months:
    next_month = date + 1
    print(f"\n{'='*50}")
    print(f"处理月份: {date} (当月末调仓，持有下一整月)")
    print(f"{'='*50}")

    if next_month not in all_months_available:
        print(f"警告: 月份 {date} 之后缺少下一月数据，跳过")
        continue

    train = panel[panel['month'] < date]
    next_month_data = panel[panel['month'] == next_month]

    print(f"训练数据量: {len(train)} 行, 下一月数据量: {len(next_month_data)} 行")
    if train.empty or next_month_data.empty:
        print(f"警告: 在月份 {date} 缺少训练或下一月数据，跳过")
        continue

    print(f"训练数据时间范围: {train['TradingDate'].min()} 至 {train['TradingDate'].max()}")
    print(f"下一月实际收益时间范围: {next_month_data['TradingDate'].min()} 至 {next_month_data['TradingDate'].max()}")

    mean_returns = train.groupby('symbol')['return'].mean()
    print(f"平均收益率计算完成，涉及 {len(mean_returns)} 只股票")

    returns_pivot = train.pivot(index='TradingDate', columns='symbol', values='return').sort_index()
    returns_pivot = returns_pivot.dropna(how='all')
    cov_matrix = returns_pivot.cov(min_periods=2)
    cov_matrix = cov_matrix.dropna(how='all').dropna(axis=1, how='all')
    print(f"协方差矩阵计算完成，形状: {cov_matrix.shape}")

    common_assets = sorted(set(mean_returns.index) & set(cov_matrix.columns))
    if len(common_assets) == 0:
        print(f"警告: 在月份 {date} 没有共同资产，跳过该月份")
        continue

    mean_returns_filtered = mean_returns.reindex(common_assets).fillna(0.0)
    cov_matrix_filtered = cov_matrix.loc[common_assets, common_assets]

    print(f"共同资产数量: {len(common_assets)}")
    print(f"过滤后均值向量形状: {mean_returns_filtered.shape}")
    print(f"过滤后协方差矩阵形状: {cov_matrix_filtered.shape}")

    zero_var_count = (np.diag(cov_matrix_filtered.to_numpy()) == 0).sum()
    if zero_var_count > 0:
        print(f"警告: 协方差矩阵包含 {zero_var_count} 个零方差资产")
        continue

    def neg_sharpe(weights, mean_vec, cov_mat):
        port_ret = np.dot(weights, mean_vec)
        port_vol = np.sqrt(np.dot(weights, np.dot(cov_mat, weights)))
        if port_vol <= 1e-8 or np.isnan(port_ret) or np.isnan(port_vol):
            return np.inf
        return -port_ret / port_vol

    n = len(common_assets)
    if n == 0:
        print(f"警告: 在月份 {date} 没有有效的资产，跳过该月份")
        continue

    print(f"投资组合优化维度: {n}")
    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1})
    bounds = tuple((0, 1) for _ in range(n))
    init_guess = np.array([1 / n] * n)

    try:
        opt = minimize(
            neg_sharpe, init_guess,
            args=(mean_returns_filtered.values, cov_matrix_filtered.values),
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )

        if not opt.success:
            print(f"警告: 在月份 {date} 优化失败: {opt.message}")
            continue

        optimal_weights_full = pd.Series(0.0, index=all_symbols)
        optimal_weights = pd.Series(opt.x.round(4), index=common_assets)
        optimal_weights_full.update(optimal_weights)
        weights_records.append(optimal_weights_full)
        weights_months.append(date)
        print(f"成功优化投资组合")
        print(f"最优权重: {optimal_weights.to_dict()}")
    except Exception as e:
        print(f"在月份 {date} 进行投资组合优化时出现错误: {e}")
        continue

    try:
        month_returns_full = next_month_data.pivot_table(
            index='TradingDate', columns='symbol', values='return', aggfunc='mean'
        ).sort_index()
        month_returns_full = month_returns_full.dropna(how='all')
        if month_returns_full.empty:
            print(f"警告: 下一月 {next_month} 的收益数据为空，跳过")
            continue

        available_symbols = month_returns_full.columns
        aligned_weights = optimal_weights_full.reindex(available_symbols).fillna(0.0)
        weight_sum = aligned_weights.sum()
        if weight_sum == 0:
            print(f"警告: 下一月 {next_month} 没有可交易的股票权重，跳过")
            continue
        aligned_weights = aligned_weights / weight_sum

        simple_returns = np.exp(month_returns_full) - 1
        daily_port_simple = simple_returns.mul(aligned_weights, axis=1).sum(axis=1)
        daily_port_log = np.log1p(daily_port_simple).dropna()
        if daily_port_log.empty:
            print(f"警告: 下一月 {next_month} 没有有效的组合日收益，跳过")
            continue

        month_port_return = daily_port_log.sum()
        portfolio_returns.append(month_port_return)
        portfolio_return_months.append(next_month)
        print(f"成功计算组合收益（下一月 {next_month}）: {month_port_return:.6f}")
    except Exception as e:
        print(f"计算月份 {next_month} 的组合收益时出现错误: {e}")
        continue

# ==================== 4. 结果输出 ====================
print(f"\n{'#' * 60}")
print(f"2024年传统马科维茨策略表现结果")
print(f"{'#' * 60}")

if len(weights_records) > 0:
    weights_df = pd.DataFrame(weights_records, index=weights_months)
    print("\n2024年每月最优权重表（完整）：")
    print(weights_df)
else:
    print("错误: 没有生成任何有效的权重记录")
    exit(1)

if len(portfolio_returns) > 0:
    portfolio_returns_series = pd.Series(portfolio_returns, index=portfolio_return_months)
    cum_returns = np.exp(portfolio_returns_series.cumsum()) - 1
    monthly_simple = np.exp(portfolio_returns_series) - 1

    annual_return = (1 + monthly_simple).prod() ** (12 / len(monthly_simple)) - 1
    monthly_vol = monthly_simple.std(ddof=0)
    annual_vol = monthly_vol * np.sqrt(12)
    sharpe_ratio = ((monthly_simple.mean() * 12) / (monthly_vol * np.sqrt(12))
                    if monthly_vol > 0 else float('nan'))

    print(f"\n2024年年化收益率：{annual_return * 100:.2f}%")
    print(f"2024年波动率：{annual_vol * 100:.2f}%")
    print(f"2024年夏普比率：{sharpe_ratio:.2f}")

    try:
        fig, ax = plt.subplots(figsize=(14, 8))
        plot_dates = [pd.Timestamp(str(date)) for date in portfolio_returns_series.index]
        ax.plot(pd.Series(cum_returns.values, index=plot_dates), linewidth=2, color='blue')
        ax.set_title('Cumulative Returns of Traditional Markowitz Portfolio Strategy in 2024\n(Based on Historical Mean Returns and Covariance)',
                    fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('Time (Months)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Cumulative Returns', fontsize=12, fontweight='bold')
        ax.grid(True, linestyle='--', alpha=0.7)
        ax.set_facecolor('#f8f9fa')
        fig.patch.set_facecolor('white')

        if len(cum_returns) > 0:
            start_return = cum_returns.iloc[0]
            end_return = cum_returns.iloc[-1]
            ax.annotate(f'Start: {start_return:.2%}',
                       xy=(plot_dates[0], start_return),
                       xytext=(10, 0), textcoords='offset points',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen', alpha=0.7),
                       arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
            ax.annotate(f'End: {end_return:.2%}',
                       xy=(plot_dates[-1], end_return),
                       xytext=(-10, 10), textcoords='offset points',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.7),
                       arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))

        plt.tight_layout()
        plt.show()

        print("\nChart Description:")
        print("- X-axis: Time (Months)")
        print("- Y-axis: Cumulative Returns (calculated from 0)")
        print("- Curve Meaning: Performance of traditional Markowitz portfolio strategy based on historical mean returns and covariance matrix")
        print("- Start Point Annotation: Cumulative return at strategy start")
        print("- End Point Annotation: Cumulative return at strategy end")
    except Exception as e:
        print(f"绘制图表时出现错误: {e}")
        print("Cumulative Returns Data:")
        for date, cum_ret in zip(portfolio_returns_series.index, cum_returns):
            print(f"{date}: {cum_ret:.6f}")
else:
    print("错误: 没有生成任何有效的投资组合收益记录")

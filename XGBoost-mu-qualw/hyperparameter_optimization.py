import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# 添加检查确保所有库正确导入
try:
    import pandas as pd
    import numpy as np
    import xgboost as xgb
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import mean_squared_error
    import warnings
    import itertools
    warnings.filterwarnings('ignore')
except ImportError as e:
    print(f"缺少必要的库: {e}")
    print("请安装所需库: pip install pandas numpy xgboost scikit-learn")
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
        
        # 成交量、成交额取对数，换手率直接用
        df['vol_log'] = np.log(df['Volume'] + 1)
        df['amount_log'] = np.log(df['Amount'] + 1)
        df['turnover'] = df['TurnoverRate1']
        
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

# 合并成大面板
panel = pd.concat(dfs)
panel = panel.sort_values(['symbol', 'TradingDate']).reset_index(drop=True)

# ==================== 3. 超强特征工程 ====================
lags = [1, 2, 3, 5, 10]

for lag in lags:
    panel[f'ret_lag{lag}'] = panel.groupby('symbol')['return'].shift(lag)
    panel[f'vol_lag{lag}'] = panel.groupby('symbol')['vol_log'].shift(lag)
    panel[f'amount_lag{lag}'] = panel.groupby('symbol')['amount_log'].shift(lag)
    panel[f'turnover_lag{lag}'] = panel.groupby('symbol')['turnover'].shift(lag)

# 滚动统计特征
panel['ret_ma5']   = panel.groupby('symbol')['return'].rolling(5).mean().reset_index(0, drop=True)
panel['ret_ma20']  = panel.groupby('symbol')['return'].rolling(20).mean().reset_index(0, drop=True)
panel['ret_vol20'] = panel.groupby('symbol')['return'].rolling(20).std().reset_index(0, drop=True)
panel['turnover_ma5'] = panel.groupby('symbol')['turnover'].rolling(5).mean().reset_index(0, drop=True)
panel['turnover_ma20'] = panel.groupby('symbol')['turnover'].rolling(20).mean().reset_index(0, drop=True)

# 目标：预测下一日对数收益率
panel['target'] = panel.groupby('symbol')['return'].shift(-1)

# 删除缺失值
panel = panel.dropna().reset_index(drop=True)

print(f"特征工程后数据量: {len(panel)} 行")
print(f"时间范围: {panel['TradingDate'].min()} 到 {panel['TradingDate'].max()}")

# 最终特征列表
features = [
    'ret_lag1', 'ret_lag2', 'ret_lag3', 'ret_lag5', 'ret_lag10',
    'vol_lag1', 'vol_lag2', 'vol_lag3', 'vol_lag5',
    'amount_lag1', 'amount_lag2', 'amount_lag3',
    'turnover_lag1', 'turnover_lag2', 'turnover_lag3', 'turnover_lag5',
    'ret_ma5', 'ret_ma20', 'ret_vol20', 'turnover_ma5', 'turnover_ma20'
]

# ==================== 4. 超参数优化 ====================
def optimize_xgboost_hyperparameters(panel, features, target='target'):
    """
    对XGBoost模型进行超参数优化
    """
    print("开始XGBoost超参数优化...")
    
    # 定义超参数搜索空间
    param_grid = {
        'n_estimators': [200, 400, 600],
        'learning_rate': [0.01, 0.05, 0.1],
        'max_depth': [3, 5, 7],
        'subsample': [0.8, 0.9, 1.0],
        'colsample_bytree': [0.8, 0.9, 1.0]
    }
    
    # 获取所有股票代码
    symbols = panel['symbol'].unique()
    print(f"优化涉及的股票数量: {len(symbols)}")
    
    # 存储每组参数的平均表现
    results = []
    
    # 生成所有参数组合
    param_combinations = list(itertools.product(
        param_grid['n_estimators'],
        param_grid['learning_rate'],
        param_grid['max_depth'],
        param_grid['subsample'],
        param_grid['colsample_bytree']
    ))
    
    print(f"总共需要测试 {len(param_combinations)} 组参数")
    
    # 对每组参数进行测试
    for i, params in enumerate(param_combinations):
        n_estimators, learning_rate, max_depth, subsample, colsample_bytree = params
        
        # 存储每个股票的MSE
        stock_mse_list = []
        
        # 对每只股票进行时间序列交叉验证
        for symbol in symbols:
            stock_data = panel[panel['symbol'] == symbol].copy()
            
            if len(stock_data) < 100:  # 数据太少跳过
                continue
                
            X = stock_data[features]
            y = stock_data[target]
            
            if X.empty or y.empty:
                continue
                
            # 时间序列交叉验证
            tscv = TimeSeriesSplit(n_splits=3)
            mse_list = []
            
            try:
                for train_index, test_index in tscv.split(X):
                    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
                    y_train, y_test = y.iloc[train_index], y.iloc[test_index]
                    
                    # 训练模型
                    model = xgb.XGBRegressor(
                        n_estimators=n_estimators,
                        learning_rate=learning_rate,
                        max_depth=max_depth,
                        subsample=subsample,
                        colsample_bytree=colsample_bytree,
                        random_state=42,
                        n_jobs=1
                    )
                    
                    model.fit(X_train, y_train)
                    
                    # 预测并计算MSE
                    y_pred = model.predict(X_test)
                    mse = mean_squared_error(y_test, y_pred)
                    mse_list.append(mse)
                
                # 计算该股票的平均MSE
                avg_mse = np.mean(mse_list)
                stock_mse_list.append(avg_mse)
                
            except Exception as e:
                print(f"  股票 {symbol} 参数测试出错: {e}")
                continue
        
        # 计算所有股票的平均MSE
        if stock_mse_list:
            overall_mse = np.mean(stock_mse_list)
            results.append({
                'params': {
                    'n_estimators': n_estimators,
                    'learning_rate': learning_rate,
                    'max_depth': max_depth,
                    'subsample': subsample,
                    'colsample_bytree': colsample_bytree
                },
                'mse': overall_mse,
                'stock_count': len(stock_mse_list)
            })
            
            print(f"进度: {i+1}/{len(param_combinations)}, "
                  f"参数: n_estimators={n_estimators}, learning_rate={learning_rate}, "
                  f"max_depth={max_depth}, subsample={subsample}, colsample_bytree={colsample_bytree}, "
                  f"MSE: {overall_mse:.6f}")
        else:
            print(f"进度: {i+1}/{len(param_combinations)}, "
                  f"参数: n_estimators={n_estimators}, learning_rate={learning_rate}, "
                  f"max_depth={max_depth}, subsample={subsample}, colsample_bytree={colsample_bytree}, "
                  f"结果: 无有效数据")
    
    # 找到最优参数
    if results:
        best_result = min(results, key=lambda x: x['mse'])
        print(f"\n{'='*60}")
        print("超参数优化完成!")
        print(f"{'='*60}")
        print(f"最优参数:")
        for param, value in best_result['params'].items():
            print(f"  {param}: {value}")
        print(f"最优MSE: {best_result['mse']:.6f}")
        print(f"参与优化的股票数: {best_result['stock_count']}")
        
        # 显示前5个最佳参数组合
        sorted_results = sorted(results, key=lambda x: x['mse'])
        print(f"\n前5个最佳参数组合:")
        for i, result in enumerate(sorted_results[:5]):
            print(f"  {i+1}. MSE: {result['mse']:.6f}, 参数: {result['params']}")
        
        return best_result['params']
    else:
        print("错误: 没有找到有效的参数组合")
        # 返回默认参数
        return {
            'n_estimators': 400,
            'learning_rate': 0.05,
            'max_depth': 5,
            'subsample': 0.8,
            'colsample_bytree': 0.8
        }

# ==================== 5. 执行超参数优化 ====================
if __name__ == "__main__":
    best_params = optimize_xgboost_hyperparameters(panel, features)
    
    print(f"\n{'#'*60}")
    print("推荐在XGBoost_MV.py和XGBoost_BL.py中使用的超参数:")
    print(f"{'#'*60}")
    print("model = xgb.XGBRegressor(")
    for param, value in best_params.items():
        if isinstance(value, str):
            print(f"    {param}='{value}',")
        else:
            print(f"    {param}={value},")
    print("    random_state=42")
    print(")")
    
    # 保存最优参数到文件
    try:
        with open('best_xgboost_params.txt', 'w') as f:
            f.write("Best XGBoost Parameters:\n")
            for param, value in best_params.items():
                f.write(f"{param}: {value}\n")
        print(f"\n最优参数已保存到 best_xgboost_params.txt 文件中")
    except Exception as e:
        print(f"保存参数文件时出错: {e}")
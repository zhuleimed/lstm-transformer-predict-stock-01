#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LSTM-Transformer股票预测系统特征工程模块
增强版：包含更多技术指标、指数特征和衍生特征
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# 导入配置和工具函数
from config import config
from utils import log_message, format_date

# 技术指标计算函数
def calculate_technical_indicators(df, stock_code):
    """
    修复版本：使用滞后数据计算技术指标，避免数据泄露
    """
    log_message(f"为股票{stock_code}计算技术指标...", "INFO", "feature_engineer")
    
    # 复制数据避免修改原数据
    df_indicators = df.copy()
    
    # 确保数值列是浮点数
    numeric_cols = ['open', 'high', 'low', 'close', 'volume', 'amount', 'turn', 'pctChg']
    for col in numeric_cols:
        if col in df_indicators.columns:
            df_indicators[col] = pd.to_numeric(df_indicators[col], errors='coerce')
    
    # ========== 1. 移动平均线（MA）- 使用滞后数据 ==========
    for period in config.MA_PERIODS:
        if len(df_indicators) >= period:
            # 简单移动平均（使用shift(1)避免数据泄露）
            df_indicators[f'MA{period}'] = df_indicators['close'].rolling(window=period).mean().shift(1)
            # 指数移动平均
            df_indicators[f'EMA{period}'] = df_indicators['close'].ewm(span=period, adjust=False).mean().shift(1)
            # 价格相对于均线的位置
            df_indicators[f'close_to_MA{period}_ratio'] = df_indicators['close'] / df_indicators[f'MA{period}'] - 1
            df_indicators[f'close_to_EMA{period}_ratio'] = df_indicators['close'] / df_indicators[f'EMA{period}'] - 1
    
    # ========== 2. 动量指标 - 使用滞后数据 ==========
    # 收益率（不同周期）- 使用shift(1)避免数据泄露
    for period in [1, 3, 5, 10, 20]:
        df_indicators[f'return_{period}d'] = df_indicators['close'].pct_change(periods=period).shift(1) * 100
    
    # 价格变化率
    df_indicators['price_change'] = df_indicators['close'] - df_indicators['close'].shift(1)
    df_indicators['price_change_pct'] = df_indicators['close'].pct_change().shift(1) * 100
    
    # ========== 3. 相对强弱指数（RSI）- 使用滞后数据 ==========
    for period in config.RSI_PERIODS:
        if len(df_indicators) >= period:
            delta = df_indicators['close'].diff().shift(1)  # 使用滞后数据
            gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
            rs = gain / (loss + 1e-8)
            df_indicators[f'RSI_{period}'] = 100 - (100 / (1 + rs))
    
    # ========== 4. MACD指标 - 使用滞后数据 ==========
    if len(df_indicators) >= config.MACD_SLOW:
        # 计算EMA（使用shift(1)）
        ema_fast = df_indicators['close'].ewm(span=config.MACD_FAST, adjust=False).mean().shift(1)
        ema_slow = df_indicators['close'].ewm(span=config.MACD_SLOW, adjust=False).mean().shift(1)
        
        # MACD线
        df_indicators['MACD'] = ema_fast - ema_slow
        # 信号线
        df_indicators['MACD_signal'] = df_indicators['MACD'].ewm(span=config.MACD_SIGNAL, adjust=False).mean()
        # 柱状图
        df_indicators['MACD_hist'] = df_indicators['MACD'] - df_indicators['MACD_signal']
        # MACD交叉信号 - 这里不能用shift，因为交叉信号是离散的
        df_indicators['MACD_cross'] = ((df_indicators['MACD'] > df_indicators['MACD_signal']) & 
                                       (df_indicators['MACD'].shift(1) <= df_indicators['MACD_signal'].shift(1))).astype(int)
    
    # ========== 5. 布林带（Bollinger Bands）- 使用滞后数据 ==========
    if len(df_indicators) >= config.BOLL_PERIOD:
        # 中轨（20日均线）
        df_indicators['BB_middle'] = df_indicators['close'].rolling(window=config.BOLL_PERIOD).mean().shift(1)
        # 标准差
        bb_std = df_indicators['close'].rolling(window=config.BOLL_PERIOD).std().shift(1)
        # 上轨和下轨
        df_indicators['BB_upper'] = df_indicators['BB_middle'] + (bb_std * config.BOLL_STD)
        df_indicators['BB_lower'] = df_indicators['BB_middle'] - (bb_std * config.BOLL_STD)
        # 布林带宽度和位置
        df_indicators['BB_width'] = (df_indicators['BB_upper'] - df_indicators['BB_lower']) / (df_indicators['BB_middle'] + 1e-8)
        df_indicators['BB_position'] = (df_indicators['close'] - df_indicators['BB_lower']) / (df_indicators['BB_upper'] - df_indicators['BB_lower'] + 1e-8)
    
    # ========== 6. 波动率指标 - 使用滞后数据 ==========
    # 真实波幅（ATR）
    if len(df_indicators) >= 14:
        high_low = df_indicators['high'] - df_indicators['low']
        high_close = np.abs(df_indicators['high'] - df_indicators['close'].shift(1))
        low_close = np.abs(df_indicators['low'] - df_indicators['close'].shift(1))
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df_indicators['ATR_14'] = true_range.rolling(window=14).mean().shift(1)
    
    # 价格波动率（标准差）
    for period in [5, 10, 20, 30]:
        if len(df_indicators) >= period:
            df_indicators[f'volatility_{period}d'] = df_indicators['close'].pct_change().rolling(window=period).std().shift(1) * 100
    
    # ========== 7. 成交量指标 - 使用滞后数据 ==========
    # 成交量移动平均
    for period in [5, 10, 20, 30]:
        if len(df_indicators) >= period:
            df_indicators[f'volume_MA{period}'] = df_indicators['volume'].rolling(window=period).mean().shift(1)
            df_indicators[f'volume_ratio_MA{period}'] = df_indicators['volume'] / (df_indicators[f'volume_MA{period}'] + 1e-8)
    
    # 成交量加权平均价格（VWAP）
    if 'amount' in df_indicators.columns and 'volume' in df_indicators.columns:
        df_indicators['VWAP'] = (df_indicators['amount'] / df_indicators['volume']).rolling(window=20).mean().shift(1)
    
    # OBV（能量潮）- 使用滞后数据
    df_indicators['OBV'] = 0
    for i in range(2, len(df_indicators)):  # 从第2天开始，使用前一天的收盘价
        if df_indicators['close'].iloc[i] > df_indicators['close'].iloc[i-1]:
            df_indicators.loc[df_indicators.index[i], 'OBV'] = df_indicators['OBV'].iloc[i-1] + df_indicators['volume'].iloc[i]
        elif df_indicators['close'].iloc[i] < df_indicators['close'].iloc[i-1]:
            df_indicators.loc[df_indicators.index[i], 'OBV'] = df_indicators['OBV'].iloc[i-1] - df_indicators['volume'].iloc[i]
        else:
            df_indicators.loc[df_indicators.index[i], 'OBV'] = df_indicators['OBV'].iloc[i-1]
    
    # ========== 8. 价格形态特征 - 使用滞后数据 ==========
    # 价格范围（振幅）
    df_indicators['price_range'] = (df_indicators['high'] - df_indicators['low']) / df_indicators['close'].shift(1).replace(0, 1e-8) * 100
    # 价格位置（收盘价在当日价格区间中的位置）
    df_indicators['price_position'] = (df_indicators['close'] - df_indicators['low']) / (df_indicators['high'] - df_indicators['low'] + 1e-8)
    
    # 缺口（Gap）
    df_indicators['gap_up'] = (df_indicators['open'] > df_indicators['high'].shift(1)).astype(int)
    df_indicators['gap_down'] = (df_indicators['open'] < df_indicators['low'].shift(1)).astype(int)
    df_indicators['gap_size'] = (df_indicators['open'] / df_indicators['close'].shift(1).replace(0, 1e-8) - 1) * 100
    
    # 处理缺失值
    df_indicators = df_indicators.fillna(method='ffill').fillna(method='bfill').fillna(0)
    
    log_message(f"技术指标计算完成，新增特征数: {len(df_indicators.columns) - len(df.columns)}", "INFO", "feature_engineer")
    
    return df_indicators

def calculate_index_features(df, stock_code, index_data_cache):
    """
    计算指数特征（简化版，避免特征维度爆炸）
    """
    log_message(f"为股票{stock_code}计算指数特征...", "INFO", "feature_engineer")
    
    if not config.USE_INDEX_FEATURES or not index_data_cache:
        return df
    
    df_index = df.copy()
    
    # 确保日期列是datetime格式
    if 'date' not in df_index.columns:
        log_message("股票数据中没有date列，无法计算指数特征", "WARNING", "feature_engineer")
        return df_index
    
    df_index['date'] = pd.to_datetime(df_index['date'])
    
    # 只选择最重要的指数特征
    important_indices = ['shangzhengzhishu', 'hushen300', 'zhongzheng500']
    
    for index_key in important_indices:
        if index_key in index_data_cache:
            index_df = index_data_cache[index_key].copy()
            index_df['date'] = pd.to_datetime(index_df['date'])
            
            # 只选择基础特征，不包含技术指标
            base_features = ['close', 'pctChg', 'volume']
            available_features = [f for f in base_features if f in index_df.columns]
            
            if not available_features:
                continue
                
            # 创建要合并的特征
            features_to_merge = index_df[['date'] + available_features].copy()
            
            # 重命名列
            rename_dict = {}
            for col in available_features:
                rename_dict[col] = f'idx_{index_key[:4]}_{col}'
            
            features_to_merge = features_to_merge.rename(columns=rename_dict)
            
            # 按日期合并
            df_index = pd.merge(df_index, features_to_merge, on='date', how='left')
            
            # 计算相对强度（个股 vs 指数）
            if 'pctChg' in df_index.columns and f'idx_{index_key[:4]}_pctChg' in df_index.columns:
                df_index[f'relative_to_{index_key[:4]}'] = df_index['pctChg'] - df_index[f'idx_{index_key[:4]}_pctChg']
    
    # 处理缺失值
    df_index = df_index.fillna(method='ffill').fillna(method='bfill').fillna(0)
    
    log_message(f"指数特征计算完成，新增特征数: {len(df_index.columns) - len(df.columns)}", "INFO", "feature_engineer")
    
    return df_index

def calculate_market_features(df, stock_code, market_data_cache):
    """
    计算市场特征（市场广度、强度等）
    
    参数:
        df: 股票数据DataFrame
        stock_code: 股票代码
        market_data_cache: 市场数据缓存（如果有多进程计算）
    
    返回:
        包含市场特征的DataFrame
    """
    log_message(f"为股票{stock_code}计算市场特征...", "INFO", "feature_engineer")
    
    if not config.USE_MARKET_FEATURES:
        return df
    
    df_market = df.copy()
    
    # 这里可以添加市场特征计算逻辑
    # 例如：市场上涨家数比例、涨停家数、跌停家数等
    
    # 由于市场特征通常需要全市场数据计算，这里使用简化版本
    # 实际应用中可以从预计算的市场特征缓存中获取
    
    log_message(f"市场特征计算完成", "INFO", "feature_engineer")
    
    return df_market

def calculate_enhanced_features(df, stock_code):
    """
    计算增强特征（衍生特征、复合特征等）
    
    参数:
        df: 股票数据DataFrame
        stock_code: 股票代码
    
    返回:
        包含增强特征的DataFrame
    """
    log_message(f"为股票{stock_code}计算增强特征...", "INFO", "feature_engineer")
    
    if not config.USE_ENHANCED_FEATURES:
        return df
    
    df_enhanced = df.copy()
    
    # ========== 1. 价格动量衍生特征 ==========
    # 动量加速（动量的变化率）
    if 'return_5d' in df_enhanced.columns and 'return_10d' in df_enhanced.columns:
        df_enhanced['momentum_accel_5_10'] = df_enhanced['return_5d'] - df_enhanced['return_10d']
    
    # 动量一致性（不同周期动量的相关性）
    if all(f'return_{period}d' in df_enhanced.columns for period in [1, 3, 5, 10]):
        # 计算短期和长期动量的比值
        df_enhanced['momentum_ratio_short_long'] = df_enhanced['return_5d'] / (df_enhanced['return_20d'].abs() + 1e-8)
    
    # ========== 2. 成交量衍生特征 ==========
    # 量价配合度（价格变化与成交量变化的相关系数）
    if 'price_change_pct' in df_enhanced.columns and 'volume' in df_enhanced.columns:
        # 计算滚动相关系数
        df_enhanced['price_volume_corr_5'] = df_enhanced['price_change_pct'].rolling(window=5).corr(df_enhanced['volume'].pct_change())
        df_enhanced['price_volume_corr_10'] = df_enhanced['price_change_pct'].rolling(window=10).corr(df_enhanced['volume'].pct_change())
    
    # 成交量集中度（大单比例估算）
    if 'volume' in df_enhanced.columns and 'amount' in df_enhanced.columns:
        # 估算平均交易价格
        avg_price = df_enhanced['amount'] / (df_enhanced['volume'] + 1e-8)
        # 估算平均每笔交易金额
        df_enhanced['avg_trade_value'] = avg_price * 100  # 假设每手100股
    
    # ========== 3. 技术指标复合特征 ==========
    # 多指标共振（多个技术指标同时发出信号）
    signal_columns = []
    if 'MACD_cross' in df_enhanced.columns:
        signal_columns.append('MACD_cross')
    if 'RSI_oversold' in df_enhanced.columns:
        signal_columns.append('RSI_oversold')
    if 'RSI_overbought' in df_enhanced.columns:
        signal_columns.append('RSI_overbought')
    
    if signal_columns:
        # 计算信号强度（同时发出的信号数量）
        df_enhanced['tech_signal_strength'] = df_enhanced[signal_columns].sum(axis=1)
    
    # ========== 4. 波动率衍生特征 ==========
    # 波动率聚集（波动率的自相关性）
    if 'volatility_10d' in df_enhanced.columns:
        df_enhanced['volatility_cluster'] = ((df_enhanced['volatility_10d'] > df_enhanced['volatility_10d'].rolling(window=20).mean()) &
                                           (df_enhanced['volatility_10d'].shift(1) > df_enhanced['volatility_10d'].rolling(window=20).mean().shift(1))).astype(int)
    
    # ========== 5. 时间序列特征 ==========
    # 季节性因子（月份效应）
    if 'month' in df_enhanced.columns:
        # 月份哑变量
        for month in range(1, 13):
            df_enhanced[f'month_{month}'] = (df_enhanced['month'] == month).astype(int)
    
    # 星期效应
    if 'day_of_week' in df_enhanced.columns:
        # 周一和周五效应
        df_enhanced['is_monday'] = (df_enhanced['day_of_week'] == 0).astype(int)
        df_enhanced['is_friday'] = (df_enhanced['day_of_week'] == 4).astype(int)
    
    # ========== 6. 价格模式特征 ==========
    # 连续上涨/下跌天数
    df_enhanced['consecutive_up'] = 0
    df_enhanced['consecutive_down'] = 0
    
    for i in range(1, len(df_enhanced)):
        if df_enhanced['close'].iloc[i] > df_enhanced['close'].iloc[i-1]:
            df_enhanced.loc[df_enhanced.index[i], 'consecutive_up'] = df_enhanced['consecutive_up'].iloc[i-1] + 1
        elif df_enhanced['close'].iloc[i] < df_enhanced['close'].iloc[i-1]:
            df_enhanced.loc[df_enhanced.index[i], 'consecutive_down'] = df_enhanced['consecutive_down'].iloc[i-1] + 1
    
    # 处理缺失值
    df_enhanced = df_enhanced.fillna(method='ffill').fillna(method='bfill').fillna(0)
    
    log_message(f"增强特征计算完成，新增特征数: {len(df_enhanced.columns) - len(df.columns)}", "INFO", "feature_engineer")
    
    return df_enhanced

def prepare_features_for_stock(stock_code, index_data_cache=None, market_data_cache=None):
    """
    为单只股票准备所有特征
    """
    log_message(f"开始为股票{stock_code}准备特征...", "INFO", "feature_engineer")
    
    try:
        # 1. 加载股票数据
        file_path = os.path.join(config.DATA_DIR, f"{stock_code}.csv")
        if not os.path.exists(file_path):
            log_message(f"股票数据文件不存在: {file_path}", "ERROR", "feature_engineer")
            return None
        
        df = pd.read_csv(file_path, encoding='utf-8')
        log_message(f"成功加载股票数据: {stock_code}, 原始形状: {df.shape}", "INFO", "feature_engineer")
        
        # 2. 数据清洗和基本处理
        # 转换数值类型
        numeric_cols = ['open', 'high', 'low', 'close', 'volume', 'amount', 
                       'turn', 'pctChg', 'peTTM', 'pbMRQ', 'psTTM', 'pcfNcfTTM']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # 按日期排序
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date').reset_index(drop=True)
        
        # 过滤ST股
        if 'isST' in df.columns:
            st_mask = df['isST'] == '1'
            if st_mask.any():
                log_message(f"过滤ST股数据: {stock_code}", "INFO", "feature_engineer")
                df = df[~st_mask].copy()
        
        # 检查数据量
        if len(df) < config.MIN_HISTORY_DAYS:
            log_message(f"股票{stock_code}数据不足: {len(df)} < {config.MIN_HISTORY_DAYS}", "WARNING", "feature_engineer")
            return None
        
        # 3. 计算目标变量 - 修复逻辑
        # 获取预测时间窗口
        horizon = config.PREDICTION_HORIZON
        
        # 根据预测时间窗口计算目标（正确计算累计收益率）
        if horizon == 1:
            # 预测下一天涨跌幅
            df['target'] = df['close'].shift(-1) / df['close'] - 1
        else:
            # 预测未来多天累计收益率
            # 正确计算未来N天的累计收益率
            future_close = df['close'].shift(-horizon)
            df['target'] = future_close / df['close'] - 1
        
        # 将收益率转换为百分比
        df['target'] = df['target'] * 100
        
        # 删除最后horizon行（没有未来数据）
        if horizon > 0:
            df = df.iloc[:-horizon].reset_index(drop=True)
        
        # 4. 计算技术指标
        if config.USE_TECHNICAL_INDICATORS:
            df = calculate_technical_indicators(df, stock_code)
        
        # 5. 计算指数特征 - 简化版本
        if config.USE_INDEX_FEATURES and index_data_cache:
            df = calculate_index_features(df, stock_code, index_data_cache)
        
        # 6. 计算市场特征
        if config.USE_MARKET_FEATURES and market_data_cache:
            df = calculate_market_features(df, stock_code, market_data_cache)
        
        # 7. 计算增强特征
        if config.USE_ENHANCED_FEATURES:
            df = calculate_enhanced_features(df, stock_code)
        
        # 8. 特征选择 - 添加特征筛选逻辑
        # 删除常数特征和相关性过高的特征
        df = remove_constant_features(df)
        df = remove_highly_correlated_features(df)
        
        # 9. 处理缺失值
        df = df.fillna(method='ffill').fillna(method='bfill').fillna(0)
        
        # 10. 限制数据量
        if len(df) > config.MAX_HISTORY_DAYS:
            df = df.iloc[-config.MAX_HISTORY_DAYS:].reset_index(drop=True)
        
        log_message(f"股票{stock_code}特征准备完成，最终形状: {df.shape}", "INFO", "feature_engineer")
        
        return df
        
    except Exception as e:
        log_message(f"为股票{stock_code}准备特征失败: {str(e)}", "ERROR", "feature_engineer")
        import traceback
        traceback.print_exc()
        return None

def remove_constant_features(df):
    """删除常数特征"""
    constant_cols = []
    for col in df.columns:
        if col not in ['date', 'target']:
            if df[col].std() == 0:
                constant_cols.append(col)
    
    if constant_cols:
        log_message(f"删除常数特征: {len(constant_cols)}个", "INFO", "feature_engineer")
        df = df.drop(columns=constant_cols)
    
    return df

def remove_highly_correlated_features(df, threshold=0.95):
    """删除高度相关的特征"""
    if len(df.columns) > 100:  # 只在特征很多时执行
        exclude_cols = ['date', 'target']
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        if len(feature_cols) < 2:
            return df
        
        # 计算相关系数矩阵
        corr_matrix = df[feature_cols].corr().abs()
        upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        
        # 找到相关性高于阈值的特征
        to_drop = [column for column in upper_tri.columns if any(upper_tri[column] > threshold)]
        
        if to_drop:
            log_message(f"删除高度相关特征: {len(to_drop)}个", "INFO", "feature_engineer")
            df = df.drop(columns=to_drop)
    
    return df

def load_index_data():
    """
    加载所有指数数据
    
    返回:
        指数数据缓存字典
    """
    log_message("开始加载指数数据...", "INFO", "feature_engineer")
    
    index_data_cache = {}
    
    if not os.path.exists(config.INDEX_DATA_DIR):
        log_message(f"指数数据目录不存在: {config.INDEX_DATA_DIR}", "ERROR", "feature_engineer")
        return index_data_cache
    
    for index_key, index_name in config.INDEX_MAPPING.items():
        file_path = os.path.join(config.INDEX_DATA_DIR, f"{index_key}.csv")
        
        if os.path.exists(file_path):
            try:
                index_df = pd.read_csv(file_path, encoding='utf-8')
                
                # 基本数据清洗
                numeric_cols = ['open', 'high', 'low', 'close', 'volume', 'pctChg']
                for col in numeric_cols:
                    if col in index_df.columns:
                        index_df[col] = pd.to_numeric(index_df[col], errors='coerce')
                
                if 'date' in index_df.columns:
                    index_df['date'] = pd.to_datetime(index_df['date'])
                    index_df = index_df.sort_values('date').reset_index(drop=True)
                
                # 计算指数技术指标（与个股相同的技术指标）
                index_df = calculate_technical_indicators(index_df, index_key)
                
                index_data_cache[index_key] = index_df
                log_message(f"成功加载指数: {index_name} ({index_key}), 数据形状: {index_df.shape}", "INFO", "feature_engineer")
                
            except Exception as e:
                log_message(f"加载指数{index_name}失败: {str(e)}", "ERROR", "feature_engineer")
        else:
            log_message(f"指数文件不存在: {file_path}", "WARNING", "feature_engineer")
    
    log_message(f"指数数据加载完成，共加载{len(index_data_cache)}个指数", "INFO", "feature_engineer")
    
    return index_data_cache

def create_sequences(df, feature_columns, target_column='target'):
    """
    创建时间序列数据（滑动窗口）
    
    参数:
        df: 包含特征的DataFrame
        feature_columns: 特征列名列表
        target_column: 目标列名
    
    返回:
        X_seq: 特征序列 [n_sequences, window_size, n_features]
        y_seq: 目标序列 [n_sequences]
    """
    window_size = config.WINDOW_SIZE
    n_samples = len(df)
    
    # 确保有足够的数据
    if n_samples < window_size + config.PREDICTION_HORIZON:
        log_message(f"数据不足，无法创建序列: {n_samples} < {window_size + config.PREDICTION_HORIZON}", "WARNING", "feature_engineer")
        return np.array([]), np.array([])
    
    X_seq = []
    y_seq = []
    
    # 提取特征和目标数据
    X = df[feature_columns].values
    y = df[target_column].values
    
    # 创建序列
    for i in range(n_samples - window_size - config.PREDICTION_HORIZON + 1):
        # 特征序列：过去window_size天的数据
        X_seq.append(X[i:(i + window_size)])
        # 目标：未来prediction_horizon天的涨跌幅（已经在前面的步骤中计算好）
        target_idx = i + window_size + config.PREDICTION_HORIZON - 1
        y_seq.append(y[target_idx])
    
    X_seq = np.array(X_seq)
    y_seq = np.array(y_seq)
    
    log_message(f"序列创建完成: X形状={X_seq.shape}, y形状={y_seq.shape}", "INFO", "feature_engineer")
    
    return X_seq, y_seq

if __name__ == "__main__":
    print("特征工程模块测试")
    
    # 测试指数数据加载
    index_data = load_index_data()
    print(f"加载了{len(index_data)}个指数的数据")
    
    # 测试单个股票特征准备
    if config.STOCK_CODES:
        test_stock = config.STOCK_CODES[0]
        df_features = prepare_features_for_stock(test_stock, index_data)
        if df_features is not None:
            print(f"股票{test_stock}特征准备成功，数据形状: {df_features.shape}")
            print(f"特征列数: {len(df_features.columns)}")
            print(f"前5个特征列: {list(df_features.columns[:5])}")
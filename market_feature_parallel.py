#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LSTM-Transformer股票预测系统市场特征并行计算模块
用于加速市场特征计算，支持多进程并行处理
"""

import os
import pandas as pd
import numpy as np
import time
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 多进程库
import multiprocessing as mp
from multiprocessing import cpu_count
from functools import partial

# 导入配置和工具函数
from config import config
from utils import log_message

# ============================================================================
# 全局共享数据容器（用于进程间数据共享）
# ============================================================================

_shared_data = None

def init_worker(shared_data):
    """
    初始化工作进程，设置共享数据
    """
    global _shared_data
    _shared_data = shared_data
    # 设置numpy随机种子，确保结果可复现
    np.random.seed(config.SEED + mp.current_process().pid)

# ============================================================================
# 核心计算函数
# ============================================================================

def calculate_market_breadth_parallel(stock_data_cache, date_str):
    """
    并行计算市场广度特征
    """
    total_stocks = 0
    up_count = 0
    limit_up_count = 0
    limit_down_count = 0
    
    for stock_code, df in stock_data_cache.items():
        if 'date' not in df.columns or 'pctChg' not in df.columns:
            continue
        
        # 查找该日期在数据中的位置
        date_mask = df['date'] == date_str
        if not date_mask.any():
            continue
        
        target_idx = date_mask[date_mask].index[0]
        total_stocks += 1
        
        pctchg = df.iloc[target_idx]['pctChg']
        if pd.notna(pctchg):
            # 上涨股票计数
            if pctchg > 0:
                up_count += 1
            
            # 涨停判断（根据股票类型）
            if stock_code.startswith(('300', '688')):
                # 创业板/科创板，涨跌幅20%
                if pctchg >= 19.5:  # 考虑数据精度误差
                    limit_up_count += 1
                elif pctchg <= -19.5:
                    limit_down_count += 1
            else:
                # 主板，涨跌幅10%
                if pctchg >= 9.5:  # 考虑数据精度误差
                    limit_up_count += 1
                elif pctchg <= -9.5:
                    limit_down_count += 1
    
    breadth_features = {
        'market_total_stocks': total_stocks,
        'market_up_ratio': up_count / max(total_stocks, 1),
        'market_limit_up_count': limit_up_count,
        'market_limit_down_count': limit_down_count,
        'market_limit_up_ratio': limit_up_count / max(total_stocks, 1),
        'market_up_down_ratio': limit_up_count / max(limit_down_count, 1) if limit_down_count > 0 else 0
    }
    
    return breadth_features

def calculate_market_strength_parallel(stock_data_cache, date_str):
    """
    并行计算市场强度特征
    """
    pct_changes = []
    amplitudes = []
    volumes = []
    
    for stock_code, df in stock_data_cache.items():
        if 'date' not in df.columns:
            continue
        
        date_mask = df['date'] == date_str
        if not date_mask.any():
            continue
        
        target_idx = date_mask[date_mask].index[0]
        
        # 涨跌幅
        if 'pctChg' in df.columns:
            pctchg = df.iloc[target_idx]['pctChg']
            if pd.notna(pctchg):
                pct_changes.append(pctchg)
        
        # 振幅
        if all(col in df.columns for col in ['high', 'low', 'close']):
            high = df.iloc[target_idx]['high']
            low = df.iloc[target_idx]['low']
            prev_close = df.iloc[target_idx-1]['close'] if target_idx > 0 else df.iloc[target_idx]['close']
            if pd.notna(high) and pd.notna(low) and pd.notna(prev_close) and prev_close != 0:
                amplitude = (high - low) / prev_close * 100
                amplitudes.append(amplitude)
        
        # 成交量
        if 'volume' in df.columns:
            volume = df.iloc[target_idx]['volume']
            if pd.notna(volume):
                volumes.append(volume)
    
    strength_features = {
        'market_avg_pctchg': np.mean(pct_changes) if pct_changes else 0,
        'market_std_pctchg': np.std(pct_changes) if len(pct_changes) > 1 else 0,
        'market_median_pctchg': np.median(pct_changes) if pct_changes else 0,
        'market_avg_amplitude': np.mean(amplitudes) if amplitudes else 0,
        'market_total_volume': np.sum(volumes) if volumes else 0,
        'market_avg_volume': np.mean(volumes) if volumes else 0
    }
    
    return strength_features

def calculate_index_features_parallel(index_data_cache, date_str):
    """
    并行计算指数特征
    """
    index_features = {}
    
    for index_key, index_df in index_data_cache.items():
        if 'date' not in index_df.columns:
            continue
        
        date_mask = index_df['date'] == date_str
        if not date_mask.any():
            continue
        
        target_idx = date_mask[date_mask].index[0]
        
        # 基础指数特征
        if 'pctChg' in index_df.columns:
            pctchg = index_df.iloc[target_idx]['pctChg']
            feature_key = f'idx_{index_key[:4]}_pctchg'
            index_features[feature_key] = pctchg if pd.notna(pctchg) else 0
        
        if 'close' in index_df.columns:
            close = index_df.iloc[target_idx]['close']
            feature_key = f'idx_{index_key[:4]}_close'
            index_features[feature_key] = close if pd.notna(close) else 0
        
        if 'volume' in index_df.columns:
            volume = index_df.iloc[target_idx]['volume']
            feature_key = f'idx_{index_key[:4]}_volume'
            index_features[feature_key] = volume if pd.notna(volume) else 0
        
        # 指数技术指标特征
        tech_indicators = ['MA20', 'RSI_14', 'MACD', 'BB_position']
        for indicator in tech_indicators:
            if indicator in index_df.columns:
                value = index_df.iloc[target_idx][indicator]
                feature_key = f'idx_{index_key[:4]}_{indicator.lower()}'
                index_features[feature_key] = value if pd.notna(value) else 0
    
    return index_features

def calculate_enhanced_market_features_parallel(stock_data_cache, date_str):
    """
    并行计算增强市场特征
    """
    enhanced_features = {}
    
    # 收集所有股票在目标日期的数据
    stock_data_list = []
    for stock_code, df in stock_data_cache.items():
        if 'date' not in df.columns:
            continue
        
        date_mask = df['date'] == date_str
        if not date_mask.any():
            continue
        
        target_idx = date_mask[date_mask].index[0]
        stock_data_list.append({
            'code': stock_code,
            'df': df,
            'idx': target_idx
        })
    
    if not stock_data_list:
        return enhanced_features
    
    # 1. 市场资金流向特征
    inflow_total = 0
    outflow_total = 0
    
    for stock_data in stock_data_list:
        df = stock_data['df']
        idx = stock_data['idx']
        
        if all(col in df.columns for col in ['close', 'open', 'volume']):
            close = df.iloc[idx]['close']
            open_price = df.iloc[idx]['open']
            volume = df.iloc[idx]['volume']
            
            if pd.notna(close) and pd.notna(open_price) and pd.notna(volume):
                if close > open_price:  # 上涨，资金流入
                    inflow_total += (close - open_price) * volume
                elif close < open_price:  # 下跌，资金流出
                    outflow_total += (open_price - close) * volume
    
    if outflow_total > 0:
        enhanced_features['market_inflow_outflow_ratio'] = inflow_total / outflow_total
    else:
        enhanced_features['market_inflow_outflow_ratio'] = inflow_total if inflow_total > 0 else 1.0
    
    enhanced_features['market_net_inflow'] = inflow_total - outflow_total
    
    # 2. 市场结构特征
    large_cap_pct = []
    small_cap_pct = []
    
    for stock_data in stock_data_list:
        stock_code = stock_data['code']
        df = stock_data['df']
        idx = stock_data['idx']
        
        if 'pctChg' in df.columns:
            pctchg = df.iloc[idx]['pctChg']
            if pd.notna(pctchg):
                # 简单按代码前缀区分大小盘
                if stock_code.startswith(('600', '601', '603', '000')):
                    large_cap_pct.append(pctchg)
                else:
                    small_cap_pct.append(pctchg)
    
    if large_cap_pct:
        enhanced_features['large_cap_avg_pctchg'] = np.mean(large_cap_pct)
    else:
        enhanced_features['large_cap_avg_pctchg'] = 0
    
    if small_cap_pct:
        enhanced_features['small_cap_avg_pctchg'] = np.mean(small_cap_pct)
    else:
        enhanced_features['small_cap_avg_pctchg'] = 0
    
    if large_cap_pct and small_cap_pct:
        enhanced_features['large_small_spread'] = np.mean(large_cap_pct) - np.mean(small_cap_pct)
    else:
        enhanced_features['large_small_spread'] = 0
    
    # 3. 市场情绪特征
    advance_count = 0
    decline_count = 0
    
    for stock_data in stock_data_list:
        df = stock_data['df']
        idx = stock_data['idx']
        
        if 'pctChg' in df.columns:
            pctchg = df.iloc[idx]['pctChg']
            if pd.notna(pctchg):
                if pctchg > 0:
                    advance_count += 1
                elif pctchg < 0:
                    decline_count += 1
    
    total_count = advance_count + decline_count
    if total_count > 0:
        enhanced_features['market_advance_decline_ratio'] = advance_count / total_count
        enhanced_features['market_advance_decline_diff'] = advance_count - decline_count
    else:
        enhanced_features['market_advance_decline_ratio'] = 0.5
        enhanced_features['market_advance_decline_diff'] = 0
    
    return enhanced_features

# ============================================================================
# 工作进程函数
# ============================================================================

def calculate_batch_market_features(date_batch):
    """
    计算一批日期的市场特征（工作进程函数）
    
    参数:
        date_batch: 日期批次列表
    
    返回:
        字典 {date_str: features}
    """
    global _shared_data
    
    if _shared_data is None:
        return {}
    
    # 从共享数据中获取所需数据
    stock_data_cache = _shared_data.get('stock_data_cache', {})
    index_data_cache = _shared_data.get('index_data_cache', {})
    
    results = {}
    
    for date_str in date_batch:
        features = {}
        
        # 1. 市场广度指标
        breadth_features = calculate_market_breadth_parallel(stock_data_cache, date_str)
        features.update(breadth_features)
        
        # 2. 市场强度指标
        strength_features = calculate_market_strength_parallel(stock_data_cache, date_str)
        features.update(strength_features)
        
        # 3. 指数指标
        index_features = calculate_index_features_parallel(index_data_cache, date_str)
        features.update(index_features)
        
        # 4. 增强市场特征
        enhanced_features = calculate_enhanced_market_features_parallel(stock_data_cache, date_str)
        features.update(enhanced_features)
        
        results[date_str] = features
    
    return results

# ============================================================================
# 主并行计算函数
# ============================================================================

def precompute_all_market_features_parallel(stock_data_cache, index_data_cache, target_dates):
    """
    并行预计算所有目标日期的市场特征
    
    参数:
        stock_data_cache: 股票数据缓存字典
        index_data_cache: 指数数据缓存字典
        target_dates: 目标日期列表
    
    返回:
        市场特征缓存字典 {date_str: features}
    """
    if not target_dates:
        log_message("没有目标日期需要计算", "WARNING", "market_feature_parallel")
        return {}
    
    start_time = time.time()
    log_message(f"开始并行计算 {len(target_dates)} 个日期的市场特征", "INFO", "market_feature_parallel")
    
    # 确定工作进程数
    if config.MULTIPROCESS_WORKERS:
        n_workers = min(config.MULTIPROCESS_WORKERS, cpu_count())
    else:
        n_workers = max(1, cpu_count() - 4)  # 保留4个核心给系统
    
    log_message(f"使用 {n_workers} 个工作进程", "INFO", "market_feature_parallel")
    
    # 准备共享数据
    shared_data = {
        'stock_data_cache': stock_data_cache,
        'index_data_cache': index_data_cache
    }
    
    # 将日期分批（每批处理10个日期）
    batch_size = 10
    date_batches = []
    for i in range(0, len(target_dates), batch_size):
        date_batches.append(target_dates[i:i+batch_size])
    
    log_message(f"将 {len(target_dates)} 个日期分成 {len(date_batches)} 个批次", 
               "INFO", "market_feature_parallel")
    
    market_features_cache = {}
    
    try:
        # 创建进程池
        with mp.Pool(
            processes=n_workers,
            initializer=init_worker,
            initargs=(shared_data,),
            maxtasksperchild=20  # 每个进程处理20个任务后重启，防止内存泄漏
        ) as pool:
            
            # 并行处理所有批次
            completed = 0
            total_batches = len(date_batches)
            
            # 使用imap_unordered提高效率
            for batch_result in pool.imap_unordered(calculate_batch_market_features, date_batches):
                # 更新主缓存
                market_features_cache.update(batch_result)
                
                # 更新进度
                completed += 1
                if completed % 5 == 0 or completed == total_batches:
                    progress = completed / total_batches
                    elapsed = time.time() - start_time
                    log_message(f"进度: {completed}/{total_batches} ({progress:.1%}) - 已用时: {elapsed:.1f}秒",
                              "INFO", "market_feature_parallel")
            
            pool.close()
            pool.join()
        
        elapsed_time = time.time() - start_time
        log_message(f"并行计算完成，总用时: {elapsed_time:.1f}秒，平均每个日期: {elapsed_time/len(target_dates):.3f}秒", 
                   "INFO", "market_feature_parallel")
        
        return market_features_cache
        
    except Exception as e:
        log_message(f"并行计算失败: {str(e)}", "ERROR", "market_feature_parallel")
        import traceback
        traceback.print_exc()
        
        # 回退到串行计算
        log_message("回退到串行计算...", "WARNING", "market_feature_parallel")
        return precompute_all_market_features_serial(stock_data_cache, index_data_cache, target_dates)

def precompute_all_market_features_serial(stock_data_cache, index_data_cache, target_dates):
    """
    串行预计算所有目标日期的市场特征（回退方案）
    """
    start_time = time.time()
    log_message(f"开始串行计算 {len(target_dates)} 个日期的市场特征", 
               "INFO", "market_feature_parallel")
    
    market_features_cache = {}
    
    for i, date_str in enumerate(target_dates, 1):
        features = {}
        
        # 1. 市场广度指标
        breadth_features = calculate_market_breadth_parallel(stock_data_cache, date_str)
        features.update(breadth_features)
        
        # 2. 市场强度指标
        strength_features = calculate_market_strength_parallel(stock_data_cache, date_str)
        features.update(strength_features)
        
        # 3. 指数指标
        index_features = calculate_index_features_parallel(index_data_cache, date_str)
        features.update(index_features)
        
        # 4. 增强市场特征
        enhanced_features = calculate_enhanced_market_features_parallel(stock_data_cache, date_str)
        features.update(enhanced_features)
        
        market_features_cache[date_str] = features
        
        # 进度显示
        if i % 50 == 0 or i == len(target_dates):
            progress = i / len(target_dates)
            elapsed = time.time() - start_time
            log_message(f"进度: {i}/{len(target_dates)} ({progress:.1%}) - 已用时: {elapsed:.1f}秒",
                       "INFO", "market_feature_parallel")
    
    elapsed_time = time.time() - start_time
    log_message(f"串行计算完成，总用时: {elapsed_time:.1f}秒", 
               "INFO", "market_feature_parallel")
    
    return market_features_cache

# ============================================================================
# 工具函数
# ============================================================================

def load_all_stock_data_parallel(stock_codes):
    """
    并行加载所有股票数据
    
    参数:
        stock_codes: 股票代码列表
    
    返回:
        股票数据缓存字典
    """
    from feature_engineer import prepare_features_for_stock
    
    if not config.ENABLE_MULTIPROCESSING or len(stock_codes) < 50:
        # 股票数量较少，使用串行加载
        return load_all_stock_data_serial(stock_codes)
    
    log_message(f"开始并行加载 {len(stock_codes)} 支股票的数据", "INFO", "market_feature_parallel")
    start_time = time.time()
    
    # 确定工作进程数
    n_workers = min(config.MULTIPROCESS_WORKERS or 16, cpu_count())
    
    # 加载指数数据（所有进程共享）
    from feature_engineer import load_index_data
    index_data_cache = load_index_data()
    
    # 准备任务列表
    tasks = [(code, index_data_cache) for code in stock_codes]
    
    stock_data_cache = {}
    loaded_count = 0
    
    try:
        # 使用进程池并行处理
        with mp.Pool(processes=n_workers) as pool:
            # 使用partial函数固定参数
            from functools import partial
            worker_func = partial(_load_single_stock_worker, index_data_cache)
            
            # 并行处理所有股票
            results = pool.map(worker_func, stock_codes)
            
            # 收集结果
            for stock_code, df in zip(stock_codes, results):
                if df is not None:
                    stock_data_cache[stock_code] = df
                    loaded_count += 1
        
        elapsed_time = time.time() - start_time
        log_message(f"并行加载完成: {loaded_count}/{len(stock_codes)} 支股票，用时: {elapsed_time:.1f}秒", 
                   "INFO", "market_feature_parallel")
        
    except Exception as e:
        log_message(f"并行加载失败: {str(e)}，回退到串行加载", "ERROR", "market_feature_parallel")
        stock_data_cache = load_all_stock_data_serial(stock_codes)
    
    return stock_data_cache

def _load_single_stock_worker(index_data_cache, stock_code):
    """工作进程函数：加载单支股票数据"""
    from feature_engineer import prepare_features_for_stock
    try:
        df = prepare_features_for_stock(stock_code, index_data_cache)
        return df
    except Exception as e:
        log_message(f"加载股票{stock_code}失败: {str(e)}", "ERROR", "market_feature_parallel")
        return None

def load_all_stock_data_serial(stock_codes):
    """
    串行加载所有股票数据
    
    参数:
        stock_codes: 股票代码列表
    
    返回:
        股票数据缓存字典
    """
    from feature_engineer import prepare_features_for_stock, load_index_data
    
    log_message(f"开始串行加载 {len(stock_codes)} 支股票的数据", "INFO", "market_feature_parallel")
    start_time = time.time()
    
    # 加载指数数据
    index_data_cache = load_index_data()
    
    stock_data_cache = {}
    loaded_count = 0
    
    for i, stock_code in enumerate(stock_codes, 1):
        df = prepare_features_for_stock(stock_code, index_data_cache)
        if df is not None:
            stock_data_cache[stock_code] = df
            loaded_count += 1
        
        # 进度显示
        if i % 50 == 0 or i == len(stock_codes):
            progress = i / len(stock_codes)
            elapsed = time.time() - start_time
            log_message(f"进度: {i}/{len(stock_codes)} ({progress:.1%}) - 已用时: {elapsed:.1f}秒",
                       "INFO", "market_feature_parallel")
    
    elapsed_time = time.time() - start_time
    log_message(f"串行加载完成: {loaded_count}/{len(stock_codes)} 支股票，用时: {elapsed_time:.1f}秒", 
               "INFO", "market_feature_parallel")
    
    return stock_data_cache

# ============================================================================
# 测试函数
# ============================================================================

def test_parallel_performance():
    """
    测试并行计算性能
    """
    print("="*80)
    print("市场特征并行计算模块测试")
    print("="*80)
    
    print(f"CPU核心数: {cpu_count()}")
    print(f"配置的工作进程数: {config.MULTIPROCESS_WORKERS}")
    print(f"是否启用多进程: {config.ENABLE_MULTIPROCESSING}")
    
    # 测试数据加载
    test_codes = config.STOCK_CODES[:3]  # 只用前3支股票测试
    print(f"\n测试股票代码: {test_codes}")
    
    # 测试并行加载
    stock_data = load_all_stock_data_parallel(test_codes)
    print(f"成功加载 {len(stock_data)} 支股票数据")
    
    if stock_data:
        # 提取日期列表
        dates = []
        for df in stock_data.values():
            if 'date' in df.columns:
                dates.extend(df['date'].dt.strftime('%Y-%m-%d').tolist())
        
        dates = sorted(set(dates))[:10]  # 取前10个日期测试
        print(f"\n测试日期数量: {len(dates)}")
        
        # 加载指数数据
        from feature_engineer import load_index_data
        index_data = load_index_data()
        
        # 测试并行计算
        market_features = precompute_all_market_features_parallel(stock_data, index_data, dates)
        print(f"成功计算 {len(market_features)} 个日期的市场特征")
        
        if market_features:
            sample_date = list(market_features.keys())[0]
            print(f"\n示例日期 {sample_date} 的市场特征:")
            sample_features = market_features[sample_date]
            for key, value in list(sample_features.items())[:5]:
                print(f"  {key}: {value:.4f}")
    
    print("="*80)

if __name__ == "__main__":
    test_parallel_performance()
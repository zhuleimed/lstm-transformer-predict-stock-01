#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LSTM-Transformer股票预测系统主程序
优化版：支持交易日判断、多日预测、自动模型训练
"""

import os
import sys
import time
import schedule
import threading
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# 导入自定义模块
from config import config
from utils import log_message, is_trading_day, create_directories
from utils import save_prediction_results, save_summary_results, get_stock_codes
from feature_engineer import prepare_features_for_stock, load_index_data
from market_feature_parallel import load_all_stock_data_parallel, precompute_all_market_features_parallel
from lstm_transformer_predictor import LSTMTransformerPredictor, ModelTrainingPipeline, batch_predict_stocks

# 导入作图模块
import matplotlib.pyplot as plt
import matplotlib
# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# ============================================================================
# 系统初始化
# ============================================================================

def setup_system():
    """
    系统初始化
    
    返回:
        True如果初始化成功，否则False
    """
    print("="*80)
    print("LSTM-Transformer股票预测系统（优化增强版）")
    print("="*80)
    print(f"启动时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"数据目录: {config.DATA_DIR}")
    print(f"运行模式: {config.RUN_MODE}")
    print(f"预测时间窗口: {config.PREDICTION_HORIZON}天 ({config.get_prediction_description()})")
    print(f"历史窗口大小: {config.WINDOW_SIZE}天")
    print(f"模型重新训练间隔: {config.MODEL_RETRAIN_INTERVAL}个交易日")
    
    # 显示多进程配置
    print(f"多进程模式: {'启用' if config.ENABLE_MULTIPROCESSING else '禁用'}")
    if config.ENABLE_MULTIPROCESSING:
        import multiprocessing
        cpu_count = multiprocessing.cpu_count()
        print(f"CPU核心数: {cpu_count}")
        print(f"多进程工作进程数: {config.MULTIPROCESS_WORKERS}")
    
    # 显示特征配置
    print(f"特征配置:")
    print(f"  技术指标: {'启用' if config.USE_TECHNICAL_INDICATORS else '禁用'}")
    print(f"  指数特征: {'启用' if config.USE_INDEX_FEATURES else '禁用'}")
    print(f"  市场特征: {'启用' if config.USE_MARKET_FEATURES else '禁用'}")
    print(f"  增强特征: {'启用' if config.USE_ENHANCED_FEATURES else '禁用'}")
    
    print(f"预测时间: 交易日 {config.PREDICTION_TIME}")
    print("="*80)
    
    # 创建必要的目录
    create_directories()
    
    # 检查数据目录
    if not os.path.exists(config.DATA_DIR):
        log_message(f"错误: 数据目录不存在: {config.DATA_DIR}", "ERROR", "main")
        return False
    
    # 检查指数数据目录
    if config.USE_INDEX_FEATURES and not os.path.exists(config.INDEX_DATA_DIR):
        log_message(f"警告: 指数数据目录不存在: {config.INDEX_DATA_DIR}", "WARNING", "main")
    
    return True

# ============================================================================
# 模型训练函数
# ============================================================================

def train_single_stock_model(stock_code, force_retrain=False):
    """
    训练单只股票的模型
    
    参数:
        stock_code: 股票代码
        force_retrain: 是否强制重新训练
    
    返回:
        (predictor, metrics) 如果训练成功，否则 (None, None)
    """
    log_message(f"开始训练股票{stock_code}的模型", "INFO", "main")
    
    # 检查模型是否需要重新训练
    from utils import get_latest_model_file, is_model_expired
    
    if not force_retrain:
        model_pattern = f"lstm_transformer_*_{stock_code}_*.pth"
        latest_model = get_latest_model_file(model_pattern)
        
        if latest_model and not is_model_expired(latest_model):
            log_message(f"股票{stock_code}的模型未过期，无需重新训练", "INFO", "main")
            
            # 加载现有模型
            predictor = LSTMTransformerPredictor()
            predictor.load_model(latest_model)
            
            # 返回现有模型（但需要重新评估）
            return predictor, None
    
    try:
        # 1. 加载指数数据
        index_data = load_index_data()
        
        # 2. 准备特征数据
        df_features = prepare_features_for_stock(stock_code, index_data)
        if df_features is None:
            log_message(f"无法为股票{stock_code}准备特征数据", "ERROR", "main")
            return None, None
        
        # 3. 选择特征列
        exclude_columns = ['date', 'target']
        feature_columns = [col for col in df_features.columns if col not in exclude_columns]
        
        # 4. 运行训练管道
        pipeline = ModelTrainingPipeline(stock_code)
        predictor, metrics = pipeline.run(df_features, feature_columns)
        
        if predictor is not None and metrics is not None:
            log_message(f"股票{stock_code}模型训练成功", "INFO", "main")
            return predictor, metrics
        else:
            log_message(f"股票{stock_code}模型训练失败", "ERROR", "main")
            return None, None
            
    except Exception as e:
        log_message(f"训练股票{stock_code}模型失败: {str(e)}", "ERROR", "main")
        import traceback
        traceback.print_exc()
        return None, None

def train_all_stock_models(force_retrain=False):
    """
    训练所有股票的模型
    
    参数:
        force_retrain: 是否强制重新训练
    
    返回:
        True如果训练成功，否则False
    """
    log_message(f"开始训练所有股票的模型 (强制重新训练: {force_retrain})", "INFO", "main")
    
    # 获取股票代码列表
    if config.STOCK_CODES:
        stock_codes = config.STOCK_CODES
    else:
        stock_codes = get_stock_codes()
        if not stock_codes:
            log_message("没有找到股票代码", "ERROR", "main")
            return False
    
    log_message(f"需要训练 {len(stock_codes)} 支股票的模型", "INFO", "main")
    
    all_results = []
    success_count = 0
    
    # 训练每只股票的模型
    for stock_code in stock_codes:
        log_message(f"训练股票 {stock_code} ({success_count+1}/{len(stock_codes)})", "INFO", "main")
        
        predictor, metrics = train_single_stock_model(stock_code, force_retrain)
        
        if predictor is not None:
            success_count += 1
            
            if metrics is not None:
                # 添加股票代码信息
                metrics['stock_code'] = stock_code
                metrics['model_trained_date'] = datetime.now().strftime('%Y-%m-%d')
                all_results.append(metrics)
        
        # 短暂暂停，避免资源竞争
        time.sleep(1)
    
    log_message(f"模型训练完成: {success_count}/{len(stock_codes)} 支股票训练成功", "INFO", "main")
    
    # 保存训练结果摘要
    if all_results:
        summary_path = save_summary_results(all_results)
        log_message(f"训练结果摘要已保存: {summary_path}", "INFO", "main")
    
    return success_count > 0

# ============================================================================
# 预测函数
# ============================================================================

def predict_single_stock(stock_code, predictor=None):
    """
    预测单只股票的未来涨跌幅
    
    参数:
        stock_code: 股票代码
        predictor: 预训练的预测器（可选）
    
    返回:
        预测结果字典
    """
    from lstm_transformer_predictor import predict_stock_future
    
    log_message(f"开始预测股票{stock_code}", "INFO", "main")
    
    try:
        # 预测
        result = predict_stock_future(stock_code, predictor)
        
        if result is not None:
            # 保存预测结果
            save_prediction_results(result, stock_code, f"{config.PREDICTION_HORIZON}day")
            
            log_message(f"股票{stock_code}预测完成: {result['predicted_return_pct']:.2f}%", "INFO", "main")
            return result
        else:
            log_message(f"股票{stock_code}预测失败", "WARNING", "main")
            return None
            
    except Exception as e:
        log_message(f"预测股票{stock_code}失败: {str(e)}", "ERROR", "main")
        return None

def predict_all_stocks():
    """
    预测所有股票的未来涨跌幅
    
    返回:
        所有股票的预测结果列表
    """
    log_message("开始预测所有股票", "INFO", "main")
    
    # 检查是否是交易日
    if not is_trading_day():
        log_message("今天不是交易日，跳过预测", "INFO", "main")
        return []
    
    # 获取股票代码列表
    if config.STOCK_CODES:
        stock_codes = config.STOCK_CODES
    else:
        stock_codes = get_stock_codes()
        if not stock_codes:
            log_message("没有找到股票代码", "ERROR", "main")
            return []
    
    log_message(f"需要预测 {len(stock_codes)} 支股票", "INFO", "main")
    
    # 使用批量预测函数
    all_results = batch_predict_stocks(stock_codes)
    
    # 保存预测摘要
    if all_results:
        summary_path = save_summary_results(all_results)
        log_message(f"预测摘要已保存: {summary_path}", "INFO", "main")
        
        # 生成可视化图表
        generate_prediction_plots(all_results)
    
    log_message(f"预测完成: {len(all_results)}/{len(stock_codes)} 支股票预测成功", "INFO", "main")
    
    return all_results

# ============================================================================
# 可视化函数
# ============================================================================

def generate_prediction_plots(all_results):
    """
    生成预测结果的可视化图表
    
    参数:
        all_results: 所有股票的预测结果列表
    """
    log_message("开始生成预测结果图表", "INFO", "main")
    
    try:
        if not all_results:
            log_message("没有预测结果，跳过图表生成", "WARNING", "main")
            return
        
        # 1. 预测收益率分布图
        plt.figure(figsize=(12, 8))
        
        # 提取预测收益率
        predictions = [r['predicted_return_pct'] for r in all_results]
        stock_codes = [r['stock_code'] for r in all_results]
        
        # 创建颜色映射（红色为负，绿色为正）
        colors = ['red' if p < 0 else 'green' for p in predictions]
        
        # 创建条形图
        plt.barh(range(len(predictions)), predictions, color=colors, alpha=0.7)
        plt.yticks(range(len(stock_codes)), stock_codes)
        plt.xlabel('预测涨跌幅 (%)')
        plt.title(f'股票预测涨跌幅分布 ({config.get_prediction_description()})')
        plt.grid(True, alpha=0.3)
        
        # 添加零线
        plt.axvline(x=0, color='black', linestyle='-', alpha=0.5)
        
        # 保存图表
        plot_path = os.path.join(config.PLOT_SAVE_DIR, f"prediction_distribution_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
        plt.tight_layout()
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        log_message(f"预测分布图已保存: {plot_path}", "INFO", "main")
        
        # 2. 预测方向统计图
        plt.figure(figsize=(10, 6))
        
        # 统计预测方向
        up_count = sum(1 for r in all_results if r['predicted_return_pct'] > 0)
        down_count = sum(1 for r in all_results if r['predicted_return_pct'] < 0)
        flat_count = sum(1 for r in all_results if r['predicted_return_pct'] == 0)
        
        labels = ['上涨', '下跌', '平盘']
        sizes = [up_count, down_count, flat_count]
        colors = ['green', 'red', 'gray']
        
        plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        plt.axis('equal')
        plt.title(f'预测方向统计 ({len(all_results)}支股票)')
        
        # 保存图表
        plot_path = os.path.join(config.PLOT_SAVE_DIR, f"prediction_direction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
        plt.tight_layout()
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        log_message(f"预测方向统计图已保存: {plot_path}", "INFO", "main")
        
        # 3. 预测收益率排名图
        if len(all_results) >= 5:  # 至少有5支股票时才生成排名图
            plt.figure(figsize=(12, 8))
            
            # 按预测收益率排序
            sorted_results = sorted(all_results, key=lambda x: x['predicted_return_pct'], reverse=True)
            top_n = min(10, len(sorted_results))  # 显示前10名
            
            top_predictions = [r['predicted_return_pct'] for r in sorted_results[:top_n]]
            top_stocks = [r['stock_code'] for r in sorted_results[:top_n]]
            
            plt.bar(range(top_n), top_predictions, color='green', alpha=0.7)
            plt.xticks(range(top_n), top_stocks, rotation=45)
            plt.xlabel('股票代码')
            plt.ylabel('预测涨跌幅 (%)')
            plt.title(f'预测收益率Top{top_n}排名 ({config.get_prediction_description()})')
            plt.grid(True, alpha=0.3)
            
            # 为每个柱子添加数值标签
            for i, v in enumerate(top_predictions):
                plt.text(i, v + (0.1 if v >= 0 else -0.5), f'{v:.2f}%', 
                        ha='center', va='bottom' if v >= 0 else 'top', fontsize=9)
            
            # 保存图表
            plot_path = os.path.join(config.PLOT_SAVE_DIR, f"prediction_ranking_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
            plt.tight_layout()
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            log_message(f"预测排名图已保存: {plot_path}", "INFO", "main")
        
        log_message("所有图表生成完成", "INFO", "main")
        
    except Exception as e:
        log_message(f"生成图表失败: {str(e)}", "ERROR", "main")
        import traceback
        traceback.print_exc()

def generate_stock_price_plot(stock_code, df_features, prediction):
    """
    生成单个股票的价格走势和预测图
    
    参数:
        stock_code: 股票代码
        df_features: 特征数据
        prediction: 预测结果
    """
    try:
        plt.figure(figsize=(14, 10))
        
        # 子图1: 价格走势图
        plt.subplot(2, 1, 1)
        
        if 'close' in df_features.columns and 'date' in df_features.columns:
            # 提取最近60天的数据
            recent_days = min(60, len(df_features))
            dates = df_features['date'].iloc[-recent_days:]
            prices = df_features['close'].iloc[-recent_days:]
            
            plt.plot(dates, prices, 'b-', linewidth=2, label='收盘价')
            
            # 添加移动平均线
            if 'MA20' in df_features.columns:
                ma20 = df_features['MA20'].iloc[-recent_days:]
                plt.plot(dates, ma20, 'r--', linewidth=1, alpha=0.7, label='20日均线')
            
            plt.xlabel('日期')
            plt.ylabel('价格 (元)')
            plt.title(f'{stock_code} 价格走势图')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.xticks(rotation=45)
        
        # 子图2: 技术指标
        plt.subplot(2, 2, 3)
        
        if 'RSI_14' in df_features.columns:
            rsi = df_features['RSI_14'].iloc[-recent_days:]
            plt.plot(dates, rsi, 'g-', linewidth=1.5, label='RSI(14)')
            plt.axhline(y=70, color='r', linestyle='--', alpha=0.5, label='超买线')
            plt.axhline(y=30, color='g', linestyle='--', alpha=0.5, label='超卖线')
            plt.axhline(y=50, color='gray', linestyle='--', alpha=0.3)
            plt.ylim(0, 100)
            plt.xlabel('日期')
            plt.ylabel('RSI')
            plt.title('相对强弱指数')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.xticks(rotation=45)
        
        # 子图3: 预测信息
        plt.subplot(2, 2, 4)
        
        # 创建预测信息文本
        prediction_text = f"""
        股票代码: {stock_code}
        预测日期: {datetime.now().strftime('%Y-%m-%d')}
        预测时间窗口: {config.get_prediction_description()}
        预测涨跌幅: {prediction['predicted_return_pct']:.2f}%
        预测方向: {prediction['prediction_direction']}
        置信度: {prediction['confidence']}
        """
        
        plt.text(0.1, 0.5, prediction_text, fontsize=12, 
                verticalalignment='center', transform=plt.gca().transAxes,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.axis('off')
        plt.title('预测信息')
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图表
        plot_path = os.path.join(config.PLOT_SAVE_DIR, f"{stock_code}_price_prediction_{datetime.now().strftime('%Y%m%d')}.png")
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        log_message(f"股票{stock_code}价格预测图已保存: {plot_path}", "INFO", "main")
        
    except Exception as e:
        log_message(f"生成股票{stock_code}价格图失败: {str(e)}", "ERROR", "main")

# ============================================================================
# 模型检查和管理函数
# ============================================================================

def check_and_update_models():
    """
    检查并更新模型（如果需要重新训练）
    
    返回:
        True如果检查/更新成功，否则False
    """
    log_message("检查模型是否需要更新...", "INFO", "main")
    
    # 检查是否是交易日
    if not is_trading_day():
        log_message("今天不是交易日，跳过模型检查", "INFO", "main")
        return True
    
    # 检查距离上次训练的天数
    from utils import get_latest_model_file, is_model_expired
    
    need_retrain = False
    
    # 检查是否有模型文件
    model_pattern = "lstm_transformer_*.pth"
    latest_model = get_latest_model_file(model_pattern)
    
    if latest_model is None:
        log_message("没有找到任何模型文件，需要训练新模型", "INFO", "main")
        need_retrain = True
    elif is_model_expired(latest_model):
        log_message("模型已过期，需要重新训练", "INFO", "main")
        need_retrain = True
    else:
        log_message("模型未过期，无需重新训练", "INFO", "main")
    
    # 如果需要重新训练，训练所有模型
    if need_retrain:
        log_message("开始重新训练所有模型...", "INFO", "main")
        return train_all_stock_models(force_retrain=True)
    
    return True

# ============================================================================
# 定时任务函数
# ============================================================================

def scheduled_prediction_task():
    """
    定时预测任务（每日21:10执行）
    """
    log_message("定时预测任务开始...", "INFO", "main")
    
    # 1. 检查并更新模型（如果需要）
    check_and_update_models()
    
    # 2. 执行预测
    prediction_results = predict_all_stocks()
    
    if prediction_results:
        log_message(f"定时预测任务完成，成功预测 {len(prediction_results)} 支股票", "INFO", "main")
        
        # 打印预测摘要
        print("\n" + "="*80)
        print("📊 今日预测结果摘要")
        print("="*80)
        
        # 按预测收益率排序
        sorted_results = sorted(prediction_results, key=lambda x: x['predicted_return_pct'], reverse=True)
        
        print(f"预测时间窗口: {config.get_prediction_description()}")
        print(f"预测股票数量: {len(sorted_results)}")
        print(f"预测日期: {datetime.now().strftime('%Y-%m-%d')}")
        print("-"*80)
        
        print("\n📈 预测收益率Top 10:")
        for i, result in enumerate(sorted_results[:10], 1):
            print(f"{i:2d}. {result['stock_code']}: {result['predicted_return_pct']:6.2f}% ({result['prediction_direction']})")
        
        print("\n📉 预测收益率Bottom 5:")
        for i, result in enumerate(sorted_results[-5:], 1):
            print(f"{i:2d}. {result['stock_code']}: {result['predicted_return_pct']:6.2f}% ({result['prediction_direction']})")
        
        # 统计信息
        up_count = sum(1 for r in sorted_results if r['predicted_return_pct'] > 0)
        down_count = sum(1 for r in sorted_results if r['predicted_return_pct'] < 0)
        
        print("\n📊 预测方向统计:")
        print(f"  看涨: {up_count} 支 ({up_count/len(sorted_results)*100:.1f}%)")
        print(f"  看跌: {down_count} 支 ({down_count/len(sorted_results)*100:.1f}%)")
        print(f"  平盘: {len(sorted_results) - up_count - down_count} 支")
        
        print("="*80)
    else:
        log_message("定时预测任务完成，但没有预测结果", "WARNING", "main")
    
    return prediction_results is not None

def scheduled_training_task():
    """
    定时训练任务（每5个交易日执行一次）
    """
    log_message("定时训练任务开始...", "INFO", "main")
    
    # 检查是否是交易日
    if not is_trading_day():
        log_message("今天不是交易日，跳过训练任务", "INFO", "main")
        return True
    
    # 训练模型
    success = train_all_stock_models(force_retrain=True)
    
    if success:
        log_message("定时训练任务完成", "INFO", "main")
    else:
        log_message("定时训练任务失败", "ERROR", "main")
    
    return success

# ============================================================================
# 命令行接口
# ============================================================================

def manual_train(force_retrain=True):
    """
    手动训练模型
    
    参数:
        force_retrain: 是否强制重新训练
    
    返回:
        True如果训练成功，否则False
    """
    log_message("手动训练模式启动...", "INFO", "main")
    
    success = train_all_stock_models(force_retrain=force_retrain)
    
    if success:
        log_message("手动训练完成", "INFO", "main")
    else:
        log_message("手动训练失败", "ERROR", "main")
    
    return success

def manual_predict():
    """
    手动执行预测
    
    返回:
        True如果预测成功，否则False
    """
    log_message("手动预测模式启动...", "INFO", "main")
    
    # 检查是否是交易日
    if not is_trading_day():
        log_message("今天不是交易日，跳过预测", "INFO", "main")
        return True
    
    success = predict_all_stocks() is not None
    
    if success:
        log_message("手动预测完成", "INFO", "main")
        return True
    else:
        log_message("手动预测失败", "ERROR", "main")
        return False

def manual_check_models():
    """
    手动检查模型状态
    
    返回:
        True如果检查成功，否则False
    """
    return check_and_update_models()

# ============================================================================
# 定时任务设置
# ============================================================================

def setup_schedule():
    """
    设置定时任务
    """
    log_message("设置定时任务...", "INFO", "main")
    
    # 每日预测任务（21:10执行）
    schedule.every().day.at(config.PREDICTION_TIME).do(scheduled_prediction_task)
    log_message(f"每日预测任务已设置: {config.PREDICTION_TIME}", "INFO", "main")
    
    # 每5个交易日训练任务（每天检查是否需要训练）
    def check_and_train_daily():
        """每天检查是否需要训练"""
        if is_trading_day():
            # 检查距离上次训练的天数
            from utils import get_latest_model_file
            latest_model = get_latest_model_file("lstm_transformer_*.pth")
            
            if latest_model:
                from utils import is_model_expired
                if is_model_expired(latest_model):
                    log_message("模型已过期，开始训练...", "INFO", "main")
                    scheduled_training_task()
            else:
                log_message("没有找到模型文件，开始训练...", "INFO", "main")
                scheduled_training_task()
    
    schedule.every().day.at("02:00").do(check_and_train_daily)
    log_message("每日模型检查任务已设置: 02:00（仅交易日执行）", "INFO", "main")
    
    # 每分钟检查一次是否需要执行任务
    log_message("定时任务已启动，等待执行...", "INFO", "main")
    
    while True:
        schedule.run_pending()
        time.sleep(60)

# ============================================================================
# 交互模式
# ============================================================================

def interactive_mode():
    """
    交互模式
    """
    log_message("启动交互模式...", "INFO", "main")
    
    while True:
        print("\n" + "="*60)
        print("LSTM-Transformer股票预测系统 - 交互模式")
        print("="*60)
        print("请选择操作:")
        print("1. 训练所有模型")
        print("2. 执行预测")
        print("3. 检查模型状态")
        print("4. 查看系统配置")
        print("5. 切换到定时任务模式")
        print("6. 退出程序")
        print("="*60)
        
        try:
            choice = input("\n请输入选项 (1-6): ").strip()
            
            if choice == "1":
                # 训练所有模型
                force = input("是否强制重新训练? (y/N): ").strip().lower()
                force_retrain = (force == 'y')
                manual_train(force_retrain=force_retrain)
                
            elif choice == "2":
                # 执行预测
                manual_predict()
                
            elif choice == "3":
                # 检查模型状态
                manual_check_models()
                
            elif choice == "4":
                # 查看系统配置
                print("\n当前系统配置:")
                print(f"  预测时间窗口: {config.PREDICTION_HORIZON}天 ({config.get_prediction_description()})")
                print(f"  历史窗口大小: {config.WINDOW_SIZE}天")
                print(f"  模型重新训练间隔: {config.MODEL_RETRAIN_INTERVAL}个交易日")
                print(f"  是否使用贝叶斯优化: {config.USE_BAYESIAN_OPTIMIZATION}")
                print(f"  是否启用多进程: {config.ENABLE_MULTIPROCESSING}")
                print(f"  特征配置:")
                print(f"    技术指标: {'启用' if config.USE_TECHNICAL_INDICATORS else '禁用'}")
                print(f"    指数特征: {'启用' if config.USE_INDEX_FEATURES else '禁用'}")
                print(f"    增强特征: {'启用' if config.USE_ENHANCED_FEATURES else '禁用'}")
                
                modify = input("\n是否修改配置? (y/N): ").strip().lower()
                if modify == 'y':
                    print("\n配置修改:")
                    
                    # 修改预测时间窗口
                    new_horizon = input(f"预测时间窗口 (当前: {config.PREDICTION_HORIZON}, 可选1/3/5): ").strip()
                    if new_horizon in ['1', '3', '5']:
                        config.PREDICTION_HORIZON = int(new_horizon)
                        print(f"预测时间窗口已修改为: {config.PREDICTION_HORIZON}天")
                    
                    # 修改历史窗口大小
                    new_window = input(f"历史窗口大小 (当前: {config.WINDOW_SIZE}, 建议60-120): ").strip()
                    if new_window.isdigit() and 30 <= int(new_window) <= 250:
                        config.WINDOW_SIZE = int(new_window)
                        print(f"历史窗口大小已修改为: {config.WINDOW_SIZE}天")
                    
                    print("配置修改完成!")
                
            elif choice == "5":
                # 切换到定时任务模式
                config.RUN_MODE = "schedule"
                log_message("切换到定时任务模式...", "INFO", "main")
                break
                
            elif choice == "6":
                # 退出程序
                log_message("程序退出", "INFO", "main")
                return
                
            else:
                print("无效选项，请重新输入")
                
        except KeyboardInterrupt:
            log_message("用户中断操作", "INFO", "main")
            break
        except Exception as e:
            log_message(f"输入错误: {str(e)}", "ERROR", "main")
    
    # 如果选择了定时任务模式，启动定时任务
    if config.RUN_MODE == "schedule":
        # 首次启动时检查模型
        if is_trading_day():
            check_and_update_models()
        
        # 启动定时任务
        setup_schedule()

# ============================================================================
# 命令行参数解析
# ============================================================================

def parse_command_line_args():
    """
    解析命令行参数
    
    返回:
        解析后的参数字典
    """
    args = {
        'command': 'interactive',  # 默认交互模式
        'force_retrain': False
    }
    
    if len(sys.argv) > 1:
        command = sys.argv[1].lower()
        
        # 处理命令
        if command in ['train', 'predict', 'check', 'schedule', 'help', '-h', '--help']:
            args['command'] = command
            
            # 解析选项
            for i in range(2, len(sys.argv)):
                arg = sys.argv[i]
                
                if arg == '--force':
                    args['force_retrain'] = True
                elif arg == '--no-force':
                    args['force_retrain'] = False
        
        else:
            print(f"未知命令: {command}")
            args['command'] = 'help'
    
    return args

def show_help():
    """显示帮助信息"""
    print("\n使用说明:")
    print("  python main.py train [--force]       # 训练所有模型")
    print("  python main.py predict               # 执行预测")
    print("  python main.py check                 # 检查模型状态")
    print("  python main.py schedule              # 启动定时任务模式")
    print("  python main.py                       # 启动交互模式")
    print("  python main.py help                  # 显示此帮助信息")
    print("\n选项:")
    print("  --force                             # 强制重新训练模型")
    print("  --no-force                          # 不强制重新训练（默认）")
    print("\n示例:")
    print("  python main.py train --force        # 强制重新训练所有模型")
    print("  python main.py predict              # 执行预测")
    print("  python main.py schedule             # 启动定时任务模式")


def test_data_leakage_fix():
    """
    测试数据泄露修复效果
    """
    log_message("测试数据泄露修复...", "INFO", "main")
    
    # 加载指数数据
    from feature_engineer import load_index_data
    index_data = load_index_data()
    
    # 测试一只股票
    test_stock = config.STOCK_CODES[0] if config.STOCK_CODES else "600894"
    
    # 准备特征
    from feature_engineer import prepare_features_for_stock
    df_features = prepare_features_for_stock(test_stock, index_data)
    
    if df_features is not None:
        # 检查是否有数据泄露
        log_message(f"测试股票{test_stock}特征数据检查:", "INFO", "main")
        log_message(f"数据形状: {df_features.shape}", "INFO", "main")
        
        # 检查技术指标是否有NaN值
        tech_cols = [col for col in df_features.columns if col.startswith('MA') or col.startswith('RSI')]
        nan_counts = df_features[tech_cols].isna().sum()
        total_nan = nan_counts.sum()
        
        log_message(f"技术指标NaN总数: {total_nan}", "INFO", "main")
        
        # 显示前几行数据
        log_message("前5行数据预览:", "INFO", "main")
        preview_cols = ['date', 'close', 'MA20', 'RSI_14', 'target']
        available_cols = [col for col in preview_cols if col in df_features.columns]
        preview_df = df_features[available_cols].head()
        
        for idx, row in preview_df.iterrows():
            log_message(f"行{idx}: {row.to_dict()}", "INFO", "main")
        
        return True
    else:
        log_message("特征准备失败", "ERROR", "main")
        return False

# ============================================================================
# 主函数
# ============================================================================

def main():
    """
    主函数
    """
    test_data_leakage_fix()

    # 系统初始化
    if not setup_system():
        return
    
    # 解析命令行参数
    args = parse_command_line_args()
    
    # 处理命令行命令
    if args['command'] == 'help' or args['command'] in ['-h', '--help']:
        show_help()
        return
    
    elif args['command'] == 'train':
        success = manual_train(force_retrain=args['force_retrain'])
        return success
    
    elif args['command'] == 'predict':
        success = manual_predict()
        return success
    
    elif args['command'] == 'check':
        success = manual_check_models()
        return success
    
    elif args['command'] == 'schedule':
        config.RUN_MODE = "schedule"
        log_message("切换到定时任务模式...", "INFO", "main")
    
    # 根据运行模式执行
    if config.RUN_MODE == "schedule":
        log_message("启动定时任务模式...", "INFO", "main")
        
        # 首次启动时检查模型
        if is_trading_day():
            check_and_update_models()
        
        # 启动定时任务
        setup_schedule()
    else:
        # 启动交互模式
        interactive_mode()

# ============================================================================
# 程序入口
# ============================================================================

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log_message("程序被用户中断", "INFO", "main")
    except Exception as e:
        log_message(f"程序运行出错: {str(e)}", "ERROR", "main")
        import traceback
        traceback.print_exc()
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LSTM-Transformer股票预测系统工具函数模块
包含日志、交易日判断、目录创建等通用功能
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, date, timedelta
import time
import traceback
import pickle
import warnings
warnings.filterwarnings('ignore')

# 导入配置
from config import config

def log_message(message, level="INFO", module=""):
    """
    记录日志信息到控制台和文件
    日志文件按月份分割：lstm_transformer_YYYYMM.log
    
    参数：
        message: 日志消息内容
        level: 日志级别（INFO, WARNING, ERROR等）
        module: 模块名称（可选）
    """
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    module_prefix = f"[{module}] " if module else ""
    log_msg = f"[{timestamp}] [{level}] {module_prefix}{message}"
    print(log_msg)
    
    # 保存到日志文件
    try:
        logs_dir = config.LOGS_DIR
        if not os.path.exists(logs_dir):
            os.makedirs(logs_dir, exist_ok=True)
        log_file = os.path.join(logs_dir, f"lstm_transformer_{datetime.now().strftime('%Y%m')}.log")
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(log_msg + "\n")
    except Exception as e:
        print(f"保存日志失败: {str(e)}")
    
    return log_msg

def is_trading_day():
    """
    判断今天是否是交易日（准确的判断逻辑）
    通过检查股票数据文件的最后交易日来判断
    
    返回：
        True如果是交易日，否则False
    """
    log_message("【交易日校验】开始校验当前是否为交易日...", "INFO", "utils")
    
    try:
        # 获取数据目录下的股票文件列表
        stock_files = [f for f in os.listdir(config.DATA_DIR) if f.endswith('.csv') and f.replace('.csv', '').isdigit()]
        if not stock_files:
            log_message("【交易日校验】数据目录下未找到任何股票CSV文件", "ERROR", "utils")
            return False
        
        # 选择第一个股票文件进行检查
        sample_stock_file = os.path.join(config.DATA_DIR, stock_files[0])
        log_message(f"【交易日校验】使用基准股票文件：{stock_files[0]}", "INFO", "utils")
        
        # 读取股票文件，获取最后交易日
        stock_df = pd.read_csv(sample_stock_file, encoding='utf-8')
        
        # 检查文件是否为空
        if stock_df.empty:
            log_message("【交易日校验】基准股票文件为空", "ERROR", "utils")
            return False
            
        # 确保有date列
        if 'date' not in stock_df.columns:
            log_message("【交易日校验】基准股票文件缺少date列", "ERROR", "utils")
            return False
            
        # 获取最后一行（最新）的交易日
        last_trading_date_str = str(stock_df['date'].iloc[-1])
        log_message(f"【交易日校验】从数据文件获取的最新交易日：{last_trading_date_str}", "INFO", "utils")
        
        # 转换日期格式
        try:
            # 尝试多种日期格式
            if '-' in last_trading_date_str:
                last_trading_date = datetime.strptime(last_trading_date_str, '%Y-%m-%d').date()
            else:
                last_trading_date = datetime.strptime(last_trading_date_str, '%Y%m%d').date()
        except Exception as e:
            log_message(f"【交易日校验】无法解析日期格式：{last_trading_date_str}，错误：{str(e)}", "ERROR", "utils")
            return False
            
        # 获取当前日期
        today_date = date.today()
        log_message(f"【交易日校验】当前系统日期：{today_date}", "INFO", "utils")
        
        # 判断逻辑
        if today_date > last_trading_date:
            log_message(f"【交易日校验】当前日期({today_date}) > 最后交易日({last_trading_date})，判定为非交易日", "INFO", "utils")
            return False
        elif today_date == last_trading_date:
            log_message(f"【交易日校验】当前日期({today_date}) = 最后交易日({last_trading_date})，判定为交易日", "INFO", "utils")
            return True
        else:  # today_date < last_trading_date
            log_message(f"【交易日校验】数据日期异常：当前日期({today_date}) < 最后交易日({last_trading_date})", "ERROR", "utils")
            return False
            
    except Exception as e:
        log_message(f"【交易日校验】校验失败：{str(e)}", "ERROR", "utils")
        return False

def get_stock_codes(data_dir=None):
    """
    从文件名提取股票代码列表
    过滤掉非股票文件（只保留6位数字的股票代码）
    
    返回：
        股票代码列表
    """
    if data_dir is None:
        data_dir = config.DATA_DIR
    
    codes = []
    try:
        files = os.listdir(data_dir)
        csv_files = [f for f in files if f.endswith('.csv')]
        
        for filename in csv_files:
            # 跳过指数数据目录
            if filename == 'index_k_data':
                continue
            
            stock_code = filename.replace('.csv', '')
            # 验证是否为股票代码格式（6位数字）
            if stock_code.isdigit() and len(stock_code) == 6:
                codes.append(stock_code)
        
        log_message(f"从目录中找到 {len(codes)} 支股票", "INFO", "utils")
    except Exception as e:
        log_message(f"读取数据目录失败: {str(e)}", "ERROR", "utils")
    
    return codes

def save_model(model, model_name, stock_code=None):
    """
    保存模型到文件
    
    参数：
        model: 要保存的模型
        model_name: 模型名称
        stock_code: 股票代码（可选，如果为单股票模型）
    
    返回：
        保存的文件路径
    """
    import torch
    from datetime import datetime
    
    try:
        # 构建文件名
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        if stock_code:
            filename = f"lstm_transformer_{model_name}_{stock_code}_{timestamp}.pth"
        else:
            filename = f"lstm_transformer_{model_name}_{timestamp}.pth"
        
        file_path = os.path.join(config.MODEL_SAVE_DIR, filename)
        
        # 保存模型状态
        torch.save({
            'model_state_dict': model.state_dict(),
            'config': config,
            'save_time': timestamp
        }, file_path)
        
        log_message(f"模型已保存到: {file_path}", "INFO", "utils")
        return file_path
        
    except Exception as e:
        log_message(f"保存模型失败: {str(e)}", "ERROR", "utils")
        return None

def load_model(model_path, model_class):
    """
    从文件加载模型
    
    参数：
        model_path: 模型文件路径
        model_class: 模型类（用于重新构建模型）
    
    返回：
        加载的模型
    """
    import torch
    
    try:
        checkpoint = torch.load(model_path, map_location=config.DEVICE)
        
        # 获取模型配置
        saved_config = checkpoint.get('config', config)
        
        # 重新构建模型
        model = model_class(saved_config)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(config.DEVICE)
        
        log_message(f"模型已从 {model_path} 加载", "INFO", "utils")
        return model
        
    except Exception as e:
        log_message(f"加载模型失败: {str(e)}", "ERROR", "utils")
        return None

def is_model_expired(model_path):
    """
    检查模型是否过期（超过重新训练间隔）
    
    参数：
        model_path: 模型文件路径
    
    返回：
        True如果模型过期，否则False
    """
    if not os.path.exists(model_path):
        return True
    
    try:
        # 计算文件年龄（天数）
        file_mtime = os.path.getmtime(model_path)
        file_age = (datetime.now() - datetime.fromtimestamp(file_mtime)).days
        
        log_message(f"模型文件年龄: {file_age}天", "INFO", "utils")
        
        if file_age >= config.MODEL_RETRAIN_INTERVAL:
            log_message(f"模型已过期 ({file_age}天 >= {config.MODEL_RETRAIN_INTERVAL}天)，需要重新训练", "INFO", "utils")
            return True
        else:
            log_message(f"模型未过期 ({file_age}天 < {config.MODEL_RETRAIN_INTERVAL}天)", "INFO", "utils")
            return False
            
    except Exception as e:
        log_message(f"检查模型年龄失败: {str(e)}，视为过期", "WARNING", "utils")
        return True

def get_latest_model_file(model_pattern="lstm_transformer_*.pth"):
    """
    获取最新的模型文件
    
    参数：
        model_pattern: 模型文件匹配模式
    
    返回：
        最新的模型文件路径，或None（如果没有找到）
    """
    import glob
    
    try:
        model_files = glob.glob(os.path.join(config.MODEL_SAVE_DIR, model_pattern))
        
        if not model_files:
            return None
        
        # 按修改时间排序，获取最新的文件
        latest_file = max(model_files, key=os.path.getmtime)
        return latest_file
        
    except Exception as e:
        log_message(f"获取最新模型文件失败: {str(e)}", "ERROR", "utils")
        return None

def calculate_performance_level(metrics):
    """
    根据评估指标计算模型性能等级
    
    参数：
        metrics: 评估指标字典，包含direction_acc, rmse, correlation等
    
    返回：
        性能等级字符串：'excellent', 'good', 'fair', 'poor', 'very_poor'
    """
    direction_acc = metrics.get('direction_acc', 0)
    rmse = metrics.get('rmse', float('inf'))
    correlation = metrics.get('correlation', 0)
    
    for level, thresholds in config.PERFORMANCE_LEVELS.items():
        if (direction_acc >= thresholds['direction_acc'] and
            rmse <= thresholds['rmse'] and
            correlation >= thresholds['correlation']):
            return level
    
    return 'very_poor'

def get_performance_description(level):
    """
    获取性能等级的描述
    
    参数：
        level: 性能等级字符串
    
    返回：
        等级描述
    """
    descriptions = {
        'excellent': '优秀：模型预测准确率高，误差小，相关性好',
        'good': '良好：模型预测效果良好，有实用价值',
        'fair': '一般：模型预测效果一般，需要进一步优化',
        'poor': '较差：模型预测效果较差，仅供参考',
        'very_poor': '极差：模型预测效果差，不建议使用'
    }
    return descriptions.get(level, '未知等级')

def save_prediction_results(results, stock_code, prediction_type):
    """
    保存预测结果到文件
    
    参数：
        results: 预测结果字典
        stock_code: 股票代码
        prediction_type: 预测类型
    
    返回：
        保存的文件路径
    """
    import json
    from datetime import datetime
    
    try:
        # 构建文件名
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"prediction_{stock_code}_{prediction_type}_{timestamp}.json"
        file_path = os.path.join(config.DETAIL_SAVE_DIR, filename)
        
        # 添加保存时间
        results['save_time'] = timestamp
        results['prediction_date'] = datetime.now().strftime('%Y-%m-%d')
        
        # 保存为JSON格式
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        log_message(f"预测结果已保存到: {file_path}", "INFO", "utils")
        return file_path
        
    except Exception as e:
        log_message(f"保存预测结果失败: {str(e)}", "ERROR", "utils")
        return None

def save_summary_results(all_results):
    """
    保存所有股票的预测结果摘要
    
    参数：
        all_results: 所有股票的结果列表
    
    返回：
        保存的文件路径
    """
    import pandas as pd
    from datetime import datetime
    
    try:
        # 提取摘要信息
        summary_data = []
        for result in all_results:
            summary = {
                'stock_code': result.get('stock_code', ''),
                'prediction_date': result.get('prediction_date', ''),
                'next_day_prediction_pct': result.get('next_day_prediction_pct', 0),
                'direction_accuracy': result.get('direction_accuracy', 0),
                'rmse': result.get('rmse', 0),
                'mae': result.get('mae', 0),
                'performance_level': result.get('performance_level', ''),
                'model_trained_date': result.get('model_trained_date', '')
            }
            summary_data.append(summary)
        
        # 创建DataFrame
        summary_df = pd.DataFrame(summary_data)
        
        # 保存为CSV
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"prediction_summary_{timestamp}.csv"
        file_path = os.path.join(config.PREDICTION_SAVE_DIR, filename)
        
        summary_df.to_csv(file_path, index=False, encoding='utf-8-sig')
        
        log_message(f"预测摘要已保存到: {file_path}", "INFO", "utils")
        return file_path
        
    except Exception as e:
        log_message(f"保存预测摘要失败: {str(e)}", "ERROR", "utils")
        return None

def format_date(date_str):
    """
    格式化日期字符串为统一格式
    
    参数：
        date_str: 日期字符串
    
    返回：
        格式化后的日期字符串（YYYY-MM-DD）
    """
    if not date_str:
        return ""
    
    # 尝试多种日期格式
    formats = ['%Y-%m-%d', '%Y%m%d', '%Y/%m/%d', '%Y.%m.%d']
    
    for fmt in formats:
        try:
            dt = datetime.strptime(str(date_str), fmt)
            return dt.strftime('%Y-%m-%d')
        except ValueError:
            continue
    
    # 如果都无法解析，返回原字符串
    return str(date_str)

def calculate_cumulative_return(returns, horizon):
    """
    计算累计收益率
    
    参数：
        returns: 收益率序列
        horizon: 累计天数
    
    返回：
        累计收益率序列
    """
    if horizon == 1:
        return returns
    
    cumulative_returns = []
    for i in range(len(returns)):
        if i + horizon <= len(returns):
            cum_return = np.prod([1 + r/100 for r in returns[i:i+horizon]]) - 1
            cumulative_returns.append(cum_return * 100)
        else:
            cumulative_returns.append(np.nan)
    
    return np.array(cumulative_returns)

def create_directories():
    """创建所有必要的目录"""
    from config import config
    
    # 重新创建目录（确保最新）
    config._setup_directories()
    
    log_message("所有目录已创建", "INFO", "utils")
    return True

if __name__ == "__main__":
    print("工具函数模块测试")
    print(f"今天是交易日吗？ {'是' if is_trading_day() else '否'}")
    print(f"性能等级测试: {calculate_performance_level({'direction_acc': 0.68, 'rmse': 1.4, 'correlation': 0.42})}")
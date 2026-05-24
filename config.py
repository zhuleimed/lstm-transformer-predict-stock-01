#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LSTM-Transformer股票预测系统配置文件
优化版：支持多日预测、增强特征工程、复杂模型架构
"""

import os
import sys
import torch

# 获取当前文件的绝对路径
current_file_path = os.path.abspath(__file__)
current_dir = os.path.dirname(current_file_path)

# 获取上上一级目录（main.py的上上一级目录）
parent_dir = os.path.dirname(current_dir)  # 上一级
grandparent_dir = os.path.dirname(parent_dir)  # 上上一级

class Config:
    """系统配置类 - 所有可调参数在此设置"""
    
    # ========== 基础路径配置 ==========
    BASE_DIR = current_dir
    # 数据目录：上上一级目录下的data/input
    DATA_DIR = os.path.join(grandparent_dir, "data", "input")
    # 指数数据目录
    INDEX_DATA_DIR = os.path.join(grandparent_dir, "data", "input", "index_k_data")
    # 输出目录
    OUTPUT_BASE_DIR = os.path.join(current_dir, "output")
    # 日志目录
    LOGS_DIR = os.path.join(OUTPUT_BASE_DIR, "logs")
    
    # ========== 运行模式配置 ==========
    RUN_MODE = "schedule"  # schedule: 定时任务模式, manual: 手动模式
    PREDICTION_TIME = "21:10"  # 每日预测时间（交易日21:10）
    ENABLE_MULTIPROCESSING = True  # 是否启用多进程
    MULTIPROCESS_WORKERS = 28  # 多进程工作进程数（36核CPU建议16-24）
    
    # ========== 数据配置 ==========
    # 股票选择（支持单只或多只）
    STOCK_CODES = ["600894", "300418", "002709"]  # 示例股票，可修改
    # 或者从文件读取股票列表
    # STOCK_LIST_FILE = os.path.join(DATA_DIR, "stock_list.csv")
    
    # 特征配置
    USE_TECHNICAL_INDICATORS = True  # 是否使用技术指标
    USE_MARKET_FEATURES = True  # 是否使用市场特征
    USE_INDEX_FEATURES = True  # 是否使用指数特征
    USE_ENHANCED_FEATURES = True  # 是否使用增强特征
    
    # 数据回溯天数
    MAX_HISTORY_DAYS = 800  # 最大历史数据天数（约3年）
    MIN_HISTORY_DAYS = 180  # 最小历史数据天数（约半年）
    
    # ========== 预测配置 ==========
    # 预测时间窗口选择：支持1天（次日）、3天（累计3日）、5天（累计5日）
    PREDICTION_HORIZON = 1  # 默认预测下一天，可改为3或5
    # 当PREDICTION_HORIZON>1时，计算累计涨跌幅
    # 例如：PREDICTION_HORIZON=3时，预测未来3天的累计涨跌幅
    
    # ========== 模型配置 ==========
    # 时间窗口大小（历史天数）
    WINDOW_SIZE = 60  # 从120减少到60

    # 数据集划分 - 增加测试集比例
    TRAIN_RATIO = 0.6  # 从0.7减少到0.6
    VAL_RATIO = 0.2    # 从0.15增加到0.2
    TEST_RATIO = 0.2   # 从0.15增加到0.2

    # 模型训练配置
    BATCH_SIZE = 16    # 从32减少到16
    LEARNING_RATE = 0.0005  # 从0.001减少到0.0005
    NUM_EPOCHS = 100
    EARLY_STOPPING_PATIENCE = 10  # 早停耐心值

    # 贝叶斯优化配置
    USE_BAYESIAN_OPTIMIZATION = False  # 暂时关闭贝叶斯优化，使用固定参数

    # 简化的模型参数（当不使用贝叶斯优化时使用）
    DEFAULT_MODEL_PARAMS = {
        'lstm_hidden': 64,
        'lstm_layers': 1,
        'transformer_dim': 64,
        'nhead': 4,
        'num_transformer_layers': 1,
        'fc_hidden': 32,
        'additional_fc_layers': 0,
        'dropout': 0.2,
        'lr': 0.0005,
        'batch_size': 16,
        'epochs': 100
    }
    
    # ========== 模型重新训练配置 ==========
    MODEL_RETRAIN_INTERVAL = 5  # 每5个交易日重新训练一次模型
    MODEL_MIN_TRAIN_DAYS = 30   # 最小训练天数间隔
    
    # ========== 设备配置 ==========
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # ========== 随机种子 ==========
    SEED = 42
    
    # ========== 评估指标配置 ==========
    # 模型性能评估等级阈值
    PERFORMANCE_LEVELS = {
        'excellent': {'direction_acc': 0.65, 'rmse': 1.5, 'correlation': 0.4},
        'good': {'direction_acc': 0.60, 'rmse': 2.0, 'correlation': 0.3},
        'fair': {'direction_acc': 0.55, 'rmse': 2.5, 'correlation': 0.2},
        'poor': {'direction_acc': 0.50, 'rmse': 3.0, 'correlation': 0.1},
        # 低于poor的为'very_poor'
    }
    
    # ========== 技术指标配置 ==========
    # 移动平均线周期
    MA_PERIODS = [5, 10, 20, 30, 60, 120]
    
    # RSI周期
    RSI_PERIODS = [6, 12, 24]
    
    # MACD参数
    MACD_FAST = 12
    MACD_SLOW = 26
    MACD_SIGNAL = 9
    
    # 布林带参数
    BOLL_PERIOD = 20
    BOLL_STD = 2
    
    # ========== 指数特征配置 ==========
    # 指数映射关系
    INDEX_MAPPING = {
        'shangzhengzhishu': '上证指数',
        'shenzhengzongzhi': '深证综指',
        'shangzheng50': '上证50',
        'hushen300': '沪深300',
        'zhongzheng500': '中证500',
        'shenzhengchengzhi': '深证成指'
    }
    
    # 指数特征计算窗口（与个股窗口保持一致）
    INDEX_WINDOW_SIZE = WINDOW_SIZE
    
    def __init__(self):
        """初始化配置，创建必要的目录"""
        self._setup_directories()
    
    def _setup_directories(self):
        """创建输出目录结构"""
        import os
        from datetime import datetime
        
        # 创建基础输出目录
        os.makedirs(self.OUTPUT_BASE_DIR, exist_ok=True)
        os.makedirs(self.LOGS_DIR, exist_ok=True)
        
        # 按日期创建子目录
        today_str = datetime.now().strftime('%Y%m%d')
        self.TODAY_DIR = os.path.join(self.OUTPUT_BASE_DIR, today_str)
        
        # 今日目录下的子目录
        self.MODEL_SAVE_DIR = os.path.join(self.TODAY_DIR, "models")
        self.PREDICTION_SAVE_DIR = os.path.join(self.TODAY_DIR, "predictions")
        self.PLOT_SAVE_DIR = os.path.join(self.PREDICTION_SAVE_DIR, "plots")
        self.DETAIL_SAVE_DIR = os.path.join(self.PREDICTION_SAVE_DIR, "details")
        
        # 创建所有目录
        dirs = [
            self.TODAY_DIR,
            self.MODEL_SAVE_DIR,
            self.PREDICTION_SAVE_DIR,
            self.PLOT_SAVE_DIR,
            self.DETAIL_SAVE_DIR
        ]
        
        for dir_path in dirs:
            os.makedirs(dir_path, exist_ok=True)
        
        print(f"✅ 目录结构已创建:")
        print(f"   今日目录: {self.TODAY_DIR}")
        print(f"   模型目录: {self.MODEL_SAVE_DIR}")
        print(f"   预测目录: {self.PREDICTION_SAVE_DIR}")
        print(f"   图表目录: {self.PLOT_SAVE_DIR}")
        print(f"   详情目录: {self.DETAIL_SAVE_DIR}")
    
    def get_feature_dimension(self):
        """计算特征维度（用于模型初始化）"""
        # 基础价格特征
        base_features = 7  # open, high, low, close, volume, amount, turn
        
        # 技术指标特征
        if self.USE_TECHNICAL_INDICATORS:
            tech_features = len(self.MA_PERIODS) * 2  # MA + 价格/MA比率
            tech_features += 3  # RSI (3个周期)
            tech_features += 4  # MACD (DIF, DEA, HIST, 信号)
            tech_features += 5  # 布林带 (上中下轨、宽度、位置)
            tech_features += 5  # 波动率特征
            tech_features += 10  # 动量特征
        else:
            tech_features = 0
        
        # 指数特征
        if self.USE_INDEX_FEATURES:
            index_features = len(self.INDEX_MAPPING) * 3  # 每个指数的收盘、涨跌幅、成交量
            index_features += 6  # 指数间相对关系
        else:
            index_features = 0
        
        # 市场特征
        if self.USE_MARKET_FEATURES:
            market_features = 10  # 市场广度、强度等特征
        else:
            market_features = 0
        
        # 增强特征
        if self.USE_ENHANCED_FEATURES:
            enhanced_features = 20  # 新增的衍生特征
        else:
            enhanced_features = 0
        
        total_features = (base_features + tech_features + 
                         index_features + market_features + enhanced_features)
        
        print(f"📊 特征维度计算:")
        print(f"   基础特征: {base_features}")
        print(f"   技术指标: {tech_features}")
        print(f"   指数特征: {index_features}")
        print(f"   市场特征: {market_features}")
        print(f"   增强特征: {enhanced_features}")
        print(f"   总特征数: {total_features}")
        
        return total_features
    
    def get_prediction_description(self):
        """获取预测时间窗口的描述"""
        if self.PREDICTION_HORIZON == 1:
            return "下一个交易日"
        elif self.PREDICTION_HORIZON == 3:
            return "未来3个交易日累计"
        elif self.PREDICTION_HORIZON == 5:
            return "未来5个交易日累计"
        else:
            return f"未来{self.PREDICTION_HORIZON}个交易日累计"

# 创建全局配置实例
config = Config()

if __name__ == "__main__":
    print("="*80)
    print("LSTM-Transformer配置验证")
    print("="*80)
    
    # 验证配置
    print(f"预测时间窗口: {config.PREDICTION_HORIZON}天 ({config.get_prediction_description()})")
    print(f"历史窗口大小: {config.WINDOW_SIZE}天")
    print(f"设备: {config.DEVICE}")
    print(f"是否使用贝叶斯优化: {config.USE_BAYESIAN_OPTIMIZATION}")
    print(f"模型重新训练间隔: {config.MODEL_RETRAIN_INTERVAL}个交易日")
    
    # 计算特征维度
    feature_dim = config.get_feature_dimension()
    print(f"预计特征维度: {feature_dim}")
    
    print("="*80)
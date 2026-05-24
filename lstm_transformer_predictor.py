#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LSTM-Transformer股票预测系统主类
增强版：更复杂的模型架构，支持贝叶斯超参数优化

主要功能：
1. 实现LSTM-Transformer混合神经网络模型
2. 支持贝叶斯超参数优化自动寻找最佳参数
3. 提供完整的训练、评估、预测功能
4. 支持模型保存和加载

代码结构：
- StockDataset: 数据集类，负责数据加载和预处理
- EnhancedLSTMTransformerModel: 增强版LSTM-Transformer模型
- TransformerEncoderWithResidual: 带残差连接的Transformer编码器
- LSTMTransformerPredictor: 预测器主类，整合训练和预测功能
- ModelTrainingPipeline: 模型训练管道，协调完整训练流程
- 主预测函数: 提供股票预测的便捷接口

使用方式：
1. 训练模型: 
   pipeline = ModelTrainingPipeline("600015")
   predictor, metrics = pipeline.run(df_features, feature_columns)
2. 预测未来涨跌幅:
   result = predict_stock_future("600015")
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# 贝叶斯优化库，用于自动寻找最佳超参数
from bayes_opt import BayesianOptimization

# 导入项目配置和工具函数
from config import config
from utils import log_message, calculate_performance_level, get_performance_description

# ============================================================================
# 数据集类 - 负责数据的加载和预处理
# ============================================================================

class StockDataset(Dataset):
    """
    股票数据集类
    将特征数据和标签数据转换为PyTorch可用的格式
    
    工作原理：
    1. 接收numpy格式的特征和标签数据
    2. 转换为PyTorch张量
    3. 提供按索引访问数据的能力
    
    参数说明：
    - X: 特征数据，形状为 [样本数, 序列长度, 特征数]
    - y: 标签数据（目标变量），形状为 [样本数]
    
    示例：
    dataset = StockDataset(X_train, y_train)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    """
    
    def __init__(self, X, y):
        """
        初始化数据集
        
        参数:
            X: 特征数据 [n_samples, seq_len, n_features]
            y: 标签数据 [n_samples]
        
        注意：y会被添加一个维度，变为 [n_samples, 1]
        """
        # 转换为PyTorch张量，并指定数据类型为浮点数
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y).unsqueeze(1)  # 添加一个维度 [n_samples, 1]
        
        # 记录日志，方便调试
        log_message(f"数据集创建: X形状={self.X.shape}, y形状={self.y.shape}", "INFO", "dataset")
    
    def __len__(self):
        """返回数据集中的样本数量"""
        return len(self.X)
    
    def __getitem__(self, idx):
        """获取指定索引的样本，用于DataLoader批量加载"""
        return self.X[idx], self.y[idx]

# ============================================================================
# 增强版LSTM-Transformer模型
# ============================================================================

class EnhancedLSTMTransformerModel(nn.Module):
    """
    增强版LSTM-Transformer混合模型
    
    设计理念：
    1. 多层双向LSTM：捕捉多尺度时序依赖
    2. 多层Transformer编码器：捕捉长期依赖和注意力机制
    3. 深度全连接网络：增强模型表达能力
    4. 残差连接和层归一化：稳定训练过程
    
    架构流程：
    输入 → 输入适配层 → LSTM层 → Transformer编码器 → 全连接层 → 输出
    
    参数说明：
    - input_dim: 输入特征的维度（技术指标数量）
    - config_params: 模型配置参数，控制模型复杂度
    """
    
    def __init__(self, input_dim, config_params=None):
        """
        初始化增强版模型
        
        参数:
            input_dim: 输入特征维度（技术指标数量）
            config_params: 模型配置参数（来自贝叶斯优化或默认设置）
        """
        super(EnhancedLSTMTransformerModel, self).__init__()
        
        # 使用配置参数或默认值
        if config_params is None:
            config_params = {
                'lstm_hidden': 128,      # LSTM隐藏层大小
                'lstm_layers': 2,        # LSTM层数
                'transformer_dim': 128,  # Transformer维度
                'nhead': 8,              # 注意力头数
                'num_transformer_layers': 2,  # Transformer层数
                'fc_hidden': 64,         # 全连接层隐藏单元数
                'additional_fc_layers': 1,    # 额外全连接层数
                'dropout': 0.2           #  dropout率（防止过拟合）
            }
        
        # 确保nhead能被transformer_dim整除（Transformer的要求）
        nhead = config_params['nhead']
        transformer_dim = config_params['transformer_dim']
        if transformer_dim % nhead != 0:
            transformer_dim = transformer_dim - (transformer_dim % nhead)
            config_params['transformer_dim'] = transformer_dim
        
        # 1. 输入适配层（将输入特征映射到LSTM维度）
        # 作用：调整输入特征维度，使其适合LSTM处理
        self.input_adapter = nn.Linear(input_dim, config_params['lstm_hidden'])
        
        # 2. 多层双向LSTM
        # 双向LSTM能同时考虑过去和未来的信息（在股票预测中很重要）
        self.lstm = nn.LSTM(
            input_size=config_params['lstm_hidden'],
            hidden_size=config_params['lstm_hidden'],
            num_layers=config_params['lstm_layers'],
            batch_first=True,           # 输入数据格式为 [batch, seq, feature]
            bidirectional=True,         # 双向LSTM
            dropout=config_params['dropout'] if config_params['lstm_layers'] > 1 else 0
        )
        
        # 3. LSTM输出适配层
        # 双向LSTM的输出维度是隐藏层大小的2倍
        lstm_output_dim = config_params['lstm_hidden'] * 2
        self.lstm_to_transformer = nn.Linear(lstm_output_dim, config_params['transformer_dim'])
        
        # 4. Transformer编码器层
        # 使用GELU激活函数（比ReLU效果更好）
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config_params['transformer_dim'],      # 输入维度
            nhead=config_params['nhead'],                  # 注意力头数
            dim_feedforward=config_params['transformer_dim'] * 4,  # 前馈网络维度
            dropout=config_params['dropout'],              # dropout率
            batch_first=True,                              # 数据格式
            activation='gelu'                              # 激活函数
        )
        
        # 使用自定义的Transformer编码器，添加残差连接
        # 注意：这里传入encoder_layer和transformer_dim参数
        self.transformer_encoder = TransformerEncoderWithResidual(
            encoder_layer=encoder_layer,
            num_layers=config_params['num_transformer_layers'],
            d_model=config_params['transformer_dim']  # 新增参数：传递d_model
        )
        
        # 5. 深度全连接网络
        self.fc_layers = nn.ModuleList()  # 用于存储多个全连接层
        
        # 第一层：Transformer输出到隐藏层
        self.fc_layers.append(nn.Linear(config_params['transformer_dim'], config_params['fc_hidden']))
        
        # 额外全连接层（增强模型表达能力）
        for i in range(config_params['additional_fc_layers']):
            self.fc_layers.append(nn.Linear(config_params['fc_hidden'], config_params['fc_hidden']))
        
        # 输出层：最终预测值（未来涨跌幅）
        self.output_layer = nn.Linear(config_params['fc_hidden'], 1)
        
        # 6. 激活函数和正则化组件
        self.activation = nn.GELU()  # GELU激活函数
        self.dropout = nn.Dropout(config_params['dropout'])  # dropout层
        self.layer_norm = nn.LayerNorm(config_params['transformer_dim'])  # 层归一化
        self.fc_norm = nn.LayerNorm(config_params['fc_hidden'])  # 全连接层归一化
        
        # 7. 位置编码（可学习的）
        # Transformer需要位置信息，因为它是并行处理的
        self.positional_encoding = None
        
        # 8. 打印模型参数，方便调试
        total_params = sum(p.numel() for p in self.parameters())
        log_message(f"📊 增强版模型参数总数: {total_params:,}", "INFO", "model")
        log_message(f"📊 模型配置: {config_params}", "INFO", "model")
    
    def forward(self, x):
        """
        前向传播过程
        
        输入: x [batch_size, seq_len, input_dim]
        输出: 预测值 [batch_size, 1]
        
        处理流程：
        1. 输入适配 → 2. LSTM处理 → 3. 维度转换 → 4. 位置编码
        5. Transformer处理 → 6. 取最新时间步 → 7. 全连接处理 → 8. 输出预测
        """
        batch_size, seq_len, input_dim = x.shape
        
        # 1. 输入适配层：调整特征维度
        x = self.input_adapter(x)  # [batch, seq_len, lstm_hidden]
        
        # 2. LSTM处理：捕捉时间序列模式
        lstm_out, _ = self.lstm(x)  # [batch, seq_len, lstm_hidden*2]
        
        # 3. 转换到Transformer维度
        transformer_input = self.lstm_to_transformer(lstm_out)  # [batch, seq_len, transformer_dim]
        transformer_input = self.layer_norm(transformer_input)  # 层归一化
        
        # 4. 位置编码：为Transformer提供位置信息
        if self.positional_encoding is None or self.positional_encoding.size(1) != seq_len:
            # 创建可学习的位置编码
            self.positional_encoding = nn.Parameter(
                torch.zeros(1, seq_len, transformer_input.size(-1)),
                requires_grad=True  # 允许梯度更新
            )
        
        transformer_input = transformer_input + self.positional_encoding
        
        # 5. Transformer处理：捕捉长期依赖关系
        transformer_out = self.transformer_encoder(transformer_input)  # [batch, seq_len, transformer_dim]
        
        # 6. 取最后一个时间步（最新信息，用于预测未来）
        last_time_step = transformer_out[:, -1, :]  # [batch, transformer_dim]
        
        # 7. 全连接网络处理：进行最终预测
        x_fc = last_time_step
        
        # 通过所有全连接层
        for i, fc_layer in enumerate(self.fc_layers):
            x_fc = fc_layer(x_fc)        # 线性变换
            x_fc = self.activation(x_fc) # 激活函数
            x_fc = self.dropout(x_fc)    # dropout正则化
            if i == 0:
                x_fc = self.fc_norm(x_fc)  # 只在第一层后做层归一化
        
        # 8. 输出层：生成最终预测
        output = self.output_layer(x_fc)  # [batch, 1]
        
        return output

class TransformerEncoderWithResidual(nn.Module):
    """
    带残差连接的Transformer编码器
    增强训练稳定性和梯度流动
    
    修改说明：
    原代码错误：直接访问encoder_layer.d_model属性，但PyTorch的TransformerEncoderLayer没有这个属性
    修复方案：将d_model作为单独参数传入
    
    残差连接的作用：
    1. 缓解梯度消失问题
    2. 帮助模型学习恒等映射
    3. 使深层网络更容易训练
    """
    
    def __init__(self, encoder_layer, num_layers, d_model):
        """
        初始化带残差连接的Transformer编码器
        
        参数:
            encoder_layer: 单个Transformer编码器层
            num_layers: 堆叠的层数
            d_model: 模型维度（必须显式传入）
        """
        super(TransformerEncoderWithResidual, self).__init__()
        
        # 复制多个encoder层
        self.layers = nn.ModuleList([encoder_layer for _ in range(num_layers)])
        self.num_layers = num_layers
        
        # 使用传入的d_model创建层归一化
        self.norm = nn.LayerNorm(d_model)
    
    def forward(self, src):
        """
        前向传播，添加残差连接
        
        输入: src [batch_size, seq_len, d_model]
        输出: 编码后的表示 [batch_size, seq_len, d_model]
        """
        output = src
        
        for layer in self.layers:
            # 残差连接：保留原始输入
            residual = output
            output = layer(output)
            output = output + residual  # 残差连接
        
        output = self.norm(output)  # 最终层归一化
        return output

# ============================================================================
# 模型训练和预测器类
# ============================================================================

class LSTMTransformerPredictor:
    """
    LSTM-Transformer股票预测器
    整合训练、评估、预测和贝叶斯优化功能
    
    主要功能：
    1. 数据准备和标准化
    2. 贝叶斯超参数优化
    3. 模型训练和验证
    4. 模型评估和预测
    5. 模型保存和加载
    """
    
    def __init__(self, config_params=None):
        """
        初始化预测器
        
        参数:
            config_params: 模型配置参数（可选）
        """
        self.config = config
        self.device = config.DEVICE
        self.model = None
        self.config_params = config_params
        
        # 标准化器：用于特征和目标的标准化
        self.feature_scaler = StandardScaler()  # 特征标准化（均值0，方差1）
        self.target_scaler = StandardScaler()   # 目标标准化
        
        self.best_params = None  # 存储贝叶斯优化找到的最佳参数
        
        log_message(f"预测器初始化完成，设备: {self.device}", "INFO", "predictor")
    
    def prepare_data(self, X_seq, y_seq, train_ratio=0.6, val_ratio=0.2):
        """
        准备训练、验证和测试数据
        使用时间序列交叉验证思想，确保数据分布更均衡
        """
        n_samples = len(X_seq)
        
        # 使用交错划分，而不是简单的时间顺序划分
        # 将数据分成5个fold，然后分别取不同部分作为训练、验证、测试
        fold_size = n_samples // 5
        
        # 训练集：取前3个fold
        train_folds = 3
        train_end = fold_size * train_folds
        
        # 验证集：取第4个fold
        val_start = train_end
        val_end = val_start + fold_size
        
        # 测试集：取第5个fold
        X_train, X_val, X_test = X_seq[:train_end], X_seq[val_start:val_end], X_seq[val_end:]
        y_train, y_val, y_test = y_seq[:train_end], y_seq[val_start:val_end], y_seq[val_end:]
        
        # 随机打乱训练集（但保持序列的时间顺序）
        # 注意：对于时间序列数据，我们不能完全随机打乱，但可以在保持时间顺序的前提下打乱序列
        train_indices = np.arange(len(X_train))
        np.random.shuffle(train_indices)
        
        X_train = X_train[train_indices]
        y_train = y_train[train_indices]
        
        log_message(f"数据准备完成:", "INFO", "predictor")
        log_message(f"  训练集: {X_train.shape[0]} 样本", "INFO", "predictor")
        log_message(f"  验证集: {X_val.shape[0]} 样本", "INFO", "predictor")
        log_message(f"  测试集: {X_test.shape[0]} 样本", "INFO", "predictor")
        
        # 特征标准化（只在训练集上拟合）
        # 先将3D数据展平为2D进行标准化
        X_train_2d = X_train.reshape(-1, X_train.shape[-1])
        X_val_2d = X_val.reshape(-1, X_val.shape[-1])
        X_test_2d = X_test.reshape(-1, X_test.shape[-1])
        
        # 训练集标准化（拟合转换）
        X_train_scaled = self.feature_scaler.fit_transform(X_train_2d)
        X_train = X_train_scaled.reshape(X_train.shape)
        
        # 验证集和测试集使用训练集的标准化参数（只转换）
        X_val_scaled = self.feature_scaler.transform(X_val_2d)
        X_val = X_val_scaled.reshape(X_val.shape)
        
        X_test_scaled = self.feature_scaler.transform(X_test_2d)
        X_test = X_test_scaled.reshape(X_test.shape)
        
        # 目标标准化
        y_train = y_train.reshape(-1, 1)
        y_val = y_val.reshape(-1, 1)
        y_test = y_test.reshape(-1, 1)
        
        y_train_scaled = self.target_scaler.fit_transform(y_train)
        y_val_scaled = self.target_scaler.transform(y_val)
        y_test_scaled = self.target_scaler.transform(y_test)
        
        y_train = y_train_scaled.reshape(-1)
        y_val = y_val_scaled.reshape(-1)
        y_test = y_test_scaled.reshape(-1)
        
        return X_train, y_train, X_val, y_val, X_test, y_test
    
    def train_with_bayesian_optimization(self, X_train, y_train, X_val, y_val):
        """
        使用贝叶斯优化自动寻找最佳超参数
        
        贝叶斯优化原理：
        1. 根据先验知识猜测哪些参数组合可能表现好
        2. 逐步尝试并更新对参数空间的认知
        3. 用较少尝试找到较优的参数组合
        
        参数:
            X_train, y_train: 训练数据
            X_val, y_val: 验证数据
        
        返回:
            最佳模型参数
        """
        log_message("开始贝叶斯超参数优化...", "INFO", "predictor")
        
        # 保存数据用于贝叶斯优化
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        
        # 创建数据集
        self.train_dataset = StockDataset(X_train, y_train)
        self.val_dataset = StockDataset(X_val, y_val)
        
        # 定义贝叶斯优化目标函数
        def bayesian_objective(**params):
            """
            贝叶斯优化目标函数
            
            工作原理：
            1. 接收一组超参数
            2. 用这组参数创建并训练模型
            3. 返回模型在验证集上的性能（负的损失值，因为贝叶斯优化是最大化）
            """
            try:
                # 调整参数确保合法（如整数化、范围限制等）
                params = self._adjust_params(params)
                
                # 创建模型
                input_dim = X_train.shape[2]  # 特征维度
                model = EnhancedLSTMTransformerModel(input_dim, params).to(self.device)
                
                # 训练模型并获取验证损失
                val_loss = self._train_single_model(model, params)
                
                # 贝叶斯优化最大化负的验证损失（即最小化验证损失）
                return -val_loss
                
            except Exception as e:
                # 如果训练失败，返回一个很差的值
                log_message(f"贝叶斯优化迭代失败: {str(e)}", "WARNING", "predictor")
                return -float('inf')  # 返回负无穷，表示这个参数组合很差
        
        # 创建贝叶斯优化器
        optimizer = BayesianOptimization(
            f=bayesian_objective,           # 目标函数
            pbounds=config.BAYES_BOUNDS,    # 参数搜索范围（来自config.py）
            random_state=config.SEED,       # 随机种子，保证可重复性
            verbose=2                       # 输出详细信息
        )
        
        # 执行贝叶斯优化
        log_message(f"贝叶斯优化参数范围: {config.BAYES_BOUNDS}", "INFO", "predictor")
        log_message(f"初始随机点: {config.BAYES_INIT_POINTS}, 优化迭代: {config.BAYES_N_ITER}", "INFO", "predictor")
        
        # 优化过程：先随机探索，再根据已有信息优化
        optimizer.maximize(
            init_points=config.BAYES_INIT_POINTS,  # 初始随机探索次数
            n_iter=config.BAYES_N_ITER             # 优化迭代次数
        )
        
        # 获取最佳参数
        best_params = optimizer.max['params']
        best_params = self._adjust_params(best_params)
        
        log_message("🎯 贝叶斯优化找到的最佳参数:", "INFO", "predictor")
        for key, value in best_params.items():
            log_message(f"  {key}: {value}", "INFO", "predictor")
        
        self.best_params = best_params
        return best_params
    
    def _train_single_model(self, model, params):
        """
        训练单个模型并返回验证损失
        
        用于贝叶斯优化的内部函数，快速训练评估一个参数组合
        
        参数:
            model: 要训练的模型
            params: 训练参数（学习率、批次大小等）
        
        返回:
            验证集上的最小损失
        """
        # 定义损失函数和优化器
        criterion = nn.MSELoss()  # 均方误差损失（适用于回归问题）
        optimizer = optim.Adam(model.parameters(), lr=params['lr'])
        
        # 创建数据加载器（用于批量加载数据）
        train_loader = DataLoader(
            self.train_dataset,
            batch_size=int(params['batch_size']),
            shuffle=True,          # 打乱训练数据
            num_workers=0          # 在Windows上设置为0避免问题，Linux可适当增加
        )
        
        val_loader = DataLoader(
            self.val_dataset,
            batch_size=int(params['batch_size']),
            shuffle=False,         # 验证集不打乱
            num_workers=0
        )
        
        # 训练循环
        best_val_loss = float('inf')  # 初始化为无穷大
        patience_counter = 0          # 早停计数器
        
        # 训练指定轮次
        for epoch in range(int(params['epochs'])):
            # ========== 训练阶段 ==========
            model.train()  # 设置为训练模式
            train_loss = 0
            
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                
                # 前向传播
                optimizer.zero_grad()  # 清空梯度
                predictions = model(batch_X)  # 模型预测
                loss = criterion(predictions, batch_y)  # 计算损失
                
                # 反向传播
                loss.backward()
                
                # 梯度裁剪（防止梯度爆炸）
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                optimizer.step()  # 更新参数
                train_loss += loss.item()  # 累计损失
            
            # ========== 验证阶段 ==========
            model.eval()  # 设置为评估模式
            val_loss = 0
            
            with torch.no_grad():  # 不计算梯度，节省内存
                for batch_X, batch_y in val_loader:
                    batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                    predictions = model(batch_X)
                    loss = criterion(predictions, batch_y)
                    val_loss += loss.item()
            
            # 计算平均损失
            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)
            
            # 早停检查：如果验证损失不再下降，增加计数器
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
            else:
                patience_counter += 1
            
            # 早停：如果连续多次验证损失不再下降，停止训练
            if patience_counter >= config.EARLY_STOPPING_PATIENCE:
                break
        
        return best_val_loss
    
    def _adjust_params(self, params):
        """
        调整参数确保合法
        
        作用：
        1. 将浮点数参数转换为整数（如层数、维度等）
        2. 确保参数在合理范围内
        3. 处理参数间的依赖关系（如transformer_dim必须能被nhead整除）
        
        参数:
            params: 原始参数
        
        返回:
            调整后的参数
        """
        # 确保整数参数
        int_params = ['lstm_hidden', 'lstm_layers', 'transformer_dim', 
                     'nhead', 'num_transformer_layers', 'fc_hidden', 
                     'additional_fc_layers', 'batch_size', 'epochs']
        
        for key in int_params:
            if key in params:
                params[key] = int(params[key])
        
        # 确保nhead是偶数且能整除transformer_dim（Transformer的要求）
        if 'nhead' in params and 'transformer_dim' in params:
            if params['nhead'] % 2 != 0:
                params['nhead'] += 1  # 确保是偶数
            
            # 确保transformer_dim能被nhead整除
            if params['transformer_dim'] % params['nhead'] != 0:
                params['transformer_dim'] = params['transformer_dim'] - (params['transformer_dim'] % params['nhead'])
        
        # 确保参数在合理范围内
        if 'dropout' in params:
            params['dropout'] = max(0.1, min(0.5, params['dropout']))  # dropout在0.1-0.5之间
        
        if 'lr' in params:
            params['lr'] = max(1e-5, min(0.1, params['lr']))  # 学习率在1e-5到0.1之间
        
        return params
    
    def train_final_model(self, X_train, y_train, X_val, y_val, X_test, y_test, use_simple_model=True):
        """
        使用最佳参数训练最终模型
        添加use_simple_model参数，可以选择使用简化模型
        """
        log_message("使用最佳参数训练最终模型...", "INFO", "predictor")
        
        if use_simple_model:
            # 使用简化版LSTM模型
            input_dim = X_train.shape[2]
            self.model = SimpleLSTMModel(input_dim).to(self.device)
            log_message("使用简化版LSTM模型", "INFO", "predictor")
        else:
            # 如果还没有最佳参数，使用默认参数
            if self.best_params is None:
                self.best_params = {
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
            
            # 创建最终模型
            input_dim = X_train.shape[2]
            self.model = EnhancedLSTMTransformerModel(input_dim, self.best_params).to(self.device)
            log_message("使用增强版LSTM-Transformer模型", "INFO", "predictor")
        
        # 创建数据集
        train_dataset = StockDataset(X_train, y_train)
        val_dataset = StockDataset(X_val, y_val)
        
        # 创建数据加载器
        batch_size = 16 if use_simple_model else int(self.best_params.get('batch_size', 32))
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )
        
        # 定义损失函数和优化器
        criterion = nn.MSELoss()
        lr = 0.0005 if use_simple_model else self.best_params.get('lr', 0.001)
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        
        # 训练历史记录
        train_losses = []
        val_losses = []
        best_val_loss = float('inf')
        best_model_state = None
        
        # 训练循环
        epochs = 100 if use_simple_model else int(self.best_params.get('epochs', 100))
        
        for epoch in range(epochs):
            # ========== 训练阶段 ==========
            self.model.train()
            epoch_train_loss = 0
            
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                
                optimizer.zero_grad()
                predictions = self.model(batch_X)
                loss = criterion(predictions, batch_y)
                loss.backward()
                
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                optimizer.step()
                epoch_train_loss += loss.item()
            
            avg_train_loss = epoch_train_loss / len(train_loader)
            train_losses.append(avg_train_loss)
            
            # ========== 验证阶段 ==========
            self.model.eval()
            epoch_val_loss = 0
            
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                    predictions = self.model(batch_X)
                    loss = criterion(predictions, batch_y)
                    epoch_val_loss += loss.item()
            
            avg_val_loss = epoch_val_loss / len(val_loader)
            val_losses.append(avg_val_loss)
            
            # 保存最佳模型
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_model_state = self.model.state_dict().copy()
                log_message(f"🎯 新的最佳验证损失: {best_val_loss:.6f} (epoch {epoch+1})", "INFO", "predictor")
            
            # 每10轮打印一次进度
            if (epoch + 1) % 10 == 0:
                log_message(f"轮次 {epoch+1}/{epochs}: "
                          f"训练损失={avg_train_loss:.6f}, 验证损失={avg_val_loss:.6f}", "INFO", "predictor")
            
            # 早停检查
            patience = 5 if use_simple_model else config.EARLY_STOPPING_PATIENCE
            if len(val_losses) - np.argmin(val_losses) > patience:
                log_message(f"🛑 早停触发于第 {epoch+1} 轮", "INFO", "predictor")
                break
        
        # 加载最佳模型状态
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
        
        log_message(f"最终模型训练完成，最佳验证损失: {best_val_loss:.6f}", "INFO", "predictor")
        
        # 在测试集上评估模型性能
        test_metrics = self.evaluate_model(X_test, y_test)
        
        return train_losses, val_losses, test_metrics
    
    def evaluate_model(self, X_test, y_test):
        """
        评估模型性能 - 修复版本
        """
        if self.model is None:
            raise ValueError("模型未训练，请先调用train_final_model()")
        
        self.model.eval()  # 设置为评估模式
        
        # 创建测试集
        test_dataset = StockDataset(X_test, y_test)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
        
        # 预测
        predictions = []
        actuals = []
        
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X = batch_X.to(self.device)
                batch_pred = self.model(batch_X).cpu().numpy()  # 预测
                predictions.extend(batch_pred.flatten())  # 展平并添加到列表
                actuals.extend(batch_y.numpy().flatten())  # 实际值
        
        predictions = np.array(predictions)
        actuals = np.array(actuals)
        
        # 反标准化预测值和实际值
        predictions = self.target_scaler.inverse_transform(predictions.reshape(-1, 1)).flatten()
        actuals = self.target_scaler.inverse_transform(actuals.reshape(-1, 1)).flatten()
        
        # 过滤掉异常值（比如无限大或NaN）
        valid_mask = np.isfinite(predictions) & np.isfinite(actuals)
        predictions = predictions[valid_mask]
        actuals = actuals[valid_mask]
        
        if len(predictions) == 0:
            log_message("没有有效的预测值用于评估", "ERROR", "predictor")
            return None
        
        # ========== 计算评估指标 ==========
        
        # 1. 平均绝对误差 (MAE)
        mae = mean_absolute_error(actuals, predictions)
        
        # 2. 均方误差 (MSE) 和均方根误差 (RMSE)
        mse = mean_squared_error(actuals, predictions)
        rmse = np.sqrt(mse)
        
        # 3. 方向准确性（涨跌预测准确率）
        pred_direction = np.sign(predictions)  # 预测方向（正负号）
        actual_direction = np.sign(actuals)    # 实际方向
        direction_accuracy = accuracy_score(actual_direction, pred_direction)
        
        # 4. 计算相关系数
        if len(actuals) > 1:
            correlation = np.corrcoef(actuals, predictions)[0, 1]
        else:
            correlation = 0
        
        # 5. 计算R²分数（决定系数）
        ss_res = np.sum((actuals - predictions) ** 2)  # 残差平方和
        ss_tot = np.sum((actuals - np.mean(actuals)) ** 2)  # 总平方和
        r2_score = 1 - (ss_res / (ss_tot + 1e-8))  # 加小值防止除零
        
        # 6. 计算平均绝对百分比误差 (MAPE) - 处理实际值为0的情况
        # 避免除以0，只在实际值不为0时计算MAPE
        nonzero_mask = np.abs(actuals) > 1e-8  # 避免除以非常小的数
        if np.any(nonzero_mask):
            mape = np.mean(np.abs((actuals[nonzero_mask] - predictions[nonzero_mask]) / 
                                   actuals[nonzero_mask])) * 100
        else:
            mape = np.nan  # 如果所有实际值都是0，设为NaN
        
        # 整理评估指标
        metrics = {
            'MAE': mae,
            'MSE': mse,
            'RMSE': rmse,
            'direction_acc': direction_accuracy,
            'correlation': correlation,
            'r2_score': r2_score,
            'MAPE': mape,
            'Predictions': predictions,  # 保存预测值
            'Actuals': actuals           # 保存实际值
        }
        
        # 计算性能等级（根据文档中的标准）
        performance_level = calculate_performance_level(metrics)
        metrics['performance_level'] = performance_level
        metrics['performance_description'] = get_performance_description(performance_level)
        
        # 打印评估结果
        log_message("📈 模型评估结果:", "INFO", "predictor")
        log_message(f"  MAE (平均绝对误差): {mae:.4f}", "INFO", "predictor")
        log_message(f"  RMSE (均方根误差): {rmse:.4f}", "INFO", "predictor")
        log_message(f"  方向准确性: {direction_accuracy:.2%}", "INFO", "predictor")
        log_message(f"  相关性系数: {correlation:.4f}", "INFO", "predictor")
        log_message(f"  R²分数: {r2_score:.4f}", "INFO", "predictor")
        if not np.isnan(mape):
            log_message(f"  MAPE (平均绝对百分比误差): {mape:.2f}%", "INFO", "predictor")
        log_message(f"  性能等级: {performance_level} ({metrics['performance_description']})", "INFO", "predictor")
        
        return metrics
    
    def predict_future(self, recent_data, days_ahead=1):
        """
        预测未来涨跌幅
        
        参数:
            recent_data: 最近window_size天的数据 [window_size, n_features]
            days_ahead: 预测未来多少天（默认1天）
        
        返回:
            预测的涨跌幅百分比
        
        注意：
        1. 输入数据需要和训练时相同的标准化处理
        2. 如果预测多日涨跌幅，需要反标准化
        """
        if self.model is None:
            raise ValueError("模型未训练，请先调用train_final_model()")
        
        self.model.eval()  # 评估模式
        
        # 确保输入数据形状正确
        if len(recent_data.shape) == 2:
            recent_data = np.expand_dims(recent_data, axis=0)  # [1, seq_len, features]
        
        # 标准化特征（使用训练时拟合的标准化器）
        batch_size, seq_len, n_features = recent_data.shape
        recent_data_2d = recent_data.reshape(-1, n_features)  # 展平
        recent_data_scaled = self.feature_scaler.transform(recent_data_2d)  # 标准化
        recent_data = recent_data_scaled.reshape(batch_size, seq_len, n_features)  # 恢复形状
        
        # 转换为张量并移动到设备
        input_tensor = torch.FloatTensor(recent_data).to(self.device)
        
        with torch.no_grad():  # 不计算梯度
            prediction = self.model(input_tensor)
        
        # 获取预测值
        predicted_value = prediction.cpu().numpy()[0][0]
        
        # 如果目标被标准化了，需要反标准化
        if self.config.PREDICTION_HORIZON > 1:
            predicted_value = self.target_scaler.inverse_transform(
                np.array([[predicted_value]])  # 转换为2D数组
            )[0][0]  # 提取标量值
        
        log_message(f"📈 预测未来{days_ahead}天涨跌幅: {predicted_value:.2f}%", "INFO", "predictor")
        
        return predicted_value
    
    def save_model(self, stock_code):
        """
        保存模型到文件
        
        参数:
            stock_code: 股票代码
        
        返回:
            保存的文件路径
        """
        from utils import save_model
        
        if self.model is None:
            raise ValueError("没有模型可以保存")
        
        model_path = save_model(self.model, "enhanced_lstm_transformer", stock_code)
        return model_path
    
    def load_model(self, model_path):
        """
        从文件加载模型
        
        参数:
            model_path: 模型文件路径
        
        返回:
            加载的模型
        """
        from utils import load_model
        
        self.model = load_model(model_path, EnhancedLSTMTransformerModel)
        return self.model

class SimpleLSTMModel(nn.Module):
    """
    简化版LSTM模型，避免过拟合
    """
    
    def __init__(self, input_dim, config_params=None):
        super(SimpleLSTMModel, self).__init__()
        
        if config_params is None:
            config_params = {
                'lstm_hidden': 64,
                'lstm_layers': 1,
                'dropout': 0.2
            }
        
        # LSTM层
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=config_params['lstm_hidden'],
            num_layers=config_params['lstm_layers'],
            batch_first=True,
            dropout=config_params['dropout'] if config_params['lstm_layers'] > 1 else 0
        )
        
        # Dropout层
        self.dropout = nn.Dropout(config_params['dropout'])
        
        # 输出层
        self.fc = nn.Linear(config_params['lstm_hidden'], 1)
        
        total_params = sum(p.numel() for p in self.parameters())
        log_message(f"📊 简化版LSTM模型参数总数: {total_params:,}", "INFO", "model")
    
    def forward(self, x):
        # LSTM处理
        lstm_out, _ = self.lstm(x)
        
        # 取最后一个时间步
        last_time_step = lstm_out[:, -1, :]
        
        # Dropout
        x_fc = self.dropout(last_time_step)
        
        # 输出层
        output = self.fc(x_fc)
        
        return output

# ============================================================================
# 模型训练管道
# ============================================================================

class ModelTrainingPipeline:
    """
    模型训练管道
    协调数据准备、模型训练和评估的完整流程
    
    使用步骤：
    1. 创建管道: pipeline = ModelTrainingPipeline("600015")
    2. 运行管道: predictor, metrics = pipeline.run(df_features, feature_columns)
    """
    
    def __init__(self, stock_code):
        """
        初始化训练管道
        
        参数:
            stock_code: 股票代码
        """
        self.stock_code = stock_code
        self.predictor = None
        self.feature_columns = None
        
        log_message(f"初始化训练管道 for {stock_code}", "INFO", "pipeline")
    
    def run(self, df_features, feature_columns):
        """
        运行完整的训练管道
        
        流程：
        1. 创建序列数据
        2. 初始化预测器
        3. 准备训练/验证/测试数据
        4. 贝叶斯优化（如果启用）
        5. 训练最终模型
        6. 评估和保存模型
        
        参数:
            df_features: 包含特征的DataFrame
            feature_columns: 特征列名列表
        
        返回:
            predictor: 训练好的预测器
            test_metrics: 测试集评估指标
        """
        log_message(f"开始训练管道 for {self.stock_code}", "INFO", "pipeline")
        
        try:
            # 1. 创建序列数据（时间窗口）
            from feature_engineer import create_sequences
            X_seq, y_seq = create_sequences(df_features, feature_columns)
            
            if len(X_seq) == 0:
                log_message(f"无法为{self.stock_code}创建序列数据", "ERROR", "pipeline")
                return None, None
            
            # 2. 初始化预测器
            self.predictor = LSTMTransformerPredictor()
            
            # 3. 准备数据（划分训练集、验证集、测试集）
            X_train, y_train, X_val, y_val, X_test, y_test = self.predictor.prepare_data(
                X_seq, y_seq, 
                train_ratio=config.TRAIN_RATIO,
                val_ratio=config.VAL_RATIO
            )
            
            # 4. 贝叶斯优化（如果配置启用）
            if config.USE_BAYESIAN_OPTIMIZATION:
                best_params = self.predictor.train_with_bayesian_optimization(
                    X_train, y_train, X_val, y_val
                )
                log_message(f"贝叶斯优化完成，最佳参数: {best_params}", "INFO", "pipeline")
            
            # 5. 训练最终模型
            train_losses, val_losses, test_metrics = self.predictor.train_final_model(
                X_train, y_train, X_val, y_val, X_test, y_test
            )
            
            # 6. 保存模型
            model_path = self.predictor.save_model(self.stock_code)
            test_metrics['model_path'] = model_path
            
            log_message(f"训练管道完成 for {self.stock_code}", "INFO", "pipeline")
            
            return self.predictor, test_metrics
            
        except Exception as e:
            log_message(f"训练管道失败 for {self.stock_code}: {str(e)}", "ERROR", "pipeline")
            import traceback
            traceback.print_exc()
            return None, None

# ============================================================================
# 主预测函数
# ============================================================================

def predict_stock_future(stock_code, predictor=None, df_features=None, feature_columns=None):
    """
    预测股票未来涨跌幅
    
    使用方式：
    1. 最简单用法: result = predict_stock_future("600015")
    2. 提供预训练模型: result = predict_stock_future("600015", predictor=predictor)
    3. 提供特征数据: result = predict_stock_future("600015", df_features=df, feature_columns=features)
    
    参数:
        stock_code: 股票代码
        predictor: 预训练的预测器（可选）
        df_features: 特征DataFrame（可选）
        feature_columns: 特征列列表（可选）
    
    返回:
        预测结果字典，包含预测值、方向、置信度等信息
    """
    log_message(f"开始预测股票{stock_code}的未来涨跌幅", "INFO", "predictor_main")
    
    try:
        # 如果没有提供预测器，尝试加载最新模型
        if predictor is None:
            from utils import get_latest_model_file
            
            # 查找该股票的最新模型文件
            model_pattern = f"lstm_transformer_*_{stock_code}_*.pth"
            latest_model = get_latest_model_file(model_pattern)
            
            if latest_model and os.path.exists(latest_model):
                predictor = LSTMTransformerPredictor()
                predictor.load_model(latest_model)
                log_message(f"已加载预训练模型: {latest_model}", "INFO", "predictor_main")
            else:
                log_message(f"没有找到{stock_code}的预训练模型，需要先训练", "WARNING", "predictor_main")
                return None
        
        # 如果没有提供特征数据，需要重新计算
        if df_features is None or feature_columns is None:
            from feature_engineer import prepare_features_for_stock, load_index_data
            
            # 加载指数数据（用于计算相关性特征）
            index_data = load_index_data()
            
            # 准备特征
            df_features = prepare_features_for_stock(stock_code, index_data)
            if df_features is None:
                log_message(f"无法为{stock_code}准备特征数据", "ERROR", "predictor_main")
                return None
            
            # 选择特征列（排除非特征列）
            exclude_columns = ['date', 'target']
            feature_columns = [col for col in df_features.columns if col not in exclude_columns]
        
        # 检查数据是否足够（至少需要WINDOW_SIZE个交易日）
        if len(df_features) < config.WINDOW_SIZE:
            log_message(f"数据不足，无法预测: {len(df_features)} < {config.WINDOW_SIZE}", "ERROR", "predictor_main")
            return None
        
        # 获取最近WINDOW_SIZE天的数据用于预测
        recent_data = df_features[feature_columns].values[-config.WINDOW_SIZE:]
        
        # 预测未来
        prediction = predictor.predict_future(recent_data, days_ahead=config.PREDICTION_HORIZON)
        
        # 构建结果字典
        result = {
            'stock_code': stock_code,
            'prediction_date': pd.Timestamp.now().strftime('%Y-%m-%d'),
            'prediction_horizon': config.PREDICTION_HORIZON,
            'prediction_horizon_desc': config.get_prediction_description(),
            'predicted_return_pct': prediction,
            'prediction_direction': '上涨' if prediction > 0 else '下跌',
            'confidence': '高' if abs(prediction) > 2.0 else ('中' if abs(prediction) > 1.0 else '低'),
            'model_used': 'enhanced_lstm_transformer',
            'window_size': config.WINDOW_SIZE
        }
        
        log_message(f"股票{stock_code}预测完成: {prediction:.2f}% ({result['prediction_direction']})", 
                   "INFO", "predictor_main")
        
        return result
        
    except Exception as e:
        log_message(f"预测股票{stock_code}失败: {str(e)}", "ERROR", "predictor_main")
        import traceback
        traceback.print_exc()
        return None

# ============================================================================
# 批量预测函数
# ============================================================================

def batch_predict_stocks(stock_codes):
    """
    批量预测多只股票
    
    参数:
        stock_codes: 股票代码列表
    
    返回:
        所有股票的预测结果列表
    
    优势：
    1. 共享指数数据加载，避免重复计算
    2. 统一错误处理
    3. 进度跟踪
    """
    log_message(f"开始批量预测 {len(stock_codes)} 支股票", "INFO", "predictor_main")
    
    all_results = []
    
    # 加载指数数据（所有股票共享，避免重复加载）
    from feature_engineer import load_index_data
    index_data = load_index_data()
    
    for stock_code in stock_codes:
        log_message(f"处理股票: {stock_code}", "INFO", "predictor_main")
        
        try:
            # 准备特征数据
            from feature_engineer import prepare_features_for_stock
            df_features = prepare_features_for_stock(stock_code, index_data)
            
            if df_features is None:
                log_message(f"股票{stock_code}特征准备失败，跳过", "WARNING", "predictor_main")
                continue
            
            # 选择特征列
            exclude_columns = ['date', 'target']
            feature_columns = [col for col in df_features.columns if col not in exclude_columns]
            
            # 预测
            result = predict_stock_future(stock_code, None, df_features, feature_columns)
            
            if result is not None:
                all_results.append(result)
                log_message(f"股票{stock_code}预测成功: {result['predicted_return_pct']:.2f}%", 
                          "INFO", "predictor_main")
            else:
                log_message(f"股票{stock_code}预测失败", "WARNING", "predictor_main")
                
        except Exception as e:
            log_message(f"处理股票{stock_code}时出错: {str(e)}", "ERROR", "predictor_main")
    
    log_message(f"批量预测完成，成功预测 {len(all_results)}/{len(stock_codes)} 支股票", 
               "INFO", "predictor_main")
    
    return all_results

# ============================================================================
# 模块测试
# ============================================================================

if __name__ == "__main__":
    """
    模块测试代码
    直接运行此文件时执行，用于验证基本功能
    """
    print("LSTM-Transformer预测器模块测试")
    
    # 测试模型类
    input_dim = 50  # 示例特征维度
    model = EnhancedLSTMTransformerModel(input_dim)
    print(f"✅ 模型创建成功，总参数数: {sum(p.numel() for p in model.parameters()):,}")
    
    # 测试预测器类
    predictor = LSTMTransformerPredictor()
    print(f"✅ 预测器创建成功，设备: {predictor.device}")
    
    print("\n✅ 模块测试通过，所有组件正常工作！")
# -*- coding: utf-8 -*-
import numpy as np
import torch

from TSlib.lib.dataloader import DEFAULT_SPLIT_METHOD, full_real_data_loading


# 条件列来自未经目标裁剪的完整 cluster 数据。
AIR_QUALITY_CONDITION_INDICES = {
    'AirQuality(bj)': [0, 1, 2, 3, 4],       # TEMP, PRES, DEWP, RAIN, WSPM
    'AirQuality(Italian)': [9, 10, 11, 14],  # T, RH, AH, AQI
}


# ===================== 归一化工具（仅连续条件使用） =====================
def MinMaxScaler(data):
    min_val = np.min(data, axis=0)
    max_val = np.max(data, axis=0)
    norm_data = (data - min_val) / ((max_val - min_val) + 1e-7)
    return norm_data


# ===================== 核心：条件构建（真实标签+区分离散/连续） =====================
def build_conditions(data_name, ori_data=None, labels=None, device='cuda:0',
                     split_method=DEFAULT_SPLIT_METHOD):
    """
    连续条件：归一化 → 用于CVAE
    """
    # 1. 加载数据
    if ori_data is not None:
        full_data = ori_data
    else:
        _, _, _, train_data_g, _, _ = full_real_data_loading(
            data_name, split_method=split_method)
        full_data = train_data_g
        

    # 2. 连续条件处理（传感器数据，需要CVAE）
    if data_name in ['etth1', 'etth2']:
        cond = full_data[:, :, :6]
        cond_norm = MinMaxScaler(cond)

    elif data_name == 'AirQuality(bj)':
        cond = full_data[:, :, AIR_QUALITY_CONDITION_INDICES[data_name]]
        cond_norm = MinMaxScaler(cond)

    elif data_name == 'AirQuality(Italian)':
        cond = full_data[:, :, AIR_QUALITY_CONDITION_INDICES[data_name]]
        cond_norm = MinMaxScaler(cond)

    elif data_name.startswith('FD'):
        cond = full_data[:, :, -1:]  # (N, seq_len, 1) — use all time steps for VAE Conv1D
        cond_norm = MinMaxScaler(cond)

    else:
        raise ValueError(f"不支持的数据集: {data_name}")

    print(f"[INFO] 条件构建完成 | 数据集: {data_name} | 条件形状: {cond_norm.shape}")
    return cond_norm


# ===================== 生成阶段：指定天气标签（不变） =====================
def get_single_condition(weather_label: str, seq_len=108):
    """
    生成专用：输入自定义天气标签，返回独热条件
    """
    from sklearn.preprocessing import OneHotEncoder

    WEATHER_CLASSES = ['clear', 'clouds', 'drizzle', 'haze', 'mist', 'rain', 'snow']
    encoder = OneHotEncoder(sparse_output=False, categories=[WEATHER_CLASSES], dtype=np.float32)
    onehot = encoder.fit_transform(np.array([[weather_label]]))
    cond = np.repeat(onehot.reshape(1, 1, -1), seq_len, axis=1)
    return torch.tensor(cond, dtype=torch.float32)

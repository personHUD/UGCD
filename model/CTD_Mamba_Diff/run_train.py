# -*- coding: utf-8 -*-
"""
CTD_Mamba_Diff 训练脚本
仅负责：配置加载 → 数据加载 → 条件构建 → 模型初始化 → 训练
"""
from __future__ import absolute_import, division, print_function
import warnings

warnings.filterwarnings("ignore")

import os
import sys

_RUN_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(os.path.dirname(_RUN_DIR))
if _PROJECT_DIR not in sys.path:
    sys.path.insert(0, _PROJECT_DIR)
# Direct script execution puts this directory on sys.path automatically.
# Remove it so its bundled mamba_ssm cannot shadow the installed CUDA backend.
sys.path[:] = [p for p in sys.path
               if os.path.normcase(os.path.abspath(p)) != os.path.normcase(_RUN_DIR)]

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from model.CTD_Mamba_Diff.lib.config_loader import ConfigLoader
from model.CTD_Mamba_Diff.lib.condition import build_conditions
import torch
import numpy as np
import random

from TSlib.lib.dataloader import real_data_loading, full_real_data_loading
from model.CTD_Mamba_Diff.modules.model import CTD_Mamba_Diff


# ===================== 全局随机种子 =====================
def set_seed(seed=3407):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


def train():
    # -------------------- 配置数据集 --------------------
    import sys
    data_name = sys.argv[1] if len(sys.argv) > 1 else 'FD001'
    _BASE = os.path.dirname(os.path.abspath(__file__))
    config_map = {
        'etth1': 'etth1.conf',
        'etth2': 'etth2.conf',
        'AirQuality(bj)': 'AirQuality(bj).conf',
        'AirQuality(Italian)': 'AirQuality(Italian).conf',
    }
    if data_name in config_map:
        opt = ConfigLoader(os.path.join(_BASE, 'config', config_map[data_name]))
    elif data_name in ["FD001", "FD002", "FD003", "FD004"]:
        opt = ConfigLoader(os.path.join(_BASE, 'config', 'C-MAPSS.conf'))
    else:
        opt = ConfigLoader(os.path.join(_BASE, 'config', 'etth1.conf'))

    feature_mode = getattr(opt, 'feature_mode')
    set_seed(getattr(opt, 'seed', 3407))

    # -------------------- 数据加载 --------------------
    print(f"[DATASET] 使用的数据集:{opt.data_name}")
    print("\n[DEBUG DATA] 开始加载数据")
    train_data, val_data, test_data, train_data_g = real_data_loading(data_name, feature_mode)
    ori_data = train_data_g

    # -------------------- 构建条件 --------------------
    _, _, _, train_data_g_full, _, _ = full_real_data_loading(data_name)
    conditions = build_conditions(data_name, ori_data=train_data_g_full)

    condition_tensor = torch.tensor(conditions, dtype=torch.float32)
    if condition_tensor.shape[0] != ori_data.shape[0]:
        print(f"[INFO] 条件裁剪: {condition_tensor.shape[0]} → {ori_data.shape[0]}")
        replace = condition_tensor.shape[0] < ori_data.shape[0]
        idx = np.random.choice(condition_tensor.shape[0], ori_data.shape[0], replace=replace)
        condition_tensor = condition_tensor[idx]

    print(f"[INFO] 训练数据形状: {ori_data.shape}")
    print(f"[INFO] 条件数据形状: {condition_tensor.shape}")

    # -------------------- 初始化模型 --------------------
    model = CTD_Mamba_Diff(opt, ori_data)

    # 输出路径固定在本模型目录下，避免随启动时的工作目录变化。
    # 同时按命令行传入的数据集命名，防止共用 C-MAPSS.conf 时
    # FD002/FD003/FD004 仍被写入 FD001 目录。
    outf = os.path.join(_RUN_DIR, 'output', data_name)
    checkpoint_dir = os.path.join(outf, 'checkpoint')
    generated_data_dir = outf

    # CTD_Mamba_Diff.train_diff() 从 opt 读取保存目录。
    opt.checkpoint_dir = checkpoint_dir
    opt.generated_data_dir = generated_data_dir

    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(generated_data_dir, exist_ok=True)

    # -------------------- 训练 --------------------
    print("\n[INFO] 开始训练 CTD_Mamba_Diff 模型...")
    model.train_diff(conditions=condition_tensor)
    print("\n[INFO] 训练完成！模型检查点已保存至:", checkpoint_dir)


if __name__ == "__main__":
    train()

# -*- coding: utf-8 -*-
"""
DDIM采样生成脚本

用法：
    python model/CTD_Mamba_Diff/generation_ddim.py <dataset_name>
    python model/CTD_Mamba_Diff/generation_ddim.py FD001
    python model/CTD_Mamba_Diff/generation_ddim.py etth1 --ddim_steps 100 --eta 0.0
"""
from __future__ import absolute_import, division, print_function
import warnings

warnings.filterwarnings("ignore")

import argparse
import os
import sys

_RUN_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(os.path.dirname(_RUN_DIR))
if _PROJECT_DIR not in sys.path:
    sys.path.insert(0, _PROJECT_DIR)
if _RUN_DIR not in sys.path:
    sys.path.insert(0, _RUN_DIR)

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from lib.config_loader import ConfigLoader
from lib.condition import build_conditions
import torch
import numpy as np
import random

from TSlib.lib.dataloader import real_data_loading, full_real_data_loading
from modules.model import CTD_Mamba_Diff


# ===================== 全局随机种子 =====================
def set_seed(seed=3407):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


# ===================== 纯 DDIM 采样核心 =====================
@torch.no_grad()
def ddim_sample(model, num_samples, conditions, ddim_steps=200, eta=0.0):
    """
    纯 DDIM 采样
    参数：
        model:         CTD_Mamba_Diff 模型实例
        num_samples:   生成样本数
        conditions:    条件张量 [N, L, cond_dim] 或 None
        ddim_steps:    DDIM 加速步数（None 则使用全部 T 步）
        eta:           0.0 = 确定性 DDIM, 1.0 = DDPM 等价

    返回：
        synthetic_data: [num_samples, seq_len, data_dim] CPU tensor
    """
    model.eval()
    device = model.device
    T = model.T  # 总扩散步数
    B, L, F = num_samples, model.seq_len, model.data_dim

    # ========== 1. 构造 DDIM 时间步子序列 ==========
    total_steps = ddim_steps if ddim_steps is not None else T
    if total_steps > T:
        total_steps = T
    skip = T // total_steps
    ddim_ts = torch.arange(0, T, skip, dtype=torch.long, device=device)
    if len(ddim_ts) < total_steps:
        ddim_ts = torch.cat([ddim_ts, torch.tensor([T - 1], device=device)])
    ddim_ts = ddim_ts[:total_steps]
    ddim_ts = ddim_ts.flip(0)  # 从 T-1 → 0 排列（高噪声 → 低噪声）

    # ========== 2. 初始化纯噪声 ==========
    xt = torch.randn(B, L, F, device=device)

    # ========== 3. 处理条件 ==========
    if conditions is not None:
        conditions = conditions.to(device)
        if conditions.shape[0] < B:
            repeat_times = (B // conditions.shape[0]) + 1
            conditions = conditions.repeat(repeat_times, 1, 1)[:B]
        elif conditions.shape[0] > B:
            conditions = conditions[:B]

    # ========== 4. DDIM 逆扩散循环 ==========
    for idx, t in enumerate(ddim_ts):
        t_tensor = torch.full((B,), t, device=device, dtype=torch.long)

        # 4a. 模型预测噪声（ε 或 v）
        model_output = model(xt, conditions, t_tensor,
                             use_condition=(conditions is not None))

        # 4b. 当前步系数
        alpha_bar_t = model.alphas_cumprod[t_tensor].view(-1, 1, 1)
        sqrt_alpha_bar_t = torch.sqrt(alpha_bar_t)
        sqrt_one_minus_alpha_bar_t = torch.sqrt(1.0 - alpha_bar_t)

        # 4c. 从模型输出推导 x0_pred 和 eps_theta
        if model.prediction_type == 'v':
            # v-prediction: v = √ᾱ * ε - √(1-ᾱ) * x₀
            x0_pred = sqrt_alpha_bar_t * xt - sqrt_one_minus_alpha_bar_t * model_output
            eps_theta = sqrt_one_minus_alpha_bar_t * xt + sqrt_alpha_bar_t * model_output
        else:
            # ε-prediction（默认）
            eps_theta = model_output
            x0_pred = (xt - sqrt_one_minus_alpha_bar_t * eps_theta) / sqrt_alpha_bar_t

        # 4d. DDIM 更新到下一步
        if idx < len(ddim_ts) - 1:
            t_prev = ddim_ts[idx + 1]
            alpha_bar_prev = model.alphas_cumprod[t_prev].view(-1, 1, 1)

            # DDIM 确定性更新: x_{t-1} = √ᾱ_{t-1} · x̂₀ + √(1-ᾱ_{t-1}) · ε_θ
            xt = (torch.sqrt(alpha_bar_prev) * x0_pred +
                  torch.sqrt(1.0 - alpha_bar_prev) * eps_theta)

            # 随机性注入（eta > 0 时退化为 DDPM）
            if eta > 0:
                sigma = (eta *
                         torch.sqrt((1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)) *
                         torch.sqrt(1.0 - alpha_bar_t / alpha_bar_prev))
                xt = xt + sigma.view(-1, 1, 1) * torch.randn_like(xt)
        else:
            # 最后一步：直接输出 x₀
            xt = x0_pred

    # ========== 5. 反标准化 & 截断 ==========
    xt = xt * model.std_true + model.mu_true
    xt = torch.clamp(xt, model.real_min, model.real_max)

    return xt.cpu()


# ===================== 生成主流程 =====================
def generate_and_save():
    # ---- 解析命令行参数 ----
    parser = argparse.ArgumentParser(description="Pure DDIM sampling for CTD_Mamba_Diff")
    parser.add_argument('data_name', type=str, nargs='?', default='FD001',
                        help='数据集名称: etth1, etth2, AirQuality(bj), AirQuality(Italian), FD001-004')
    parser.add_argument('--ddim_steps', type=int, default=200,
                        help='DDIM 采样步数（默认 200，越小越快但质量可能下降）')
    parser.add_argument('--eta', type=float, default=0.0,
                        help='DDIM 随机性 (0=确定性, 1=等价DDPM)')
    parser.add_argument('--seed', type=int, default=3407,
                        help='随机种子')
    parser.add_argument('--generate_times', type=int, default=None,
                        help='重复生成批次数（覆盖配置文件）')
    args = parser.parse_args()

    data_name = args.data_name
    set_seed(args.seed)

    # ---- 加载配置 ----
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
    generate_times = args.generate_times if args.generate_times is not None else getattr(opt, 'generate_times')

    print(f"[CONFIG] 数据集: {data_name}")
    print(f"[CONFIG] DDIM 步数: {args.ddim_steps}, eta: {args.eta}")
    print(f"[CONFIG] 生成批次: {generate_times}")

    # ---- 加载数据 ----
    print("\n[INFO] 加载数据...")
    train_data, val_data, test_data, train_data_g = real_data_loading(data_name, feature_mode)
    ori_data = train_data_g
    print(f"[INFO] 训练数据形状: {ori_data.shape}")

    # ---- 构建条件 ----
    _, _, _, train_data_g_full, _, _ = full_real_data_loading(data_name)
    conditions = build_conditions(data_name, ori_data=train_data_g_full)

    condition_tensor = torch.tensor(conditions, dtype=torch.float32)
    if condition_tensor.shape[0] != ori_data.shape[0]:
        print(f"[INFO] 条件裁剪: {condition_tensor.shape[0]} → {ori_data.shape[0]}")
        replace = condition_tensor.shape[0] < ori_data.shape[0]
        idx = np.random.choice(condition_tensor.shape[0], ori_data.shape[0], replace=replace)
        condition_tensor = condition_tensor[idx]
    print(f"[INFO] 条件数据形状: {condition_tensor.shape}")

    # ---- 初始化模型 ----
    model = CTD_Mamba_Diff(opt, ori_data)

    checkpoint_dir = getattr(opt, 'checkpoint_dir', './output/checkpoint')
    generated_data_dir = getattr(opt, 'generated_data_dir', './output/generated')
    os.makedirs(generated_data_dir, exist_ok=True)

    # ---- 加载检查点 ----
    ckpt_path = os.path.join(checkpoint_dir, "CTD_Mamba_best.pth")
    if os.path.exists(ckpt_path):
        print(f"\n[INFO] 加载检查点: {ckpt_path}")
        state_dict = torch.load(ckpt_path, map_location='cpu')
        if 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']
        model.load_state_dict(state_dict, strict=False)
        print("[INFO] 检查点加载成功")
    else:
        print(f"\n[WARNING] 未找到检查点 {ckpt_path}，将使用未训练模型")

    # ---- DDIM 生成 ----
    print(f"\n[INFO] 开始 DDIM 采样 (steps={args.ddim_steps}, eta={args.eta})...")
    original_condition = condition_tensor.to(model.device)
    synthetic_list = []

    for i in range(generate_times):
        print(f"  批次 {i + 1}/{generate_times}...")
        batch_data = ddim_sample(
            model,
            num_samples=ori_data.shape[0],
            conditions=original_condition,
            ddim_steps=args.ddim_steps,
            eta=args.eta,
        )
        synthetic_list.append(batch_data)

    synthetic_data = torch.cat(synthetic_list, axis=0)
    synthetic_data_np = synthetic_data.numpy()

    print(f"[INFO] 生成数据形状: {synthetic_data_np.shape}")
    print(f"[INFO] 生成数据范围: [{synthetic_data_np.min():.6f}, {synthetic_data_np.max():.6f}]")
    print(f"[INFO] 原始数据范围: [{ori_data.min():.6f}, {ori_data.max():.6f}]")

    # ---- 保存 ----
    save_path = os.path.join(generated_data_dir, f"{data_name}_ddim.npy")
    np.save(save_path, synthetic_data_np)
    print(f"\n[DONE] 数据已保存至: {save_path}")

    # ---- 快速质量摘要 ----
    real_flat = ori_data.reshape(-1)
    fake_flat = synthetic_data_np.reshape(-1)
    print(f"\n{'=' * 50}")
    print(f"[SUMMARY] 基础统计对比")
    print(f"{'=' * 50}")
    print(f"  真实数据: mean={real_flat.mean():.6f}, std={real_flat.std():.6f}")
    print(f"  生成数据: mean={fake_flat.mean():.6f}, std={fake_flat.std():.6f}")
    print(f"  NaN 数量: {np.isnan(synthetic_data_np).sum()}")
    print(f"  Inf 数量: {np.isinf(synthetic_data_np).sum()}")


if __name__ == "__main__":
    generate_and_save()

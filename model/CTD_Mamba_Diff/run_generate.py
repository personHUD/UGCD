# -*- coding: utf-8 -*-
"""
CTD_Mamba_Diff 生成+评估脚本
仅负责：配置加载 → 数据加载 → 条件构建 → 模型初始化 → 加载检查点 → 生成数据 → 质量评估 → 可视化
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
from scipy.stats import wasserstein_distance, pearsonr, skew, kurtosis

import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.figsize'] = (14, 10)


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


def generate_and_eval():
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

    print(f"[INFO] 训练数据形状: {ori_data.shape}")

    # -------------------- 构建条件 --------------------
    _, _, _, train_data_g_full, _, _ = full_real_data_loading(data_name)
    conditions = build_conditions(data_name, ori_data=train_data_g_full)

    condition_tensor = torch.tensor(conditions, dtype=torch.float32)
    if condition_tensor.shape[0] != ori_data.shape[0]:
        print(f"[INFO] 条件裁剪: {condition_tensor.shape[0]} → {ori_data.shape[0]}")
        replace = condition_tensor.shape[0] < ori_data.shape[0]
        idx = np.random.choice(condition_tensor.shape[0], ori_data.shape[0], replace=replace)
        condition_tensor = condition_tensor[idx]
    print(f"[INFO] 条件数据形状: {condition_tensor.shape}")

    # -------------------- 初始化模型 --------------------
    model = CTD_Mamba_Diff(opt, ori_data)

    outf = getattr(opt, 'outf', './output')
    checkpoint_dir = getattr(opt, 'checkpoint_dir', os.path.join(outf, 'checkpoint'))
    generated_data_dir = getattr(opt, 'generated_data_dir', os.path.join(outf, 'generated'))
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(generated_data_dir, exist_ok=True)

    # -------------------- 加载训练好的检查点 --------------------
    ckpt_path = os.path.join(checkpoint_dir, "CTD_Mamba_best.pth")
    if os.path.exists(ckpt_path):
        print(f"\n[INFO] 加载模型检查点: {ckpt_path}")
        state_dict = torch.load(ckpt_path, map_location='cpu')
        # 兼容处理：检查点可能只包含 state_dict 或包含额外信息
        if 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']
        model.load_state_dict(state_dict, strict=False)
        print("[INFO] 检查点加载成功")
    else:
        print(f"\n[WARNING] 未找到检查点 {ckpt_path}，将使用未训练的模型进行生成")

    # -------------------- 生成数据 --------------------
    print("\n[INFO] 开始生成合成数据...")
    generate_times = getattr(opt, 'generate_times')
    original_condition = condition_tensor.to(model.device)
    synthetic_list = []

    for i in range(generate_times):
        print(f"[INFO] 生成第 {i + 1}/{generate_times} 批数据...")
        batch_data = model.generation_ddim(
            num_samples=ori_data.shape[0], conditions=original_condition,
            eta=0.0,
            kl_correction=True, kl_last_steps=200, kl_scale=0.3,
        )
        synthetic_list.append(batch_data)

    synthetic_data = torch.cat(synthetic_list, axis=0)
    synthetic_data_np = synthetic_data.cpu().detach().numpy()

    print(f"[INFO] 生成数据范围: [{synthetic_data_np.min():.6f}, {synthetic_data_np.max():.6f}]")
    print(f"[INFO] 原始数据范围: [{ori_data.min():.6f}, {ori_data.max():.6f}]")

    save_path = os.path.join(generated_data_dir, f"{data_name}.npy")
    np.save(save_path, synthetic_data_np)
    print(f"\n[INFO] 合成数据保存至: {save_path}")
    print(f"[INFO] 合成数据形状: {synthetic_data_np.shape}")
    print("[INFO] 全流程执行完成！")

    # ====================== 质量检查 ======================
    n_lags = [1, 2, 4, 8, 16]

    def dtw_distance(x, y):
        n, m = len(x), len(y)
        dtw = np.zeros((n + 1, m + 1))
        dtw[:, 0] = np.inf
        dtw[0, :] = np.inf
        dtw[0, 0] = 0
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                cost = abs(x[i - 1] - y[j - 1])
                dtw[i, j] = cost + min(dtw[i - 1, j], dtw[i, j - 1], dtw[i - 1, j - 1])
        return dtw[n, m]

    def multi_lag_acf(seq, lags):
        vals = []
        for lag in lags:
            if lag >= len(seq):
                continue
            r = pearsonr(seq[lag:], seq[:-lag])[0] or 0
            vals.append(r)
        return np.mean(vals)

    n_sample = min(100, ori_data.shape[0])
    indices = np.random.choice(ori_data.shape[0], n_sample, replace=False)

    ac_diffs = []
    dtws = []
    for idx in indices:
        real_seq = ori_data[idx, :, 0]
        fake_seq = synthetic_data_np[idx, :, 0]
        r_ac = multi_lag_acf(real_seq, n_lags)
        f_ac = multi_lag_acf(fake_seq, n_lags)
        ac_diffs.append(abs(r_ac - f_ac))
        dtws.append(dtw_distance(real_seq, fake_seq))

    print("\n" + "=" * 60)
    print("[REPORT] 生成数据质量全面检测报告")
    print("=" * 60)

    print("\n【1. 基础信息检查】")
    print(f"真实数据 shape: {ori_data.shape}")
    print(f"生成数据 shape: {synthetic_data_np.shape}")

    real_flat = ori_data.reshape(-1)
    fake_flat = synthetic_data_np.reshape(-1)
    w_dist = wasserstein_distance(real_flat, fake_flat)
    print(f"Wasserstein距离: {w_dist:.4f}（越小越好）")

    ac_diff = float(np.mean(ac_diffs))
    dtw_dist = float(np.mean(dtws))
    print(f"多lag自相关差异（{n_sample}条平均）: {ac_diff:.4f}（<0.1 优秀）")
    print(f"DTW距离（{n_sample}条平均）: {dtw_dist:.4f}（越小越好）")

    print(f"\n【2. 分布统计量对比】")
    def describe_dist(data, name):
        flat = data.reshape(-1)
        print(f"  {name}: mean={flat.mean():.6f}, std={flat.std():.6f}, "
              f"skew={skew(flat):.4f}, kurt={kurtosis(flat):.4f}")

    describe_dist(ori_data, "真实数据")
    describe_dist(synthetic_data_np, "生成数据")

    print(f"\n【3. 时序特征对比】")
    print(f"  Wasserstein距离: {w_dist:.6f}")
    print(f"  多lag自相关差异（{n_sample}条平均）: {ac_diff:.6f}")
    print(f"  DTW距离（{n_sample}条平均）: {dtw_dist:.6f}")

    # ====================== 评分 ======================
    print("\n【5. 质量评分（时序专用）】")
    score = 0
    if w_dist < 0.05:
        score += 1
    if abs(ori_data.mean() - synthetic_data_np.mean()) < 0.02:
        score += 1
    if ac_diff < 0.1:
        score += 1
    if dtw_dist < 5.0:
        score += 1

    if score == 4:
        res = "[PERFECT] 完美质量，可直接用于下游预测"
    elif score >= 3:
        res = "[GOOD] 优秀质量，满足科研/工程要求"
    elif score >= 2:
        res = "[OK] 合格质量，微调生成噪声即可提升"
    else:
        res = "[POOR] 质量较差"
    print(f"综合评分: {score}/4 | {res}")

    # ====================== 时序可视化对比 ======================
    print("\n【6. 时序可视化对比】")

    plt.subplot(2, 2, 1)
    plt.plot(ori_data[0, :, 0], linewidth=2, label='真实数据', color='#2E86AB')
    plt.title('真实时序曲线（第1条）', fontsize=12)
    plt.grid(alpha=0.3)
    plt.legend()

    plt.subplot(2, 2, 2)
    plt.plot(synthetic_data_np[0, :, 0], linewidth=2, label='生成数据', color='#E74C3C')
    plt.title('生成时序曲线（第1条）', fontsize=12)
    plt.grid(alpha=0.3)
    plt.legend()

    max_lag = min(20, ori_data.shape[1] // 2)
    lags = range(1, max_lag + 1)
    real_acf_vals = [multi_lag_acf(ori_data[0, :, 0], [l]) for l in lags]
    fake_acf_vals = [multi_lag_acf(synthetic_data_np[0, :, 0], [l]) for l in lags]
    plt.subplot(2, 2, 3)
    plt.plot(lags, real_acf_vals, 'o-', linewidth=2, label='真实 ACF', color='#2E86AB')
    plt.plot(lags, fake_acf_vals, 's--', linewidth=2, label='生成 ACF', color='#E74C3C')
    plt.title('自相关函数对比', fontsize=12)
    plt.xlabel('Lag')
    plt.ylabel('Autocorrelation')
    plt.grid(alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(generated_data_dir, f"{data_name}_quality.png"), dpi=150, bbox_inches='tight')
    print(f"[SAVED] 质量对比图保存至: {os.path.join(generated_data_dir, f'{data_name}_quality.png')}")

    plt.show()


if __name__ == "__main__":
    generate_and_eval()

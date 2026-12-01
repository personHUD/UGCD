# -*- coding: utf-8 -*-
"""
ETTh2 数据处理：基于 KNN 密度的稀有样本识别与数据划分
1. 滑动窗口生成时间序列 + StandardScaler 标准化（与 processing_ETTh2.py 一致）
2. 对 6 维条件特征计算 KNN 密度（k=20，归一化欧氏距离）
3. 密度升序排序，取前 5% 为稀有样本
4. 非稀有样本按 8:1:1 划分 train/val/test，稀有样本单独保存
   输出 4 个 npy → ./dataProcess2/ett2/
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
import os
import warnings

warnings.filterwarnings('ignore')

np.random.seed(2026)

# ============================================================
# 全局参数（与原 processing_ETTh2.py 完全一致）
# ============================================================
SEQ_LEN = 96          # 输入序列长度
PRED_LEN = 12         # 输出序列长度
WINDOW_SIZE = SEQ_LEN + PRED_LEN  # 108
STRIDE = 24           # 滑动步长

COND_FEATURES = ['HUFL', 'HULL', 'MUFL', 'MULL', 'LUFL', 'LULL']  # 6 个条件特征
TARGET_FEATURES = ['OT']                                           # 1 个目标特征
ALL_FEATURES = COND_FEATURES + TARGET_FEATURES                     # 共 7 列

DATA_PATH = 'dataProcess/ETT/data/ETTh2.csv'
OUTPUT_DIR = './dataProcess2/ett2'

# KNN 密度参数
K = 20              # 近邻数
RARE_RATIO = 0.05   # 稀有样本比例（密度最低的 5%）
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 1. 数据加载与滑动窗口（与原代码一致）
# ============================================================
def load_and_preprocess(data_path, seq_len, pred_len, window_size, stride):
    """加载 CSV → 分离条件/目标 → 滑动窗口 → [N, 108, 7]"""
    df = pd.read_csv(data_path)

    cond_data = df[COND_FEATURES].values       # [17420, 6]
    target_data = df[TARGET_FEATURES].values    # [17420, 1]
    original_data = np.hstack([cond_data, target_data])  # [17420, 7]

    sequences = []
    indices = []
    n_samples = len(original_data)
    i = 0
    while i + window_size <= n_samples:
        sequences.append(original_data[i:i + window_size])
        indices.append(i)
        i += stride

    sequences = np.array(sequences, dtype=np.float64)  # [N, 108, 7]
    indices = np.array(indices)

    print(f"[1] 原始数据形状: {original_data.shape}")
    print(f"    生成序列数量: {len(sequences)}")
    print(f"    每个序列形状: {sequences[0].shape}")
    print(f"    总序列形状:   {sequences.shape}")
    return sequences, indices


def standardize_sequences(sequences):
    """
    StandardScaler：条件特征 & 目标特征分别 fit_transform
    完全复现 processing_ETTh2.py 的标准化逻辑
    """
    n_samples, window_size, n_features = sequences.shape
    n_cond = len(COND_FEATURES)
    n_target = len(TARGET_FEATURES)

    cond_seq = sequences[:, :, :n_cond]        # [N, 108, 6]
    target_seq = sequences[:, :, n_cond:]       # [N, 108, 1]

    # 条件特征标准化
    cond_scaler = StandardScaler()
    cond_flat = cond_seq.reshape(-1, n_cond)
    cond_scaled = cond_scaler.fit_transform(cond_flat)
    cond_scaled = cond_scaled.reshape(n_samples, window_size, n_cond)

    # 目标特征标准化
    target_scaler = StandardScaler()
    target_flat = target_seq.reshape(-1, n_target)
    target_scaled = target_scaler.fit_transform(target_flat)
    target_scaled = target_scaled.reshape(n_samples, window_size, n_target)

    scaled = np.concatenate([cond_scaled, target_scaled], axis=2)

    print(f"[2] 标准化完成")
    print(f"    条件特征均值: {cond_scaler.mean_}")
    print(f"    条件特征标准差: {cond_scaler.scale_}")
    print(f"    目标特征均值: {target_scaler.mean_[0]:.4f}")
    print(f"    目标特征标准差: {target_scaler.scale_[0]:.4f}")
    return scaled, cond_scaler, target_scaler


# ============================================================
# 2. KNN 密度计算（多维归一化欧氏距离）
# ============================================================
def compute_knn_density(cond_data_3d, k=K):
    """
    对标准化后的条件特征 [N, 108, 6] 计算 KNN 密度。

    方法：
      1. 展平为 [N, 648]
      2. 计算 pairwise 欧氏距离（数据已标准化，等价于归一化欧氏距离）
      3. 对每个样本取 k 个最近邻的平均距离
      4. density = 1 / mean_knn_distance（距离越小 → 密度越大）

    Returns:
        density:  [N]  每个样本的密度值
        mean_dist:[N]  每个样本的 k 近邻平均距离
    """
    n = cond_data_3d.shape[0]
    flat = cond_data_3d.reshape(n, -1)  # [N, 648]

    print(f"\n[3] KNN 密度计算 (k={k})")
    print(f"    展平后特征维度: {flat.shape}")

    # 使用 sklearn 高效计算 k+1 近邻（+1 因为包含自身）
    nbrs = NearestNeighbors(n_neighbors=k + 1, metric='euclidean', algorithm='auto')
    nbrs.fit(flat)
    distances, _ = nbrs.kneighbors(flat)

    # distances[:, 0] 是自身距离 (≈0)，取 [:, 1:] 是 k 个真实近邻
    knn_distances = distances[:, 1:]          # [N, k]
    mean_dist = knn_distances.mean(axis=1)    # [N]

    # 密度 = 1 / 平均距离（加微小值防止除零）
    density = 1.0 / (mean_dist + 1e-12)

    print(f"    k={k} 平均距离: mean={mean_dist.mean():.4f}, std={mean_dist.std():.4f}")
    print(f"    密度范围:       [{density.min():.4f}, {density.max():.4f}]")
    return density, mean_dist


# ============================================================
# 3. 稀有样本识别
# ============================================================
def identify_rare_samples(density, rare_ratio=RARE_RATIO):
    """
    按密度升序排序，取前 rare_ratio 作为稀有样本。
    密度越小 → 越稀疏 → 越稀有
    """
    n = len(density)
    sorted_idx = np.argsort(density)  # 升序：密度最小的在前
    n_rare = max(1, int(n * rare_ratio))

    rare_idx = sorted_idx[:n_rare]
    non_rare_idx = sorted_idx[n_rare:]

    print(f"\n[4] 稀有样本识别 (ratio={rare_ratio})")
    print(f"    总样本数:        {n}")
    print(f"    稀有样本数:      {n_rare}")
    print(f"    非稀有样本数:    {n - n_rare}")
    print(f"    稀有样本密度范围: [{density[rare_idx].min():.4f}, {density[rare_idx].max():.4f}]")
    print(f"    非稀有密度范围:   [{density[non_rare_idx].min():.4f}, {density[non_rare_idx].max():.4f}]")
    return rare_idx, non_rare_idx


# ============================================================
# 4. 数据划分与保存
# ============================================================
def split_and_save(sequences, rare_idx, non_rare_idx, output_dir):
    """
    非稀有样本：shuffle → 8:1:1 划分 train/val/test
    稀有样本：直接保存
    输出 4 个 npy 文件（原始未标准化数据，包含全部 7 个特征）
    """
    # 分离稀有和非稀有原始序列
    rare_seqs = sequences[rare_idx]        # [n_rare, 108, 7]
    non_rare_seqs = sequences[non_rare_idx]  # [n_non_rare, 108, 7]

    # 非稀有样本 shuffle
    np.random.shuffle(non_rare_seqs)

    n_total = len(non_rare_seqs)
    n_train = int(n_total * TRAIN_RATIO)
    n_val = int(n_total * VAL_RATIO)
    n_test = n_total - n_train - n_val

    train_seqs = non_rare_seqs[:n_train]
    val_seqs = non_rare_seqs[n_train:n_train + n_val]
    test_seqs = non_rare_seqs[n_train + n_val:]

    # 保存 4 个文件
    train_path = os.path.join(output_dir, 'train.npy')
    val_path = os.path.join(output_dir, 'val.npy')
    test_path = os.path.join(output_dir, 'test.npy')
    rare_path = os.path.join(output_dir, 'rare.npy')

    np.save(train_path, train_seqs)
    np.save(val_path, val_seqs)
    np.save(test_path, test_seqs)
    np.save(rare_path, rare_seqs)

    print(f"\n[5] 数据保存到 '{output_dir}/'")
    print(f"    train.npy  →  {train_seqs.shape}  (非稀有 80%)")
    print(f"    val.npy    →  {val_seqs.shape}  (非稀有 10%)")
    print(f"    test.npy   →  {test_seqs.shape}  (非稀有 10%)")
    print(f"    rare.npy   →  {rare_seqs.shape}  (稀有 5%)")

    return train_seqs, val_seqs, test_seqs, rare_seqs


# ============================================================
# 主流程
# ============================================================
def main():
    print("=" * 70)
    print("ETTh2 → KNN 密度稀有样本识别 + 8:1:1 划分")
    print("=" * 70)

    # ---- 1. 加载 & 滑动窗口 ----
    sequences, indices = load_and_preprocess(
        DATA_PATH, SEQ_LEN, PRED_LEN, WINDOW_SIZE, STRIDE)
    # sequences: [722, 108, 7] (原始值)

    # ---- 2. 标准化 ----
    scaled_seqs, cond_scaler, target_scaler = standardize_sequences(sequences)
    # scaled_seqs: [722, 108, 7]

    # ---- 3. KNN 密度（仅用 6 个条件特征） ----
    cond_scaled = scaled_seqs[:, :, :len(COND_FEATURES)]  # [722, 108, 6]
    density, mean_dist = compute_knn_density(cond_scaled, k=K)

    # ---- 4. 稀有样本识别 ----
    rare_idx, non_rare_idx = identify_rare_samples(density, rare_ratio=RARE_RATIO)

    # ---- 5. 划分 & 保存（保存原始值，方便下游直接使用） ----
    train, val, test, rare = split_and_save(sequences, rare_idx, non_rare_idx, OUTPUT_DIR)

    # ================================================================
    # 维度信息汇总
    # ================================================================
    print("\n" + "=" * 70)
    print("维度信息汇总")
    print("=" * 70)
    print(f"""
┌────────────────────┬─────────────────────────────────────────┐
│  阶段               │  维度                                    │
├────────────────────┼─────────────────────────────────────────┤
│  原始 CSV           │  (17420, 8) 含 date 列                   │
│  数值数据           │  (17420, 7) 6 条件 + 1 目标              │
│  滑动窗口序列       │  ({sequences.shape[0]}, {sequences.shape[1]}, {sequences.shape[2]})                        │
│  标准化后序列       │  ({scaled_seqs.shape[0]}, {scaled_seqs.shape[1]}, {scaled_seqs.shape[2]})                     │
│  条件特征(聚类用)   │  ({cond_scaled.shape[0]}, {cond_scaled.shape[1]}, {cond_scaled.shape[2]})                    │
│  展平后(KNN输入)    │  ({cond_scaled.shape[0]}, {cond_scaled.shape[1] * cond_scaled.shape[2]})                   │
├────────────────────┼─────────────────────────────────────────┤
│  训练集 train.npy   │  {train.shape}                      │
│  验证集 val.npy     │  {val.shape}                        │
│  测试集 test.npy    │  {test.shape}                       │
│  稀有集 rare.npy    │  {rare.shape}                       │
├────────────────────┼─────────────────────────────────────────┤
│  稀有样本占比       │  {len(rare_idx)}/{sequences.shape[0]} = {len(rare_idx)/sequences.shape[0]*100:.1f}%              │
│  train:val:test     │  {train.shape[0]}:{val.shape[0]}:{test.shape[0]}                           │
└────────────────────┴─────────────────────────────────────────┘
""")

    # 验证
    total_saved = train.shape[0] + val.shape[0] + test.shape[0] + rare.shape[0]
    assert total_saved == sequences.shape[0], \
        f"数量不匹配: {total_saved} != {sequences.shape[0]}"
    print(f"✓ 样本总数验证通过: {total_saved} == {sequences.shape[0]}")
    print(f"✓ 全部完成！数据已保存到 {os.path.abspath(OUTPUT_DIR)}")


if __name__ == "__main__":
    main()

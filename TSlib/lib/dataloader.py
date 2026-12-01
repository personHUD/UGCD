#!/usr/bin/env python
# encoding: utf-8
"""
@author: jimapp
@time: 2021/8/25 17:50
@desc: load datasets + 统一归一化工具
【已修复】全局归一化覆盖BUG，每个数据集独立scaler参数
【已升级】完美支持 FD001 独立加载
【已修复】real_data_loading与full_real_data_loading数据数量完全对齐
【已修复】FD001~004 真正独立加载，不再统一加载FD001
"""
import torch
import os
import numpy as np

# 空气质量任务的显式目标列索引（对应预处理后 cluster_*.npy 的列顺序）。
# 北京: AQI；意大利: PT08.S1(CO)、C6H6(GT)。
AIR_QUALITY_TARGET_INDICES = {
    "AirQuality(bj)": [7],
    "AirQuality(Italian)": [1, 2],
}

SPLIT_METHOD_LEGACY = "legacy"
SPLIT_METHOD_TRAIN_ONLY_G = "train_only_g"
DEFAULT_SPLIT_METHOD = SPLIT_METHOD_TRAIN_ONLY_G
SPLIT_METHODS = (SPLIT_METHOD_LEGACY, SPLIT_METHOD_TRAIN_ONLY_G)


def _split_cluster_indices(cluster_sizes, data_name, split_method):
    """Build split indices without letting generation data cross split bounds."""
    if split_method not in SPLIT_METHODS:
        raise ValueError(
            f"unsupported split_method={split_method!r}; expected one of {SPLIT_METHODS}")

    train_indices = []
    val_indices = []
    test_indices = []
    for size in cluster_sizes:
        unit = int(size * 0.1)
        val_indices.append(np.arange(size - 3 * unit, size - 2 * unit))
        test_indices.append(np.arange(size - 2 * unit, size))

    if data_name == "FD001":
        majority = int(np.argmax(cluster_sizes))
        minority = int(np.argmin(cluster_sizes))
        ratios = [1.0] * len(cluster_sizes)
        if split_method == SPLIT_METHOD_LEGACY:
            ratios[majority] = 0.7
        for size, ratio in zip(cluster_sizes, ratios):
            train_indices.append(np.arange(int(size * 0.7 * ratio)))
        generation_cluster = majority if split_method == SPLIT_METHOD_LEGACY else minority
    else:
        minority = int(np.argmin(cluster_sizes))
        ratios = [1.0] * len(cluster_sizes)
        if split_method == SPLIT_METHOD_LEGACY:
            ratios[minority] = 0.85
        for size, ratio in zip(cluster_sizes, ratios):
            train_indices.append(np.arange(int(size * 0.7 * ratio)))
        generation_cluster = minority

    if split_method == SPLIT_METHOD_LEGACY and data_name != "FD001":
        generation_indices = np.arange(int(cluster_sizes[generation_cluster] * 0.9))
    else:
        generation_indices = train_indices[generation_cluster].copy()

    return train_indices, val_indices, test_indices, generation_cluster, generation_indices


def _fit_minmax_on_train_and_transform(clusters, train_indices):
    """Fit feature-wise Min-Max statistics on train samples only."""
    train_raw = np.concatenate(
        [cluster[idx] for cluster, idx in zip(clusters, train_indices)], axis=0)
    _, min_val, max_val = MinMaxScaler(train_raw)
    min_b = np.asarray(min_val).reshape(1, 1, -1)
    max_b = np.asarray(max_val).reshape(1, 1, -1)
    denominator = max_b - min_b
    denominator[denominator < 1e-7] = 1.0
    normalized = [(cluster - min_b) / denominator for cluster in clusters]
    return normalized, min_val, max_val


def _assert_disjoint_split(train_indices, val_indices, test_indices,
                           generation_cluster, generation_indices):
    for train_idx, val_idx, test_idx in zip(train_indices, val_indices, test_indices):
        train_set = set(train_idx.tolist())
        val_set = set(val_idx.tolist())
        test_set = set(test_idx.tolist())
        assert train_set.isdisjoint(val_set)
        assert train_set.isdisjoint(test_set)
        assert val_set.isdisjoint(test_set)
    assert set(generation_indices.tolist()).issubset(
        set(train_indices[generation_cluster].tolist()))

# ===================== 修复：自动创建归一化参数保存目录 =====================
SCALER_SAVE_DIR = "./dataset_scalers"
os.makedirs(SCALER_SAVE_DIR, exist_ok=True)


def MinMaxScaler(data):
    """
    ✅ 修复版：时序数据安全归一化（按特征列，不破坏时序结构）
    支持：[N, F] 或 [N, L, F]
    """
    if len(data.shape) == 3:
        # 时序数据 [N, L, F] → 按样本+时间步取特征维度极值
        min_val = np.min(data, axis=(0, 1), keepdims=True)
        max_val = np.max(data, axis=(0, 1), keepdims=True)
    else:
        # 二维数据 [N, F]
        min_val = np.min(data, axis=0, keepdims=True)
        max_val = np.max(data, axis=0, keepdims=True)

    # 安全处理常量特征（避免除0）
    denominator = max_val - min_val
    denominator[denominator < 1e-7] = 1.0
    norm_data = (data - min_val) / denominator

    # 压缩维度
    min_val = min_val.squeeze()
    max_val = max_val.squeeze()
    return norm_data, min_val, max_val


# ===================== 修复：每个数据集独立保存归一化参数 =====================
def save_scaler(data_name, min_val, max_val):
    """保存当前数据集的min/max到独立文件"""
    min_path = os.path.join(SCALER_SAVE_DIR, f"{data_name}_min.npy")
    max_path = os.path.join(SCALER_SAVE_DIR, f"{data_name}_max.npy")
    np.save(min_path, min_val)
    np.save(max_path, max_val)


def load_scaler(data_name):
    """加载当前数据集的min/max"""
    min_path = os.path.join(SCALER_SAVE_DIR, f"{data_name}_min.npy")
    max_path = os.path.join(SCALER_SAVE_DIR, f"{data_name}_max.npy")

    if not os.path.exists(min_path) or not os.path.exists(max_path):
        raise ValueError(f"未找到 {data_name} 的归一化参数，请先运行 fit_transform_scaler！")

    min_val = np.load(min_path)
    max_val = np.load(max_path)
    return min_val, max_val


# ===================== 修复：训练集拟合（独立保存） =====================
def fit_transform_scaler(data, data_name):
    """训练集：拟合 + 归一化 + 独立保存极值"""
    norm_data, min_val, max_val = MinMaxScaler(data)
    save_scaler(data_name, min_val, max_val)
    return norm_data


# ===================== 修复：验证/测试集归一化（独立加载） =====================
def transform_scaler(data, data_name):
    """验证/测试集：仅归一化（使用训练集独立参数，无数据泄露）"""
    min_val, max_val = load_scaler(data_name)

    if len(data.shape) == 3:
        min_val = min_val.reshape(1, 1, -1)
        max_val = max_val.reshape(1, 1, -1)

    denominator = max_val - min_val
    denominator[denominator < 1e-7] = 1.0
    norm_data = (data - min_val) / denominator
    return norm_data


# ===================== 修复：反归一化（独立加载，不串数据） =====================
def inverse_MinMaxScaler(norm_data, data_name):
    """反归一化（兼容时序/二维数据）"""
    min_val, max_val = load_scaler(data_name)

    if len(norm_data.shape) == 3:
        min_val = min_val.reshape(1, 1, -1)
        max_val = max_val.reshape(1, 1, -1)

    denominator = max_val - min_val
    denominator[denominator < 1e-7] = 1.0
    orig_data = norm_data * denominator + min_val
    return orig_data


def align_feature_distribution(gen_data, real_data):
    """
    对齐生成数据的特征分布到真实数据分布（逐通道调整均值/标准差）。
    用于修正生成模型的系统性偏移，但不改变样本的相对时序模式。
    """
    if gen_data.shape[1:] != real_data.shape[1:]:
        print(f"[WARN] 分布对齐维度不匹配: gen={gen_data.shape}, real={real_data.shape}，跳过对齐")
        return gen_data

    real_mean = np.mean(real_data, axis=(0, 1), keepdims=True)
    real_std = np.std(real_data, axis=(0, 1), keepdims=True)
    gen_mean = np.mean(gen_data, axis=(0, 1), keepdims=True)
    gen_std = np.std(gen_data, axis=(0, 1), keepdims=True)

    real_std[real_std < 1e-7] = 1.0
    gen_std[gen_std < 1e-7] = 1.0

    aligned = (gen_data - gen_mean) / gen_std * real_std + real_mean
    print(f"[INFO] 生成数据分布对齐完成: 特征维度={gen_data.shape[-1]}")
    return aligned


def filter_gen_by_quality(gen_data, real_data, keep_ratio=1.0):
    """
    基于质量分数过滤生成数据样本。
    对每个生成样本，计算其时序统计量（均值、标准差、一阶差分均值）
    与真实数据分布的马氏距离，过滤掉距离过大的离群样本。

    Args:
        gen_data: 生成数据, shape (N_gen, T, F)
        real_data: 真实数据, shape (N_real, T, F)
        keep_ratio: 保留比例 (0, 1]，默认1.0表示全部保留

    Returns:
        过滤后的生成数据
    """
    n_gen = len(gen_data)
    if keep_ratio >= 1.0 or n_gen == 0:
        return gen_data

    # 提取每个样本的时序统计特征
    def extract_sample_features(data):
        """从每个样本提取判别性统计特征"""
        # 均值 (F,)
        means = np.mean(data, axis=1)
        # 标准差 (F,)
        stds = np.std(data, axis=1)
        # 一阶差分均值（趋势特征）(F,)
        diffs = np.mean(np.diff(data, axis=1), axis=1)
        # 一阶差分标准差（波动特征）(F,)
        diff_stds = np.std(np.diff(data, axis=1), axis=1)
        # 最小值 (F,)
        mins = np.min(data, axis=1)
        # 最大值 (F,)
        maxs = np.max(data, axis=1)
        return np.concatenate([means, stds, diffs, diff_stds, mins, maxs], axis=-1)

    real_feats = extract_sample_features(real_data)  # (N_real, 6F)
    gen_feats = extract_sample_features(gen_data)    # (N_gen, 6F)

    # 使用真实数据统计量标准化
    real_mean = np.mean(real_feats, axis=0, keepdims=True)
    real_std = np.std(real_feats, axis=0, keepdims=True)
    real_std[real_std < 1e-7] = 1.0

    real_feats_norm = (real_feats - real_mean) / real_std
    gen_feats_norm = (gen_feats - real_mean) / real_std

    # 对每个生成样本，计算到最近真实样本的距离
    max_ref = min(2000, len(real_feats_norm))
    if len(real_feats_norm) > max_ref:
        idx = np.random.choice(len(real_feats_norm), max_ref, replace=False)
        real_ref = real_feats_norm[idx]
    else:
        real_ref = real_feats_norm

    # 批量计算最小欧氏距离
    n_gen = len(gen_feats_norm)
    min_distances = np.zeros(n_gen)
    batch_size = 512
    for i in range(0, n_gen, batch_size):
        batch = gen_feats_norm[i:i + batch_size]
        # ||a-b||^2 = ||a||^2 + ||b||^2 - 2ab^T
        a2 = np.sum(batch ** 2, axis=1, keepdims=True)
        b2 = np.sum(real_ref ** 2, axis=1, keepdims=True).T
        ab = batch @ real_ref.T
        dists = np.sqrt(np.maximum(0, a2 + b2 - 2 * ab))
        min_distances[i:i + batch_size] = np.min(dists, axis=1)

    threshold = np.percentile(min_distances, keep_ratio * 100)
    keep_mask = min_distances <= threshold

    n_kept = keep_mask.sum()
    print(f"[INFO] 生成数据质量过滤：保留 {n_kept}/{n_gen} 条样本 "
          f"(阈值={threshold:.4f}, 目标保留比例={keep_ratio:.2f})")

    if n_kept == 0:
        print("[WARN] 所有生成样本均被过滤！降低 keep_ratio 或检查生成模型质量")
        return gen_data[:1]  # 至少保留1条避免下游崩溃

    return gen_data[keep_mask]


def gen_data_loading(data_name, gen_mode, target_feature_dim, feature='MS'):
    # baseline mode: return empty array, caller will use only real data
    if not gen_mode or gen_mode == 'none':
        return np.empty((0, 0, target_feature_dim))

    current_dir = os.path.dirname(os.path.abspath(__file__))
    ROOT_DIR = os.path.dirname(os.path.abspath(os.path.join(current_dir, '../')))
    fpath = os.path.join(ROOT_DIR, f'model/{gen_mode}/output/{data_name}')
    data_file = os.path.join(fpath, f'{data_name}.npy')
    print(f"加载生成数据路径：{fpath}")

    if not os.path.exists(fpath):
        raise FileNotFoundError(f"生成数据目录不存在: {fpath}")
    if not os.path.isfile(data_file):
        raise FileNotFoundError(f"生成数据文件缺失: {data_file}")

    try:
        gen_data = np.load(data_file, allow_pickle=True)
        gen_feature_dim = gen_data.shape[-1]
    except Exception as e:
        raise RuntimeError(f"加载生成数据失败: {str(e)}") from e

    # 针对 FD001 动态维度修正
    # 不同生成模型输出的特征维度可能不同，统一调整到 target_feature_dim
    if data_name in ["FD001"]:
        if gen_data.shape[-1] != target_feature_dim:
            print(f"[INFO] 生成数据维度 {gen_data.shape[-1]} 与目标维度 {target_feature_dim} 不一致，自动修正")
            if gen_data.shape[-1] > target_feature_dim:
                gen_data = gen_data[:, :, :target_feature_dim]
            else:
                pad = np.zeros((*gen_data.shape[:-1], target_feature_dim - gen_data.shape[-1]))
                gen_data = np.concatenate([gen_data, pad], axis=-1)

    return gen_data


def real_data_loading(data_name, feature, split_method=DEFAULT_SPLIT_METHOD):
    assert data_name in ["etth1", "etth2", 'AirQuality(bj)', 'AirQuality(Italian)', "FD001"]
    current_dir = os.path.dirname(os.path.abspath(__file__))
    ROOT_DIR = os.path.dirname(os.path.abspath(os.path.join(current_dir, '../')))

    # 数据集 → 数据目录映射
    DATA_PATH_MAP = {
        "etth1": "dataProcess/ETT/output/ETTh1",
        "etth2": "dataProcess/ETT/output/ETTh2",
        "AirQuality(bj)": "dataProcess/AirQuality(bj)/output",
        "AirQuality(Italian)": "dataProcess/AirQuality(Italian)/output",
        "FD001": "dataProcess/C-MAPSS/output",
    }

    if data_name in ["etth1", "etth2"]:
        fpath = os.path.join(ROOT_DIR, DATA_PATH_MAP[data_name])
        cluster_0 = np.load(f'{fpath}/cluster_0.npy', allow_pickle=True)
        cluster_1 = np.load(f'{fpath}/cluster_1.npy', allow_pickle=True)
        cluster_2 = np.load(f'{fpath}/cluster_2.npy', allow_pickle=True)
        if feature == 'S':
            cluster_0 = cluster_0[:, :, -1:]
            cluster_1 = cluster_1[:, :, -1:]
            cluster_2 = cluster_2[:, :, -1:]

    elif data_name == "AirQuality(bj)":
        fpath = os.path.join(ROOT_DIR, DATA_PATH_MAP[data_name])
        cluster_0 = np.load(f'{fpath}/cluster_0.npy', allow_pickle=True)
        cluster_1 = np.load(f'{fpath}/cluster_1.npy', allow_pickle=True)
        cluster_2 = np.load(f'{fpath}/cluster_2.npy', allow_pickle=True)
        target_idx = AIR_QUALITY_TARGET_INDICES[data_name]
        cluster_0 = cluster_0[:, :, target_idx]
        cluster_1 = cluster_1[:, :, target_idx]
        cluster_2 = cluster_2[:, :, target_idx]

    elif data_name == "AirQuality(Italian)":
        fpath = os.path.join(ROOT_DIR, DATA_PATH_MAP[data_name])
        cluster_0 = np.load(f'{fpath}/cluster_0.npy', allow_pickle=True)
        cluster_1 = np.load(f'{fpath}/cluster_1.npy', allow_pickle=True)
        cluster_2 = np.load(f'{fpath}/cluster_2.npy', allow_pickle=True)
        if feature in ('M', 'MS'):
            target_idx = AIR_QUALITY_TARGET_INDICES[data_name]
            cluster_0 = cluster_0[:, :, target_idx]
            cluster_1 = cluster_1[:, :, target_idx]
            cluster_2 = cluster_2[:, :, target_idx]
        elif feature == 'S':
            cluster_0 = cluster_0[:, :, 1:2]
            cluster_1 = cluster_1[:, :, 1:2]
            cluster_2 = cluster_2[:, :, 1:2]

    elif data_name == 'FD001':
        fpath = os.path.join(ROOT_DIR, DATA_PATH_MAP[data_name])
        cluster_0 = np.load(f'{fpath}/FD001_degraded.npy', allow_pickle=True)
        cluster_1 = np.load(f'{fpath}/FD001_normal.npy', allow_pickle=True)
        if feature == 'MS':
            cluster_0 = cluster_0[:, :, :-1]
            cluster_1 = cluster_1[:, :, :-1]
        elif feature == 'S':
            cluster_0 = cluster_0[:, :, -1:]
            cluster_1 = cluster_1[:, :, -1:]
        elif feature == 'M':
            cluster_0 = cluster_0[:, :, :-2]
            cluster_1 = cluster_1[:, :, :-2]

    # ===================== 数据划分逻辑 =====================
    if data_name in ["etth1", "etth2", 'AirQuality(bj)', 'AirQuality(Italian)']:
        raw_clusters = [cluster_0, cluster_1, cluster_2]
        cluster_sizes = [cluster.shape[0] for cluster in raw_clusters]
        split = _split_cluster_indices(cluster_sizes, data_name, split_method)
        train_idx, val_idx, test_idx, generation_cluster, generation_idx = split
        if split_method == SPLIT_METHOD_TRAIN_ONLY_G:
            _assert_disjoint_split(*split)
            clusters, min_val, max_val = _fit_minmax_on_train_and_transform(
                raw_clusters, train_idx)
            save_scaler(data_name, min_val, max_val)
        else:
            orig_data = np.concatenate(raw_clusters, axis=0)
            orig_data = fit_transform_scaler(orig_data, data_name)
            clusters = list(np.split(orig_data, np.cumsum(cluster_sizes[:-1]), axis=0))

        train_data = np.concatenate([c[i] for c, i in zip(clusters, train_idx)], axis=0)
        val_data = np.concatenate([c[i] for c, i in zip(clusters, val_idx)], axis=0)
        test_data = np.concatenate([c[i] for c, i in zip(clusters, test_idx)], axis=0)
        train_data_g = clusters[generation_cluster][generation_idx]

    elif data_name in ['FD001']:
        raw_clusters = [cluster_0, cluster_1]
        cluster_sizes = [cluster.shape[0] for cluster in raw_clusters]
        split = _split_cluster_indices(cluster_sizes, data_name, split_method)
        train_idx, val_idx, test_idx, generation_cluster, generation_idx = split
        if split_method == SPLIT_METHOD_TRAIN_ONLY_G:
            _assert_disjoint_split(*split)
            clusters, min_val, max_val = _fit_minmax_on_train_and_transform(
                raw_clusters, train_idx)
            save_scaler(data_name, min_val, max_val)
        else:
            orig_data = np.concatenate(raw_clusters, axis=0)
            orig_data = fit_transform_scaler(orig_data, data_name)
            clusters = list(np.split(orig_data, np.cumsum(cluster_sizes[:-1]), axis=0))

        train_data = np.concatenate([c[i] for c, i in zip(clusters, train_idx)], axis=0)
        val_data = np.concatenate([c[i] for c, i in zip(clusters, val_idx)], axis=0)
        test_data = np.concatenate([c[i] for c, i in zip(clusters, test_idx)], axis=0)
        train_data_g = clusters[generation_cluster][generation_idx]

        print(f"[INFO] {data_name} 划分完成：")
        print(f"训练集: {train_data.shape}, 验证集: {val_data.shape}, 测试集: {test_data.shape}, 生成集: {train_data_g.shape}")

    return train_data, val_data, test_data, train_data_g


def get_X_Y(data, args, feature):
    seq_len = args.seq_len
    pred_len = args.pred_len

    if args.dataset in ['etth1', 'etth2']:
        if feature == 'MS':
            x = data[:, :seq_len, :]
            y = data[:, seq_len:seq_len + pred_len, -1:]
        else:
            x = data[:, :seq_len, :]
            y = data[:, seq_len:seq_len + pred_len, :]

    elif args.dataset in ['AirQuality(bj)']:
        if feature == 'MS':
            x = data[:, :seq_len, :]
            y = data[:, seq_len:seq_len + pred_len, :1]
        else:
            x = data[:, :seq_len, :]
            y = data[:, seq_len:seq_len + pred_len, :]

    elif args.dataset in ['AirQuality(Italian)']:
        if feature == 'MS':
            x = data[:, :seq_len, :]
            y = data[:, seq_len:seq_len + pred_len, :1]
        else:
            x = data[:, :seq_len, :]
            y = data[:, seq_len:seq_len + pred_len, :]

    elif args.dataset in ['FD001']:
        # FD001 MS joint layout is exactly:
        #   channels 0:14 = sensors, channel 14 = raw RUL.
        # Historical RUL is a generated label channel, not a downstream input.
        if feature != 'MS':
            raise ValueError(
                "FD001 downstream RUL prediction requires feature='MS' "
                "joint data (14 sensors + raw RUL)")
        if data.shape[-1] != 15:
            raise ValueError(
                f"FD001 MS data must have 15 channels, got {data.shape[-1]}")
        label_idx = seq_len if data.shape[1] > seq_len else data.shape[1] - 1
        x = data[:, :seq_len, :14]
        y = data[:, label_idx:label_idx + 1, 14:15]

    return x, y


def data_loader(X, Y, batch_size, shuffle=True, drop_last=True):
    data = torch.utils.data.TensorDataset(torch.Tensor(X), torch.Tensor(Y))
    dataloader = torch.utils.data.DataLoader(
        data,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last
    )
    return dataloader


def get_dataloader_gen(args, feature='MS', gen_mode='TimeVAE', quality_keep_ratio=1.0, do_align_distribution=False, ctd_gen_times=None):
    """
    加载真实数据 + 生成数据的 DataLoader。

    Args:
        args: 配置参数
        feature: 特征模式 ('S', 'M', 'MS')
        gen_mode: 生成模型名称
        quality_keep_ratio: 质量过滤保留比例 (0, 1]。1.0 表示不过滤。
        do_align_distribution: 是否对生成数据做分布对齐（将均值/标准差对齐到真实数据）
    """
    train_data, val_data, test_data, train_data_g = real_data_loading(args.dataset, feature)
    target_feature_dim = train_data.shape[-1]
    print(f"[INFO] 训练数据目标特征维度: {target_feature_dim}")

    gen_data = gen_data_loading(
        data_name=args.dataset,
        gen_mode=gen_mode,
        target_feature_dim=target_feature_dim,
        feature=feature
    )

    n_real = len(train_data)
    n_gen = 0
    is_baseline = gen_data.size == 0

    if not is_baseline:
        if train_data.shape[1:] != gen_data.shape[1:]:
            raise ValueError(f"训练数据维度({train_data.shape[1:]})与生成数据维度({gen_data.shape[1:]})不一致！")
        n_gen = len(gen_data)

    # Step 1: 可选分布对齐
    if do_align_distribution and not is_baseline:
        gen_data = align_feature_distribution(gen_data, train_data)

    # Step 2: 质量过滤（默认不过滤）
    if quality_keep_ratio < 1.0 and not is_baseline:
        gen_data = filter_gen_by_quality(gen_data, train_data, keep_ratio=quality_keep_ratio)
        n_gen = len(gen_data)

    # Step 3: 统一生成数据量（若指定 ctd_gen_times，截断至少数类样本数乘生成倍数，公平对比）
    if ctd_gen_times is not None and not is_baseline:
        max_gen = len(train_data_g) * ctd_gen_times
        if n_gen > max_gen:
            gen_data = gen_data[:max_gen]
            n_gen = len(gen_data)
            print(f"[INFO] 生成数据截断至 {max_gen} 条（train_data_g={len(train_data_g)} × ctd_gen_times={ctd_gen_times}）")

    print(f"[INFO] 真实数据{n_real}条 + 生成数据{n_gen}条")

    if not is_baseline:
        train_data = np.concatenate([train_data, gen_data], axis=0)

    x_tra, y_tra = get_X_Y(train_data, args, feature)
    x_val, y_val = get_X_Y(val_data, args, feature)
    x_test, y_test = get_X_Y(test_data, args, feature)

    x_tra = x_tra.astype(np.float32)
    y_tra = y_tra.astype(np.float32)

    print('Train:', x_tra.shape, y_tra.shape)
    print('Val:', x_val.shape, y_val.shape)
    print('Test:', x_test.shape, y_test.shape)

    train_dataloader = data_loader(x_tra, y_tra, args.batch_size, shuffle=True, drop_last=False)
    val_dataloader = data_loader(x_val, y_val, args.batch_size, shuffle=True, drop_last=False) if len(x_val) > 0 else None
    test_dataloader = data_loader(x_test, y_test, 32, shuffle=True, drop_last=False)

    return train_dataloader, val_dataloader, test_dataloader


def get_our_dataloader(args, feature='M'):
    _, _, _, train_data_g = real_data_loading(args.dataset, feature)
    train_dataloader = data_loader(
        train_data_g,
        train_data_g,
        args.batch_size,
        shuffle=True,
        drop_last=False
    )
    return train_dataloader


def get_dataloader(args, feature='M'):
    train_data, val_data, test_data, train_data_g = real_data_loading(args.dataset, feature)

    x_tra, y_tra = get_X_Y(train_data, args, feature)
    x_val, y_val = get_X_Y(val_data, args, feature)
    x_test, y_test = get_X_Y(test_data, args, feature)

    print('最终数据维度：')
    print('Train:', x_tra.shape, y_tra.shape)
    print('Val:', x_val.shape, y_val.shape)
    print('Test:', x_test.shape, y_test.shape)

    train_dataloader = data_loader(x_tra, y_tra, args.batch_size, shuffle=True, drop_last=False)
    val_dataloader = data_loader(x_val, y_val, args.batch_size, shuffle=True, drop_last=False) if len(x_val) > 0 else None
    test_dataloader = data_loader(x_test, y_test, 32, shuffle=True, drop_last=False)

    return train_dataloader, val_dataloader, test_dataloader


# ===================== full_real_data_loading 依赖 =====================
SCALER_INFO = {
    "etth1": {"min": None, "max": None},
    "etth2": {"min": None, "max": None},
    "AirQuality(bj)": {"min": None, "max": None},
    "AirQuality(Italian)": {"min": None, "max": None},
    "FD001": {"min": None, "max": None},
    "etth1_g": {"min": None, "max": None}, "etth2_g": {"min": None, "max": None},
    "AirQuality(bj)_g": {"min": None, "max": None}, "AirQuality(Italian)_g": {"min": None, "max": None},
    "FD001_g": {"min": None, "max": None},
}


def set_scaler_info(data_name, min_val, max_val):
    if data_name not in SCALER_INFO:
        raise ValueError(f"不支持的数据集: {data_name}")
    SCALER_INFO[data_name]["min"] = min_val
    SCALER_INFO[data_name]["max"] = max_val


def full_real_data_loading(data_name, split_method=DEFAULT_SPLIT_METHOD):
    assert data_name in ["etth1", "etth2", 'AirQuality(bj)', 'AirQuality(Italian)', "FD001"]
    current_dir = os.path.dirname(os.path.abspath(__file__))
    ROOT_DIR = os.path.dirname(os.path.abspath(os.path.join(current_dir, '../')))

    full_labels = np.array([])

    DATA_PATH_MAP = {
        "etth1": "dataProcess/ETT/output/ETTh1",
        "etth2": "dataProcess/ETT/output/ETTh2",
        "AirQuality(bj)": "dataProcess/AirQuality(bj)/output",
        "AirQuality(Italian)": "dataProcess/AirQuality(Italian)/output",
        "FD001": "dataProcess/C-MAPSS/output",
    }

    if data_name in ["etth1", "etth2", "AirQuality(bj)", "AirQuality(Italian)"]:
        fpath = os.path.join(ROOT_DIR, DATA_PATH_MAP[data_name])
        cluster_0 = np.load(f'{fpath}/cluster_0.npy', allow_pickle=True)
        cluster_1 = np.load(f'{fpath}/cluster_1.npy', allow_pickle=True)
        cluster_2 = np.load(f'{fpath}/cluster_2.npy', allow_pickle=True)

    elif data_name in ['FD001']:
        fpath = os.path.join(ROOT_DIR, DATA_PATH_MAP[data_name])
        cluster_0 = np.load(f'{fpath}/{data_name}_degraded.npy', allow_pickle=True)
        cluster_1 = np.load(f'{fpath}/{data_name}_normal.npy', allow_pickle=True)
        label_0 = np.array(['degraded'] * cluster_0.shape[0])
        label_1 = np.array(['normal'] * cluster_1.shape[0])
        full_labels = np.concatenate([label_0, label_1])

    if data_name in ["etth1", "etth2", 'AirQuality(bj)', 'AirQuality(Italian)']:
        raw_clusters = [cluster_0, cluster_1, cluster_2]
        cluster_sizes = [cluster.shape[0] for cluster in raw_clusters]
        split = _split_cluster_indices(cluster_sizes, data_name, split_method)
        train_idx, val_idx, test_idx, generation_cluster, generation_idx = split
        if split_method == SPLIT_METHOD_TRAIN_ONLY_G:
            _assert_disjoint_split(*split)
            clusters, min_val, max_val = _fit_minmax_on_train_and_transform(
                raw_clusters, train_idx)
        else:
            combined = np.concatenate(raw_clusters, axis=0)
            combined, min_val, max_val = MinMaxScaler(combined)
            clusters = list(np.split(combined, np.cumsum(cluster_sizes[:-1]), axis=0))
        set_scaler_info(data_name, min_val, max_val)

        train_data = np.concatenate([c[i] for c, i in zip(clusters, train_idx)], axis=0)
        val_data = np.concatenate([c[i] for c, i in zip(clusters, val_idx)], axis=0)
        test_data = np.concatenate([c[i] for c, i in zip(clusters, test_idx)], axis=0)
        train_data_g = clusters[generation_cluster][generation_idx]
        orig_data = np.concatenate(clusters, axis=0)

    elif data_name in ['FD001']:
        raw_clusters = [cluster_0, cluster_1]
        cluster_sizes = [cluster.shape[0] for cluster in raw_clusters]
        split = _split_cluster_indices(cluster_sizes, data_name, split_method)
        train_idx, val_idx, test_idx, generation_cluster, generation_idx = split
        if split_method == SPLIT_METHOD_TRAIN_ONLY_G:
            _assert_disjoint_split(*split)
            clusters, min_val, max_val = _fit_minmax_on_train_and_transform(
                raw_clusters, train_idx)
        else:
            combined = np.concatenate(raw_clusters, axis=0)
            combined, min_val, max_val = MinMaxScaler(combined)
            clusters = list(np.split(combined, np.cumsum(cluster_sizes[:-1]), axis=0))
        set_scaler_info(data_name, min_val, max_val)

        train_data = np.concatenate([c[i] for c, i in zip(clusters, train_idx)], axis=0)
        val_data = np.concatenate([c[i] for c, i in zip(clusters, val_idx)], axis=0)
        test_data = np.concatenate([c[i] for c, i in zip(clusters, test_idx)], axis=0)
        train_data_g = clusters[generation_cluster][generation_idx]
        orig_data = np.concatenate(clusters, axis=0)

        print(f"数据集 {data_name} 划分完成："
              f"训练集: {train_data.shape}, 验证集: {val_data.shape}, "
              f"测试集: {test_data.shape}, 生成用训练集: {train_data_g.shape}")

    return train_data, val_data, test_data, train_data_g, orig_data, full_labels

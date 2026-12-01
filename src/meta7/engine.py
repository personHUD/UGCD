

import argparse
import configparser
import copy
import json
import os
import random
import sys
from contextlib import redirect_stdout
from datetime import datetime
from io import StringIO
from typing import Dict, List, Optional, Tuple

import numpy as np
import openpyxl
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.func import functional_call

# ── t-SNE ──
from sklearn.manifold import TSNE
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── 路径 ──
_FILE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _FILE_DIR not in sys.path:
    sys.path.insert(0, _FILE_DIR)
# Import CTD through the project package; do not shadow the environment's
# CUDA mamba_ssm with CTD's bundled reference implementation.

# ── TSlib 导入 ──
from TSlib.lib.dataloader import full_real_data_loading, real_data_loading, load_scaler
from TSlib.lib.metrics import All_Metrics, MAE_torch
from TSlib.others.attn_lstm import Attn_LSTM
from TSlib.others.mLSTM import mLSTM
from TSlib.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast

# ── CTD_Mamba_Diff 导入 ──
from model.CTD_Mamba_Diff.lib.config_loader import ConfigLoader as CTDConfigLoader
from model.CTD_Mamba_Diff.lib.condition import build_conditions
from model.CTD_Mamba_Diff.modules.model import CTD_Mamba_Diff


class SimpleMLP(nn.Module):
    """极简 MLP: 将过去窗口展平 → 隐藏层 → 预测未来窗口。

    接口兼容 TSlib 模型: forward(X_past, x_mark_enc, x_dec, x_mark_dec, x_dec_enc=None)
    """
    def __init__(self, seq_len: int, pred_len: int, enc_in: int,
                 hidden_dim: int = 256, num_layers: int = 3):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        input_dim = seq_len * enc_in
        output_dim = pred_len * enc_in

        layers = []
        in_dim = input_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, X_past, x_mark_enc=None, x_dec=None,
                x_mark_dec=None, x_dec_enc=None):
        # X_past: [B, seq_len, F]
        B = X_past.shape[0]
        x = X_past.reshape(B, -1)            # [B, seq_len * F]
        out = self.net(x)                     # [B, pred_len * F]
        return out.reshape(B, self.pred_len, self.enc_in)


# ═══════════════════════════════════════════════════════════════
#  常量定义
# ═══════════════════════════════════════════════════════════════
EXP_MODELS: set = {
    'TimesNet', 'Autoformer', 'Transformer', 'Nonstationary_Transformer', 'DLinear',
    'FEDformer', 'Informer', 'LightTS', 'Reformer', 'ETSformer', 'PatchTST', 'Pyraformer',
    'MICN', 'Crossformer', 'FiLM', 'SegRNN', 'NLinear', 'RLinear', 'TSMixer',
    'PatchMixer', 'TimeXer', 'iTransformer', 'TimeMixer'}

STANDALONE_MODELS: Dict[str, type] = {
    'lstm-att': Attn_LSTM,
    'LSTM': mLSTM,
    'MLP': SimpleMLP,
}

TASK_MAP: Dict[str, type] = {
    'long_term_forecast': Exp_Long_Term_Forecast}

CTD_CONFIG_MAP: Dict[str, str] = {
    'etth1': 'etth1.conf', 'etth2': 'etth2.conf',
    'AirQuality(bj)': 'AirQuality(bj).conf',
    'AirQuality(Italian)': 'AirQuality(Italian).conf'}

# MLP 默认超参（无需配置文件）
MLP_DEFAULTS: Dict[str, dict] = {
    'seq_len': 96, 'pred_len': 96, 'enc_in': None,  # enc_in 从数据推断
    'batch_size': 32, 'lr_init': 1e-3, 'epochs': 50,
    'early_stop_patience': 10, 'hidden_dim': 256, 'num_layers': 3,
}

# ── 输出根目录 ──
_OUTPUT_ROOT = 'outputmeta7'

# t-SNE 固定 perplexity
_TSNE_PERPLEXITY = 30.0

# 跨运行固定内层起点: 首次运行保存随机初始参数, 之后复用(删除文件可重置)
_FIX_RAND_INIT = True

# 内层 shuffle 固定种子: 每个外层 epoch 用相同 batch 顺序, 使 U 成为 μ/σ 的确定性函数
_INNER_SHUFFLE_SEED = 0


# ═══════════════════════════════════════════════════════════════
#  工具函数
# ═══════════════════════════════════════════════════════════════
def set_seed(seed: int = 3407):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_ctd_config(data_name: str) -> CTDConfigLoader:
    _BASE = os.path.join(_FILE_DIR, 'model', 'CTD_Mamba_Diff', 'config')
    if data_name in CTD_CONFIG_MAP:
        return CTDConfigLoader(os.path.join(_BASE, CTD_CONFIG_MAP[data_name]))
    elif data_name.startswith('FD'):
        return CTDConfigLoader(os.path.join(_BASE, 'C-MAPSS.conf'))
    else:
        return CTDConfigLoader(os.path.join(_BASE, 'etth1.conf'))


def compute_vae_latent_stats(
    vae: nn.Module,
    conditions: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    vae.eval()
    cond_tensor = torch.from_numpy(conditions).float().to(device)
    all_mu = []
    with torch.no_grad():
        for i in range(0, len(cond_tensor), batch_size):
            batch = cond_tensor[i:i + batch_size]
            mu, _ = vae.encode(batch)
            all_mu.append(mu.cpu())
    all_mu = torch.cat(all_mu, dim=0)
    mu_mean = all_mu.mean(dim=0)
    mu_std = all_mu.std(dim=0, unbiased=True)
    log_sigma = torch.log(mu_std + 1e-6)
    print(f"[LatentStats] 样本数={len(all_mu)}, latent_dim={mu_mean.shape[0]}"
          f" | mu_mean norm={mu_mean.norm().item():.4f}"
          f" | mu_std norm={mu_std.norm().item():.4f}"
          f" | log_sigma norm={log_sigma.norm().item():.4f}")
    return mu_mean, log_sigma


FD001_SENSOR_DIM = 14
FD001_RAW_RUL_INDEX = 14


def split_supervised_window(
    data: torch.Tensor,
    seq_len: int,
    pred_len: int,
    dataset_name: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split a joint sequence into model inputs and supervised targets.

    FD001 joint samples contain 14 sensors followed by raw RUL.  The downstream
    task deliberately excludes historical RUL from the encoder and predicts the
    raw RUL at the forecast position.
    """
    if seq_len + pred_len > data.shape[1]:
        raise ValueError(
            f"window too short: seq_len={seq_len}, pred_len={pred_len}, "
            f"window={data.shape[1]}")
    if dataset_name == 'FD001':
        if data.shape[-1] != FD001_RAW_RUL_INDEX + 1:
            raise ValueError(
                "FD001 joint data must have exactly 15 channels "
                "(14 sensors + raw RUL); got " + str(data.shape[-1]))
        x_past = data[:, :seq_len, :FD001_SENSOR_DIM]
        target = data[:, seq_len:seq_len + pred_len,
                      FD001_RAW_RUL_INDEX:FD001_RAW_RUL_INDEX + 1]
        return x_past, target
    return (data[:, :seq_len],
            data[:, seq_len:seq_len + pred_len])


def _require_matching_prediction(pred: torch.Tensor,
                                 target: torch.Tensor,
                                 context: str) -> None:
    """Reject silent PyTorch broadcasting between predictions and targets."""
    if pred.shape != target.shape:
        raise ValueError(
            f"{context}: prediction/target shape mismatch: "
            f"pred={tuple(pred.shape)}, target={tuple(target.shape)}")

# 普通模型调用
def model_predict(  
    model: nn.Module,
    X_past: torch.Tensor,
    X_future: torch.Tensor,
    device: torch.device,
    batch_size: int = None,
) -> torch.Tensor:
    if (getattr(model, '_meta7_dataset_name', None) == 'FD001'
            and model.__class__.__module__.endswith('Informer')):
        # Strict 14-sensor -> raw-RUL task: Informer's decoder receives only
        # zero placeholders, never historical or future ground-truth RUL.
        label_len = int(getattr(model, 'label_len', 0))
        X_future = torch.zeros(
            X_future.shape[0], label_len + X_future.shape[1], 1,
            dtype=X_future.dtype, device=X_future.device)
    B, _, F = X_past.shape
    if batch_size is None or batch_size >= B:
        X_past = X_past.to(device)
        X_future = X_future.to(device)
        pred = model(X_past, None, X_future, None)
        return pred

    preds = []
    for start in range(0, B, batch_size):
        end = min(start + batch_size, B)
        batch_x = X_past[start:end].to(device)
        batch_y = X_future[start:end].to(device)
        pred = model(batch_x, None, batch_y, None)
        preds.append(pred)
    return torch.cat(preds, dim=0)

# 函数式模型调用 用于MAML内层
def functional_model_predict(
    model: nn.Module,
    param_dict: Dict[str, nn.Parameter],
    X_past: torch.Tensor,
    X_future: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    if (getattr(model, '_meta7_dataset_name', None) == 'FD001'
            and model.__class__.__module__.endswith('Informer')):
        label_len = int(getattr(model, 'label_len', 0))
        X_future = torch.zeros(
            X_future.shape[0], label_len + X_future.shape[1], 1,
            dtype=X_future.dtype, device=X_future.device)
    X_past = X_past.to(device)
    X_future = X_future.to(device)
    with torch.backends.cudnn.flags(enabled=False):
        return functional_call(model, param_dict, (X_past, None, X_future, None))
        # 保留原来的模型结构，但在本次前向传播中临时使用外部提供的参数，而不是使用模型内部保存的参数。
        # 普通优化器可以直接修改模型参数model.parameters()，但原地修改模型参数，无法保留清晰的、可供高阶求导的参数更新计算图
        # MAML需要对参数更新过程本身求导，函数式更新创建新张量param_dict，使用新张量前向传播，就能让验证损失沿着内层更新链反向传播。


def inverse_minmax_torch(x: torch.Tensor, dataset_name: str) -> torch.Tensor:
    """MinMax 反归一化（torch 可微版，与 BasicTrainer_sw 的 scaler.inverse_transform 对齐）。"""
    mn, mx = load_scaler(dataset_name)
    mn = torch.from_numpy(np.asarray(mn).reshape(-1)).float().to(x.device)
    mx = torch.from_numpy(np.asarray(mx).reshape(-1)).float().to(x.device)
    if dataset_name == 'FD001' and x.shape[-1] == 1:
        if mn.numel() != FD001_RAW_RUL_INDEX + 1:
            raise ValueError(
                f"FD001 scaler must have 15 channels; got {mn.numel()}")
        mn = mn[FD001_RAW_RUL_INDEX:FD001_RAW_RUL_INDEX + 1]
        mx = mx[FD001_RAW_RUL_INDEX:FD001_RAW_RUL_INDEX + 1]
    elif x.shape[-1] != mn.numel():
        raise ValueError(
            f"反归一化通道数不匹配: tensor={x.shape[-1]}, scaler={mn.numel()}")
    denom = (mx - mn).clamp_min(1e-7)
    if x.dim() == 3:
        mn = mn.view(1, 1, -1)
        mx = mx.view(1, 1, -1)
        denom = denom.view(1, 1, -1)
    elif x.dim() == 2:
        mn = mn.view(1, -1)
        mx = mx.view(1, -1)
        denom = denom.view(1, -1)
    return x * denom + mn


def _procrustes_transform(points: np.ndarray, reference: np.ndarray):
    """求解把 points 对齐到 reference 的相似变换（旋转 + 缩放 + 平移）。

    返回 (scale, M, m_r)，对齐方式: aligned = scale * (X - m_p) @ M + m_r。
    用原始点作为对应关系，可消除 t-SNE 布局固有的旋转/平移/缩放自由度。
    """
    P = points
    R = reference
    m_p = P.mean(axis=0, keepdims=True)
    m_r = R.mean(axis=0, keepdims=True)
    Pc = P - m_p
    Rc = R - m_r

    U, _, Vt = np.linalg.svd(Pc.T @ Rc)
    M = U @ Vt                       # 正交矩阵（旋转）
    if np.linalg.det(M) < 0:         # 若为反射，修正为纯旋转
        Vt[-1] *= -1
        M = U @ Vt
    Q = Pc @ M
    scale = float(np.sum(Rc * Q) / max(np.sum(Q * Q), 1e-12))
    return scale, M, m_r


def plot_tsne_comparison(
    X_original: np.ndarray,
    X_gen: np.ndarray,
    epoch: int,
    save_dir: str,
    max_samples: int = 500,
    orig_idx: Optional[np.ndarray] = None,
    gen_idx: Optional[np.ndarray] = None,
    pca=None,
    anchor: Optional[np.ndarray] = None,
    seed: int = 3407,
):
    os.makedirs(save_dir, exist_ok=True)

    N_orig = X_original.shape[0]
    N_gen = X_gen.shape[0]
    n_orig_use = min(N_orig, max_samples)
    n_gen_use = min(N_gen, max_samples)

    # 固定采样索引, 跨 epoch 复用
    rng = np.random.default_rng(seed)
    if orig_idx is None or len(orig_idx) != n_orig_use:
        orig_idx = rng.choice(N_orig, n_orig_use, replace=False)
    if gen_idx is None or len(gen_idx) != n_gen_use:
        gen_idx = np.linspace(0, N_gen - 1, n_gen_use, dtype=np.int64)

    X_orig_flat = X_original[orig_idx].reshape(n_orig_use, -1)
    X_gen_flat = X_gen[gen_idx].reshape(n_gen_use, -1)
    combined = np.concatenate([X_orig_flat, X_gen_flat], axis=0)
    labels = np.array([0] * n_orig_use + [1] * n_gen_use)
    n_total = combined.shape[0]

    # PCA 仅用原始数据拟合一次并复用
    if combined.shape[1] > 50:
        if pca is None:
            from sklearn.decomposition import PCA
            pca_n = max(1, min(50, n_orig_use - 1, combined.shape[1]))
            pca = PCA(n_components=pca_n, random_state=seed)
            pca.fit(X_orig_flat)
        combined = pca.transform(combined)

    # 固定 init='pca'(不用 warm-start), 布局可复现
    tsne = TSNE(n_components=2, random_state=seed,
                perplexity=min(_TSNE_PERPLEXITY, n_total - 1), init='pca')
    embedded = tsne.fit_transform(combined)

    # 锚点: 仅原始数据 t-SNE, 用于消旋转/平移/缩放自由度
    if anchor is None and n_orig_use >= 2:
        anchor_tsne = TSNE(n_components=2, random_state=seed,
                           perplexity=min(_TSNE_PERPLEXITY, n_orig_use - 1),
                           init='pca')
        anchor = anchor_tsne.fit_transform(X_orig_flat)

    # Procrustes 对齐: 原始点钉回锚点
    plot_embedded = embedded
    if anchor is not None and anchor.shape == (n_orig_use, 2):
        scale, M, m_r = _procrustes_transform(embedded[labels == 0], anchor)
        plot_embedded = scale * ((embedded - embedded[labels == 0].mean(0)) @ M) + m_r
        plot_embedded[labels == 0] = anchor

    # 绘图
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(plot_embedded[labels == 0, 0], plot_embedded[labels == 0, 1],
               c='#2196F3', alpha=0.5, s=15, label=f'Original (n={n_orig_use})')
    ax.scatter(plot_embedded[labels == 1, 0], plot_embedded[labels == 1, 1],
               c='#FF5722', alpha=0.5, s=15, label=f'Generated (n={n_gen_use})')
    ax.set_title(f't-SNE — Epoch {epoch + 1}')
    ax.legend()
    ax.grid(True, alpha=0.3)

    save_path = os.path.join(save_dir, f'tsne_epoch_{epoch + 1:04d}.png')
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return save_path, orig_idx, gen_idx, pca, plot_embedded, anchor


# MetaCondOptModel
# 封装了可学习的潜变量分布参数 μ/logσ 和冻结的CTD生成器
class MetaCondOptModel(nn.Module):
    def __init__(
        self,
        mu: nn.Parameter,
        log_sigma: nn.Parameter,
        vae: nn.Module,
        ddim: CTD_Mamba_Diff,
        ctd_seq_len: int,
        device: torch.device,
        ddim_grad_steps: int,
        batch_size: int = None,
        fix_noise: bool = True,
        noise_cache_dir: Optional[str] = None,
    ):
        super().__init__()
        self.ctd_seq_len = ctd_seq_len
        self.device = device
        self.batch_size = batch_size
        self.mu = mu
        self.log_sigma = log_sigma
        self.ddim_grad_steps = ddim_grad_steps
        self.fix_noise = fix_noise
        self.noise_cache_dir = noise_cache_dir

        # 运行内缓存: 首轮采样一次, 之后复用
        self._eps_cache: Dict[int, torch.Tensor] = {}
        self._xt_cache: Dict[int, torch.Tensor] = {}

        self.vae = vae
        self.ddim = ddim
        for m in [self.vae, self.ddim]:
            m.eval()
            for p in m.parameters():
                p.requires_grad = False

        # ── 梯度诊断 ──
        self._grad_log: Dict[str, float] = {}
        self._enable_grad_diag: bool = True  # 主开关

        # ── 最新一次生成的中间量缓存（外层按 epoch 存为 npy）──
        self._last_z: Optional[torch.Tensor] = None       # 重参数化 z = μ + σ·ε
        self._last_h_c: Optional[torch.Tensor] = None     # 条件编码 h_z
        self._last_xt: Optional[torch.Tensor] = None      # DDIM 起点噪声 xt

    def _fixed_noise(self, name: str, shape, device: torch.device) -> torch.Tensor:
        """固定噪声: 优先从磁盘加载, 否则采样并存盘, 保证跨运行一致。"""
        if self.noise_cache_dir is None:
            return torch.randn(shape, device=device)
        os.makedirs(self.noise_cache_dir, exist_ok=True)
        path = os.path.join(self.noise_cache_dir, f'{name}_{shape[0]}.npy')
        if os.path.exists(path):
            return torch.from_numpy(np.load(path)).float().to(device)
        arr = torch.randn(shape, device='cpu')
        np.save(path, arr.numpy())
        return arr.to(device)

    def _ddim_sample_with_grad(
        self, h_c: torch.Tensor, num_samples: int,
        store_intermediates: bool = False,
    ) -> torch.Tensor:
        ddim = self.ddim
        L, F = self.ctd_seq_len, ddim.data_dim    # 确定生成形状
        T = ddim.T

        h_c = h_c.to(self.device)
        if h_c.dim() == 2:
            h_c = h_c.unsqueeze(1)

        total_steps = min(self.ddim_grad_steps, T)     # 选择ddim采样的的时间步
        skip = T // total_steps
        ddim_ts = torch.arange(0, T, skip, dtype=torch.long, device=self.device)
        if len(ddim_ts) < total_steps:
            ddim_ts = torch.cat([ddim_ts, torch.tensor([T - 1], device=self.device)])
        ddim_ts = ddim_ts[:total_steps]

        bs = self.batch_size if self.batch_size else num_samples
        all_results = []
        init_xts: List[torch.Tensor] = []   # 每 batch 的 DDIM 起点（供保存）

        # 固定 DDIM 起点 xt   磁盘缓存里
        fixed_xt = None
        if self.fix_noise:
            if num_samples not in self._xt_cache:
                self._xt_cache[num_samples] = self._fixed_noise(
                    'xt', (num_samples, L, F), self.device)
            fixed_xt = self._xt_cache[num_samples]

        for batch_start in range(0, num_samples, bs):
            batch_end = min(batch_start + bs, num_samples)
            B_cur = batch_end - batch_start
            h_c_batch = h_c[batch_start:batch_end]
            h_c_batch = h_c_batch.expand(-1, L, -1)

            if fixed_xt is not None:
                xt = fixed_xt[batch_start:batch_end].clone()
            else:
                xt = torch.randn(B_cur, L, F, device=self.device)
            if store_intermediates:
                init_xts.append(xt.detach().cpu().clone())

            for i in range(len(ddim_ts) - 1, -1, -1):
                t = ddim_ts[i]
                t_tensor = torch.full((B_cur,), t, device=self.device, dtype=torch.long)
                h_t = ddim.time_embedding(t_tensor)
                if h_t.dim() == 2:
                    h_t = h_t.unsqueeze(1).expand(-1, L, -1)
                h_cond = ddim.condition_fusion(torch.cat([h_c_batch, h_t], dim=-1))   # 融合条件编码与时间编码

                if i > 10:   # 调整DDIM可微步数
                    with torch.no_grad():
                        model_output = ddim.noise_predictor(xt, h_cond)
                else:
                    model_output = ddim.noise_predictor(xt, h_cond)
                    # ∂U/∂model_output
                    if self._enable_grad_diag and model_output.requires_grad:
                        def _hook_mo(g, name='dU/d_model_out'):
                            self._grad_log[name] = g.norm().item()
                            return g
                        model_output.register_hook(_hook_mo)    # 梯度诊断

                ab = ddim.alphas_cumprod[t_tensor].view(-1, 1, 1)    # 每个时间步的前向加噪系数 α_t^2
                sqrt_ab = torch.sqrt(ab.clamp(min=1e-8))    # 前向加噪系数
                sqrt_1m_ab = torch.sqrt((1.0 - ab).clamp(min=1e-8))   # 前向噪声系数

                if ddim.prediction_type == 'v':
                    x0 = sqrt_ab * xt - sqrt_1m_ab * model_output
                    eps = sqrt_1m_ab * xt + sqrt_ab * model_output
                else:
                    eps = model_output    # 预测噪声
                    x0 = (xt - sqrt_1m_ab * eps) / sqrt_ab.clamp(min=1e-8)         # 计算得到当前预测x0
                if i > 0:   # DDIM update until the final clean-sample prediction
                    t_prev = ddim_ts[i - 1]
                    ab_prev = ddim.alphas_cumprod[t_prev].view(-1, 1, 1)
                    xt = torch.sqrt(ab_prev.clamp(min=1e-8)) * x0 \
                       + torch.sqrt((1.0 - ab_prev).clamp(min=1e-8)) * eps
                else:
                    xt = x0

                if torch.isnan(xt).any() or torch.isinf(xt).any():
                    raise RuntimeError(
                        f"[DDIM] NaN/Inf at step {i} (t={t.item()}): "
                        f"xt_nan={torch.isnan(xt).sum().item()}, "
                        f"xt_inf={torch.isinf(xt).sum().item()}, "
                        f"model_nan={torch.isnan(model_output).sum().item()}, "
                        f"ab={ab.mean().item():.6f}, "
                        f"mu_norm={self.mu.norm().item():.4f}, "
                        f"sigma_norm={torch.exp(self.log_sigma).norm().item():.4f}"
                    )

            xt = xt * ddim.std_true + ddim.mu_true   # 反归一化到原始数据范围
            xt = torch.clamp(xt, ddim.real_min, ddim.real_max) # clamp
            all_results.append(xt)

        if store_intermediates and init_xts:
            self._last_xt = torch.cat(init_xts, dim=0)
        return torch.cat(all_results, dim=0)

    def generate(self, num_samples: int,
                 store_intermediates: bool = False) -> torch.Tensor:
        # ── 固定模式: 防止外层 meta_model.train() 把 vae/ddim 切回训练模式 ──
        #    eval() 只关闭 Dropout 等随机性，不影响对输入 z 的梯度回传
        self.vae.eval()
        self.ddim.eval()
        self._grad_log.clear()
        sigma = torch.exp(self.log_sigma)
        # 固定 eps(磁盘缓存, 跨运行一致)
        if self.fix_noise and num_samples in self._eps_cache:
            eps = self._eps_cache[num_samples]
        elif self.fix_noise:
            eps = self._fixed_noise('eps', (num_samples, self.mu.shape[0]), self.device)
            self._eps_cache[num_samples] = eps
        else:
            eps = torch.randn(num_samples, self.mu.shape[0], device=self.device)
        z = self.mu + sigma * eps    # 重参数化采样

        if self._enable_grad_diag and z.requires_grad:
            def _hook_z(g, name='dU/dz'):
                self._grad_log[name] = g.norm().item()
                return g
            z.register_hook(_hook_z)    # 记录 ∂U/∂z 的梯度范数 用于梯度诊断

        h_c = self.ddim.condition_encoder(z)

        if self._enable_grad_diag and h_c.requires_grad:
            def _hook_hc(g, name='dU/dh_c'):
                self._grad_log[name] = g.norm().item()
                return g
            h_c.register_hook(_hook_hc)
        if store_intermediates:
            self._last_z = z.detach().cpu()
            self._last_h_c = h_c.detach().cpu()
        return self._ddim_sample_with_grad(    # 执行去噪 生成样本
            h_c, num_samples, store_intermediates=store_intermediates)

class MetaCondOptSampler:
    def __init__(
        self,
        vae: nn.Module,
        ddim: CTD_Mamba_Diff,
        dataset_name: str,
        model_names: List[str],
        ddim_grad_steps: int,
        inner_epochs: int = 2,
        inner_diff_steps: int = -1,               #  >0: 最后多少个 mini-batch 步可微；<=0: 全部步可微
        inner_lr: float = 1e-5,
        inner_batch_size: int = 64,
        inner_early_stop: bool = True,             #  内层早停开关
        inner_reset: bool = True,                  #  内层起点: True 每轮重置到 base；False 每轮从固定随机初始参数开始
        inner_patience: int = 10,                  #  连续无改善 epoch 数
        inner_delta: float = 1e-6,                 #  原始 epoch 损失改善阈值（早停判定）
        inner_optim: str = 'adam',                 #  内层优化器: adam / sgd（sgd 与 meta3 一致）
        inner_beta1: float = 0.9,                  #  内层 Adam β1
        inner_beta2: float = 0.999,                #  内层 Adam β2
        inner_eps: float = 1e-8,                   #  内层 Adam ε
        latent_dim: Optional[int] = None,
        lr_cond: float = 1e-8,
        outer_optim_type: str = 'adam',          #  可切换: adam, sgd, adamw
        use_scheduler: bool = True,               #  ReduceLROnPlateau 开关
        outer_patience: int = 5,                  #  外层早停: 连续无改善 epoch 数
        outer_delta: float = 1e-4,                #  外层早停相对改善阈值
        outer_delta_abs: float = 0.0,             #  外层早停绝对改善下限
        outer_early_stop: bool = True,            #  外层早停开关
        device: str = 'cuda',
        base_dir: str = './evaluator_models',
        conditions: Optional[np.ndarray] = None,
        batch_size: int = None,
        val_cluster_splits: Optional[List[int]] = None,
        # t-SNE 相关
        use_tsne: bool = True,                     #  t-SNE 总开关
        tsne_interval: int = 1,                   #  每隔多少 epoch 画一次 t-SNE
        tsne_max_samples: int = 500,              #  t-SNE 最大样本数
        fix_noise: bool = True,                   #  固定条件采样 eps / DDIM 起点 xt
        seed: int = 3407,                         #  正式运行统一随机种子
    ):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.dataset_name = dataset_name
        self.model_names = model_names
        self.seed = int(seed)
        self.model_tag = '_'.join(model_names)
        self.batch_size = batch_size
        self.inner_epochs = inner_epochs
        # Per-model budget: config wins; otherwise an independent epoch-0 pass
        # calibrates with first-order training before the outer loop starts.
        self._fixed_inner_epochs: Dict[str, int] = {}
        self.inner_diff_steps = inner_diff_steps
        self.inner_lr = inner_lr
        self.inner_batch_size = inner_batch_size
        self.inner_early_stop = inner_early_stop
        self.inner_reset = inner_reset
        self.inner_patience = inner_patience
        self.inner_delta = inner_delta
        if inner_optim not in ('adam', 'sgd'):
            raise ValueError(f"不支持的内层优化器: {inner_optim}，可选: adam, sgd")
        self.inner_optim = inner_optim
        self.inner_beta1 = inner_beta1
        self.inner_beta2 = inner_beta2
        self.inner_eps = inner_eps
        self.lr_cond = lr_cond
        self.outer_optim_type = outer_optim_type
        self.use_scheduler = use_scheduler
        self.outer_patience = outer_patience
        self.outer_delta = outer_delta
        self.outer_delta_abs = outer_delta_abs
        self.outer_early_stop = outer_early_stop
        self.base_dir = os.path.join(base_dir, dataset_name, 'base')
        # ── 固定内层起点文件: 跨运行复用同一份随机初始参数（受 _FIX_RAND_INIT 控制）──
        self._rand_init_path = os.path.join(
            self.base_dir, f'rand_init_{self.model_tag}.pth')
        self.ddim_grad_steps = ddim_grad_steps
        self.ctd_seq_len = getattr(ddim, 'seq_len', None)
        self.val_cluster_splits = val_cluster_splits

        # t-SNE
        self._use_tsne = use_tsne
        self.tsne_interval = tsne_interval
        self.tsne_max_samples = tsne_max_samples
        self.fix_noise = fix_noise
        self._tsne_dir = os.path.join(_FILE_DIR, _OUTPUT_ROOT,
                                      self.dataset_name,
                                      self.model_tag, 'tsne')
        # 固定噪声 eps/xt 磁盘缓存目录(跨运行一致)
        self._noise_cache_dir = os.path.join(
            _FILE_DIR, _OUTPUT_ROOT, self.dataset_name,
            self.model_tag, 'noise')

        if latent_dim is not None:
            self.latent_dim = latent_dim
        elif hasattr(vae, 'latent_dim'):
            self.latent_dim = vae.latent_dim
        else:
            raise ValueError("无法推断 latent_dim")

        # VAE / DDIM 冻结
        self.vae = vae.to(self.device)
        self.ddim = ddim.to(self.device)
        for m in [self.vae, self.ddim]:
            m.eval()
            for p in m.parameters():
                p.requires_grad = False

        # ── 可学习 μ, σ ──
        if conditions is not None:
            init_mu, init_log_sigma = compute_vae_latent_stats(
                self.vae, conditions, self.device)
            self.mu = nn.Parameter(init_mu.to(self.device))
            self.log_sigma = nn.Parameter(init_log_sigma.to(self.device))
        else:
            self.mu = nn.Parameter(torch.zeros(self.latent_dim, device=self.device))
            self.log_sigma = nn.Parameter(torch.zeros(self.latent_dim, device=self.device))

        # ── 梯度诊断 ──
        self._enable_grad_diag: bool = True  # 主开关，由外部覆盖
        self._grad_diag_interval = 1  # 默认每 epoch 打印，由外部覆盖
        self._sampler_grad_log: Dict[str, float] = {}

        print(f"[INFO] MetaCondOptSampler latent_dim={self.latent_dim}, "
              f"inner_epochs={inner_epochs}, inner_diff_steps={inner_diff_steps}, "
              f"inner_lr={inner_lr}, inner_optim={inner_optim}, "
              f"outer_optim={outer_optim_type}")
        print(f"[INFO] 内层采样: 配置固定轮数；未配置时 epoch-0 一阶早停标定，上限 {inner_epochs} epoch，"
              f"每 epoch shuffle 后切片遍历、全覆盖全部样本"
              f"（batch_size={inner_batch_size}）")
        _diff_desc = ('全部内层步可微(全二阶)' if inner_diff_steps <= 0
                      else f'最后 {inner_diff_steps} 个 mini-batch 步可微(截断二阶)')
        print(f"[INFO] 二阶梯度: {_diff_desc}，"
              f"此前步骤 detach 切断(一阶)")
        _opt_desc = (f"Adam(β1={inner_beta1}, β2={inner_beta2}, ε={inner_eps})"
                     if inner_optim == 'adam' else '纯 SGD')
        print(f"[INFO] 内层优化器: {inner_optim} — {_opt_desc} "
              f"（Adam 动量状态 m/v 每轮内层循环重置，可微步经 m_hat/sqrt(v_hat) 回传二阶梯度）")
        print(f"[INFO] 内层早停: 仅用于未配置模型的独立 epoch-0 标定，"
              f"patience={inner_patience} epochs, delta={inner_delta} "
              f"（基于原始 epoch 平均 loss，无 EMA 平滑，适合 Adam）")
        print(f"[INFO] 内层起点: "
              f"{'每轮重置到 base 检查点' if inner_reset else '每轮从固定随机初始参数开始'}")
        print(f"[INFO] 固定随机参数: fix_noise={fix_noise}"
              f"（eps/xt 磁盘缓存, 跨运行一致: {self._noise_cache_dir}）")

        # 下游模型
        self.models: List[nn.Module] = []
        self.model_args: List[argparse.Namespace] = []
        #  固定随机初始参数（inner_reset=False 时每轮内层的起点）
        self._rand_init_states: List[Dict[str, torch.Tensor]] = []
        self.data_seq_lens: List[int] = []
        self.data_pred_lens: List[int] = []
        self.criterion = nn.MSELoss()

        # ── MinMax scaler（反归一化，与 BasicTrainer_sw.test() 的 real_value 对齐）──
        _mn, _mx = load_scaler(dataset_name)
        self._scaler_min = torch.from_numpy(
            np.asarray(_mn).reshape(-1)).float().to(self.device)
        self._scaler_max = torch.from_numpy(
            np.asarray(_mx).reshape(-1)).float().to(self.device)

        # 基础 checkpoint 目录
        os.makedirs(self.base_dir, exist_ok=True)

        # CondOpt 模型 + 外层优化器 + 调度器
        self.meta_model: Optional[MetaCondOptModel] = None
        self.optimizer_cond = None
        self.scheduler_cond = None

        # 训练历史
        self.U_history: List[float] = []
        self.mu_history: List[float] = []
        self.sigma_history: List[float] = []
        self.lr_history: List[float] = []              #  记录学习率变化
        self.val_loss_history: List[List[float]] = []

        # Excel — 输出到 output3
        self._excel_path = os.path.join(
            _FILE_DIR, _OUTPUT_ROOT, dataset_name, self.model_tag,
            'cond_opt_training_log.xlsx')
        os.makedirs(os.path.dirname(self._excel_path), exist_ok=True)
        self._wb = openpyxl.Workbook()
        self._ws = self._wb.active
        self._ws.title = 'CondOptTrainingLog'

        headers = (['Epoch'] + [f'{n}_ValLoss' for n in model_names]
                   + [f'{n}_C0' for n in model_names]
                   + [f'{n}_C1' for n in model_names]
                   + [f'{n}_C2' for n in model_names]
                   + ['U', 'Mean_ValLoss', 'Var_ValLoss',
                      'mu_norm', 'sigma_norm', 'LR'])
        
        self._ws.append(headers)
        self._wb.save(self._excel_path)

        # 存储原始数据引用（用于 t-SNE）
        self._X_original_np: Optional[np.ndarray] = None

        # t-SNE 固定性缓存: 样本索引 / PCA / 锚点
        self._tsne_orig_idx: Optional[np.ndarray] = None
        self._tsne_gen_idx: Optional[np.ndarray] = None
        self._tsne_pca = None
        self._tsne_anchor: Optional[np.ndarray] = None

    # ═══ 模型构建 ═══════════════════════════════════════════

    def _load_config(self, model_name: str) -> configparser.ConfigParser:
        """加载配置文件；MLP 返回 None（无配置）。"""
        if model_name == 'MLP':
            return None
        config_path = os.path.join('configs', self.dataset_name, f'{model_name}.conf')
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"配置文件不存在: {config_path}")
        cfg = configparser.ConfigParser()
        cfg.read(config_path, encoding='utf-8')
        if self.dataset_name == 'FD001':
            cfg.set('model', 'enc_in', '14')
            cfg.set('model', 'dec_in', '1')
            cfg.set('model', 'c_out', '1')
        return cfg

    def _build_args(self, cfg: Optional[configparser.ConfigParser],
                    model_name: str) -> argparse.Namespace:
        parser = argparse.ArgumentParser(description='MetaCondOptSampler')

        if model_name == 'MLP':
            # MLP 使用内置默认值
            parser.add_argument('--task_name', type=str, default='long_term_forecast')
            parser.add_argument('--model', type=str, default='MLP')
            parser.add_argument('--dataset', type=str, default=self.dataset_name)
            parser.add_argument('--device', type=str, default=str(self.device))
            parser.add_argument('--seq_len', type=int, default=MLP_DEFAULTS['seq_len'])
            parser.add_argument('--pred_len', type=int, default=MLP_DEFAULTS['pred_len'])
            parser.add_argument('--enc_in', type=int, default=MLP_DEFAULTS['enc_in'])
            parser.add_argument('--batch_size', type=int, default=MLP_DEFAULTS['batch_size'])
            parser.add_argument('--lr_init', type=float, default=MLP_DEFAULTS['lr_init'])
            parser.add_argument('--epochs', type=int, default=MLP_DEFAULTS['epochs'])
            parser.add_argument('--early_stop_patience', type=int,
                                default=MLP_DEFAULTS['early_stop_patience'])
            parser.add_argument('--hidden_dim', type=int, default=MLP_DEFAULTS['hidden_dim'])
            parser.add_argument('--num_layers', type=int, default=MLP_DEFAULTS['num_layers'])
            parser.add_argument('--seed', type=int, default=3407)
            parser.add_argument('--loss_func', type=str, default='mse')
            args = parser.parse_args([])
            return args

        task_name = cfg.get('train', 'task_name', fallback='long_term_forecast')

        parser.add_argument('--task_name', type=str, default=task_name)
        parser.add_argument('--is_training', type=int, default=1)
        parser.add_argument('--model_id', type=str, default=f'{self.dataset_name}_{model_name}')
        parser.add_argument('--model', type=str, default=model_name)
        parser.add_argument('--dataset', type=str, default=self.dataset_name)
        parser.add_argument('--mode', type=str, default='Train')
        parser.add_argument('--optim', type=str, default=cfg.get('train', 'optim', fallback='adam'))
        parser.add_argument('--device', type=str, default=str(self.device))

        parser.add_argument('--seq_len', type=int, default=cfg.getint('data', 'seq_len'))
        parser.add_argument('--pred_len', type=int, default=cfg.getint('data', 'pred_len'))
        parser.add_argument('--label_len', type=int, default=cfg.getint('data', 'label_len', fallback=48))
        parser.add_argument('--val_ratio', type=float, default=cfg.getfloat('data', 'val_ratio', fallback=0.2))
        parser.add_argument('--test_ratio', type=float, default=cfg.getfloat('data', 'test_ratio', fallback=0.2))
        parser.add_argument('--normalizer', type=str, default=cfg.get('data', 'normalizer', fallback='max01'))
        parser.add_argument('--stamp', type=lambda x: x.lower() == 'true',
                            default=cfg.get('data', 'stamp', fallback='False'))
        parser.add_argument('--freq', type=str, default=cfg.get('data', 'freq', fallback='h'))

        parser.add_argument('--top_k', type=int, default=cfg.getint('model', 'top_k', fallback=5))
        parser.add_argument('--num_kernels', type=int, default=cfg.getint('model', 'num_kernels', fallback=6))
        parser.add_argument('--enc_in', type=int, default=cfg.getint('model', 'enc_in', fallback=1))
        parser.add_argument('--dec_in', type=int, default=cfg.getint('model', 'dec_in', fallback=1))
        parser.add_argument('--c_out', type=int, default=cfg.getint('model', 'c_out', fallback=1))
        parser.add_argument('--d_model', type=int, default=cfg.getint('model', 'd_model', fallback=512))
        # LSTM 复杂度旋钮（mLSTM 使用）
        parser.add_argument('--lstm_hidden', type=int, default=cfg.getint('model', 'lstm_hidden', fallback=64))
        parser.add_argument('--lstm_layers', type=int, default=cfg.getint('model', 'lstm_layers', fallback=1))
        parser.add_argument('--lstm_dropout', type=float, default=cfg.getfloat('model', 'lstm_dropout', fallback=0.1))
        parser.add_argument('--n_heads', type=int, default=cfg.getint('model', 'n_heads', fallback=8))
        parser.add_argument('--d_ff', type=int, default=cfg.getint('model', 'd_ff', fallback=2048))
        parser.add_argument('--moving_avg', type=int, default=cfg.getint('model', 'moving_avg', fallback=25))
        parser.add_argument('--factor', type=int, default=cfg.getint('model', 'factor', fallback=3))
        parser.add_argument('--embed', type=str, default=cfg.get('model', 'embed', fallback='timeF'))
        parser.add_argument('--dropout', type=float, default=cfg.getfloat('model', 'dropout', fallback=0.1))
        parser.add_argument('--timeenc', type=int, default=cfg.getint('model', 'timeenc', fallback=1))
        parser.add_argument('--e_layers', type=int, default=cfg.getint('model', 'e_layers', fallback=2))
        parser.add_argument('--d_layers', type=int, default=cfg.getint('model', 'd_layers', fallback=1))
        parser.add_argument('--column_wise', type=lambda x: x.lower() == 'true',
                            default=cfg.get('model', 'column_wise', fallback='False'))
        parser.add_argument('--output_attention', action='store_true', default=False)
        parser.add_argument('--activation', type=str, default='gelu')
        parser.add_argument('--distil', action='store_false', default=True)

        parser.add_argument('--test_action', action='store_true', default=False)
        parser.add_argument('--loss_func', type=str, default=cfg.get('train', 'loss_func', fallback='mse'))
        parser.add_argument('--seed', type=int, default=cfg.getint('train', 'seed', fallback=3407))
        parser.add_argument('--batch_size', type=int, default=cfg.getint('train', 'batch_size', fallback=32))
        parser.add_argument('--epochs', type=int, default=cfg.getint('train', 'epochs', fallback=50))
        parser.add_argument('--lr_init', type=float, default=cfg.getfloat('train', 'lr_init', fallback=1e-4))
        parser.add_argument('--weight_decay', type=float, default=cfg.getfloat('train', 'weight_decay', fallback=0.0))
        parser.add_argument('--lr_decay', type=eval, default=cfg.get('train', 'lr_decay', fallback='False'))
        parser.add_argument('--lr_decay_rate', type=float, default=cfg.getfloat('train', 'lr_decay_rate', fallback=0.1))
        parser.add_argument('--lr_decay_step', type=str, default=cfg.get('train', 'lr_decay_step', fallback='5,20,40,70'))
        parser.add_argument('--early_stop', type=eval, default=cfg.get('train', 'early_stop', fallback='True'))
        parser.add_argument('--early_stop_patience', type=int, default=cfg.getint('train', 'early_stop_patience', fallback=10))
        parser.add_argument('--grad_norm', type=eval, default=cfg.get('train', 'grad_norm', fallback='False'))
        parser.add_argument('--max_grad_norm', type=int, default=cfg.getint('train', 'max_grad_norm', fallback=5))
        parser.add_argument('--teacher_forcing', type=eval, default=cfg.get('train', 'teacher_forcing', fallback='False'))
        parser.add_argument('--tf_decay_steps', type=int, default=cfg.getint('train', 'tf_decay_steps', fallback=2000))
        parser.add_argument('--real_value', type=eval, default=cfg.get('train', 'real_value', fallback='False'))

        parser.add_argument('--mae_thresh', type=eval, default=cfg.get('test', 'mae_thresh', fallback='None'))
        parser.add_argument('--mape_thresh', type=float, default=cfg.getfloat('test', 'mape_thresh', fallback=0.0))
        parser.add_argument('--log_step', type=int, default=cfg.getint('log', 'log_step', fallback=5))

        parser.add_argument('--use_gpu', type=bool, default=True)
        parser.add_argument('--gpu', type=int, default=0)
        parser.add_argument('--use_multi_gpu', action='store_true', default=False)
        parser.add_argument('--devices', type=str, default='0,1,2,3')
        parser.add_argument('--horizon', type=int, default=cfg.getint('data', 'horizon', fallback=16))

        args = parser.parse_args([])
        args.ktype = cfg.get('train', 'ktype', fallback='normal')
        args.noise_ratio = cfg.getfloat('train', 'noise_ratio', fallback=0)

        current_time = datetime.now().strftime('%Y%m%d%H%M%S')
        args.log_dir = os.path.join(_FILE_DIR, 'cond_opt_logs',
                                    self.dataset_name, model_name, current_time)
        return args

    def _build_model(self, args: argparse.Namespace, model_name: str,
                     quiet: bool = False) -> nn.Module:
        if model_name == 'MLP':
            seq_len = getattr(args, 'seq_len', 96)
            pred_len = getattr(args, 'pred_len', 96)
            enc_in = getattr(args, 'enc_in', None)
            if enc_in is None:
                enc_in = self._infer_enc_in()
            hidden_dim = getattr(args, 'hidden_dim', 256)
            num_layers = getattr(args, 'num_layers', 3)
            return SimpleMLP(seq_len, pred_len, enc_in, hidden_dim, num_layers)
        elif model_name in EXP_MODELS:
            task_name = getattr(args, 'task_name', 'long_term_forecast')
            ExpClass = TASK_MAP.get(task_name, Exp_Long_Term_Forecast)
            if quiet:
                with redirect_stdout(StringIO()):
                    exp = ExpClass(args)
            else:
                exp = ExpClass(args)
            return exp.model
        elif model_name in STANDALONE_MODELS:
            return STANDALONE_MODELS[model_name](args)
        else:
            raise ValueError(f"不支持的模型: {model_name}")

    def _infer_enc_in(self) -> int:
        """从原始数据推断特征维数。"""
        if self._X_original_np is not None:
            return self._X_original_np.shape[-1]
        return 1

    def _param_init(self, model: nn.Module, model_name: str):
        if model_name == 'TimeMixer' or model_name == 'MLP':
            return
        for p in model.parameters():
            if p.dim() > 1:
                nn.init.kaiming_uniform_(p, mode='fan_in', nonlinearity='relu')
            else:
                nn.init.uniform_(p)
        if model_name == 'MICN':
            with torch.no_grad():
                model.regression.weight.fill_(1.0 / model.seq_len)

    def prepare_models(self, X_original):
        self._X_original_np = (X_original if isinstance(X_original, np.ndarray)
                               else X_original.numpy())
        self.models.clear()
        self.model_args.clear()
        self.data_seq_lens.clear()
        self.data_pred_lens.clear()
        self._rand_init_states.clear()

        rand_init_loaded = None
        if _FIX_RAND_INIT and os.path.exists(self._rand_init_path):
            rand_init_loaded = torch.load(self._rand_init_path, map_location='cpu')    # 加载共同起点
            print(f"[INFO] 内层起点: 加载固定初始参数 "
                  f"{self._rand_init_path}（跨运行一致）")

        for model_name in self.model_names:
            cfg = self._load_config(model_name)
            configured_epochs = (cfg.getint('meta', 'inner_epochs', fallback=None)
                                 if cfg is not None else None)
            if configured_epochs is not None:
                if configured_epochs < 1:
                    raise ValueError(f'{model_name}: [meta] inner_epochs must be positive')
                previous = self._fixed_inner_epochs.get(model_name)
                if previous is not None and previous != configured_epochs:
                    raise ValueError(f'{model_name}: checkpoint/config inner epoch mismatch')
                self._fixed_inner_epochs[model_name] = configured_epochs
            budget = self._fixed_inner_epochs.get(model_name)
            print(f'[InnerBudget] {model_name}: '
                  + (f'fixed={budget}' if budget is not None
                     else f'calibrate once, cap={self.inner_epochs}'))
            args = self._build_args(cfg, model_name)
            # The command-line seed is the experiment seed of record.  Dataset
            # config files contain historical seeds and must not silently
            # override a formal run (for example FD001 previously used 12).
            args.seed = self.seed
            # MLP 的 enc_in 在 _build_model 中从数据推断
            self.model_args.append(args)

            seq_len = getattr(args, 'seq_len', 96)
            pred_len = getattr(args, 'pred_len', 96)
            if model_name == 'MLP':
                # enc_in 提前注入
                enc_in = self._infer_enc_in()
                args.enc_in = enc_in
                L = self._X_original_np.shape[1]
                seq_len = max(1, min(seq_len, L - 1))
                pred_len = max(1, L - seq_len)
                args.seq_len = seq_len
                args.pred_len = pred_len
            else:
                seq_len = cfg.getint('data', 'seq_len')
                pred_len = cfg.getint('data', 'pred_len')
            if self.dataset_name in ('AirQuality(bj)', 'AirQuality(Italian)'):
                expected_dim = self._infer_enc_in()
                configured_dims = {
                    'enc_in': int(args.enc_in),
                    'dec_in': int(args.dec_in),
                    'c_out': int(args.c_out),
                }
                wrong_dims = {
                    name: value for name, value in configured_dims.items()
                    if value != expected_dim
                }
                if wrong_dims:
                    raise ValueError(
                        f"{self.dataset_name}/{model_name} 下游通道配置错误: "
                        f"数据需要 {expected_dim}/{expected_dim}/{expected_dim}，"
                        f"实际 enc_in/dec_in/c_out="
                        f"{args.enc_in}/{args.dec_in}/{args.c_out}")
            self.data_seq_lens.append(seq_len)
            self.data_pred_lens.append(pred_len)

            set_seed(args.seed)
            model = self._build_model(args, model_name).to(self.device)
            model._meta7_dataset_name = self.dataset_name
            self._param_init(model, model_name)
            #  保存固定随机初始参数: inner_reset=False 时每轮内层都从这个起点开始
            self._rand_init_states.append({
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()})
            self.models.append(model)

        # ── 用磁盘上的固定初始参数覆盖本次随机初始化；首次运行时保存一份 ──
        if rand_init_loaded is not None:
            self._rand_init_states = [
                {k: v.clone() for k, v in sd.items()}
                for sd in rand_init_loaded]
            print(f"[INFO] 内层起点已覆盖为固定初始参数"
                  f"（{len(self._rand_init_states)} 个模型）")
        elif _FIX_RAND_INIT:
            torch.save(self._rand_init_states, self._rand_init_path)
            print(f"[INFO] 已保存固定随机初始参数: {self._rand_init_path}"
                  f"（之后每次运行将复用，想重置请删除该文件）")

        # MICN 的趋势回归使用单位行和初始化；只覆盖回归权重，其他参数
        # 继续复用磁盘上的固定随机起点，以保证内层和下游验证可比较。
        for i, model_name in enumerate(self.model_names):
            if model_name == 'MICN':
                self._rand_init_states[i]['regression.weight'].fill_(
                    1.0 / self.model_args[i].seq_len)

        for i, name in enumerate(self.model_names):
            a = self.model_args[i]
            print(f"[INFO] {name} | seq_len={self.data_seq_lens[i]}, "
                  f"pred_len={self.data_pred_lens[i]}"
                  f" | lr={a.lr_init}, epochs={a.epochs}, "
                  f"patience={a.early_stop_patience}")

        self._ensure_base_checkpoints(X_original)
        self._build_meta_model()

    # ═══ 外层优化器 + 调度器 ═══════════════════════════════

    def _build_meta_model(self):    # 构建 CondOpt 模型 + 外层优化器 + 调度器
        self.meta_model = MetaCondOptModel(
            mu=self.mu, log_sigma=self.log_sigma,
            vae=self.vae, ddim=self.ddim,
            ctd_seq_len=self.ctd_seq_len,
            device=self.device,
            ddim_grad_steps=self.ddim_grad_steps,
            batch_size=self.batch_size,
            fix_noise=self.fix_noise,
            noise_cache_dir=self._noise_cache_dir,
        ).to(self.device)
        self.meta_model._enable_grad_diag = self._enable_grad_diag

        params = [self.meta_model.mu, self.meta_model.log_sigma]
        opt_type = self.outer_optim_type.lower()
        if opt_type == 'adam':
            self.optimizer_cond = optim.Adam(params, lr=self.lr_cond)
        elif opt_type == 'adamw':
            self.optimizer_cond = optim.AdamW(params, lr=self.lr_cond)
        elif opt_type == 'sgd':
            self.optimizer_cond = optim.SGD(params, lr=self.lr_cond, momentum=0.9)
        else:
            raise ValueError(f"不支持的外层优化器: {opt_type}，可选: adam, adamw, sgd")

        #  ReduceLROnPlateau 调度器（可开关）
        if self.use_scheduler:
            self.scheduler_cond = optim.lr_scheduler.ReduceLROnPlateau(    #随着val_loss下降而调整lr
                self.optimizer_cond,
                mode='min',
                factor=0.5,
                patience=5,
                verbose=True,
                threshold=0.0001,
                threshold_mode='rel',
                cooldown=0,
                min_lr=1e-7,
                eps=1e-8,
            )
        else:
            self.scheduler_cond = None
        print(f"[INFO] 外层优化器: {opt_type}, lr={self.lr_cond}, "
              f"scheduler={'ReduceLROnPlateau' if self.use_scheduler else 'None'}")

    def _inverse_scale(self, x: torch.Tensor) -> torch.Tensor:
        """可微反归一化（缓存 scaler 参数）。"""
        mn = self._scaler_min.to(x.device)
        mx = self._scaler_max.to(x.device)
        if self.dataset_name == 'FD001' and x.shape[-1] == 1:
            mn = mn.reshape(-1)[FD001_RAW_RUL_INDEX:FD001_RAW_RUL_INDEX + 1]
            mx = mx.reshape(-1)[FD001_RAW_RUL_INDEX:FD001_RAW_RUL_INDEX + 1]
        denom = (mx - mn).clamp_min(1e-7)
        if x.dim() == 3:
            mn = mn.view(1, 1, -1)
            mx = mx.view(1, 1, -1)
            denom = denom.view(1, 1, -1)
        elif x.dim() == 2:
            mn = mn.view(1, -1)
            mx = mx.view(1, -1)
            denom = denom.view(1, -1)
        return x * denom + mn

    @staticmethod
    def _target_for(model: nn.Module, target: torch.Tensor) -> torch.Tensor:
        return target

    def _base_path(self, model_name: str) -> str:
        return os.path.join(self.base_dir, f'{model_name}.pth')

    def _ensure_base_checkpoints(self, X_original_np):
        X_original = (torch.from_numpy(X_original_np).float()
                      if isinstance(X_original_np, np.ndarray)
                      else X_original_np.float())
        os.makedirs(self.base_dir, exist_ok=True)
        for i, model_name in enumerate(self.model_names):
            base_path = self._base_path(model_name)
            if os.path.exists(base_path):
                continue
            args = self.model_args[i]
            model = self.models[i]
            model.train()

            split = self.data_seq_lens[i]
            pred_len = self.data_pred_lens[i]
            L = X_original.shape[1]
            if split + pred_len > L:
                raise ValueError(
                    f"[Basetrain:{model_name}] 窗口长度不足: seq_len={split} + "
                    f"pred_len={pred_len} > 数据长度 {L}，请检查 seq_len/pred_len 配置")
            batch_size = getattr(args, 'batch_size', None)
            N = X_original.shape[0]
            bs = batch_size if batch_size and batch_size < N else N
            optimizer = optim.Adam(model.parameters(), lr=args.lr_init)

            best_loss = float('inf')
            wait = 0
            for epoch in range(args.epochs):
                epoch_loss = 0.0
                perm = torch.randperm(N)
                for start in range(0, N, bs):
                    end = min(start + bs, N)
                    idx = perm[start:end]
                    X_past, target = split_supervised_window(
                        X_original[idx], split, pred_len, self.dataset_name)
                    X_past = X_past.to(self.device)
                    target = target.to(self.device)
                    pred = model_predict(model, X_past, target, self.device)
                    _require_matching_prediction(pred, target,
                                                 f'Basetrain:{model_name}')
                    loss = self.criterion(pred, target)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    epoch_loss += loss.item() * (end - start)
                loss_value = epoch_loss / N
                if loss_value < best_loss - 1e-6:
                    best_loss = loss_value
                    wait = 0
                    torch.save(model.state_dict(), base_path)
                else:
                    wait += 1
                if (epoch + 1) % 10 == 0 or epoch == 0:
                    print(f"[Basetrain:{model_name}] Epoch:{epoch+1}/{args.epochs}, "
                          f"loss={loss_value:.6f}")
                if wait >= args.early_stop_patience:
                    print(f"[Basetrain:{model_name}] 早停于 epoch {epoch+1}")
                    break

            if os.path.exists(base_path):
                model.load_state_dict(torch.load(base_path, map_location=self.device))
        # 恢复内层起点: reset=True 加载 base checkpoint；否则恢复固定随机初始参数
        for i, model_name in enumerate(self.model_names):
            if self.inner_reset:
                base_path = self._base_path(model_name)
                if os.path.exists(base_path):
                    self.models[i].load_state_dict(
                        torch.load(base_path, map_location=self.device))
            else:
                self.models[i].load_state_dict(self._rand_init_states[i])

    def _adam_step(
        self,
        g: torch.Tensor,
        m: torch.Tensor,
        v: torch.Tensor,
        t: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """单步 Adam 更新量（保留计算图，供二阶梯度回传）。

        返回 (m_new, v_new, step)，其中 step = m_hat / sqrt(v_hat + ε)。
        注意: ε 必须放在 sqrt 内——若写成 sqrt(v_hat)+ε，当 v_hat=0 时
        sqrt 的二阶导数是 1/(2·sqrt(0))=inf，double backward 会 NaN
        （典型触发: 单特征 LayerNorm 梯度恒 0）。
        t 为当前内层循环的全局步数（用于偏差修正），每轮内层循环从 1 开始。
        """
        bc1 = max(1.0 - self.inner_beta1 ** t, 1e-12)
        bc2 = max(1.0 - self.inner_beta2 ** t, 1e-12)
        m_new = self.inner_beta1 * m + (1.0 - self.inner_beta1) * g
        v_new = self.inner_beta2 * v + (1.0 - self.inner_beta2) * g * g
        m_hat = m_new / bc1
        v_hat = v_new / bc2
        step = m_hat / torch.sqrt(v_hat + self.inner_eps)
        return m_new, v_new, step

    def _save_inner_budgets(self) -> None:
        budget_path = os.path.join(
            os.path.dirname(self._excel_path), 'inner_budgets.json')
        with open(budget_path, 'w', encoding='utf-8') as budget_file:
            json.dump(self._fixed_inner_epochs, budget_file, indent=2)

    def _calibrate_inner_budget(      # 独立训练返回确定的内层轮次
        self,
        model: nn.Module,
        X_train: torch.Tensor,
        seq_len: int,
        pred_len: int,
        model_name: str,
        shuffle_seed: int = _INNER_SHUFFLE_SEED,
    ) -> int:
        calibration_model = copy.deepcopy(model).to(self.device)     # 创建元模型副本
        calibration_model.train()
        calibration_state = {
            **dict(calibration_model.named_parameters()),
            **dict(calibration_model.named_buffers()),
        }
        if self.inner_optim == 'adam':    # 优化器
            optimizer = optim.Adam(
                calibration_model.parameters(), lr=self.inner_lr,
                betas=(self.inner_beta1, self.inner_beta2), eps=self.inner_eps)
        else:
            optimizer = optim.SGD(
                calibration_model.parameters(), lr=self.inner_lr)

        N_train = X_train.shape[0]
        shuffle_gen = torch.Generator()
        shuffle_gen.manual_seed(shuffle_seed)
        best_inner_loss = float('inf')
        inner_wait = 0
        completed = 0
        last_loss = float('nan')

        for ep in range(self.inner_epochs):
            perm = torch.randperm(N_train, generator=shuffle_gen)
            epoch_loss_sum = 0.0
            for start in range(0, N_train, self.inner_batch_size):
                end = min(start + self.inner_batch_size, N_train)
                batch_x = X_train[perm[start:end]]
                X_past, target = split_supervised_window(
                    batch_x, seq_len, pred_len, self.dataset_name)
                X_past = X_past.to(self.device)
                target = target.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                pred = functional_model_predict(       
                    calibration_model, calibration_state, 
                    X_past, target, self.device)
                _require_matching_prediction(
                    pred, target, f'InnerBudget:{model_name}')
                loss = self.criterion(pred, target)
                loss.backward()
                optimizer.step()
                epoch_loss_sum += loss.detach().item() * (end - start)

            completed = ep + 1
            last_loss = epoch_loss_sum / N_train
            if last_loss < best_inner_loss - self.inner_delta:
                best_inner_loss = last_loss
                inner_wait = 0
            else:
                inner_wait += 1
            if self.inner_early_stop and inner_wait >= self.inner_patience:
                break

        reason = ('early_stop' if completed < self.inner_epochs
                  else 'cap_reached')
        print(f'[InnerBudget:epoch0] {model_name}: calibrated={completed}, '
              f'reason={reason}, train_loss={last_loss:.8e}; '
              'calibration graph discarded')
        del optimizer, calibration_model
        torch.cuda.empty_cache()
        return completed

    def _calibrate_missing_inner_budgets(   
        self,
        X_original: torch.Tensor,
        num_gen_samples: int,
    ) -> None:
        missing = [name for name in self.model_names
                   if name not in self._fixed_inner_epochs]     # 找到没有确定内层轮次的模型
        if not missing:
            return

        self.meta_model.eval()
        with torch.no_grad():
            X_epoch0 = self.meta_model.generate(num_gen_samples).detach()     # 生成epoch0的校准数据
        calibration_dir = os.path.join(
            _FILE_DIR, _OUTPUT_ROOT, self.dataset_name, self.model_tag)
        os.makedirs(calibration_dir, exist_ok=True)
        calibration_path = os.path.join(
            calibration_dir, 'cond_opt_gen_epoch_0.npy')
        np.save(calibration_path, X_epoch0.cpu().numpy())     # 保存生成的校准epoch0数据
        X_train = torch.cat(
            [X_original.to(self.device), X_epoch0], dim=0).detach()
        print(f'[InnerBudget:epoch0] generated detached calibration data: '
              f'{tuple(X_epoch0.shape)} -> {calibration_path}')

        for i, model_name in enumerate(self.model_names):    
            if model_name not in missing:
                continue     # 便利模型，跳过已经有固定内层轮次的模型
            devices = ([self.device.index if self.device.index is not None
                        else torch.cuda.current_device()]
                       if self.device.type == 'cuda' else [])
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(_INNER_SHUFFLE_SEED)
                for device_index in devices:
                    torch.cuda.default_generators[device_index].manual_seed(
                        _INNER_SHUFFLE_SEED)
                budget = self._calibrate_inner_budget(     # 单独训练，确定当前模型的训练轮数
                    self.models[i], X_train,
                    self.data_seq_lens[i], self.data_pred_lens[i], model_name)
            self._fixed_inner_epochs[model_name] = budget
            self._save_inner_budgets()

        del X_train, X_epoch0
        torch.cuda.empty_cache()

    def _maml_inner_loop(
        self,
        model: nn.Module,
        X_train: torch.Tensor,
        val_data: torch.Tensor,
        seq_len: int,
        pred_len: int,
        shuffle_seed: Optional[int] = None,
        model_name: Optional[str] = None,
    ) -> Tuple[torch.Tensor, float, List[float]]:
        if model_name is None:
            model_name = self.model_names[self.models.index(model)]   # 获取当前模型的名称
        budget = self._fixed_inner_epochs.get(model_name)   # 获取当前模型的内层训练轮数
        if budget is None:
            raise RuntimeError(
                f'{model_name}: inner budget was not calibrated before the outer loop')
        devices = ([self.device.index if self.device.index is not None
                    else torch.cuda.current_device()]
                   if self.device.type == 'cuda' else [])
        
        # 保存当前 CPU/GPU 随机状态，退出时恢复。
        # 因此内层训练虽然会使用随机数，但不会推进外层代码的随机数状态
        with torch.random.fork_rng(devices=devices):     
            torch.random.default_generator.manual_seed(
                shuffle_seed if shuffle_seed is not None else _INNER_SHUFFLE_SEED)
            for device_index in devices:
                torch.cuda.default_generators[device_index].manual_seed(
                    shuffle_seed if shuffle_seed is not None else _INNER_SHUFFLE_SEED)
                
            result = self._maml_inner_loop_impl(
                model, X_train, val_data, seq_len, pred_len, shuffle_seed,
                epoch_limit=budget,
                early_stop=False)   # 真正的内层训练循环，使用固定轮数
        completed = int(self._inner_grad_log_last['n_epochs'])   # 获取实际完成的内层训练轮数
        print(f'[InnerFixed] {model_name}: epochs={completed}, '
              f'steps={int(self._inner_grad_log_last["n_total_steps"])}, '
              f'train_loss={self._inner_grad_log_last["last_epoch_loss"]:.8e}')
        self._save_inner_budgets()
        return result 

    def _maml_inner_loop_impl(
        self,
        model: nn.Module,
        X_train: torch.Tensor,
        val_data: torch.Tensor,
        seq_len: int,
        pred_len: int,
        shuffle_seed: Optional[int] = None,
        epoch_limit: Optional[int] = None,
        early_stop: bool = False,   # 关闭内层早停
    ) -> Tuple[torch.Tensor, float, List[float]]:
        model_label = model.__class__.__name__   # 获取模型类名

        epoch_limit = self.inner_epochs if epoch_limit is None else epoch_limit   # 获取内层训练轮数
        if epoch_limit < 1:
            raise ValueError('Inner epoch limit must be positive')
        N_train = X_train.shape[0]    # 获取训练样本数量
        param_dict = {name: param for name, param in model.named_parameters()}   # 获取模型参数字典
        buffer_dict = {name: buf for name, buf in model.named_buffers()}     # 获取模型缓冲区字典
        params = list(model.parameters())    # 建立参数列表

        # Adam 动量状态（每轮内层循环重置)
        # 标准优化器通常进行原地参数更新，不适合保留完整的可微参数更新链
        use_adam = (self.inner_optim == 'adam')
        m_list = ([torch.zeros_like(p) for p in params]
                  if use_adam else [None] * len(params))
        v_list = ([torch.zeros_like(p) for p in params]
                  if use_adam else [None] * len(params))
        adam_t = 0

        inner_losses: List[float] = []          # 每个完整 epoch 的平均训练 loss
        epoch_losses: List[torch.Tensor] = []   # 当前 epoch 内每步 loss（GPU 张量，避免逐步同步）

        # 梯度诊断：记录首/尾步梯度统计
        _inner_grad_log: Dict[str, float] = {}
        total_params = len(params)

        # 内层早停
        best_inner_loss = float('inf')
        inner_wait = 0

        total_step = 0
        n_epochs_done = 0

        # 按真实 mini-batch step 计数。正数表示只对最后 N 步保留二阶图；
        # 前面的步骤照常更新参数和 Adam 状态，但 detach 后不进入 meta 梯度链。
        steps_per_epoch = (N_train + self.inner_batch_size - 1) // self.inner_batch_size
        planned_total_steps = epoch_limit * steps_per_epoch
        diff_step_count = (planned_total_steps if self.inner_diff_steps <= 0
                           else min(self.inner_diff_steps, planned_total_steps))   # 保留多少个可微更新步骤
        diff_start_step = planned_total_steps - diff_step_count
        # 二阶窗口之前只需要得到参数和优化器状态的数值，不需要把输入连接到生成器。
        # detach() 共享底层数据，不会额外复制完整训练集。
        X_train_nondiff = X_train.detach()
        print(f'[InnerDiffWindow] total_steps={planned_total_steps}, '
              f'second_order_steps={diff_step_count}, '
              f'range={diff_start_step + 1}-{planned_total_steps} (1-based)')

        # 固定种子生成器: 每次外层 epoch 用相同 shuffle 序列(消除内层随机性)
        shuffle_gen = torch.Generator()
        if shuffle_seed is not None:
            shuffle_gen.manual_seed(shuffle_seed)

        for ep in range(epoch_limit):
            n_epochs_done += 1
            perm = torch.randperm(N_train, generator=shuffle_gen)
            epoch_losses.clear()

            for step_in_epoch in range(steps_per_epoch):
                start = step_in_epoch * self.inner_batch_size
                end = min(start + self.inner_batch_size, N_train)   # 计算当前batch范围
                if start >= N_train: 
                    break
                idx = perm[start:end]    # 获取当前batch的索引
                differentiable = (total_step >= diff_start_step)   # 是否保留二阶梯度链
                train_source = X_train if differentiable else X_train_nondiff
                batch_x = train_source[idx]    # 最后 N 步使用原始输入，保留到生成器的梯度链
                X_past, target = split_supervised_window(
                    batch_x, seq_len, pred_len, self.dataset_name)
                X_past = X_past.to(self.device)
                target = target.to(self.device)

                pred = functional_model_predict(model,
                                                {**param_dict, **buffer_dict},
                                                X_past, target, self.device)
                _require_matching_prediction(
                    pred, target, f'InnerTrain:{model_label}')   # 检查预测和目标形状是否匹配
                train_loss = self.criterion(pred, target)   # 计算当前batch的训练loss
 
                if use_adam:
                    adam_t += 1
                if differentiable:
                    # 计算trainloss关于参数的梯度，并保留梯度的计算图，后续对梯度再求导
                    grads = torch.autograd.grad(train_loss, params,
                                                create_graph=True,
                                                allow_unused=True)
                    new_params = []
                    new_m, new_v = [], []
                    for p, g, m, v in zip(params, grads, m_list, v_list):   # 遍历参数、梯度、动量状态
                        if g is not None:
                            if use_adam:
                                m_new, v_new, step = self._adam_step(
                                    g, m, v, adam_t)    # 计算Adam更新量
                                new_m.append(m_new)
                                new_v.append(v_new)
                            else:
                                step = g
                                new_m.append(None)
                                new_v.append(None)
                            new_params.append(p - self.inner_lr * step)   # 更新参数
                        else:
                            new_params.append(p)
                            new_m.append(m)
                            new_v.append(v)   # 没有梯度的参数保持不变
                else:
                    # 前段仍需计算模型的一阶梯度；只有参数和 Adam 数值更新不建图。
                    grads = torch.autograd.grad(train_loss, params,
                                                create_graph=False,
                                                allow_unused=True)
                    new_params = []
                    new_m, new_v = [], []
                    with torch.no_grad():
                        for p, g, m, v in zip(params, grads, m_list, v_list):
                            if g is not None:
                                if use_adam:
                                    m_new, v_new, step = self._adam_step(
                                        g, m, v, adam_t)   # 计算Adam更新量
                                    new_m.append(m_new)
                                    new_v.append(v_new)
                                else:
                                    step = g
                                    new_m.append(None)
                                    new_v.append(None)
                                p_new = p - self.inner_lr * step
                            else:
                                p_new = p
                                new_m.append(m)
                                new_v.append(v)   # 没有梯度的参数保持不变
                            # 下一步仍需对模型参数求一阶梯度，因此重新设为叶子参数。
                            new_params.append(p_new.detach().requires_grad_(True))

                if self._enable_grad_diag:
                    valid_grads = [g for g in grads if g is not None]
                    n_valid = len(valid_grads)
                    n_none = total_params - n_valid
                    if n_valid > 0:
                        g_norms = torch.stack([g.norm() for g in valid_grads])
                        g_mean = g_norms.mean().item()
                        g_max = g_norms.max().item()
                        g_min = g_norms.min().item()
                    else:
                        g_mean = g_max = g_min = 0.0
                    tag = 'step0' if total_step == 0 else 'last'
                    _inner_grad_log[f'{tag}_n_valid'] = float(n_valid)
                    _inner_grad_log[f'{tag}_n_none'] = float(n_none)
                    _inner_grad_log[f'{tag}_g_mean'] = g_mean
                    _inner_grad_log[f'{tag}_g_max'] = g_max
                    _inner_grad_log[f'{tag}_g_min'] = g_min
                    _inner_grad_log[f'{tag}_train_loss'] = train_loss.detach().item()

                params = new_params   # 使用new_params更新参数列表  而不影响模型原始参数
                if use_adam:
                    m_list, v_list = new_m, new_v
                param_dict = {name: p for (name, _), p
                              in zip(model.named_parameters(), params)}   # 重新构造参数字典，对齐更新后的参数列表
                epoch_losses.append(train_loss.detach() * (end - start))    # 留在 GPU，避免每个 batch 同步
                total_step += 1
            if not epoch_losses:
                break

            # 加权平均
            epoch_loss = torch.stack(epoch_losses).sum().item() / N_train
            inner_losses.append(epoch_loss)

            # 内层早停判定（基于原始 epoch 平均 loss 改善）
            if early_stop:
                if epoch_loss < best_inner_loss - self.inner_delta:
                    best_inner_loss = epoch_loss
                    inner_wait = 0
                else:
                    inner_wait += 1
            # print(f"[Inner] Epoch {ep + 1}/{self.inner_epochs} "
            #       f"train_loss={epoch_loss:.6f} "
            #       f"| wait={inner_wait}/{self.inner_patience}")
            if early_stop and inner_wait >= self.inner_patience:
                print(f"[Inner] 早停于 epoch {ep + 1} "
                      f"(总步数 {total_step}, epoch_loss={epoch_loss:.6e})")
                break

        _inner_grad_log['n_epochs'] = float(n_epochs_done)
        _inner_grad_log['n_total_steps'] = float(total_step)
        _inner_grad_log['last_epoch_loss'] = (
            inner_losses[-1] if inner_losses else float('nan'))

        # meta 目标始终在最终内层参数上评估。最后 N 步连续可微，因此该目标
        # 对这 N 步形成截断二阶梯度，同时与最终训练状态保持一致。
        meta_param_dict = param_dict
        meta_params = params   # 最终内层参数列表

        X_past_val, X_future_val = split_supervised_window(
            val_data, seq_len, pred_len, self.dataset_name)   # 切分验证数据
        X_past_val = X_past_val.to(self.device)
        X_future_val = X_future_val.to(self.device)

        # 可微的meta目标（用于外层 U 反向传播）
        pred_val = functional_model_predict(
            model, {**meta_param_dict, **buffer_dict},
            X_past_val, X_future_val, self.device)
        _require_matching_prediction(
            pred_val, X_future_val, f'MetaValidation:{model_label}')
        pred_val_u = self._inverse_scale(pred_val)
        true_val_u = self._inverse_scale(X_future_val)
        val_loss = MAE_torch(pred_val_u, true_val_u, None)
        val_loss_val = val_loss.detach().item()

        _inner_grad_log['final_val_loss'] = val_loss_val

        if self._enable_grad_diag:
            val_grads = torch.autograd.grad(val_loss, meta_params,
                                            retain_graph=True,
                                            allow_unused=True)
            valid_vg = [g for g in val_grads if g is not None]
            if valid_vg:
                vg_norms = torch.stack([g.norm() for g in valid_vg])
                _inner_grad_log['val_dLoss/dThetaK_mean'] = vg_norms.mean().item()
                _inner_grad_log['val_dLoss/dThetaK_max'] = vg_norms.max().item()
            else:
                _inner_grad_log['val_dLoss/dThetaK_mean'] = 0.0
                _inner_grad_log['val_dLoss/dThetaK_max'] = 0.0

        # 将 inner 层梯度日志存入 sampler 级别，供外层打印
        self._inner_grad_log_last = _inner_grad_log

        # 按 cluster 分别计算 val loss
        cluster_losses: List[float] = []
        if self.val_cluster_splits is not None:
            splits = self.val_cluster_splits
            boundaries = [0] + splits + [len(val_data)]
            with torch.no_grad():
                for ci in range(len(boundaries) - 1):
                    start, end = boundaries[ci], boundaries[ci + 1]
                    if start >= end:
                        cluster_losses.append(float('nan'))
                        continue
                    val_c = val_data[start:end]
                    X_past_c, X_future_c = split_supervised_window(
                        val_c, seq_len, pred_len, self.dataset_name)
                    X_past_c = X_past_c.to(self.device)
                    X_future_c = X_future_c.to(self.device)
                    pred_c = functional_model_predict(
                        model, {**param_dict, **buffer_dict},
                        X_past_c, X_future_c, self.device)
                    _require_matching_prediction(
                        pred_c, X_future_c, f'ClusterValidation:{model_label}')
                    loss_c = self.criterion(pred_c, X_future_c)
                    cluster_losses.append(loss_c.item())
        else:
            cluster_losses = []

        return val_loss, val_loss_val, cluster_losses

    def train(
        self,
        X_generation_reference,
        X_inner_real,
        val_data,
        outer_epoch: int = 300,
        num_gen_samples: int = 200,
        log_interval: int = 50,
        C_original=None,
        save_gen_epochs: Optional[List[int]] = None,
    ):
        if isinstance(X_generation_reference, np.ndarray):
            X_generation_reference = torch.from_numpy(X_generation_reference).float()
        if isinstance(X_inner_real, np.ndarray):
            X_inner_real = torch.from_numpy(X_inner_real).float()
        if isinstance(val_data, np.ndarray):
            val_data = torch.from_numpy(val_data).float()
        num_gen_samples = max(1, num_gen_samples)
        save_gen_epochs_set = ({int(e) for e in save_gen_epochs}
                               if save_gen_epochs else set())
        saved_gen_epochs = set()

        if not self.models:
            self.prepare_models(X_inner_real)

        val_data = val_data.to(self.device)

        self._calibrate_missing_inner_budgets(
            X_inner_real, num_gen_samples)  # 与最终下游训练场景保持一致

        # 用于 t-SNE
        X_orig_np = X_generation_reference.detach().cpu().numpy()

        best_outer_loss = float('inf')
        best_outer_state = None
        best_outer_epoch = 0
        try:
            from .early_stopping import ScaleAwareEarlyStopping
        except ImportError:
            from early_stopping import ScaleAwareEarlyStopping
        outer_stopper = ScaleAwareEarlyStopping(
            patience=self.outer_patience,
            relative_delta=self.outer_delta,
            absolute_delta=self.outer_delta_abs,
        )

        for epoch in range(outer_epoch):
            self.meta_model.train()
            # 生成器必须保持eval: 防止下游Dropout随机性
            self.vae.eval()
            self.ddim.eval()   ########################
            need_save = bool(save_gen_epochs_set
                             and (epoch + 1) in save_gen_epochs_set)
            X_new = self.meta_model.generate(       
                num_gen_samples, store_intermediates=need_save)    #  生成样本

            if self._enable_grad_diag:
                self._sampler_grad_log.clear()
                def _hook_xnew(g, name='dU/dX_new'):
                    self._sampler_grad_log[name] = g.norm().item()
                    return g
                X_new.register_hook(_hook_xnew)

            # 指定epoch保存当轮生成数据+μ/σ参数+生成中间量
            if need_save:
                gen_dir = os.path.join(_FILE_DIR, _OUTPUT_ROOT,
                                       self.dataset_name, self.model_tag)
                os.makedirs(gen_dir, exist_ok=True)
                gen_path = os.path.join(
                    gen_dir, f'cond_opt_gen_epoch_{epoch + 1}.npy')
                np.save(gen_path, X_new.detach().cpu().numpy())

                # 保存当轮 μ/logσ/σ/σ²
                mu_np = self.mu.detach().cpu().numpy()
                log_sigma_np = self.log_sigma.detach().cpu().numpy()
                sigma_np = np.exp(log_sigma_np)
                var_np = sigma_np ** 2

                # 生成中间量: 重参数化 z / 条件编码 h_z / DDIM 起点 xt
                z_np = (self.meta_model._last_z.numpy()
                        if self.meta_model._last_z is not None
                        else np.empty(0))
                hz_np = (self.meta_model._last_h_c.numpy()
                         if self.meta_model._last_h_c is not None
                         else np.empty(0))
                xt_np = (self.meta_model._last_xt.numpy()
                         if self.meta_model._last_xt is not None
                         else np.empty(0))

                saved_paths = [gen_path]
                for tag, arr in [('mu', mu_np), ('log_sigma', log_sigma_np),
                                 ('sigma', sigma_np), ('var', var_np),
                                 ('z', z_np), ('h_z', hz_np), ('xt', xt_np)]:
                    p = os.path.join(
                        gen_dir, f'cond_opt_{tag}_epoch_{epoch + 1}.npy')
                    np.save(p, arr)
                    saved_paths.append(p)
                saved_gen_epochs.add(epoch + 1)
                # Keep console text encodable by the default Windows GBK code page.
                print(f"[SaveGen] Epoch {epoch + 1} 已保存 {len(saved_paths)} 个文件"
                      f"（生成数据 + μ/logσ/σ/sigma^2 + z/h_z/xt）→ {gen_dir}")

            # 外层优化与最终评估一致：全部真实训练数据 + 生成数据。
            X_train = torch.cat([X_inner_real.to(self.device), X_new], dim=0)

            #  t-SNE 可视化（按 interval）
            if self._use_tsne and (epoch + 1) % self.tsne_interval == 0:
                X_new_np = X_new.detach().cpu().numpy()
                tsne_path, self._tsne_orig_idx, self._tsne_gen_idx, \
                    self._tsne_pca, _, self._tsne_anchor = plot_tsne_comparison(
                        X_orig_np, X_new_np, epoch, self._tsne_dir,
                        max_samples=self.tsne_max_samples,
                        orig_idx=self._tsne_orig_idx,
                        gen_idx=self._tsne_gen_idx,
                        pca=self._tsne_pca,
                        anchor=self._tsne_anchor)
                print(f"[t-SNE] Epoch {epoch+1} → {tsne_path}")

            val_losses = []
            val_losses_no_grad = []
            cluster_losses_all: List[List[float]] = []

            for i, model in enumerate(self.models):
                #  内层起点: reset=True 每轮从 base 重新开始；否则从固定随机初始参数开始
                if self.inner_reset:
                    base_path = self._base_path(self.model_names[i])
                    model.load_state_dict(torch.load(base_path, map_location=self.device))
                else:
                    model.load_state_dict(self._rand_init_states[i])
                model.train()

                seq_len = self.data_seq_lens[i]
                pred_len = self.data_pred_lens[i]

                val_loss, vl_item, cl = self._maml_inner_loop(
                    model, X_train, val_data, seq_len, pred_len,
                    shuffle_seed=_INNER_SHUFFLE_SEED,
                    model_name=self.model_names[i])
                val_losses.append(val_loss)
                val_losses_no_grad.append(vl_item)
                cluster_losses_all.append(cl)

            val_losses_tensor = torch.stack(val_losses)
            U = torch.mean(val_losses_tensor)   # 所有模型的平均验证 loss

            self.optimizer_cond.zero_grad()
            U.backward()   # 计算外层梯度
            mu_grad = self.meta_model.mu.grad
            sigma_grad = self.meta_model.log_sigma.grad
            if (not torch.isfinite(U).all() or mu_grad is None or sigma_grad is None
                    or not torch.isfinite(mu_grad).all()
                    or not torch.isfinite(sigma_grad).all()):     
                raise RuntimeError('Non-finite or disconnected outer gradient; stopping before update')   # 梯度检查
            print(f'[OuterGrad] mu={mu_grad.norm().item():.8e} '
                  f'log_sigma={sigma_grad.norm().item():.8e}')

            if self.model_names == ['LSTM']:
                norm = torch.nn.utils.clip_grad_norm_(
                    [self.meta_model.mu, self.meta_model.log_sigma], max_norm=1.0)
                print(f'[OuterClip] pre_clip_norm={float(norm):.8e} max_norm=1.0')    # LSTM裁剪外层梯度

            do_diag = (self._enable_grad_diag and self._grad_diag_interval > 0 and
                       (epoch + 1) % self._grad_diag_interval == 0)    # 梯度链诊断
            if do_diag:
                mu_g = self.meta_model.mu.grad
                ls_g = self.meta_model.log_sigma.grad
                mu_grad_norm = mu_g.norm().item() if mu_g is not None else 0.0
                sigma_grad_norm = ls_g.norm().item() if ls_g is not None else 0.0

                gl = self.meta_model._grad_log         
                sgl = self._sampler_grad_log            
                il = getattr(self, '_inner_grad_log_last', {})  # 内层日志

                def _fmt(v):
                    """根据数量级自动选择科学计数或小数"""
                    if v is None or v < 0:
                        return f"{v:.6e}" if v is not None and v >= 0 else "N/A"
                    if v == 0:
                        return "0.0"
                    if v < 1e-4 or v > 1e4:
                        return f"{v:.6e}"
                    return f"{v:.8f}"

                print(f"\n{'='*70}")
                print(f"  🔍 梯度链诊断 — Epoch {epoch+1}/{outer_epoch}  (U={U.item():.6e})")
                print(f"{'='*70}")

                # ── 层级 6: 最终输出 ──
                print(f"  ∂U/∂μ          = {mu_grad_norm:.6e}")
                print(f"  ∂U/∂logσ       = {sigma_grad_norm:.6e}")

                # ── 层级 5: 穿过 DDIM 生成器 ──
                print(f"  --- 生成器链路 ---")
                print(f"  ∂U/∂z          = {_fmt(gl.get('dU/dz', -1))}")
                print(f"  ∂U/∂h_c        = {_fmt(gl.get('dU/dh_c', -1))}")
                print(f"  ∂U/∂model_out  = {_fmt(gl.get('dU/d_model_out', -1))}")
                print(f"  ∂U/∂X_new      = {_fmt(sgl.get('dU/dX_new', -1))}")

                # ── 层级 4: 穿过 MAML 内层 ──
                print(f"  --- MAML 内层 (最后模型) ---")
                step0_l = il.get('step0_train_loss', -1)
                last_l = il.get('last_train_loss', -1)
                print(f"  train_loss:  step0={step0_l:.6e}  →  last={last_l:.6e}")
                print(f"  epochs={il.get('n_epochs', -1):.0f}  "
                      f"steps={il.get('n_total_steps', -1):.0f}  "
                      f"last_epoch_loss={il.get('last_epoch_loss', -1):.6e}")
                print(f"  ∇L_train(θ₀): mean={_fmt(il.get('step0_g_mean', -1))}  "
                      f"max={_fmt(il.get('step0_g_max', -1))}  "
                      f"valid={il.get('step0_n_valid', -1):.0f}/{il.get('step0_n_valid', -1)+il.get('step0_n_none', 0):.0f}")
                print(f"  ∇L_train(θ_last): mean={_fmt(il.get('last_g_mean', -1))}  "
                      f"max={_fmt(il.get('last_g_max', -1))}  "
                      f"valid={il.get('last_n_valid', -1):.0f}")
                print(f"  ∂val_loss/∂θ_last: mean={_fmt(il.get('val_dLoss/dThetaK_mean', -1))}  "
                      f"max={_fmt(il.get('val_dLoss/dThetaK_max', -1))}")

                # ── 汇总判断 ──
                issues = []
                if mu_grad_norm < 1e-12:
                    issues.append(f'∂U/∂μ ≈ 0 ({mu_grad_norm:.2e})')
                if sigma_grad_norm < 1e-12:
                    issues.append(f'∂U/∂logσ ≈ 0 ({sigma_grad_norm:.2e})')
                dz = gl.get('dU/dz', 1.0)
                if dz >= 0 and dz < 1e-12:
                    issues.append(f'∂U/∂z ≈ 0 ({dz:.2e})')
                dmo = gl.get('dU/d_model_out', 1.0)
                if dmo >= 0 and dmo < 1e-12:
                    issues.append(f'∂U/∂model_out ≈ 0 ({dmo:.2e})')
                dxn = sgl.get('dU/dX_new', 1.0)
                if dxn >= 0 and dxn < 1e-12:
                    issues.append(f'∂U/∂X_new ≈ 0 ({dxn:.2e})')
                if il.get('step0_n_valid', 1) == 0:
                    issues.append('内层 step0 全零梯度!')

                if issues:
                    print(f"  [WARNING] 问题: {' | '.join(issues)}")
                else:
                    print("  [OK] 梯度链正常流通")
                print(f"{'='*70}\n")
            else:
                if self._enable_grad_diag:
                    mu_g = self.meta_model.mu.grad
                    ls_g = self.meta_model.log_sigma.grad
                    mu_grad_norm = mu_g.norm().item() if mu_g is not None else 0.0
                    sigma_grad_norm = ls_g.norm().item() if ls_g is not None else 0.0
                    print(f"[Grad] mu={mu_grad_norm:.6e} sigma={sigma_grad_norm:.6e}")

            # U 是由当前条件参数计算得到的。先保存这组“被评估参数”，
            # 避免把 optimizer.step() 后的下一组参数误记为当前最佳状态。
            evaluated_outer_state = {
                'mu': self.mu.detach().cpu().clone(),
                'log_sigma': self.log_sigma.detach().cpu().clone(),
            }

            self.optimizer_cond.step()

            # ReduceLROnPlateau
            if self.scheduler_cond is not None:
                self.scheduler_cond.step(U.item())
            current_lr = self.optimizer_cond.param_groups[0]['lr']    # 获取当前学习率

            # 恢复模型内层起点 下一轮初始起点一致
            for i, model in enumerate(self.models):
                if self.inner_reset:
                    base_path = self._base_path(self.model_names[i])
                    model.load_state_dict(torch.load(base_path, map_location=self.device))
                else:
                    model.load_state_dict(self._rand_init_states[i])

            loss_value = U.item()   # 离开计算图 计算早停指标
            stop_update = outer_stopper.update(loss_value)
            if stop_update.improved:
                best_outer_loss = stop_update.best
                best_outer_epoch = epoch + 1
                best_outer_state = evaluated_outer_state
                # 保存真正产生当前最佳 U 的外层参数状态。
            self.U_history.append(loss_value)
            self.mu_history.append(self.mu.detach().cpu().norm().item())
            self.sigma_history.append(
                torch.exp(self.log_sigma).detach().cpu().norm().item())
            self.lr_history.append(current_lr)
            self.val_loss_history.append(val_losses_no_grad)   # 训练历史
 
            vl_str = " | ".join(
                f"{n}={v:.6f}" for n, v in zip(self.model_names, val_losses_no_grad))
            cl_str = ""
            if cluster_losses_all and cluster_losses_all[0]:
                cl_str = " | C0={:.6f} C1={:.6f} C2={:.6f}".format(
                    *cluster_losses_all[0])
            print(f"[Meta] Epoch {epoch+1}/{outer_epoch}: U={loss_value:.6f} "
                  f"| LR={current_lr:.2e} | ValLoss → {vl_str}{cl_str}")

            mu_norm = self.mu_history[-1]
            sigma_norm = self.sigma_history[-1]
            flat_cl = []
            for cl in cluster_losses_all:
                if len(cl) >= 3:
                    flat_cl.extend([cl[0], cl[1], cl[2]])
                else:
                    flat_cl.extend([float('nan')] * 3)
            row = ([epoch + 1] + val_losses_no_grad + flat_cl
                   + [U.item(), np.mean(val_losses_no_grad),
                      np.var(val_losses_no_grad),
                      mu_norm, sigma_norm, current_lr])    # 记录当前epoch的训练日志

            self._ws.append(row)
            if (epoch + 1) % 5 == 0:   # 每5轮保存一次Excel日志
                self._wb.save(self._excel_path)

            if self.outer_early_stop:   # 外层早停判定
                if stop_update.improved:
                    print(f"[Outer] Epoch {epoch+1}/{outer_epoch}, "
                          f"loss={loss_value:.6f}, U={U.item():.6f}, "
                          f"best={stop_update.best:.6f}")
                else:
                    print(f"[Outer] Epoch {epoch+1}/{outer_epoch}, "
                          f"loss={loss_value:.6f}, "
                          f"相对改善不足（需 >={stop_update.required_improvement:.3e}），"
                          f"等待 {stop_update.wait}/{self.outer_patience}")
                if stop_update.should_stop:
                    print(f"[Outer] 早停于 epoch {epoch+1}；"
                          f"最佳 epoch={best_outer_epoch}, "
                          f"best_U={best_outer_loss:.8e}")
                    break

            if (epoch + 1) % log_interval == 0:
                self._save_checkpoint(epoch)
            torch.cuda.empty_cache()

        if save_gen_epochs_set:   # 检查指定的epoch是否都已保存生成数据
            missing = sorted(save_gen_epochs_set - saved_gen_epochs)
            if missing:
                print(f"[WARNING] 以下指定 epoch 未保存生成数据"
                      f"（未训练到该轮或超出范围）: {missing}")

        if best_outer_state is not None:
            self.mu.data.copy_(best_outer_state['mu'].to(self.device))
            self.log_sigma.data.copy_(best_outer_state['log_sigma'].to(self.device))
            self._save_checkpoint(best_outer_epoch - 1, filename='best.pth')
            print(f'[OuterBest] restored epoch={best_outer_epoch} U={best_outer_loss:.8e}')   # 恢复最佳外层参数状态

        self._wb.save(self._excel_path)
        print(f"[Excel] 训练日志已保存至: {self._excel_path}")

    # ═══ 保存 / 加载 ════════════════════════════════════════

    def _save_checkpoint(self, epoch: int, filename: Optional[str] = None):
        ckpt_dir = os.path.join(_FILE_DIR, _OUTPUT_ROOT, self.dataset_name, 'checkpoints')
        os.makedirs(ckpt_dir, exist_ok=True)
        path = os.path.join(ckpt_dir, self.model_tag,
                            filename or f'epoch_{epoch + 1}.pth')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'epoch': epoch + 1,
            'mu': self.mu.detach().cpu(),
            'log_sigma': self.log_sigma.detach().cpu(),
            'mu_history': self.mu_history,
            'sigma_history': self.sigma_history,
            'U_history': self.U_history,
            'lr_history': self.lr_history,
            'val_loss_history': self.val_loss_history,
            'fixed_inner_epochs': self._fixed_inner_epochs,
        }, path)
        print(f"[Save] Checkpoint {path}")

    def load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.mu.data.copy_(ckpt['mu'].to(self.device))
        self.log_sigma.data.copy_(ckpt['log_sigma'].to(self.device))
        self.mu_history = ckpt.get('mu_history', [])
        self.sigma_history = ckpt.get('sigma_history', [])
        self.U_history = ckpt.get('U_history', [])
        self.lr_history = ckpt.get('lr_history', [])
        self.val_loss_history = ckpt.get('val_loss_history', [])
        self._fixed_inner_epochs = ckpt.get('fixed_inner_epochs', {})


    def generate_with_final_params(
        self,
        num_samples: int,
        save_path: Optional[str] = None,
        X_original: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        self.meta_model.eval()
        with torch.no_grad():
            X_gen = self.meta_model.generate(num_samples)
        X_gen_np = X_gen.detach().cpu().numpy()

        if self.dataset_name == 'FD001':
            if X_gen_np.ndim != 3 or X_gen_np.shape[-1] != 15:
                raise ValueError(
                    "FD001 Meta7 output must be joint 15-channel data "
                    "(14 sensors + raw RUL); got " + str(X_gen_np.shape))
            if not np.isfinite(X_gen_np).all():
                raise ValueError("FD001 Meta7 output contains NaN or Inf")

        if save_path is not None:
            os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
            np.save(save_path, X_gen_np)
            if self.dataset_name == 'FD001':
                contract_path = os.path.splitext(save_path)[0] + '_task_contract.json'
                with open(contract_path, 'w', encoding='utf-8') as stream:
                    json.dump({
                        'dataset': 'FD001',
                        'joint_layout': '[14 sensors, raw RUL]',
                        'joint_channels': 15,
                        'sensor_indices': list(range(FD001_SENSOR_DIM)),
                        'target_index': FD001_RAW_RUL_INDEX,
                        'target_name': 'raw_RUL',
                        'historical_RUL_as_downstream_input': False,
                    }, stream, ensure_ascii=False, indent=2)
            print(f"[Generate] 已保存 {num_samples} 条合成数据到: {save_path}")

        mu_norm = self.mu.norm().item()
        sigma_norm = torch.exp(self.log_sigma).norm().item()
        print(f"[Generate] μ norm={mu_norm:.6f}, σ norm={sigma_norm:.6f}, "
              f"shape={X_gen_np.shape}, "
              f"range=[{X_gen_np.min():.4f}, {X_gen_np.max():.4f}]")
        return X_gen_np

    # ═══ 训练历史绘图 ═══════════════════════════════════════

    def plot_training_history(self, save_dir: Optional[str] = None) -> str:
        import matplotlib.pyplot as plt
        if save_dir is None:
            save_dir = os.path.join(_FILE_DIR, _OUTPUT_ROOT, self.dataset_name)
        os.makedirs(save_dir, exist_ok=True)
        epochs = list(range(1, len(self.U_history) + 1))

        fig, axes = plt.subplots(1, 4, figsize=(22, 5))

        ax = axes[0]
        ax.plot(epochs, self.U_history, 'o-', color='#2196F3',
                linewidth=1.5, markersize=4)
        ax.set_xlabel('Outer Epoch')
        ax.set_ylabel('U = Mean(ValLoss)')
        ax.set_title('Meta U')
        ax.grid(True, alpha=0.3)

        ax = axes[1]
        ax.plot(epochs, self.mu_history, 's-', color='#4CAF50',
                linewidth=1.5, markersize=4)
        ax.set_xlabel('Outer Epoch')
        ax.set_ylabel(r'$\|\mu\|_2$')
        ax.set_title(r'$\mu$ Norm')
        ax.grid(True, alpha=0.3)

        ax = axes[2]
        ax.plot(epochs, self.sigma_history, '^-', color='#FF9800',
                linewidth=1.5, markersize=4)
        ax.set_xlabel('Outer Epoch')
        ax.set_ylabel(r'$\|\sigma\|_2$')
        ax.set_title(r'$\sigma$ Norm')
        ax.grid(True, alpha=0.3)

        ax = axes[3]
        ax.plot(epochs, self.lr_history, 'D-', color='#9C27B0',
                linewidth=1.5, markersize=4)
        ax.set_xlabel('Outer Epoch')
        ax.set_ylabel('LR')
        ax.set_title('Learning Rate')
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)

        fig.suptitle(f'{self.dataset_name} — CondOpt Training',
                     fontsize=13, fontweight='bold')
        plt.tight_layout()
        plot_path = os.path.join(
            save_dir, self.model_tag, 'cond_opt_training_history.png')
        os.makedirs(os.path.dirname(plot_path), exist_ok=True)
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        print(f"[Plot] 训练历史图已保存: {plot_path}")
        return plot_path

def main():
    global _OUTPUT_ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='etth1')
    parser.add_argument('--split_method', type=str, default='train_only_g',
                        choices=['train_only_g', 'legacy'],
                        help='数据划分/归一化协议；legacy 可复现改动前行为')
    parser.add_argument('--meta_inner_real_source', type=str, default='train',
                        choices=['train', 'train_g'],
                        help='Meta7 内层预测器真实样本来源；train_g 可复现旧行为')
    parser.add_argument('--output_root', type=str, default='outputmeta7')
    parser.add_argument('--model_names', type=str, nargs='+',
                        default=['Informer'],
                        help='下游模型，如 MLP LSTM RLinear')  # Informer TimesNet  RLinear  TSMixer  LSTM  PatchTST
    
    parser.add_argument('--latent_dim', type=int, default=None)
    parser.add_argument('--lr_cond', type=float, default=1e-2,
                        help='外层学习率')
    parser.add_argument('--outer_optim', type=str, default='adam',
                        choices=['adam', 'adamw', 'sgd'],
                        help='外层优化器类型')
    parser.add_argument('--use_scheduler', type=lambda x: x.lower() == 'true',
                        default=False,
                        help='ReduceLROnPlateau 开关')
    parser.add_argument('--inner_epochs', type=int, default=1000,
                        help='未配置 [meta] inner_epochs 时，epoch-0 一阶早停标定的最大轮数')
    parser.add_argument('--inner_diff_steps', type=int, default=-1,
                        help='最后多少个mini-batch 步保留二阶图；<=0 表示全部步可微')
    parser.add_argument('--inner_lr', type=float, default=1e-3,
                        help='MAML 内层学习率')
    parser.add_argument('--inner_optim', type=str, default='adam',
                        choices=['adam', 'sgd'],
                        help='MAML 内层优化器: adam=Adam  sgd=原始 SGD')
    parser.add_argument('--inner_beta1', type=float, default=0.9,
                        help='内层 Adam β1')
    parser.add_argument('--inner_beta2', type=float, default=0.999,
                        help='内层 Adam β2')
    parser.add_argument('--inner_eps', type=float, default=1e-8,
                        help='内层 Adam ε')
    parser.add_argument('--inner_batch_size', type=int, default=32,
                        help='内层 batch')
    parser.add_argument('--inner_early_stop', type=lambda x: x.lower() == 'true',
                        default=True, help='仅独立 epoch-0 标定启用早停，正式外层使用固定轮数')
    parser.add_argument('--inner_reset', type=lambda x: x.lower() == 'true',
                        default=False,
                        help='内层每轮起点: True base  False 固定随机初始参数')
    parser.add_argument('--inner_patience', type=int, default=10,
                        help='内层早停 patience')
    parser.add_argument('--inner_delta', type=float, default=1e-6,
                        help='内层早停改善阈值')
    
    parser.add_argument('--outer_epoch', type=int, default=200)
    parser.add_argument('--outer_patience', type=int, default=10,
                        help='外层早停 patience（连续无改善 epoch 数）')
    parser.add_argument('--outer_delta', type=float, default=1e-4,
                        help='外层早停最小相对改善比例（如 1e-4 表示 0.01%%）')
    parser.add_argument('--outer_delta_abs', type=float, default=0.0,
                        help='外层早停最小绝对改善下限；最终阈值取相对值与该值的较大者')
    parser.add_argument('--outer_early_stop', type=lambda x: x.lower() == 'true',
                        default=True, help='外层早停开关（默认开启）')

    parser.add_argument('--save_gen_epochs', type=int, nargs='*', default=[],
                        help='额外保存指定 epoch 的生成数据；统一入口默认每 10 轮保存')
    parser.add_argument('--num_gen', type=float, default=1)
    parser.add_argument('--evaluate_downstream', type=lambda x: x.lower() == 'true',
                        default=True,
                        help='Run built-in RealOnly vs Meta7 evaluation after generation')
    parser.add_argument('--ddim_grad_steps', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=None,
                        help='DDIM 生成的 batch 大小')
    parser.add_argument('--fix_noise', type=lambda x: x.lower() == 'true',
                        default=True,
                        help='固定条件采样 eps 与 DDIM 起点 xt')
     
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--base_dir', type=str, default='./evaluator_models')
    parser.add_argument('--seed', type=int, default=3407)
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--ctd_checkpoint', type=str, default=None)

    parser.add_argument('--use_tsne', type=lambda x: x.lower() == 'true', default=True,
                        help='t-SNE开关')
    parser.add_argument('--tsne_interval', type=int, default=10,
                        help='t-SNE绘制间隔')
    parser.add_argument('--tsne_max_samples', type=int, default=500,
                        help='t-SNE最大样本数')
    
    parser.add_argument('--grad_diag_interval', type=int, default=1,
                        help='梯度链诊断打印间隔  0为关闭')
    parser.add_argument('--grad_diag', type=lambda x: x.lower() == 'true', default=False,
                        help='梯度诊断开关')

    args_cli = parser.parse_args()
    _OUTPUT_ROOT = args_cli.output_root
    set_seed(args_cli.seed)

    ctd_opt = build_ctd_config(args_cli.dataset)
    feature_mode = getattr(ctd_opt, 'feature_mode', 'MS')
    checkpoint_dir = os.path.join(_FILE_DIR, 'model', 'CTD_Mamba_Diff',
                                  'output', args_cli.dataset, 'checkpoint')

    train_data, val_data, test_data, train_data_g = real_data_loading(
        args_cli.dataset, feature_mode, split_method=args_cli.split_method)
    X_generation_reference = train_data_g
    X_inner_real = (train_data if args_cli.meta_inner_real_source == 'train'
                    else train_data_g)
    _, _, _, train_data_g_full, _, _ = full_real_data_loading(
        args_cli.dataset, split_method=args_cli.split_method)
    C_original = build_conditions(
        args_cli.dataset, ori_data=train_data_g_full)
    if len(C_original) != len(X_generation_reference):
        raise ValueError(
            "generation target/condition count mismatch: "
            f"target={len(X_generation_reference)}, condition={len(C_original)}")
    print(f"[INFO] data protocol={args_cli.split_method} | "
          f"Meta7 inner real source={args_cli.meta_inner_real_source}")

    actual_data_dim = int(X_generation_reference.shape[-1])
    configured_data_dim = int(ctd_opt.data_dim)
    if actual_data_dim != configured_data_dim:
        raise ValueError(
            f"{args_cli.dataset} 生成目标通道不一致: "
            f"数据加载得到 {actual_data_dim}，CTD data_dim={configured_data_dim}")

    actual_condition_dim = int(C_original.shape[-1])
    configured_condition_dim = int(ctd_opt.condition_dim)
    if actual_condition_dim != configured_condition_dim:
        raise ValueError(
            f"{args_cli.dataset} 条件通道不一致: "
            f"条件构造得到 {actual_condition_dim}，"
            f"CTD condition_dim={configured_condition_dim}")

    print(f"[INFO] 维度校验通过 | target_dim={actual_data_dim}, "
          f"condition_dim={actual_condition_dim}")

    # ── 计算 val 中各 cluster 的样本边界 ──
    val_cluster_splits = None
    if args_cli.dataset in ('etth1', 'etth2',
                            'AirQuality(bj)', 'AirQuality(Italian)'):
        _DATA_PATH_MAP = {
            'etth1': 'dataProcess/ETT/output/ETTh1',
            'etth2': 'dataProcess/ETT/output/ETTh2',
            'AirQuality(bj)': 'dataProcess/AirQuality(bj)/output',
            'AirQuality(Italian)': 'dataProcess/AirQuality(Italian)/output',
        }
        _fpath = os.path.join(_FILE_DIR, _DATA_PATH_MAP[args_cli.dataset])
        _c0 = np.load(os.path.join(_fpath, 'cluster_0.npy'), allow_pickle=True)
        _c1 = np.load(os.path.join(_fpath, 'cluster_1.npy'), allow_pickle=True)
        _c2 = np.load(os.path.join(_fpath, 'cluster_2.npy'), allow_pickle=True)
        _c0_t = int(_c0.shape[0] * 0.1)
        _c1_t = int(_c1.shape[0] * 0.1)
        _c2_t = int(_c2.shape[0] * 0.1)
        val_cluster_splits = [_c0_t, _c0_t + _c1_t]
        print(f"[INFO] val cluster splits: c0={_c0_t}, c1={_c1_t}, "
              f"c2={_c2_t} → boundaries={val_cluster_splits}")

    num_gen_samples = max(1, int(len(train_data_g) * args_cli.num_gen))

    # 加载 CTD_Mamba_Diff
    ctd_model = CTD_Mamba_Diff(ctd_opt, X_generation_reference)
    ckpt_path = (args_cli.ctd_checkpoint
                 or os.path.join(checkpoint_dir, "CTD_Mamba_best.pth"))
    print(f"[INFO] 检查点路径: {ckpt_path}")
    if os.path.exists(ckpt_path):
        state_dict = torch.load(ckpt_path, map_location='cpu')
        if 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']
        ctd_model.load_state_dict(state_dict, strict=False)
        print("[INFO] 检查点加载成功")
    else:
        print(f"[WARNING] 未找到检查点 {ckpt_path}，将使用未训练模型")

    vae = ctd_model.condition_vae

    sampler = MetaCondOptSampler(
        vae=vae, ddim=ctd_model,
        dataset_name=args_cli.dataset,
        model_names=args_cli.model_names,
        latent_dim=args_cli.latent_dim,
        lr_cond=args_cli.lr_cond,
        outer_optim_type=args_cli.outer_optim,
        use_scheduler=args_cli.use_scheduler,
        outer_patience=args_cli.outer_patience,
        outer_delta=args_cli.outer_delta,
        outer_delta_abs=args_cli.outer_delta_abs,
        outer_early_stop=args_cli.outer_early_stop,
        inner_epochs=args_cli.inner_epochs,
        inner_diff_steps=args_cli.inner_diff_steps,
        inner_lr=args_cli.inner_lr,
        inner_optim=args_cli.inner_optim,
        inner_beta1=args_cli.inner_beta1,
        inner_beta2=args_cli.inner_beta2,
        inner_eps=args_cli.inner_eps,
        inner_batch_size=args_cli.inner_batch_size,
        inner_early_stop=args_cli.inner_early_stop,
        inner_reset=args_cli.inner_reset,
        inner_patience=args_cli.inner_patience,
        inner_delta=args_cli.inner_delta,
        device=args_cli.device,
        base_dir=args_cli.base_dir,
        ddim_grad_steps=args_cli.ddim_grad_steps,
        conditions=C_original,
        batch_size=args_cli.batch_size,
        val_cluster_splits=val_cluster_splits,
        use_tsne=args_cli.use_tsne,
        tsne_interval=args_cli.tsne_interval,
        tsne_max_samples=args_cli.tsne_max_samples,
        fix_noise=args_cli.fix_noise,
        seed=args_cli.seed,
    )
    sampler._grad_diag_interval = args_cli.grad_diag_interval
    sampler._enable_grad_diag = args_cli.grad_diag

    if args_cli.resume and os.path.exists(args_cli.resume):
        sampler.load_checkpoint(args_cli.resume)

    sampler.prepare_models(X_inner_real)

    sampler.train(
        X_generation_reference=X_generation_reference,
        X_inner_real=X_inner_real,
        val_data=val_data,
        outer_epoch=args_cli.outer_epoch,
        num_gen_samples=num_gen_samples,
        C_original=C_original,
        save_gen_epochs=args_cli.save_gen_epochs,
    )

    sampler.plot_training_history()

    _tag = '_'.join(args_cli.model_names)
    gen_save_path = os.path.join(_FILE_DIR, _OUTPUT_ROOT, args_cli.dataset,
                                 _tag, 'cond_opt_gen.npy')
    X_gen_final = sampler.generate_with_final_params(
        num_samples=num_gen_samples,
        save_path=gen_save_path,
        X_original=X_generation_reference,
    )

    if args_cli.evaluate_downstream:
        # Optional convenience evaluation. Formal generator comparisons use the
        # isolated evaluator instead, so each method is retrained exactly once.
        print("\n" + "=" * 70)
        print("  下游模型效果验证：A (train_data) vs B (train_data + X_gen)")
        print("=" * 70)

        _evaluate_downstream_benefit(
            dataset_name=args_cli.dataset,
            model_names=args_cli.model_names,
            train_data=train_data,
            test_data=test_data,
            X_gen=X_gen_final,
            data_seq_lens=sampler.data_seq_lens,
            data_pred_lens=sampler.data_pred_lens,
            model_args_list=sampler.model_args,
            device=sampler.device,
            seed=args_cli.seed,
            inner_initial_states=sampler._rand_init_states,
        )

def _train_one_model(
    model: nn.Module,
    X_train: np.ndarray,
    seq_len: int,
    pred_len: int,
    device: torch.device,
    criterion: nn.Module,
    args: argparse.Namespace,
) -> float:
    model.train()
    batch_size = getattr(args, 'batch_size', None)
    N = X_train.shape[0]
    bs = batch_size if batch_size and batch_size < N else N
    optimizer = optim.Adam(model.parameters(), lr=args.lr_init)

    best_loss = float('inf')
    wait = 0
    patience = getattr(args, 'early_stop_patience', 10)

    X_t = torch.from_numpy(X_train).float().to(device)
    dataset_name = getattr(model, '_meta7_dataset_name',
                           getattr(args, 'dataset', ''))

    for epoch in range(args.epochs):
        epoch_loss = 0.0
        perm = torch.randperm(N)
        for start in range(0, N, bs):
            end = min(start + bs, N)
            idx = perm[start:end]
            X_past, target = split_supervised_window(
                X_t[idx], seq_len, pred_len, dataset_name)
            pred = model_predict(model, X_past, target, device)
            _require_matching_prediction(pred, target, 'DownstreamTrain')
            loss = criterion(pred, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * (end - start)
        loss_value = epoch_loss / N
        if loss_value < best_loss - 1e-6:
            best_loss = loss_value
            wait = 0
        else:
            wait += 1
        if wait >= patience:
            break
    return best_loss


def _evaluate_model(
    model: nn.Module,
    X_eval: np.ndarray,
    seq_len: int,
    pred_len: int,
    device: torch.device,
    args: argparse.Namespace,
    dataset_name: str,
) -> Tuple[float, float, float, List[List[float]]]:
    """与 BasicTrainer_sw.test() 对齐: teacher forcing + 反归一化 + 逐 horizon/平均 MAE/RMSE/MAPE。"""
    model.eval()
    X_t = torch.from_numpy(X_eval).float().to(device)
    X_past, target = split_supervised_window(
        X_t, seq_len, pred_len, dataset_name)
    with torch.no_grad():
        pred = model_predict(model, X_past, target, device)
    _require_matching_prediction(pred, target, 'DownstreamEvaluation')
    pred = inverse_minmax_torch(pred, dataset_name)
    target = inverse_minmax_torch(target, dataset_name)

    horizon_metrics: List[List[float]] = []
    for t in range(pred.shape[1]):
        mae, rmse, mape = All_Metrics(pred[:, t], target[:, t],
                                      args.mae_thresh, args.mape_thresh)
        print("Horizon {:02d}, MAE: {:.4f}, RMSE: {:.4f}, MAPE: {:.4f}%".format(
            t + 1, mae, rmse, mape * 100))
        horizon_metrics.append([t, mae.cpu().item(), rmse.cpu().item(),
                                mape.cpu().item()])

    mae, rmse, mape = All_Metrics(pred, target, args.mae_thresh, args.mape_thresh)
    print("Average Horizon, MAE: {:.4f}, RMSE: {:.4f}, MAPE: {:.4f}%".format(
        mae, rmse, mape * 100))
    return mae.cpu().item(), rmse.cpu().item(), mape.cpu().item(), horizon_metrics


def _build_model_standalone(
    args: argparse.Namespace,
    model_name: str,
    device: torch.device,
) -> nn.Module:
    if model_name == 'MLP':
        seq_len = getattr(args, 'seq_len', 96)
        pred_len = getattr(args, 'pred_len', 96)
        enc_in = getattr(args, 'enc_in', 1)
        hidden_dim = getattr(args, 'hidden_dim', 256)
        num_layers = getattr(args, 'num_layers', 3)
        model = SimpleMLP(seq_len, pred_len, enc_in, hidden_dim, num_layers).to(device)
    elif model_name in EXP_MODELS:
        task_name = getattr(args, 'task_name', 'long_term_forecast')
        ExpClass = TASK_MAP.get(task_name, Exp_Long_Term_Forecast)
        with redirect_stdout(StringIO()):
            exp = ExpClass(args)
        model = exp.model.to(device)
    elif model_name in STANDALONE_MODELS:
        model = STANDALONE_MODELS[model_name](args).to(device)
    else:
        raise ValueError(f"不支持的模型: {model_name}")
    model._meta7_dataset_name = getattr(args, 'dataset', None)
    return model


def _load_inner_initial_state_for_downstream(     # 调用内层初始化的权重
    model: nn.Module,
    model_name: str,
    inner_initial_state: Optional[Dict[str, torch.Tensor]],
) -> bool:
    if model_name != 'MICN':
        return False
    if inner_initial_state is None:
        raise ValueError('MICN 下游评估缺少内层固定初始化参数')
    model.load_state_dict(inner_initial_state, strict=True)
    return True


def _evaluate_downstream_benefit(
    dataset_name: str,
    model_names: List[str],
    train_data: np.ndarray,
    test_data: np.ndarray,
    X_gen: np.ndarray,
    data_seq_lens: List[int],
    data_pred_lens: List[int],
    model_args_list: List[argparse.Namespace],
    device: torch.device,
    seed: int = 3407,
    inner_initial_states: Optional[List[Dict[str, torch.Tensor]]] = None,
):
    criterion = nn.MSELoss()
    results = {}
    for i, model_name in enumerate(model_names):
        seq_len = data_seq_lens[i]
        pred_len = data_pred_lens[i]
        args = model_args_list[i]
        set_seed(seed)

        model_A = _build_model_standalone(args, model_name, device)
        inner_initial_state = (
            inner_initial_states[i]
            if inner_initial_states is not None and i < len(inner_initial_states)
            else None
        )
        reused_inner_init = _load_inner_initial_state_for_downstream(
            model_A, model_name, inner_initial_state)
        if reused_inner_init:
            print(f'[DownstreamInit] {model_name}: A/B 复用 Meta7 内层固定初始化')

        model_A._meta7_dataset_name = dataset_name
        train_loss_A = _train_one_model(model_A, train_data, seq_len, pred_len, device, criterion, args)
        print(f"\n[{model_name}] A (train only)")
        mae_A, rmse_A, mape_A, _ = _evaluate_model(
            model_A, test_data, seq_len, pred_len, device, args, dataset_name)

        torch.cuda.empty_cache()
        set_seed(seed)

        model_B = _build_model_standalone(args, model_name, device)
        _load_inner_initial_state_for_downstream(
            model_B, model_name, inner_initial_state)

        model_B._meta7_dataset_name = dataset_name
        X_train_B = np.concatenate([train_data, X_gen], axis=0)
        train_loss_B = _train_one_model(model_B, X_train_B, seq_len, pred_len, device, criterion, args)
        print(f"[{model_name}] B (train + X_gen)")
        mae_B, rmse_B, mape_B, _ = _evaluate_model(
            model_B, test_data, seq_len, pred_len, device, args, dataset_name)

        delta_mae = mae_B - mae_A
        delta_rmse = rmse_B - rmse_A
        delta_mape = mape_B - mape_A
        pct_mae = (delta_mae / (mae_A + 1e-8)) * 100
        better = "[BETTER] 提升" if delta_mae < 0 else "[WORSE] 下降"

        results[model_name] = {
            'mae_A': mae_A, 'mae_B': mae_B, 'delta_mae': delta_mae,
            'pct_mae': pct_mae,
            'rmse_A': rmse_A, 'rmse_B': rmse_B, 'delta_rmse': delta_rmse,
            'mape_A': mape_A, 'mape_B': mape_B, 'delta_mape': delta_mape,
            'train_loss_A': train_loss_A, 'train_loss_B': train_loss_B,
        }

        print(f"[{model_name}] A: train_loss={train_loss_A:.6f}, "
              f"MAE={mae_A:.6f}, RMSE={rmse_A:.6f}, MAPE={mape_A * 100:.4f}%")
        print(f"[{model_name}] B: train_loss={train_loss_B:.6f}, "
              f"MAE={mae_B:.6f}, RMSE={rmse_B:.6f}, MAPE={mape_B * 100:.4f}%")
        print(f"[{model_name}] ΔMAE={delta_mae:+.6f} ({pct_mae:+.2f}%) {better} | "
              f"ΔRMSE={delta_rmse:+.6f} | ΔMAPE={delta_mape * 100:+.4f}%")

        torch.cuda.empty_cache()

    print("\n" + "=" * 70)
    print("  汇总MAE")
    print("=" * 70)
    print(f"{'Model':<15} {'MAE A':>10} {'MAE B':>10} {'ΔMAE':>10} {'%':>8} {'结论'}")
    print("-" * 60)
    for model_name in model_names:
        r = results[model_name]
        better = "BETTER" if r['delta_mae'] < 0 else "WORSE"
        print(f"{model_name:<15} {r['mae_A']:>10.6f} "
              f"{r['mae_B']:>10.6f} "
              f"{r['delta_mae']:>+10.6f} {r['pct_mae']:>+7.2f}% {better}")

    _tag = '_'.join(model_names)
    csv_path = os.path.join(_FILE_DIR, _OUTPUT_ROOT, dataset_name, _tag, 'downstream_eval.csv')
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, 'w') as f:
        f.write("model,mae_A,mae_B,delta_mae,pct_mae,rmse_A,rmse_B,delta_rmse,"
                "mape_A,mape_B,delta_mape\n")
        for model_name in model_names:
            r = results[model_name]
            f.write(f"{model_name},{r['mae_A']:.6f},{r['mae_B']:.6f},"
                    f"{r['delta_mae']:.6f},{r['pct_mae']:.2f},"
                    f"{r['rmse_A']:.6f},{r['rmse_B']:.6f},{r['delta_rmse']:.6f},"
                    f"{r['mape_A']:.6f},{r['mape_B']:.6f},{r['delta_mape']:.6f}\n")
    print(f"\n[Eval] 结果已保存: {csv_path}")


if __name__ == '__main__':
    main()

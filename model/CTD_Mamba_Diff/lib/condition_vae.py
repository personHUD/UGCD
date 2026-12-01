# -*- coding: utf-8 -*-
import os
import sys
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

# 将项目根目录加入 path，确保导入正常工作
_CTD_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROJECT_DIR = os.path.dirname(os.path.dirname(_CTD_DIR))
if _PROJECT_DIR not in sys.path:
    sys.path.insert(0, _PROJECT_DIR)

from model.CTD_Mamba_Diff.lib.config_loader import ConfigLoader
from TSlib.lib.dataloader import full_real_data_loading
from model.CTD_Mamba_Diff.lib.condition import build_conditions
from torch.optim.lr_scheduler import CosineAnnealingLR

# ===================== 工具函数 =====================
def MinMaxScaler(data):
    numerator = data - np.min(data, 0)
    denominator = np.max(data, 0) - np.min(data, 0)
    norm_data = numerator / (denominator + 1e-7)
    return norm_data

# ===================== 残差卷积块 =====================
class ResBlock1D(nn.Module):
    """Conv1d 残差块：Conv1d + BN + GELU + Conv1d + BN + shortcut"""
    def __init__(self, channels, kernel_size=3, stride=1):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, stride=stride, padding=padding)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, stride=1, padding=padding)
        self.bn2 = nn.BatchNorm1d(channels)
        self.gelu = nn.GELU()

        if stride != 1:
            self.shortcut = nn.Sequential(
                nn.Conv1d(channels, channels, kernel_size=1, stride=stride),
                nn.BatchNorm1d(channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        shortcut = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.gelu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        return self.gelu(out + shortcut)


# ===================== 注意力池化 =====================
class AttentionPooling(nn.Module):
    """可学习 query 的注意力池化：对时间步做加权平均"""
    def __init__(self, hidden_dim):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, hidden_dim, 1) * 0.02)
        self.key_proj = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1)
        self.scale = hidden_dim ** 0.5

    def forward(self, x):
        # x: (B, C, T)
        keys = self.key_proj(x)  # (B, C, T)
        attn = torch.matmul(self.query.transpose(1, 2), keys) / self.scale  # (B, 1, T)
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(x, attn.transpose(1, 2))  # (B, C, 1)
        return out.squeeze(-1)  # (B, C)


# ==============================================
# 连续条件专用 CVAE（U-Net 结构 — 残差编解码 + 跳跃连接）
# 编码器: stride=3 下采样，108→36→12→4
# 解码器: ConvTranspose1d stride=3 上采样，4→12→36→108 + 跳跃连接
# ==============================================
class SeqConditionCVAE(nn.Module):
    def __init__(self, condition_dim, latent_dim=32, hidden_dim=256, seq_len=108, use_skip=True):
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.condition_dim = condition_dim
        self.seq_len = seq_len
        self.use_skip = use_skip

        # ========== 编码器：stride=3 下采样，与解码器分辨率对齐 ==========
        self.input_proj = nn.Sequential(
            nn.Conv1d(condition_dim, hidden_dim, kernel_size=7, padding=3),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )
        self.encoder_stage1 = nn.Sequential(
            ResBlock1D(hidden_dim, kernel_size=5),
            ResBlock1D(hidden_dim, kernel_size=5),          # (B, H, 108) → skip to up3
        )
        self.encoder_down1 = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, stride=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            ResBlock1D(hidden_dim, kernel_size=3),          # (B, H, 36)  → skip to up2
        )
        self.encoder_down2 = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, stride=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            ResBlock1D(hidden_dim, kernel_size=3),          # (B, H, 12)  → skip to up1
        )
        self.encoder_down3 = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, stride=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            ResBlock1D(hidden_dim, kernel_size=3),          # (B, H, 4)
        )
        self.attention_pool = AttentionPooling(hidden_dim)   # (B, H)
        self.mu_layer = nn.Linear(hidden_dim, latent_dim)
        self.logvar_layer = nn.Linear(hidden_dim, latent_dim)

        # ========== 计算瓶颈分辨率（适配不同 seq_len） ==========
        bottleneck_res = seq_len
        for _ in range(3):
            bottleneck_res = (bottleneck_res + 2 - 3) // 3 + 1  # Conv1d(k=3,s=3,p=1) output
        self.bottleneck_res = bottleneck_res

        # ========== 解码器：ConvTranspose1d ==========
        self.decoder_fc = nn.Linear(latent_dim, hidden_dim * bottleneck_res)

        # up1: 4→12 + skip from encoder_down2
        self.decoder_up1_conv = nn.ConvTranspose1d(hidden_dim, hidden_dim, kernel_size=3, stride=3)
        self.decoder_up1_bn = nn.BatchNorm1d(hidden_dim)
        self.decoder_up1_res = nn.Sequential(
            ResBlock1D(hidden_dim, kernel_size=5),
            ResBlock1D(hidden_dim, kernel_size=3),
        )
        # up2: 12→36 + skip from encoder_down1
        self.decoder_up2_conv = nn.ConvTranspose1d(hidden_dim, hidden_dim, kernel_size=3, stride=3)
        self.decoder_up2_bn = nn.BatchNorm1d(hidden_dim)
        self.decoder_up2_res = nn.Sequential(
            ResBlock1D(hidden_dim, kernel_size=5),
            ResBlock1D(hidden_dim, kernel_size=3),
        )
        # up3: 36→108 + skip from encoder_stage1
        self.decoder_up3_conv = nn.ConvTranspose1d(hidden_dim, hidden_dim, kernel_size=3, stride=3)
        self.decoder_up3_bn = nn.BatchNorm1d(hidden_dim)
        self.decoder_up3_res = nn.Sequential(
            ResBlock1D(hidden_dim, kernel_size=5),
            ResBlock1D(hidden_dim, kernel_size=3),
        )
        self.decoder_out = nn.Conv1d(hidden_dim, condition_dim, kernel_size=7, padding=3)

    def encode(self, c):
        """返回 (mu, logvar)，同时保存跳跃连接供 decode 使用"""
        x = c.permute(0, 2, 1)
        x = self.input_proj(x)                     # (B, H, L)
        x = self.encoder_stage1(x)                 # (B, H, L)
        skips = [x]
        x = self.encoder_down1(x)                  # (B, H, L//3)
        skips.append(x)
        x = self.encoder_down2(x)                  # (B, H, L//9)
        skips.append(x)
        x = self.encoder_down3(x)                  # (B, H, L//27)
        feat = self.attention_pool(x)              # (B, H)
        self._skips = skips
        mu = self.mu_layer(feat)
        logvar = torch.clamp(self.logvar_layer(feat), -4, 4)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        """解码，use_skip=True 时通过 _skips 注入跳跃连接（自适应分辨率）"""
        h = self.decoder_fc(z).view(-1, self.hidden_dim, self.bottleneck_res)  # (B, H, L_bottleneck)

        h = self.decoder_up1_conv(h)                          # (B, H, L_up1)
        h = self.decoder_up1_bn(h)
        h = F.gelu(h)
        if self.use_skip:
            skip = self._skips[2]
            if skip.shape[2] != h.shape[2]:
                skip = F.adaptive_avg_pool1d(skip, h.shape[2])
            h = h + skip
        h = self.decoder_up1_res(h)

        h = self.decoder_up2_conv(h)                          # (B, H, L_up2)
        h = self.decoder_up2_bn(h)
        h = F.gelu(h)
        if self.use_skip:
            skip = self._skips[1]
            if skip.shape[2] != h.shape[2]:
                skip = F.adaptive_avg_pool1d(skip, h.shape[2])
            h = h + skip
        h = self.decoder_up2_res(h)

        h = self.decoder_up3_conv(h)                          # (B, H, L_up3)
        h = self.decoder_up3_bn(h)
        h = F.gelu(h)
        if self.use_skip:
            skip = self._skips[0]
            if skip.shape[2] != h.shape[2]:
                skip = F.adaptive_avg_pool1d(skip, h.shape[2])
            h = h + skip
        h = self.decoder_up3_res(h)

        out = self.decoder_out(h)                              # (B, C, L_out)
        return out.permute(0, 2, 1)                            # (B, L_out, C)

    def forward(self, c):
        # Pad to multiple of 27 for compatible Conv1d/ConvTranspose1d stride-3
        orig_len = c.shape[1]
        pad_len = ((orig_len + 26) // 27) * 27
        if pad_len > orig_len:
            c = F.pad(c, (0, 0, 0, pad_len - orig_len))
        mu, logvar = self.encode(c)
        z = self.reparameterize(mu, logvar)
        recon_c = self.decode(z)
        # Crop any excess
        if recon_c.shape[1] > orig_len:
            recon_c = recon_c[:, :orig_len, :]
        return recon_c, mu, logvar

    def inference(self, c):
        mu, logvar = self.encode(c)
        z = self.reparameterize(mu, logvar)
        return z

# ==============================================
# MMD损失
# ==============================================
def mmd_loss(x, y):
    x = x.reshape(x.size(0), -1)
    y = y.reshape(y.size(0), -1)
    sigmas = [0.5, 1, 2]
    loss = 0.0
    for sigma in sigmas:
        kxx = torch.exp(-torch.cdist(x, x) ** 2 / (2 * sigma ** 2))
        kyy = torch.exp(-torch.cdist(y, y) ** 2 / (2 * sigma ** 2))
        kxy = torch.exp(-torch.cdist(x, y) ** 2 / (2 * sigma ** 2))
        loss += (kxx.mean() + kyy.mean() - 2 * kxy.mean())
    return loss / len(sigmas)

# ==============================================
# 连续条件 CVAE 训练函数
# ==============================================
# ===================== 连续条件 CVAE 训练函数（稳定版） =====================
def train_seq_condition_cvae(condition_data, opt, device="cuda"):
    original_shape = condition_data.shape
    condition_dim = condition_data.shape[-1]

    batch_size = opt.batch_size
    epochs = 300
    lr = opt.lr
    save_path = opt.condition_vae_ckpt
    # 将相对路径解析到 CTD_DIR（lib 的父目录）
    if not os.path.isabs(save_path):
        save_path = os.path.join(_CTD_DIR, 'lib', save_path)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cond_tensor = torch.from_numpy(condition_data).float().to(device)

    seq_len = original_shape[1]
    use_skip = getattr(opt, 'vae_use_skip', True)
    model = SeqConditionCVAE(
        condition_dim=condition_dim,
        latent_dim=opt.vae_latent_dim,
        hidden_dim=opt.vae_hidden_dim,
        seq_len=seq_len,
        use_skip=use_skip,
    ).to(device)

    # 打印模型结构和潜空间维度
    # print("=" * 60)
    # print(f"[CVAE] 模型结构:\n{model}")
    # print("-" * 40)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[CVAE] 总参数量: {total_params:,} | 可训练: {trainable_params:,}")
    print(f"[CVAE] 潜空间维度: {opt.vae_latent_dim} | 隐层维度: {opt.vae_hidden_dim}")
    print(f"[CVAE] 条件维度: {condition_dim} | 序列长度: {seq_len}")
    print(f"[CVAE] 瓶颈分辨率: {model.bottleneck_res} | 跳跃连接: {use_skip}")
    print("=" * 60)

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    dataloader = DataLoader(
        TensorDataset(cond_tensor),
        batch_size=batch_size, shuffle=True, drop_last=True)

    best_loss = float('inf')
    early_stop_patience = 30
    early_stop_counter = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_recon = 0.0
        total_kl = 0.0

        # ✅ KL warm-up: 从 0 线性升至 0.1（避免压制重构）
        kl_weight = min(0.1, epoch / 100 * 0.1)

        for (batch_c,) in dataloader:
            batch_c = batch_c.to(device)

            # # ✅ 输入高斯噪声（防过拟合，仅 65 条数据）
            # if epoch < 50:
            #     noise_std = 0.01 * (1 - epoch / 50)
            #     batch_c_in = batch_c + torch.randn_like(batch_c) * noise_std
            # else:
            #     batch_c_in = batch_c

            batch_c_in = batch_c
            

            recon_c, mu, logvar = model(batch_c_in)

            # ===================== Loss =====================
            recon_loss = F.mse_loss(recon_c, batch_c)

            # ✅ KL per-dim（free bits）
            kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
            free_bits = 0.2
            kl_loss = torch.mean(torch.clamp(kl_per_dim, min=free_bits))

            loss = recon_loss + kl_weight * kl_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_recon += recon_loss.item()
            total_kl += kl_loss.item()

        scheduler.step()

        avg_recon = total_recon / len(dataloader)
        avg_kl = total_kl / len(dataloader)

        current_total = avg_recon + kl_weight * avg_kl

        if current_total < best_loss:
            best_loss = current_total
            early_stop_counter = 0
            torch.save(model.state_dict(), save_path)
        else:
            early_stop_counter += 1

        if epoch % 10 == 0:
            print(f"[Epoch {epoch:3d}] Recon: {avg_recon:.4f} | KL: {avg_kl:.4f} | Best: {best_loss:.4f}")

        if early_stop_counter >= early_stop_patience:
            print("Early stop triggered.")
            break

    model.load_state_dict(torch.load(save_path, map_location=device))
    return model
# ==============================================
# 主函数
# ==============================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Train the condition VAE on generation-cluster train data")
    parser.add_argument(
        "dataset", nargs="?", default="etth1",
        choices=("etth1", "etth2", "AirQuality(bj)",
                 "AirQuality(Italian)", "FD001"))
    parser.add_argument(
        "--split-method", choices=("train_only_g", "legacy"),
        default="train_only_g")
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()
    data_name = args.dataset

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    _CONFIG_DIR = os.path.join(_CTD_DIR, 'config')
    config_map = {
        'etth1': 'etth1.conf',
        'etth2': 'etth2.conf',
        'AirQuality(bj)': 'AirQuality(bj).conf',
        'AirQuality(Italian)': 'AirQuality(Italian).conf',
    }
    if data_name in config_map:
        opt = ConfigLoader(os.path.join(_CONFIG_DIR, config_map[data_name]))
    elif data_name in ["FD001", "FD002", "FD003", "FD004"]:
        opt = ConfigLoader(os.path.join(_CONFIG_DIR, "C-MAPSS.conf"))
    else:
        opt = ConfigLoader(os.path.join(_CONFIG_DIR, "etth1.conf"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, _, _, train_g_full, _, _ = full_real_data_loading(
        data_name, split_method=args.split_method)
    cond = build_conditions(data_name, ori_data=train_g_full, device=device)

    # 训练连续条件 CVAE
    print(f"[INFO] 开始训练 SeqConditionCVAE | 数据集: {data_name} | "
          f"协议: {args.split_method} | 条件来源: train_g | "
          f"条件形状: {cond.shape} | 设备: {device} | seed: {args.seed}")
    model = train_seq_condition_cvae(cond, opt, device=device)
    print(f"[INFO] 训练完成，模型已保存至: {opt.condition_vae_ckpt}")



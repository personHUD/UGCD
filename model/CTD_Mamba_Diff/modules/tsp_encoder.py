# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import math
import torch.nn.functional as F


# ===================== SE通道注意力（支持消融） =====================
class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.reduction = reduction
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, max(channel // reduction, 1), bias=False),
            nn.GELU(),
            nn.Linear(max(channel // reduction, 1), channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        B, L, C = x.shape
        y = self.avg_pool(x.transpose(1, 2)).view(B, C)
        y = self.fc(y).view(B, 1, C)
        return x * y.expand_as(x)


# ===================== TimeMAR 官方核心分解模块 =====================
class moving_avg(nn.Module):
    def __init__(self, kernel_size, stride):
        super(moving_avg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        front = x[:, 0:1, :].repeat(1, self.kernel_size - 1 - math.floor((self.kernel_size - 1) // 2), 1)
        end = x[:, -1:, :].repeat(1, math.floor((self.kernel_size - 1) // 2), 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x


class series_decomp_multi(nn.Module):
    def __init__(self, kernel_size=[5, 7]):
        super().__init__()
        self.moving_avg = [moving_avg(kernel, stride=1) for kernel in kernel_size]
        self.layer = nn.Linear(1, len(kernel_size))

    def forward(self, x):
        moving_mean = []
        for func in self.moving_avg:
            ma = func(x)
            moving_mean.append(ma.unsqueeze(-1))
        moving_mean = torch.cat(moving_mean, dim=-1)
        weight = torch.softmax(self.layer(x.unsqueeze(-1)), dim=-1)
        trend = torch.sum(moving_mean * weight, dim=-1)
        seasonal = x - trend
        return seasonal, trend


# ===================== TSP编码器（支持消融：SE / 分量） =====================
class TSPEncoder(nn.Module):
    def __init__(self, in_dim, embedding_dim, kernel_size=7, freq_modes=24,
                 se_reduction=16, use_se=True, use_trend=True,
                 use_seasonal=True, use_peak=True):
        super().__init__()
        self.use_se = use_se
        self.use_trend = use_trend
        self.use_seasonal = use_seasonal
        self.use_peak = use_peak

        self.decomp_ts = series_decomp_multi(kernel_size=[5, 7])

        self.trend_proj = nn.Sequential(
            nn.Linear(in_dim, embedding_dim),
            nn.GELU(),
            nn.LayerNorm(embedding_dim)
        )
        self.season_proj = nn.Sequential(
            nn.Linear(in_dim, embedding_dim),
            nn.GELU(),
            nn.LayerNorm(embedding_dim)
        )
        self.peak_proj = nn.Sequential(
            nn.Linear(in_dim, embedding_dim),
            nn.GELU(),
            nn.LayerNorm(embedding_dim)
        )

        self.trend_se = SEBlock(embedding_dim, reduction=se_reduction)
        self.season_se = SEBlock(embedding_dim, reduction=se_reduction)
        self.peak_se = SEBlock(embedding_dim, reduction=se_reduction)

        # 统计实际使用的分量数，动态调整融合层输入维度
        n_components = sum([use_trend, use_seasonal, use_peak])
        self.fusion = nn.Sequential(
            nn.Linear(embedding_dim * n_components, embedding_dim),
            nn.GELU(),
            nn.LayerNorm(embedding_dim)
        )
        self.residual = nn.Linear(in_dim, embedding_dim)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        x = torch.nan_to_num(x)
        B, L, C = x.shape
        res = self.residual(x)

        seasonal, trend = self.decomp_ts(x)
        coarse_season = F.avg_pool1d(
            seasonal.transpose(1, 2),
            kernel_size=3,
            stride=1,
            padding=1
        ).transpose(1, 2)
        peak = seasonal - coarse_season

        emb_list = []
        if self.use_trend:
            te = self.trend_proj(trend)
            if self.use_se:
                te = self.trend_se(te)
            emb_list.append(te)
        if self.use_seasonal:
            se = self.season_proj(coarse_season)
            if self.use_se:
                se = self.season_se(se)
            emb_list.append(se)
        if self.use_peak:
            pe = self.peak_proj(peak)
            if self.use_se:
                pe = self.peak_se(pe)
            emb_list.append(pe)

        fused = torch.cat(emb_list, dim=-1) if len(emb_list) > 1 else emb_list[0]
        fused = self.fusion(fused) + res
        fused = self.dropout(fused)

        return torch.nan_to_num(fused)

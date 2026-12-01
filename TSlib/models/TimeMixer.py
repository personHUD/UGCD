import torch
import torch.nn as nn
import torch.nn.functional as F


class RevIN(nn.Module):
    """Reversible Instance Normalization"""
    def __init__(self, num_features, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.affine = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x, mode='norm'):
        if mode == 'norm':
            self._get_statistics(x)
            x = self._normalize(x)
        else:
            x = self._denormalize(x)
        return x

    def _get_statistics(self, x):
        self.mean = x.mean(dim=1, keepdim=True).detach()
        self.stdev = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps).detach()

    def _normalize(self, x):
        x = x - self.mean
        x = x / self.stdev
        return x * self.affine + self.bias

    def _denormalize(self, x):
        x = (x - self.bias) / self.affine
        x = x * self.stdev
        x = x + self.mean
        return x


class SeriesDecomp(nn.Module):
    """Moving average decomposition: x = seasonal + trend"""
    def __init__(self, kernel_size):
        super().__init__()
        self.avg = nn.AvgPool1d(kernel_size, stride=1, padding=(kernel_size - 1) // 2,
                                count_include_pad=False)

    def forward(self, x):
        trend = self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)
        seasonal = x - trend
        return seasonal, trend


class DownsampleAvg(nn.Module):
    """Average pooling for multi-scale partitioning (factor 2)"""
    def __init__(self, d_model, kernel_size=3):
        super().__init__()
        self.pool = nn.AvgPool1d(kernel_size, stride=2, padding=kernel_size // 2,
                                 count_include_pad=False)

    def forward(self, x):
        return self.pool(x.permute(0, 2, 1)).permute(0, 2, 1)


class UpsampleConv(nn.Module):
    """Nearest-neighbour upsample for cross-scale mixing"""
    def __init__(self, d_model):
        super().__init__()
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=3, stride=1, padding=1)

    def forward(self, x, target_len):
        x = x.permute(0, 2, 1)
        x = F.interpolate(x, size=target_len, mode='nearest')
        x = self.conv(x)
        return x.permute(0, 2, 1)


class MLPBlock(nn.Module):
    def __init__(self, d_model, d_ff=None, dropout=0.1):
        super().__init__()
        d_ff = d_ff or d_model * 4
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class PDMBlock(nn.Module):
    """Past Decomposable Mixing: seasonal-trend decomp + within/cross-scale mixing"""
    def __init__(self, d_model, decomp_kernel, d_ff=None, dropout=0.1):
        super().__init__()
        self.decomp = SeriesDecomp(decomp_kernel)
        self.seasonal_mix = MLPBlock(d_model, d_ff, dropout)
        self.trend_mix = MLPBlock(d_model, d_ff, dropout)
        self.cross_seasonal = nn.Linear(d_model, d_model)
        self.cross_trend = nn.Linear(d_model, d_model)
        self.upsample = UpsampleConv(d_model)

    def forward(self, x, x_coarse=None):
        seasonal, trend = self.decomp(x)

        if x_coarse is not None:
            coarse_up = self.upsample(x_coarse, x.size(1))
            coarse_seasonal, coarse_trend = self.decomp(coarse_up)
            seasonal = seasonal + self.cross_seasonal(coarse_seasonal)
            trend = trend + self.cross_trend(coarse_trend)

        seasonal = seasonal + self.seasonal_mix(seasonal)
        trend = trend + self.trend_mix(trend)

        return seasonal + trend


class FMMBlock(nn.Module):
    """Future Multipredictor Mixing"""
    def __init__(self, seq_len, pred_len, d_model, n_scales):
        super().__init__()
        self.predictors = nn.ModuleList([
            nn.Linear(seq_len // (2 ** i), pred_len)
            for i in range(n_scales)
        ])
        self.cross_mixes = nn.ModuleList([
            nn.Linear(d_model, d_model) if i > 0 else nn.Identity()
            for i in range(n_scales)
        ])
        self.upsample = UpsampleConv(d_model)

    def forward(self, multi_scale_h):
        S = len(multi_scale_h)
        preds = []

        for i in range(S):
            h = multi_scale_h[i]
            pred = self.predictors[i](h.permute(0, 2, 1))
            pred = pred.permute(0, 2, 1)
            preds.append(pred)

        # Top-down mixing
        for i in range(S - 2, -1, -1):
            coarse_pred = self.upsample(preds[i + 1], preds[i].size(1))
            preds[i] = preds[i] + self.cross_mixes[i](coarse_pred)

        return preds[0]


class Model(nn.Module):
    """
    TimeMixer: Decomposable Multiscale Mixing for Time Series Forecasting (AAAI 2024)
    """
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        c_out = getattr(configs, 'c_out', configs.enc_in)
        d_model = getattr(configs, 'd_model', 128)
        d_ff = getattr(configs, 'd_ff', 256)
        n_layers = getattr(configs, 'e_layers', 2)
        dropout = getattr(configs, 'dropout', 0.1)
        n_scales = getattr(configs, 'n_scales', 0) or max(2, min(3, self.seq_len // 16))
        raw_kernel = getattr(configs, 'decomp_kernel', 0) or min(25, max(7, self.seq_len // 4))
        decomp_kernel = raw_kernel if raw_kernel % 2 == 1 else raw_kernel + 1  # must be odd

        # RevIN — normalization for input features
        self.revin = RevIN(self.enc_in)

        # Input projection enc_in → d_model
        self.input_proj = nn.Linear(self.enc_in, d_model)

        # Multi-scale downsampling (avg pooling)
        self.down_pools = nn.ModuleList()
        for _ in range(n_scales - 1):
            self.down_pools.append(DownsampleAvg(d_model))

        # PDM blocks
        self.pdm_layers = nn.ModuleList()
        for _ in range(n_layers):
            self.pdm_layers.append(PDMBlock(d_model, decomp_kernel, d_ff, dropout))

        # FMM
        self.fmm = FMMBlock(self.seq_len, self.pred_len, d_model, n_scales)

        # Output: d_model → enc_in (for RevIN denorm), then enc_in → c_out
        self.output_proj = nn.Linear(d_model, self.enc_in)
        self.final_proj = nn.Identity() if self.enc_in == c_out else nn.Linear(self.enc_in, c_out)

        self.n_scales = n_scales
        self.c_out = c_out

    def _build_multi_scale(self, x):
        scales = [x]
        for down in self.down_pools:
            scales.append(down(scales[-1]))
        return scales

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        # RevIN norm on input features
        x = self.revin(x_enc, 'norm')

        # Project to d_model
        x = self.input_proj(x)

        # Multi-scale partitioning
        scales = self._build_multi_scale(x)

        # PDM stacked layers (bottom-up pass: coarse → fine)
        # Cross-scale mixing uses ALREADY-PROCESSED coarser scale
        for pdm in self.pdm_layers:
            new_scales = []
            for i in range(len(scales) - 1, -1, -1):
                coarse_h = None if i == len(scales) - 1 else new_scales[-1]
                h = pdm(scales[i], coarse_h)
                new_scales.append(h)
            scales = list(reversed(new_scales))

        # FMM prediction fusion
        output = self.fmm(scales)  # [B, pred_len, d_model]

        # Project back to enc_in for RevIN denorm
        output = self.output_proj(output)  # [B, pred_len, enc_in]

        # RevIN denorm
        output = self.revin(output, 'denorm')  # [B, pred_len, enc_in]

        # Final projection to c_out if needed
        output = self.final_proj(output)  # [B, pred_len, c_out]

        return output

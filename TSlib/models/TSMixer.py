import torch
import torch.nn as nn
import torch.nn.functional as F


class TSMixerBlock(nn.Module):
    """Single TSMixer block: time mixing + feature mixing with residual."""
    def __init__(self, seq_len, hidden_dim, enc_in, dropout=0.1):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.Linear(seq_len, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, seq_len),
            nn.Dropout(dropout),
        )
        self.feature_mlp = nn.Sequential(
            nn.Linear(enc_in, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, enc_in),
            nn.Dropout(dropout),
        )
        self.norm_time = nn.LayerNorm(seq_len)
        self.norm_feat = nn.LayerNorm(enc_in)

    def forward(self, x):
        # x: [B, L, D]
        # Time mixing: mix along L, shared across D
        x_t = x.permute(0, 2, 1)  # [B, D, L]
        x_t = self.norm_time(x_t)  # LN along L
        x_t = self.time_mlp(x_t)   # [B, D, L]
        x = x + x_t.permute(0, 2, 1)  # [B, L, D]

        # Feature mixing: mix along D, shared across L
        x_f = self.norm_feat(x)    # LN along D
        x_f = self.feature_mlp(x_f)  # [B, L, D]
        x = x + x_f

        return x


class Model(nn.Module):
    """
    TSMixer: Lightweight MLP-Mixer Model for Multivariate Time Series Forecasting
    (KDD 2023)

    Uses stacked MLP blocks to mix information across time and feature dimensions.
    """
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.c_out = getattr(configs, 'c_out', configs.enc_in)

        n_blocks = getattr(configs, 'e_layers', 2)
        hidden_dim = getattr(configs, 'd_model', 64)
        dropout = getattr(configs, 'dropout', 0.1)

        # Input projection (optional, if enc_in != c_out)
        self.input_proj = nn.Linear(self.enc_in, self.c_out) if self.enc_in != self.c_out else nn.Identity()

        # TSMixer blocks
        self.blocks = nn.ModuleList([
            TSMixerBlock(self.seq_len, hidden_dim, self.c_out, dropout)
            for _ in range(n_blocks)
        ])

        # Output projection: pool over time then project to pred_len
        self.head = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        # x_enc: [B, L, D]
        x = self.input_proj(x_enc)  # [B, L, c_out]

        # TSMixer blocks
        for block in self.blocks:
            x = block(x)  # [B, L, c_out]

        # Output: transpose to [B, c_out, L], project to [B, c_out, pred_len], transpose back
        x = x.permute(0, 2, 1)  # [B, c_out, L]
        x = self.head(x)        # [B, c_out, pred_len]
        x = x.permute(0, 2, 1)  # [B, pred_len, c_out]

        return x[:, -self.pred_len:, :self.c_out]

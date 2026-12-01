import torch
import torch.nn as nn
import torch.nn.functional as F


class RevIN(nn.Module):
    """Reversible Instance Normalization (RevIN)"""
    def __init__(self, num_features, eps=1e-5, affine=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if self.affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x, mode='norm'):
        if mode == 'norm':
            self._get_statistics(x)
            return self._normalize(x)
        elif mode == 'denorm':
            return self._denormalize(x)

    def _get_statistics(self, x):
        self.mean = torch.mean(x, dim=1, keepdim=True).detach()
        self.stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + self.eps).detach()

    def _normalize(self, x):
        x = x - self.mean
        x = x / self.stdev
        if self.affine:
            x = x * self.weight + self.bias
        return x

    def _denormalize(self, x):
        if self.affine:
            x = x - self.bias
            x = x / self.weight
        x = x * self.stdev
        x = x + self.mean
        return x


class PatchMixerBlock(nn.Module):
    """Depthwise separable convolution block for PatchMixer"""
    def __init__(self, num_patches, d_model, kernel_size=3, dropout=0.1):
        super().__init__()
        self.depthwise = nn.Conv1d(d_model, d_model, kernel_size,
                                   padding=kernel_size // 2, groups=d_model)
        self.pointwise = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.bn1 = nn.BatchNorm1d(d_model)
        self.bn2 = nn.BatchNorm1d(d_model)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [B, N, d_model]  (N = num_patches)
        x = x.permute(0, 2, 1)  # [B, d_model, N]
        # Depthwise conv: mix along patch dimension, per feature channel
        x1 = self.depthwise(x)     # [B, d_model, N]
        x1 = self.bn1(x1)
        x1 = self.activation(x1)
        x1 = self.dropout(x1)
        # Pointwise conv: mix feature channels, per patch position
        x2 = self.pointwise(x1)    # [B, d_model, N]
        x2 = self.bn2(x2)
        x2 = self.activation(x2)
        x2 = self.dropout(x2)
        # Residual
        x = x + x2
        x = x.permute(0, 2, 1)  # [B, N, d_model]
        return x


class Model(nn.Module):
    """
    PatchMixer: A Patch-Mixing Architecture for Long-Term Time Series Forecasting
    (arXiv 2310.00655)

    Key components:
    - RevIN instance normalization (per-channel)
    - Overlapping patch embedding (patch_len=16, stride=8)
    - Depthwise separable conv blocks (within-patch + between-patch mixing)
    - Dual head: linear + MLP, outputs summed
    - Channel independence (each channel processed separately)
    """
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.c_out = getattr(configs, 'c_out', configs.enc_in)

        # Model hyperparams
        d_model = getattr(configs, 'd_model', 128)
        n_blocks = getattr(configs, 'e_layers', 2)
        dropout = getattr(configs, 'dropout', 0.1)
        patch_len = getattr(configs, 'patch_len', 16)
        stride = getattr(configs, 'stride', 8)
        kernel_size = getattr(configs, 'kernel_size', 3)

        # Derived: number of patches
        self.patch_len = patch_len
        self.stride = stride
        self.num_patches = (self.seq_len - patch_len) // stride + 1
        if self.num_patches < 1:
            self.num_patches = 1

        # Channel independence
        self.revin = RevIN(self.enc_in)

        # Patch embedding: project each patch to d_model
        self.patch_embedding = nn.Linear(patch_len, d_model)

        # Stacked PatchMixer blocks
        self.blocks = nn.ModuleList([
            PatchMixerBlock(self.num_patches, d_model, kernel_size, dropout)
            for _ in range(n_blocks)
        ])

        # Dual head
        # Linear head
        self.linear_head = nn.Linear(self.num_patches * d_model, self.pred_len)
        # MLP head
        mlp_hidden = getattr(configs, 'd_ff', self.pred_len * 4)
        self.mlp_head = nn.Sequential(
            nn.Linear(self.num_patches * d_model, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, self.pred_len),
        )

        # Output projection (if enc_in != c_out)
        self.proj = nn.Linear(self.enc_in, self.c_out) if self.enc_in != self.c_out else nn.Identity()

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        # x_enc: [B, L, D]
        B, L, D = x_enc.shape

        # RevIN normalize (per-channel)
        x = self.revin(x_enc, mode='norm')  # [B, L, D]

        # Channel independence: process each channel separately
        # Reshape to [B*D, L] for per-channel processing
        x = x.permute(0, 2, 1)  # [B, D, L]
        x = x.reshape(-1, L)    # [B*D, L]

        # Patch: unfold into overlapping patches
        # [B*D, L] → [B*D, num_patches, patch_len]
        x = x.unfold(-1, self.patch_len, self.stride)  # [B*D, N, P]

        # Patch embedding: [B*D, N, P] → [B*D, N, d_model]
        x = self.patch_embedding(x)

        # PatchMixer blocks
        for block in self.blocks:
            x = block(x)  # [B*D, N, d_model]

        # Flatten
        x = x.reshape(B * D, -1)  # [B*D, N*d_model]

        # Dual head: linear + MLP
        pred_linear = self.linear_head(x)   # [B*D, pred_len]
        pred_mlp = self.mlp_head(x)         # [B*D, pred_len]
        pred = pred_linear + pred_mlp       # [B*D, pred_len]

        # Reshape back to [B, D, pred_len] → [B, pred_len, D]
        pred = pred.reshape(B, D, -1)    # [B, D, pred_len]
        pred = pred.permute(0, 2, 1)     # [B, pred_len, D]

        # RevIN denormalize
        pred = self.revin(pred, mode='denorm')

        # Output projection
        pred = self.proj(pred)

        return pred[:, -self.pred_len:, :self.c_out]

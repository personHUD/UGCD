import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class RevIN(nn.Module):
    """Reversible Instance Normalization"""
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
        self.stdev = torch.sqrt(
            torch.var(x, dim=1, keepdim=True, unbiased=False) + self.eps).detach()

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


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float()
                    * -(math.log(10000.0) / d_model)).exp()
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.pe[:, :x.size(1)]


class SelfAttention(nn.Module):
    """Multi-head self-attention"""
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_head = d_model // n_heads
        self.n_heads = n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, L, D = x.shape
        Q = self.q_proj(x).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        K = self.k_proj(x).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        V = self.v_proj(x).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        attn = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_head)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, L, D)
        return self.out_proj(out)


class CrossAttention(nn.Module):
    """Multi-head cross-attention: query attends to key/value"""
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_head = d_model // n_heads
        self.n_heads = n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value):
        B, Lq, D = query.shape
        Lk = key.shape[1]
        Q = self.q_proj(query).view(B, Lq, self.n_heads, self.d_head).transpose(1, 2)
        K = self.k_proj(key).view(B, Lk, self.n_heads, self.d_head).transpose(1, 2)
        V = self.v_proj(value).view(B, Lk, self.n_heads, self.d_head).transpose(1, 2)
        attn = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_head)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, Lq, D)
        return self.out_proj(out)


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1, activation='gelu'):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.gelu if activation == 'gelu' else F.relu

    def forward(self, x):
        return self.dropout(self.linear2(self.dropout(self.activation(self.linear1(x)))))


class Model(nn.Module):
    """
    TimeXer: Empowering Transformers for Time Series Forecasting
    with Exogenous Variables (NeurIPS 2024)

    Architecture:
    - Endogenous (target) vars: non-overlapping patches + learnable global token
    - Exogenous vars: variate-level tokens (whole series -> linear)
    - Self-attention on endogenous tokens (per-channel)
    - Cross-attention: global token (Q) attends to exogenous tokens (K,V)
    """
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.c_out = getattr(configs, 'c_out', configs.enc_in)

        d_model = getattr(configs, 'd_model', 128)
        n_heads = getattr(configs, 'n_heads', 4)
        d_ff = getattr(configs, 'd_ff', 256)
        e_layers = getattr(configs, 'e_layers', 2)
        dropout = getattr(configs, 'dropout', 0.1)
        activation = getattr(configs, 'activation', 'gelu')
        patch_len = getattr(configs, 'patch_len', 16)

        # Endogenous = target vars; Exogenous = remaining input vars
        self.n_endo = self.c_out
        self.n_exo = self.enc_in - self.c_out

        # Non-overlapping patches
        self.patch_len = patch_len
        self.stride = patch_len
        self.num_patches = max(1, (self.seq_len - patch_len) // self.stride + 1)

        # RevIN
        self.revin = RevIN(self.enc_in)

        # Endogenous: patch embedding + positional encoding
        self.endo_patch_embed = nn.Linear(patch_len, d_model)
        self.endo_pos_embed = PositionalEmbedding(d_model)

        # Global token (learnable, per endogenous channel)
        self.endo_global_token = nn.Parameter(torch.randn(1, 1, d_model))

        # Exogenous: variate-level embedding (full series -> d_model)
        if self.n_exo > 0:
            self.exo_embed = nn.Linear(self.seq_len, d_model)

        # Shared encoder sub-layers
        self.self_attn_layers = nn.ModuleList([
            SelfAttention(d_model, n_heads, dropout) for _ in range(e_layers)
        ])
        if self.n_exo > 0:
            self.cross_attn_layers = nn.ModuleList([
                CrossAttention(d_model, n_heads, dropout) for _ in range(e_layers)
            ])
        self.ff_layers = nn.ModuleList([
            FeedForward(d_model, d_ff, dropout, activation) for _ in range(e_layers)
        ])
        self.norm_layers = nn.ModuleList([
            nn.ModuleList([nn.LayerNorm(d_model) for _ in range(3)])
            for _ in range(e_layers)
        ])
        self.dropout = nn.Dropout(dropout)

        # Output head: flattened patches -> pred_len
        self.head = nn.Linear(self.num_patches * d_model, self.pred_len)

        # Output projection (enc_in -> c_out)
        self.proj = nn.Linear(self.enc_in, self.c_out) if self.enc_in != self.c_out else nn.Identity()

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        B, L, D = x_enc.shape

        # RevIN normalize
        x = self.revin(x_enc, mode='norm')

        # Split endogenous / exogenous
        endo = x[:, :, :self.n_endo]  # [B, L, n_endo]
        exo = x[:, :, self.n_endo:] if self.n_exo > 0 else None

        # --- Endogenous: channel-independent patching ---
        # [B, n_endo, L] -> [B*n_endo, L]
        endo = endo.permute(0, 2, 1).reshape(-1, L)
        # Non-overlapping patches
        endo = endo.unfold(-1, self.patch_len, self.stride)  # [B*n_endo, N, patch_len]
        endo_tokens = self.endo_patch_embed(endo)  # [B*n_endo, N, d_model]
        endo_tokens = endo_tokens + self.endo_pos_embed(endo_tokens)

        # Add global token per endogenous channel
        global_token = self.endo_global_token.expand(B * self.n_endo, -1, -1)
        endo_tokens = torch.cat([global_token, endo_tokens], dim=1)  # [B*n_endo, N+1, d_model]

        # --- Exogenous: variate-level tokens ---
        exo_tokens = None
        if exo is not None:
            exo_tokens = self.exo_embed(exo.permute(0, 2, 1))  # [B, n_exo, d_model]

        # --- Encoder layers ---
        # endo_tokens: [B*n_endo, N+1, d_model] for per-channel self-attention
        # For cross-attn, we reshape to [B, n_endo, N+1, d_model] and expand exo_tokens
        for i in range(len(self.self_attn_layers)):
            # Self-attention (per-channel, works in flat [B*n_endo] dim)
            residual = endo_tokens
            endo_tokens = self.norm_layers[i][0](endo_tokens)
            endo_tokens = residual + self.dropout(self.self_attn_layers[i](endo_tokens))

            # Cross-attention: global token (first) attends to exogenous tokens
            if exo_tokens is not None:
                endo_tokens = endo_tokens.view(B, self.n_endo, -1, endo_tokens.shape[-1])
                global_t = endo_tokens[:, :, :1, :]  # [B, n_endo, 1, d_model]

                residual_g = global_t
                global_t = self.norm_layers[i][1](global_t)

                # Each endogenous channel independently attends to exogenous tokens
                g_flat = global_t.reshape(B * self.n_endo, 1, -1)
                exo_expanded = exo_tokens.repeat_interleave(self.n_endo, dim=0)
                g_flat = residual_g.reshape(B * self.n_endo, 1, -1) + self.dropout(
                    self.cross_attn_layers[i](g_flat, exo_expanded, exo_expanded)
                )
                global_t = g_flat.view(B, self.n_endo, 1, -1)
                endo_tokens = torch.cat([global_t, endo_tokens[:, :, 1:, :]], dim=2)
                endo_tokens = endo_tokens.reshape(B * self.n_endo, -1, endo_tokens.shape[-1])

            # Feed-forward
            residual = endo_tokens
            endo_tokens = self.norm_layers[i][2](endo_tokens)
            endo_tokens = residual + self.dropout(self.ff_layers[i](endo_tokens))

        # --- Output ---
        endo_tokens = endo_tokens.view(B, self.n_endo, -1, endo_tokens.shape[-1])
        patch_tokens = endo_tokens[:, :, 1:, :]  # remove global token -> [B, n_endo, N, d_model]

        # Flatten and project
        flat = patch_tokens.reshape(B, self.n_endo, -1)
        pred = self.head(flat)  # [B, n_endo, pred_len]
        pred = pred.permute(0, 2, 1)  # [B, pred_len, n_endo]

        # Pad to full enc_in for RevIN denormalize
        if self.n_endo < self.enc_in:
            pad = torch.zeros(B, self.pred_len, self.enc_in - self.n_endo, device=x.device)
            pred = torch.cat([pred, pad], dim=-1)

        # RevIN denormalize
        pred = self.revin(pred, mode='denorm')
        pred = self.proj(pred)

        return pred[:, -self.pred_len:, :self.c_out]

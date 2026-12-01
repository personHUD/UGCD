import torch
import torch.nn as nn


class RevIN(nn.Module):
    """Reversible Instance Normalization (RevIN)"""
    def __init__(self, num_features, eps=1e-5, affine=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x, mode='norm'):
        if mode == 'norm':
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == 'denorm':
            x = self._denormalize(x)
        return x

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


class Model(nn.Module):
    """
    RLinear: RevIN + Linear for long-term time series forecasting.

    Paper: "Reversible Instance Normalization for Accurate Time-Series
            Forecasting against Distribution Shift" (ICLR 2023)
    """
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.c_out = getattr(configs, 'c_out', configs.enc_in)
        self.individual = getattr(configs, 'individual', False)

        # RevIN
        self.revin = RevIN(self.enc_in)

        if self.individual:
            self.linears = nn.ModuleList()
            for _ in range(self.enc_in):
                self.linears.append(nn.Linear(self.seq_len, self.pred_len))
        else:
            self.linear = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        # x_enc: [B, L, D]
        # RevIN norm
        x = self.revin(x_enc, 'norm')

        # Linear projection
        x = x.permute(0, 2, 1)  # [B, D, L]
        if self.individual:
            out = torch.zeros(x.shape[0], self.enc_in, self.pred_len, device=x.device)
            for i in range(self.enc_in):
                out[:, i, :] = self.linears[i](x[:, i, :])
        else:
            out = self.linear(x)  # [B, D, pred_len]
        out = out.permute(0, 2, 1)  # [B, pred_len, D]

        # RevIN denorm
        out = self.revin(out, 'denorm')

        return out[:, -self.pred_len:, :self.c_out]

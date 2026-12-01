import torch
import torch.nn as nn


class Model(nn.Module):
    """
    NLinear: Normalization + Linear for long-term time series forecasting.

    Paper: "Are Transformers Effective for Time Series Forecasting?" (AAAI 2023)
    Normalizes input by subtracting the last value, applies linear layer, adds the
    subtracted value back to output.
    """

    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.c_out = getattr(configs, 'c_out', configs.enc_in)
        self.individual = getattr(configs, 'individual', False)

        if self.individual:
            self.linears = nn.ModuleList()
            for _ in range(self.enc_in):
                self.linears.append(nn.Linear(self.seq_len, self.pred_len))
        else:
            self.linear = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        # x_enc: [B, L, D]
        # Normalization: subtract last value
        last = x_enc[:, -1:, :]  # [B, 1, D]
        x = x_enc - last

        # Linear projection
        x = x.permute(0, 2, 1)  # [B, D, L]
        if self.individual:
            out = torch.zeros(x.shape[0], self.enc_in, self.pred_len, device=x.device)
            for i in range(self.enc_in):
                out[:, i, :] = self.linears[i](x[:, i, :])
        else:
            out = self.linear(x)  # [B, D, pred_len]
        out = out.permute(0, 2, 1)  # [B, pred_len, D]

        # Denormalization: add last value back
        out = out + last

        return out[:, -self.pred_len:, :self.c_out]

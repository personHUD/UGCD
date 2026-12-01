import torch
import torch.nn as nn


class Model(nn.Module):
    """
    iTransformer: Inverted Transformer for Time Series Forecasting.

    Instead of applying self-attention to the time dimension (each timestep as
    a token), iTransformer treats each VARIABLE as a token and applies attention
    along the variable dimension. This captures cross-variate dependencies while
    using linear layers for temporal modeling.

    Paper: https://arxiv.org/abs/2310.06625 (ICLR 2024)
    """
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        c_out = getattr(configs, 'c_out', configs.enc_in)
        d_model = getattr(configs, 'd_model', 128)
        n_heads = getattr(configs, 'n_heads', 4)
        d_ff = getattr(configs, 'd_ff', 256)
        e_layers = getattr(configs, 'e_layers', 2)
        dropout = getattr(configs, 'dropout', 0.1)

        # Variable tokenization: each variable's full seq → d_model embedding
        self.tokenizer = nn.Linear(self.seq_len, d_model)

        # Learnable positional embedding for variable order
        self.pos_embed = nn.Parameter(torch.randn(1, self.enc_in, d_model))

        # Transformer encoder — attention applied on variable dimension
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, activation='gelu', batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=e_layers)

        # Prediction head
        self.head = nn.Linear(d_model, self.pred_len)

        # Project enc_in → c_out if different (e.g. FD001: 15→1)
        self.proj = nn.Linear(self.enc_in, c_out) if self.enc_in != c_out else nn.Identity()

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        # x_enc: [B, seq_len, enc_in]
        # Permute to [B, enc_in, seq_len] — each row = one variable's full time series
        x = x_enc.permute(0, 2, 1)  # [B, D, L]

        # Tokenize: project each variable's sequence to d_model
        x = self.tokenizer(x)  # [B, D, d_model]

        # Add positional embedding
        x = x + self.pos_embed

        # Transformer encoder — self-attention along variable dimension
        x = self.encoder(x)  # [B, D, d_model]

        # Predict each variable's future values
        x = self.head(x)  # [B, D, pred_len]

        # Permute back to [B, pred_len, D]
        x = x.permute(0, 2, 1)  # [B, pred_len, enc_in]

        # Project to c_out if needed
        x = self.proj(x)  # [B, pred_len, c_out]

        return x

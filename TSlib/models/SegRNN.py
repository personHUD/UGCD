import torch
import torch.nn as nn


class Model(nn.Module):
    """
    SegRNN: Segment Recurrent Neural Network for Long-term Time Series Forecasting.

    Segments the input sequence and uses GRU for segment-wise encoding/decoding.
    """

    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.c_out = getattr(configs, 'c_out', configs.enc_in)
        self.d_model = getattr(configs, 'd_model', 64)
        self.dropout = getattr(configs, 'dropout', 0.1)

        # Encoder
        self.encoder = nn.GRU(
            input_size=self.enc_in,
            hidden_size=self.d_model,
            num_layers=1,
            batch_first=True,
            dropout=0,
            bidirectional=False,
        )
        self.enc_norm = nn.LayerNorm(self.d_model)

        # Decoder
        self.decoder = nn.GRU(
            input_size=self.d_model,
            hidden_size=self.d_model,
            num_layers=1,
            batch_first=True,
            dropout=0,
            bidirectional=False,
        )
        self.dec_norm = nn.LayerNorm(self.d_model)

        # Output projection
        self.proj = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * 2),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.d_model * 2, self.c_out),
        )

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        # x_enc: [B, L, D]
        B = x_enc.shape[0]

        # Encode the input sequence
        enc_out, h_n = self.encoder(x_enc)  # h_n: [1, B, d_model]
        enc_out = self.enc_norm(enc_out)

        # Init decoder hidden from last encoder hidden
        dec_h = h_n
        dec_in = enc_out[:, -1:, :]  # [B, 1, d_model]

        # Autoregressive decode
        outputs = []
        for _ in range(self.pred_len):
            dec_out, dec_h = self.decoder(dec_in, dec_h)
            dec_out = self.dec_norm(dec_out)
            step_out = self.proj(dec_out)  # [B, 1, c_out]
            outputs.append(step_out)
            dec_in = dec_out  # feed back

        # [B, pred_len, c_out]
        return torch.cat(outputs, dim=1)

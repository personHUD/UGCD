#!/usr/bin/env python
# encoding: utf-8
"""
mLSTM — 简化版下游 LSTM 预测模型

旧版结构: encode(LSTM) + decoder(LSTM) 两层堆叠、隐层固定 128，
且每次 forward 用 randn 随机初始化 h0/c0（评估结果不确定）。
新版结构: 单层 LSTM(batch_first) + FC 输出头，隐状态零初始化（确定性）。

复杂度旋钮（在 configs/{dataset}/LSTM.conf 的 [model] 段或 args 中调整）:
  lstm_hidden : 隐层维度    (默认 64, 旧版固定 128)
  lstm_layers : LSTM 层数   (默认 1,  旧版 encode+decoder 共 2 层)
  lstm_dropout: 输出 Dropout (默认 0.1)
"""
import torch
import torch.nn as nn
import warnings
warnings.filterwarnings("ignore")


class mLSTM(torch.nn.Module):
    def __init__(self, args):
        super(mLSTM, self).__init__()
        self.seq_len = args.seq_len
        self.pre_len = args.pred_len
        self.enc_in = args.enc_in
        self.c_out = args.c_out
        self.dataset = args.dataset

        # ── 复杂度旋钮 ──
        self.lstm_hidden = getattr(args, 'lstm_hidden', 64)
        self.lstm_layers = getattr(args, 'lstm_layers', 1)
        self.lstm_dropout = getattr(args, 'lstm_dropout', 0.1)

        self.lstm = nn.LSTM(input_size=self.enc_in,
                            hidden_size=self.lstm_hidden,
                            num_layers=self.lstm_layers,
                            batch_first=True)
        self.fc = nn.Linear(self.lstm_hidden, self.pre_len * self.c_out)
        self.drop = nn.Dropout(self.lstm_dropout)

    def forward(self, x, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        sample_num = x.shape[0]

        # 残差预测: 非 C-MAPSS 数据集先减去最后一步，输出时加回
        if self.dataset not in ['FD001', 'FD002', 'FD003', 'FD004']:
            seq_last = x[:, -1, :].unsqueeze(1)      # [B, 1, F]
            x = x - seq_last

        # x: [B, L, F] → lstm → [B, L, H]，取最后一步; 隐状态零初始化（确定性）
        out, _ = self.lstm(x)
        out = out[:, -1]                             # [B, H]

        # out = self.drop(self.fc(out))                # [B, pre_len * c_out]
        out = self.fc(out)
        out = out.reshape(sample_num, self.pre_len, self.c_out)

        if self.dataset in ['FD001', 'FD002', 'FD003', 'FD004']:
            return out
        if self.c_out == self.enc_in:
            out = out + seq_last
        return out

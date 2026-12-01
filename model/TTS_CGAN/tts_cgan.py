"""A dependency-light, variable-shape TTS-CGAN implementation.

The upstream project fixes the ECG shape (187, 1) and five classes.  This
version keeps its label-conditioned Transformer idea while making sequence
length and channel count configurable for GenDataCode datasets.
"""
from __future__ import annotations

import torch
from torch import nn


class TTSGenerator(nn.Module):
    def __init__(self, seq_len: int, channels: int, num_classes: int = 5,
                 latent_dim: int = 128, embed_dim: int = 64, depth: int = 3,
                 heads: int = 4, dropout: float = 0.1):
        super().__init__()
        if embed_dim % heads:
            raise ValueError("embed_dim must be divisible by heads")
        self.seq_len, self.channels = seq_len, channels
        self.label = nn.Embedding(num_classes, embed_dim)
        self.input = nn.Linear(latent_dim + embed_dim, seq_len * embed_dim)
        layer = nn.TransformerEncoderLayer(embed_dim, heads, embed_dim * 4,
                                           dropout=dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, depth)
        # GenDataCode's default generator space is max01; keep synthetic
        # values in the same space as the real windows used by the trainer.
        self.output = nn.Sequential(nn.Linear(embed_dim, channels), nn.Sigmoid())

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        x = self.input(torch.cat((z, self.label(labels)), dim=1))
        x = self.encoder(x.view(-1, self.seq_len, self.input.out_features // self.seq_len))
        return self.output(x)


class TTSDiscriminator(nn.Module):
    def __init__(self, seq_len: int, channels: int, num_classes: int = 5,
                 embed_dim: int = 64, depth: int = 3, heads: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        if embed_dim % heads:
            raise ValueError("embed_dim must be divisible by heads")
        self.label = nn.Embedding(num_classes, embed_dim)
        self.input = nn.Linear(channels, embed_dim)
        layer = nn.TransformerEncoderLayer(embed_dim, heads, embed_dim * 4,
                                           dropout=dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, depth)
        self.adv = nn.Linear(embed_dim, 1)
        self.cls = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor):
        h = self.encoder(self.input(x))
        pooled = h.mean(dim=1)
        return self.adv(pooled).squeeze(-1), self.cls(pooled)

# -*- coding: utf-8 -*-
"""A faithful, dependency-light implementation of the CTS pipeline.

The implementation follows CTS (arXiv:2403.03698):
VAE -> condition clustering -> DCS (near/far clusters) -> NNS in latent
space -> white-box condition mapping -> VAE decoding.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


class WindowVAE(nn.Module):
    """Shape-agnostic VAE for fixed-length time-series windows."""
    def __init__(self, seq_len: int, channels: int, latent_dim: int = 32,
                 hidden_dim: int = 256):
        super().__init__()
        self.seq_len, self.channels, self.latent_dim = seq_len, channels, latent_dim
        n = seq_len * channels
        self.encoder = nn.Sequential(nn.Linear(n, hidden_dim), nn.GELU(),
                                     nn.LayerNorm(hidden_dim))
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.GELU(),
                                     nn.Linear(hidden_dim, n), nn.Sigmoid())

    def encode(self, x):
        h = self.encoder(x.flatten(1))
        return self.mu(h), self.logvar(h)

    def reparameterize(self, mu, logvar):
        return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)

    def decode(self, z):
        return self.decoder(z).view(-1, self.seq_len, self.channels)

    def forward(self, x):
        mu, logvar = self.encode(x)
        return self.decode(self.reparameterize(mu, logvar)), mu, logvar


def _kmeans(x: np.ndarray, k: int, iters: int = 50, seed: int = 3407):
    rng = np.random.RandomState(seed)
    k = max(1, min(int(k), len(x)))
    centers = x[rng.choice(len(x), k, replace=False)].copy()
    labels = np.zeros(len(x), dtype=np.int64)
    for _ in range(iters):
        d = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        new_labels = d.argmin(1)
        if np.array_equal(labels, new_labels):
            break
        labels = new_labels
        for j in range(k):
            hit = x[labels == j]
            if len(hit):
                centers[j] = hit.mean(0)
    return labels, centers


class CTSGenerator:
    """CTS training and generation stages for GenDataCode windows."""
    def __init__(self, seq_len, channels, latent_dim=32, hidden_dim=256,
                 n_clusters=5, k1=2, k2=8, device=None):
        self.seq_len, self.channels = seq_len, channels
        self.latent_dim = latent_dim
        self.n_clusters, self.k1, self.k2 = n_clusters, k1, k2
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.vae = WindowVAE(seq_len, channels, latent_dim, hidden_dim).to(self.device)
        self.x = self.conditions = self.mu = self.logvar = None
        self.labels = self.centers = None

    def fit_vae(self, x, epochs=200, batch_size=64, lr=1e-3, beta=1e-3, seed=3407):
        torch.manual_seed(seed); np.random.seed(seed)
        self.x = np.asarray(x, dtype=np.float32)
        loader = torch.utils.data.DataLoader(torch.from_numpy(self.x), batch_size=batch_size,
                                             shuffle=True, drop_last=False)
        opt = torch.optim.Adam(self.vae.parameters(), lr=lr)
        self.vae.train()
        for _ in range(epochs):
            for xb in loader:
                xb = xb.to(self.device)
                rec, mu, logvar = self.vae(xb)
                rec_loss = (rec - xb).pow(2).mean()
                kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean()
                loss = rec_loss + beta * kl
                opt.zero_grad(); loss.backward(); opt.step()
        self.vae.eval()
        with torch.no_grad():
            vals = torch.utils.data.DataLoader(torch.from_numpy(self.x), batch_size=512)
            mus, logs = [], []
            for xb in vals:
                m, l = self.vae.encode(xb.to(self.device)); mus.append(m.cpu().numpy()); logs.append(l.cpu().numpy())
        self.mu, self.logvar = np.concatenate(mus), np.concatenate(logs)
        return self

    def fit_conditions(self, conditions, seed=3407):
        self.conditions = np.asarray(conditions, dtype=np.float32)
        self.labels, self.centers = _kmeans(self.conditions, self.n_clusters, seed=seed)
        return self

    def _select(self, c0, z0):
        dist = np.linalg.norm(self.centers - c0[None, :], axis=1)
        near = np.argsort(dist)[: max(1, self.k1 // 2)]
        far = np.argsort(dist)[-max(1, self.k1 - len(near)):]
        selected_clusters = np.unique(np.concatenate([near, far]))
        chosen = []
        for cluster in selected_clusters:
            idx = np.flatnonzero(self.labels == cluster)
            if not len(idx):
                continue
            order = np.argsort(np.linalg.norm(self.mu[idx] - z0[None, :], axis=1))
            chosen.extend(idx[order[:self.k2]].tolist())
        return np.asarray(chosen, dtype=np.int64)

    @staticmethod
    def _fit_mapping(c, mu):
        try:
            from sklearn.tree import DecisionTreeRegressor
            model = DecisionTreeRegressor(random_state=3407, min_samples_leaf=2)
            model.fit(c, mu)
            return model
        except Exception:
            # Linear least-squares fallback keeps the integration runnable without sklearn.
            a = np.concatenate([c, np.ones((len(c), 1), dtype=np.float32)], axis=1)
            w = np.linalg.pinv(a) @ mu
            return ('linear', w)

    @staticmethod
    def _predict(model, c):
        if isinstance(model, tuple):
            return np.concatenate([c, np.ones((len(c), 1), dtype=np.float32)], axis=1) @ model[1]
        return model.predict(c)

    def generate(self, target_conditions, anchors=None, seed=3407):
        if self.mu is None or self.labels is None:
            raise RuntimeError('call fit_vae() and fit_conditions() before generate()')
        rng = np.random.RandomState(seed)
        target = np.asarray(target_conditions, dtype=np.float32)
        anchors = np.arange(len(target)) if anchors is None else np.asarray(anchors)
        out = []
        for i, c0 in enumerate(target):
            anchor = int(anchors[i % len(anchors)])
            selected = self._select(self.conditions[anchor], self.mu[anchor])
            if len(selected) < 2:
                selected = np.arange(len(self.x))
            mapping = self._fit_mapping(self.conditions[selected], self.mu[selected])
            mean = self._predict(mapping, c0[None, :])[0]
            z = mean + np.exp(0.5 * self.logvar[anchor]) * rng.randn(self.latent_dim)
            with torch.no_grad():
                y = self.vae.decode(torch.from_numpy(z[None].astype(np.float32)).to(self.device))
            out.append(y.cpu().numpy()[0])
        return np.asarray(out, dtype=np.float32)

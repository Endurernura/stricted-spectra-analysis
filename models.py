"""Six-block CNN adapted from Ke et al. (2024), and MiniSOC."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from threadpoolctl import threadpool_limits


class ConvBlock(nn.Module):
    """Conv1d + BatchNorm1d + ReLU + MaxPool1d(2,2)."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(c_in, c_out, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(c_out),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNNBaseline(nn.Module):
    def __init__(
        self,
        n_bands: int = 4200,
        channels: tuple[int, ...] = (16, 32, 64, 128, 192, 256),
        n_targets: int = 1,
    ):
        super().__init__()
        convs = []
        c_in = 1
        for c_out in channels:
            convs.append(ConvBlock(c_in, c_out))
            c_in = c_out
        self.convs = nn.Sequential(*convs)
        self.n_channels = channels[-1]
        L = n_bands
        for _ in channels:
            L = (L - 2) // 2 + 1
        self.flat_dim = self.n_channels * L
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.flat_dim, 1000),
            nn.ReLU(),
            nn.Linear(1000, 500),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(500, n_targets),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.convs(x.unsqueeze(1))               # (B, 256, L')
        return self.fc(h).squeeze(-1)


class GatedMixer(nn.Module):
    def __init__(self, d=48):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.local = nn.Sequential(nn.Linear(d, 2*d), nn.GELU(), nn.Linear(2*d, d))
        self.context = nn.Linear(d, d)
        self.gate = nn.Linear(2*d, d)

    def forward(self, x):
        z = self.norm(x)
        context = self.context(z.mean(1, keepdim=True)).expand_as(z)
        gate = torch.sigmoid(self.gate(torch.cat((z, context), dim=-1)))
        return x + self.local(z) * gate


class MiniSOC(nn.Module):
    """Interval-gated regression for the two restricted spectral windows."""

    def __init__(self, n_bands, n_bins=128):
        super().__init__()
        offset = {1201: 0, 821: 480}.get(n_bands)
        if offset is None:
            raise ValueError("Expected 1201 or 821 bands")
        self.n_bands = n_bands
        self.n_bins = n_bins
        edges = torch.linspace(0, n_bands, n_bins + 1)
        self.register_buffer("left", edges.floor().long().clamp(max=n_bands))
        self.register_buffer("frac", edges - edges.floor())
        # Express each interval on the 4,200-band parent grid.
        centers = (edges[:-1] + edges[1:]) / 2 / n_bands
        widths = (edges[1:] - edges[:-1]) / n_bands
        self.register_buffer("centers", ((centers*n_bands + offset) / 4200).view(1, -1, 1))
        self.register_buffer("widths", (widths*n_bands / 4200).view(1, -1, 1))
        self.stem = nn.Sequential(nn.Linear(4, 48), nn.GELU(), nn.Linear(48, 48))
        self.mixers = nn.Sequential(GatedMixer(), GatedMixer())
        self.attention = nn.Linear(48, 1)
        self.head = nn.Sequential(nn.Linear(144, 64), nn.GELU(), nn.Linear(64, 1))

    def area_bin(self, x):
        """Average by exact overlap with each piecewise-constant input band."""
        if x.ndim != 2 or x.shape[1] != self.n_bands:
            raise ValueError(f"Expected (batch, {self.n_bands})")
        cumulative = torch.cat((torch.zeros_like(x[:, :1]), x.float().cumsum(1)), 1)
        edge_values = x[:, self.left.clamp(max=self.n_bands - 1)]
        integral = cumulative[:, self.left] + self.frac * edge_values
        return (integral[:, 1:] - integral[:, :-1]) / (self.n_bands / self.n_bins)

    def forward(self, x):
        values = self.area_bin(x).unsqueeze(-1)
        features = (values, self.centers.expand_as(values), self.widths.expand_as(values),
                    torch.ones_like(values))
        tokens = self.mixers(self.stem(torch.cat(features, dim=-1)))
        pooled = (self.attention(tokens).softmax(1) * tokens).sum(1)
        return self.head(torch.cat((pooled, tokens.mean(1), tokens.max(1).values), dim=-1))


def forest(seed=42):
    """Random forest for the channel comparison. Use 42 + outer fold index."""
    return RandomForestRegressor(n_estimators=300, max_features="sqrt",
                                 random_state=seed, n_jobs=4)


def pls(x, y, folds, k):
    """Select a component count by pooled held-out squared error within the calibration set."""
    x, y, folds = np.asarray(x), np.asarray(y).reshape(-1), np.asarray(folds)
    train = np.flatnonzero(folds != k)
    groups = np.unique(folds[train])
    limit = min(120, x.shape[1], min(int((folds[train] != b).sum())-1 for b in groups))
    sse = np.zeros(limit)
    def fit(rows, count):
        return PLSRegression(n_components=count, scale=True, max_iter=500, tol=1e-6).fit(
            x[rows].astype(float), y[rows,None].astype(float))
    with threadpool_limits(limits=1):
        for b in groups:
            fit_rows = train[folds[train] != b]
            val = np.flatnonzero(folds == b)
            z = x[val].astype(float)
            if limit <= 11:
                path = np.column_stack([fit(fit_rows, q).predict(z).ravel() for q in range(1, limit+1)])
            else:
                m = fit(fit_rows, limit)
                xw = ((z - m._x_mean) / m._x_std) @ m.x_weights_
                pw = m.x_loadings_.T @ m.x_weights_
                load = m.y_loadings_.T
                path = np.column_stack([
                    (xw[:, :q] @ (np.linalg.pinv(pw[:q, :q]) @ load[:q]) * m._y_std
                     + m._y_mean).ravel() for q in range(1, limit+1)])
                np.testing.assert_allclose(path[:, -1], m.predict(z).ravel(), atol=1e-6, rtol=1e-8)
            sse += ((path - y[val,None]) ** 2).sum(0)
        components = int(sse.argmin()+1)
        model = fit(train, components)
        return model.predict(x[folds == k].astype(float)).ravel(), components

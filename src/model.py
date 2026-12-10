import torch
import torch.nn as nn


class Branch(nn.Module):
    def __init__(self, in_ch, width, k):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, width, k, padding=k // 2),
            nn.BatchNorm1d(width),
            nn.ReLU(inplace=True),
            nn.Conv1d(width, width, k, padding=k // 2),
            nn.BatchNorm1d(width),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class MultiScale1DCNN(nn.Module):
    def __init__(self, in_channels=5, num_classes=4, kernels=(3, 7, 15), width=32, dropout=0.3):
        super().__init__()
        self.kernels = tuple(kernels)
        self.branches = nn.ModuleList([Branch(in_channels, width, k) for k in self.kernels])
        self.head = nn.Sequential(
            nn.Linear(width * len(self.kernels), 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def features(self, x):
        return [b(x) for b in self.branches]

    def forward(self, x):
        return self.head(torch.cat(self.features(x), dim=1))

    @torch.no_grad()
    def branch_importance(self, x):
        feats = self.features(x)
        full = torch.softmax(self.head(torch.cat(feats, 1)), 1)
        cls = full.argmax(1, keepdim=True)
        base = full.gather(1, cls).squeeze(1)
        drops = []
        for i in range(len(feats)):
            f = [torch.zeros_like(t) if j == i else t for j, t in enumerate(feats)]
            p = torch.softmax(self.head(torch.cat(f, 1)), 1).gather(1, cls).squeeze(1)
            drops.append((base - p).clamp(min=0))
        d = torch.stack(drops, 1)
        mag = torch.stack([f.abs().mean(1) for f in feats], 1)
        d = torch.where(d.sum(1, keepdim=True) < 1e-6, mag, d)
        return d / (d.sum(1, keepdim=True) + 1e-8)

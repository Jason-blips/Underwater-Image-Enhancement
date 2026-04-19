"""
Lightweight DnCNN-style denoiser (residual learning: predict noise n, output = y - n_hat).
Aligned with project spec: CNN denoising; tractable depth for laptops.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DnCNN(nn.Module):
    def __init__(
        self,
        channels: int = 3,
        features: int = 64,
        depth: int = 17,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        if depth < 2:
            raise ValueError("depth must be >= 2")
        padding = kernel_size // 2
        layers: list[nn.Module] = [
            nn.Conv2d(channels, features, kernel_size, padding=padding, bias=False),
            nn.ReLU(inplace=True),
        ]
        for _ in range(depth - 2):
            layers += [
                nn.Conv2d(features, features, kernel_size, padding=padding, bias=False),
                nn.BatchNorm2d(features),
                nn.ReLU(inplace=True),
            ]
        layers.append(
            nn.Conv2d(features, channels, kernel_size, padding=padding, bias=False)
        )
        self.net = nn.Sequential(*layers)

    def forward(self, noisy: torch.Tensor) -> torch.Tensor:
        noise = self.net(noisy)
        return noisy - noise

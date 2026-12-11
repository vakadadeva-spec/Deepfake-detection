import torch
import torch.nn as nn
import torch.nn.functional as F


class SRMFilterLayer(nn.Module):
    """Fixed 3-kernel Steganalysis Rich Model (SRM) high-pass noise residual extractor."""

    def __init__(self):
        super().__init__()
        # 3 standard 5x5 SRM high-pass filters (normalized)
        f1 = [
            [0,  0,  0,  0, 0],
            [0, -1,  2, -1, 0],
            [0,  2, -4,  2, 0],
            [0, -1,  2, -1, 0],
            [0,  0,  0,  0, 0],
        ]
        f2 = [
            [-1,  2, -2,  2, -1],
            [ 2, -6,  8, -6,  2],
            [-2,  8,-12,  8, -2],
            [ 2, -6,  8, -6,  2],
            [-1,  2, -2,  2, -1],
        ]
        f3 = [
            [0, 0,  0, 0, 0],
            [0, 0,  0, 0, 0],
            [0, 1, -2, 1, 0],
            [0, 0,  0, 0, 0],
            [0, 0,  0, 0, 0],
        ]

        q = [4.0, 12.0, 2.0]
        kernels = torch.tensor([f1, f2, f3], dtype=torch.float32)
        for i in range(3):
            kernels[i] /= q[i]

        # Expand to (3 out_channels, 3 in_channels, 5, 5) so each filter processes RGB luminance/channels
        weights = torch.zeros((3, 3, 5, 5), dtype=torch.float32)
        for i in range(3):
            for c in range(3):
                weights[i, c] = kernels[i] / 3.0

        self.register_buffer("weight", weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (N, 3, H, W) -> returns clamped noise residual (N, 3, H, W)
        noise = F.conv2d(x, self.weight, padding=2)
        return torch.clamp(noise, -2.0, 2.0)


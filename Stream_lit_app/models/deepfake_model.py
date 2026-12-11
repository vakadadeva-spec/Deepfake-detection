import torch
import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from preprocessing.srm_filter import SRMFilterLayer


class SRMNoiseBranch(nn.Module):
    """Extracts high-frequency manipulation artifacts from SRM noise residuals."""

    def __init__(self, out_dim: int = 256):
        super().__init__()
        self.srm = SRMFilterLayer()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, out_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.srm(x)
        return self.features(residual).flatten(1)


class DualBranchBiLSTMDetector(nn.Module):
    """
    Dual-Branch Spatiotemporal Deepfake Video Detector:
      1. EfficientNet-B0 (Spatial Feature Extraction)
      2. SRM + CNN (Noise Feature Extraction)
      3. Feature Fusion Layer
      4. Bidirectional LSTM + Temporal Attention (Video Classification)
    """

    def __init__(self, lstm_hidden: int = 256, dropout: float = 0.4, pretrained_backbone: bool = False):
        super().__init__()

        # 1. Spatial Branch: EfficientNet-B0
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained_backbone else None
        backbone = efficientnet_b0(weights=weights)
        self.spatial_features = backbone.features
        self.spatial_pool = backbone.avgpool
        spatial_dim = 1280

        # 2. Noise Branch: SRM + CNN
        noise_dim = 256
        self.noise_branch = SRMNoiseBranch(out_dim=noise_dim)

        # 3. Feature Fusion
        fused_dim = 512
        self.fusion = nn.Sequential(
            nn.Linear(spatial_dim + noise_dim, fused_dim),
            nn.LayerNorm(fused_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # 4. Temporal Classification: Bi-LSTM
        self.bilstm = nn.LSTM(
            input_size=fused_dim,
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3,
        )

        # Temporal attention pooling across the sequence
        self.attn = nn.Linear(lstm_hidden * 2, 1)

        # Final REAL (0) / FAKE (1) classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden * 2, 1),
        )

    def set_backbone_trainable(self, trainable: bool):
        """Freeze or unfreeze EfficientNet spatial backbone for staged fine-tuning."""
        for param in self.spatial_features.parameters():
            param.requires_grad = trainable

    def forward_with_attention(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Run forward pass and return both logits and normalized temporal attention weights.

        Args:
            x: Video tensor of shape (Batch, SeqLen, 3, 224, 224)
        Returns:
            logits: Raw prediction logits of shape (Batch,)
            attn_weights: Normalized attention weights of shape (Batch, SeqLen)
        """
        b, t, c, h, w = x.shape
        frames = x.view(b * t, c, h, w)

        # Spatial features
        s_feat = self.spatial_pool(self.spatial_features(frames)).flatten(1)  # (B*T, 1280)

        # Noise features
        n_feat = self.noise_branch(frames)                                  # (B*T, 256)

        # Fuse spatial + noise features per frame
        fused = self.fusion(torch.cat([s_feat, n_feat], dim=1))             # (B*T, 512)
        seq_in = fused.view(b, t, -1)                                       # (B, T, 512)

        # Bi-LSTM sequence modeling
        lstm_out, _ = self.bilstm(seq_in)                                   # (B, T, 512)

        # Attention-weighted temporal aggregation
        weights = torch.softmax(self.attn(lstm_out), dim=1)                 # (B, T, 1)
        video_repr = torch.sum(lstm_out * weights, dim=1)                   # (B, 512)

        logits = self.classifier(video_repr).squeeze(-1)                    # (B,)
        return logits, weights.squeeze(-1)                                  # (B,), (B, T)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Video tensor of shape (Batch, SeqLen, 3, 224, 224)
        Returns:
            logits: Raw prediction logits of shape (Batch,)
        """
        logits, _ = self.forward_with_attention(x)
        return logits


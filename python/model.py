"""
Depth-Anything-Novus: Metric Depth Estimation Model

Transformer-based monocular depth estimation with metric scale recovery.
Architecture: Vision Transformer encoder + Dense Prediction Transformer decoder
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import math


class PatchEmbedding(nn.Module):
    """Split image into patches and embed them."""

    def __init__(self, img_size: int = 518, patch_size: int = 14, in_channels: int = 3, embed_dim: int = 1024):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2

        self.projection = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        # Handle dynamic image sizes
        B, C, H, W = x.shape
        assert H % self.patch_size == 0 and W % self.patch_size == 0, \
            f"Image size ({H}x{W}) must be divisible by patch size ({self.patch_size})"

        x = self.projection(x)  # (B, embed_dim, H/patch_size, W/patch_size)
        x = x.flatten(2).transpose(1, 2)  # (B, n_patches, embed_dim)
        return x


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention mechanism."""

    def __init__(self, embed_dim: int = 1024, num_heads: int = 16, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"

        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, C = x.shape

        # Generate Q, K, V
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # Each: (B, num_heads, N, head_dim)

        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        if mask is not None:
            attn = attn.masked_fill(mask == 0, float('-inf'))
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # Apply attention to values
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return x


class TransformerBlock(nn.Module):
    """Transformer encoder block with pre-normalization."""

    def __init__(self, embed_dim: int = 1024, num_heads: int = 16, mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)

        mlp_hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class ViTEncoder(nn.Module):
    """Vision Transformer Encoder."""

    def __init__(
        self,
        img_size: int = 518,
        patch_size: int = 14,
        in_channels: int = 3,
        embed_dim: int = 1024,
        depth: int = 24,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1
    ):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.patch_embed.n_patches + 1, embed_dim))
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)

        # Feature extraction indices (every 1/4 of depth, rounded)
        self.feature_indices = [
            depth // 4 - 1,
            depth // 2 - 1,
            3 * depth // 4 - 1,
            depth - 1
        ]
        self.feature_indices = [max(0, idx) for idx in self.feature_indices]

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def _interpolate_pos_embed(self, target_length: int) -> torch.Tensor:
        """Interpolate position embeddings to match target sequence length."""
        # Separate cls token and patch embeddings
        cls_pos = self.pos_embed[:, :1, :]  # (1, 1, embed_dim)
        patch_pos = self.pos_embed[:, 1:, :]  # (1, n_patches, embed_dim)

        # Calculate grid size
        n_patches = patch_pos.shape[1]
        grid_size_old = int(math.sqrt(n_patches))
        grid_size_new = int(math.sqrt(target_length - 1))

        # Reshape to 2D grid
        patch_pos = patch_pos.reshape(1, grid_size_old, grid_size_old, -1)
        patch_pos = patch_pos.permute(0, 3, 1, 2)  # (1, embed_dim, H, W)

        # Interpolate
        patch_pos = F.interpolate(
            patch_pos,
            size=(grid_size_new, grid_size_new),
            mode='bicubic',
            align_corners=False
        )

        # Reshape back to sequence
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, -1, patch_pos.shape[1])

        # Concatenate with cls token
        pos_embed = torch.cat([cls_pos, patch_pos], dim=1)
        return pos_embed

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, list]:
        B = x.shape[0]
        x = self.patch_embed(x)

        # Add cls token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)

        # Add positional encoding with interpolation if needed
        if x.shape[1] != self.pos_embed.shape[1]:
            # Interpolate position embeddings for different input sizes
            pos_embed = self._interpolate_pos_embed(x.shape[1])
        else:
            pos_embed = self.pos_embed

        x = x + pos_embed
        x = self.dropout(x)

        # Store intermediate features for skip connections
        features = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i in self.feature_indices:  # Extract features at different depths
                features.append(x)

        x = self.norm(x)
        return x, features


class DPTDecoder(nn.Module):
    """Dense Prediction Transformer Decoder for depth estimation."""

    def __init__(
        self,
        embed_dim: int = 1024,
        decoder_dim: int = 256,
        num_scales: int = 4
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.decoder_dim = decoder_dim

        # Project encoder features to decoder dimension
        self.projections = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(embed_dim, decoder_dim, 1),
                nn.ConvTranspose2d(decoder_dim, decoder_dim, 4, stride=2, padding=1),
            ) for _ in range(num_scales)
        ])

        # Refinement modules
        self.refinement = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(decoder_dim, decoder_dim, 3, padding=1),
                nn.BatchNorm2d(decoder_dim),
                nn.ReLU(inplace=True),
                nn.Conv2d(decoder_dim, decoder_dim, 3, padding=1),
                nn.BatchNorm2d(decoder_dim),
                nn.ReLU(inplace=True),
            ) for _ in range(num_scales)
        ])

        # Fusion modules
        self.fusion = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(decoder_dim * 2, decoder_dim, 1),
                nn.BatchNorm2d(decoder_dim),
                nn.ReLU(inplace=True),
            ) for _ in range(num_scales - 1)
        ])

        # Final depth head
        self.depth_head = nn.Sequential(
            nn.Conv2d(decoder_dim, decoder_dim // 2, 3, padding=1),
            nn.BatchNorm2d(decoder_dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(decoder_dim // 2, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
            nn.ReLU()  # Ensure positive depth values
        )

    def reshape_features(self, x: torch.Tensor, patch_size: int = 14) -> torch.Tensor:
        """Reshape flattened patches back to 2D feature maps."""
        B, N, C = x.shape
        H = W = int(math.sqrt(N - 1))  # -1 for cls token
        x = x[:, 1:, :]  # Remove cls token
        x = x.transpose(1, 2).reshape(B, C, H, W)
        return x

    def forward(self, features: list) -> torch.Tensor:
        # Process and fuse multi-scale features
        processed_features = []
        for feat, proj, refine in zip(features, self.projections, self.refinement):
            feat_2d = self.reshape_features(feat)
            feat_proj = proj(feat_2d)
            feat_refined = refine(feat_proj)
            processed_features.append(feat_refined)

        # Hierarchical fusion from coarse to fine
        x = processed_features[-1]
        for i in range(len(processed_features) - 2, -1, -1):
            x = F.interpolate(x, size=processed_features[i].shape[2:], mode='bilinear', align_corners=False)
            x = torch.cat([x, processed_features[i]], dim=1)
            x = self.fusion[i](x)

        # Upsample to full resolution
        x = F.interpolate(x, scale_factor=4, mode='bilinear', align_corners=False)

        # Predict depth
        depth = self.depth_head(x)
        return depth


class MetricScaleEstimator(nn.Module):
    """Estimates metric scale using camera parameters and scene priors."""

    def __init__(self, embed_dim: int = 1024, hidden_dim: int = 512):
        super().__init__()
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        self.scale_net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, 2),  # [scale, shift]
        )

    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # features: (B, N, C)
        x = features[:, 0, :]  # Use cls token
        params = self.scale_net(x)
        scale = torch.exp(params[:, 0:1])  # Ensure positive scale
        shift = params[:, 1:2]
        return scale, shift


class DepthAnythingNovus(nn.Module):
    """
    Complete Depth-Anything-Novus model for metric depth estimation.

    Features:
    - Vision Transformer encoder (ViT-Large)
    - Dense Prediction Transformer decoder
    - Metric scale recovery
    - Multi-scale feature fusion
    """

    def __init__(
        self,
        img_size: int = 518,
        patch_size: int = 14,
        in_channels: int = 3,
        embed_dim: int = 1024,
        encoder_depth: int = 24,
        num_heads: int = 16,
        decoder_dim: int = 256,
        num_scales: int = 4
    ):
        super().__init__()
        self.encoder = ViTEncoder(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
            depth=encoder_depth,
            num_heads=num_heads
        )

        self.decoder = DPTDecoder(
            embed_dim=embed_dim,
            decoder_dim=decoder_dim,
            num_scales=num_scales
        )

        self.metric_scale_estimator = MetricScaleEstimator(embed_dim)

    def forward(
        self,
        x: torch.Tensor,
        return_intermediate: bool = False
    ) -> dict:
        """
        Args:
            x: Input image (B, 3, H, W)
            return_intermediate: Whether to return intermediate features

        Returns:
            dict with 'depth', 'scale', 'shift', and optionally 'features'
        """
        # Encode
        encoded, features = self.encoder(x)

        # Estimate metric scale
        scale, shift = self.metric_scale_estimator(encoded)

        # Decode to depth map
        relative_depth = self.decoder(features)

        # Apply metric scale
        metric_depth = scale.view(-1, 1, 1, 1) * relative_depth + shift.view(-1, 1, 1, 1)

        output = {
            'depth': metric_depth,
            'relative_depth': relative_depth,
            'scale': scale,
            'shift': shift
        }

        if return_intermediate:
            output['features'] = features
            output['encoded'] = encoded

        return output

    def estimate_depth(self, x: torch.Tensor) -> torch.Tensor:
        """Convenience method to get just the depth map."""
        with torch.no_grad():
            output = self.forward(x)
            return output['depth']


class FailureModeClassifier(nn.Module):
    """
    Classifies AV failure modes from depth maps and scene features.

    Failure modes:
    - Sensor occlusion
    - Depth ambiguity
    - Dynamic object interaction
    - Static obstacle misclassification
    - Emergency braking scenario
    - Lane departure
    """

    def __init__(self, embed_dim: int = 1024, num_classes: int = 6):
        super().__init__()
        self.num_classes = num_classes

        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # features: cls token from encoder (B, embed_dim)
        logits = self.classifier(features)
        return logits


def create_model(
    model_size: str = 'large',
    pretrained: bool = False
) -> DepthAnythingNovus:
    """
    Factory function to create model with different sizes.

    Args:
        model_size: 'small', 'base', or 'large'
        pretrained: Whether to load pretrained weights (not implemented)

    Returns:
        Initialized model
    """
    configs = {
        'small': {
            'embed_dim': 384,
            'encoder_depth': 12,
            'num_heads': 6,
            'decoder_dim': 128
        },
        'base': {
            'embed_dim': 768,
            'encoder_depth': 12,
            'num_heads': 12,
            'decoder_dim': 192
        },
        'large': {
            'embed_dim': 1024,
            'encoder_depth': 24,
            'num_heads': 16,
            'decoder_dim': 256
        }
    }

    config = configs[model_size]
    model = DepthAnythingNovus(**config)

    if pretrained:
        # TODO: Load pretrained weights
        print("Warning: Pretrained weights not implemented yet")

    return model


if __name__ == '__main__':
    # Test model
    model = create_model('large')
    x = torch.randn(2, 3, 518, 518)

    print(f"Input shape: {x.shape}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    output = model(x, return_intermediate=True)
    print(f"Output depth shape: {output['depth'].shape}")
    print(f"Scale: {output['scale']}")
    print(f"Shift: {output['shift']}")

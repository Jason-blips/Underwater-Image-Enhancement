from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# 卷积 + Patch Transformer 混合复原网络（水下图像）


class ResBlock(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class SEBlock(nn.Module):
    def __init__(self, ch: int, r: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, ch // r, 1),
            nn.GELU(),
            nn.Conv2d(ch // r, ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.net(x)


class PatchTransformerRestorer(nn.Module):
    """
    浅层卷积特征 + 重叠 patch unfold → Transformer → fold → 卷积重建 + 全局残差。
    消融开关：use_se、unfold_stride_mode（half=重叠 / full=无重叠）。
    """

    def __init__(
        self,
        channels: int = 3,
        img_size: int = 128,
        patch_p: int = 8,
        embed_dim: int = 384,
        depth: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        *,
        use_se: bool = True,
        unfold_stride_mode: str = "full",
        num_res_blocks: int = 4,
    ) -> None:
        super().__init__()
        if img_size % patch_p != 0:
            raise ValueError(f"img_size {img_size} must be divisible by patch_p {patch_p}")
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim {embed_dim} must be divisible by num_heads {num_heads}")
        if unfold_stride_mode not in ("half", "full"):
            raise ValueError("unfold_stride_mode must be 'half' or 'full'")
        if patch_p < 2 or patch_p % 2 != 0:
            raise ValueError("patch_p must be even and >= 2 for half stride")
        if num_res_blocks < 0:
            raise ValueError("num_res_blocks must be >= 0")

        self.channels = channels
        self.img_size = img_size
        self.patch_p = patch_p
        self.use_se = use_se
        self.unfold_stride_mode = unfold_stride_mode
        self.reduce = nn.Conv2d(64, 32, 1)
        self.pre_token_conv = nn.Conv2d(32, 32, 3, 1, 1)
        self.expand = nn.Conv2d(32, 64, 1)
        self.fuse = nn.Sequential(
            nn.Conv2d(32 * 2, 64, 1),
            nn.GELU(),
            nn.Conv2d(64, 64, 1),
        )
        self.local_context = nn.Conv2d(64, 64, 3, 1, 1, groups=64)
        stride = patch_p // 2 if unfold_stride_mode == "half" else patch_p
        self._unfold_stride = stride
        n_side = (img_size - patch_p) // stride + 1
        num_tokens = n_side * n_side
        self._num_tokens = num_tokens
        patch_dim = 32 * patch_p * patch_p
        self.se = SEBlock(64) if use_se else nn.Identity()
        self.skip = nn.Conv2d(3, 64, 1)
        self.local_enhance = nn.Conv2d(3, 64, 3, 1, 1)
        self.recon_refine = nn.Sequential(
            nn.Conv2d(64, 64, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, 1, 1),
        )
        self.res_scale = nn.Parameter(torch.tensor(0.2))

        blocks: list[nn.Module] = [
            nn.Conv2d(64, 64, 3, 1, 1),
            nn.GELU(),
        ]
        blocks.extend([ResBlock(64) for _ in range(num_res_blocks)])
        self.conv_in = nn.Sequential(*blocks)

        self.patch_embed = nn.Linear(patch_dim, embed_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, patch_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, embed_dim))
        self.pre_norm = nn.LayerNorm(patch_dim)

        self.conv_out = nn.Sequential(
            nn.Conv2d(64, 64, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(64, 3, 3, 1, 1),
        )

        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.zeros_(self.head.bias)
        nn.init.kaiming_normal_(self.conv_out[-1].weight)
        nn.init.zeros_(self.conv_out[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        if C != self.channels:
            raise ValueError(f"expected {self.channels} input channels, got {C}")
        if H != self.img_size or W != self.img_size:
            raise ValueError(f"expected {self.img_size}x{self.img_size}, got {H}x{W}")

        P = self.patch_p
        stride = self._unfold_stride

        global_residual = x

        residual = self.skip(x)
        x = self.local_enhance(x)
        x = x + residual
        x = self.conv_in(x)
        x = self.se(x)
        x = self.local_context(x) + x
        x = self.reduce(x)
        x = self.pre_token_conv(x)
        low_feat = x

        unfolded = F.unfold(x, kernel_size=P, stride=stride)
        seq = unfolded.transpose(1, 2)
        seq = self.pre_norm(seq)
        tok = self.patch_embed(seq)

        if tok.size(1) != self.pos_embed.size(1):
            raise RuntimeError(
                f"token count {tok.size(1)} != pos_embed {self.pos_embed.size(1)}; "
                f"img_size={self.img_size}, patch_p={P}, stride={stride}"
            )
        tok = tok + self.pos_embed

        tok = self.encoder(tok)
        tok = self.norm(tok)
        out = self.head(tok)

        out = out.transpose(1, 2)
        folded_raw = F.fold(out, (H, W), kernel_size=P, stride=stride)

        ones = torch.ones_like(x)
        norm = F.fold(
            F.unfold(ones, kernel_size=P, stride=stride),
            (H, W),
            kernel_size=P,
            stride=stride,
        )
        folded_norm = folded_raw / norm.clamp(min=1e-8)
        fusion = torch.cat([folded_norm, low_feat], dim=1)
        folded_with_detail = self.fuse(fusion)
        folded_refined = self.recon_refine(self.expand(folded_with_detail))

        out = self.conv_out(folded_refined)
        out = global_residual + self.res_scale * out

        return out
        

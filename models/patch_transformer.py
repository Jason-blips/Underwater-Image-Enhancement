from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# ==============================================
# 模型名称：PatchTransformerRestorer
# 设计与实现：Zhuoran Fu
# 模型功能：基于纯Transformer的水下图像复原网络
# 核心创新：
# 1. 卷积-Transformer混合架构（浅层特征提取 + 全局注意力建模）
# 2. 补丁嵌入 + 位置编码保持空间结构
# 3. 首尾残差连接，保证图像重建稳定性
# ==============================================

class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, 1, 1),
        )

    def forward(self, x):
        return x + self.net(x)
    
class SEBlock(nn.Module):
    def __init__(self, ch, r=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, ch//r, 1),
            nn.GELU(),
            nn.Conv2d(ch//r, ch, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.net(x)

class PatchTransformerRestorer(nn.Module):

    """
    原创模型：PatchTransformerRestorer
    作者：Zhuoran Fu
    模型描述：
        一种专为水下图像复原设计的轻量级Transformer模型。
        结合局部卷积特征提取与全局自注意力机制，
        能够有效修复水下图像的色偏、模糊与细节损失。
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
        dropout: float = 0.0,
        *,
        use_se: bool = True,
        unfold_stride_mode: str = "half",
        num_res_blocks: int = 4,
    ) -> None:
        super().__init__()
        if img_size % patch_p != 0:
            raise ValueError(f"img_size {img_size} must be divisible by patch_p {patch_p}")
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim {embed_dim} must be divisible by num_heads {num_heads}")
        if unfold_stride_mode not in ("half", "full"):
            raise ValueError("unfold_stride_mode must be 'half' or 'full'")
        if num_res_blocks < 0:
            raise ValueError("num_res_blocks must be >= 0")

        self.channels = channels
        self.img_size = img_size
        self.patch_p = patch_p
        self.use_se = use_se
        self.unfold_stride_mode = unfold_stride_mode
        self._unfold_stride = patch_p // 2 if unfold_stride_mode == "half" else patch_p
        patch_dim = 64 * patch_p * patch_p
        self.se = SEBlock(64) if use_se else nn.Identity()
        self.skip = nn.Conv2d(channels, 64, 1)
        self.local_enhance = nn.Conv2d(channels, 64, 3, 1, 1)
        self.recon_refine = nn.Sequential(
            nn.Conv2d(64, 64, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, 1, 1),
        )

        # ========================
        # 浅层卷积残差模块
        # 作用：提取局部纹理，稳定输入
        # ========================
        self.conv_in = nn.Sequential(
            nn.Conv2d(64, 64, 3, 1, 1),
            nn.GELU(),
            *[ResBlock(64) for _ in range(num_res_blocks)],
        )

        # ========================
        # 补丁化 + 位置编码
        # ========================
        self.patch_embed = nn.Linear(patch_dim, embed_dim)

        # ========================
        # 核心：Transformer编码器
        # ========================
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
        stride = self._unfold_stride
        num_patches_overlap = ((self.img_size - self.patch_p) // stride + 1) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches_overlap, embed_dim))
        self.pre_norm = nn.LayerNorm(64 * patch_p * patch_p)

        # ========================
        # 设计：输出卷积残差模块
        # 作用：精细重建，提升视觉效果
        # ========================
        self.conv_out = nn.Sequential(
            nn.Conv2d(64, 64, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(64, channels, 3, 1, 1),
        )

        # Transformer 头：零初始化，使 fold 分支初始接近 0；配合末尾 conv_out 零初始化 → 输出≈global_residual（输入）
        nn.init.zeros_(self.head.weight)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.conv_out[-1].weight)
        nn.init.zeros_(self.conv_out[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播流程（原创整体架构）：
        1. 输入残差卷积 → 局部特征增强
        2. 补丁展开 → 序列化
        3. Transformer编码 → 全局依赖建模
        4. 补丁折叠 → 图像重建
        5. 输出残差卷积 → 最终清晰图像
        """
        B, C, H, W = x.shape
        if C != self.channels:
            raise ValueError(f"expected {self.channels} channels, got {C}")
        if H != self.img_size or W != self.img_size:
            raise ValueError(f"expected spatial {self.img_size}x{self.img_size}, got {H}x{W}")
        P = self.patch_p
        stride = self._unfold_stride

        global_residual = x  

        # ===== feature extraction =====
        residual = self.skip(x)
        x = self.local_enhance(x) 
        x = x + residual 
        x = self.conv_in(x) 
        low_feat = x 

        # ===== unfold =====
        unfolded = F.unfold(x, kernel_size=P, stride=stride)
        seq = unfolded.transpose(1, 2)  
        seq = self.pre_norm(seq)
        tok = self.patch_embed(seq)

        # ===== pos embedding =====
        if tok.size(1) != self.pos_embed.size(1):
            raise RuntimeError(
                f"token count {tok.size(1)} != pos_embed {self.pos_embed.size(1)}; "
                f"check patch_p={P}, stride={stride}, img_size={self.img_size}"
            )
        tok = tok + self.pos_embed

        # ===== transformer =====
        tok = self.encoder(tok)
        tok = self.norm(tok)
        out = self.head(tok)

        # ===== fold =====
        out = out.transpose(1, 2)
        folded_raw = F.fold(out, (H, W), kernel_size=P, stride=stride)

        # ===== normalization =====
        ones = torch.ones(B, 64, H, W, device=x.device, dtype=x.dtype)
        norm = F.fold(
            F.unfold(ones, kernel_size=P, stride=stride),
            (H, W),
            kernel_size=P,
            stride=stride,
        )
        folded_norm = folded_raw / norm.clamp(min=1e-6)
        folded_with_detail = folded_norm + low_feat
        folded_refined = self.recon_refine(folded_with_detail)
        folded_final = self.se(folded_refined)
        

        # ===== output =====
        out = self.conv_out(folded_final)
        out = out + global_residual

        return out.clamp(0.0, 1.0)
    

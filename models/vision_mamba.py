"""
============================================================
  models/vision_mamba.py
  Vision Mamba — Pure SSM (no CNN decoder)
  Pure State Space Model for breast tumor segmentation
============================================================
Reference:
    "Vision Mamba: Efficient Visual Representation Learning
     with Bidirectional State Space Model"
    Zhu et al., 2024. ICML.

Key difference from VM-UNet:
    - No skip connections (pure SSM encoder → decoder)
    - Global context modeled across ALL tokens simultaneously
    - No inductive locality bias
    This is WHY we expect lower BIR (boundary-interior ratio)
    but stronger global/interior understanding than U-Net.
============================================================
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import math


# ─────────────────────────────────────────────────────────
# IMPORT SSM CORE FROM VM-UNET (shared implementation)
# ─────────────────────────────────────────────────────────

import sys
sys.path.insert(0, '.')

try:
    from models.vm_unet import SelectiveSSM, BidirectionalSSM
except ImportError:
    from vm_unet import SelectiveSSM, BidirectionalSSM


# ─────────────────────────────────────────────────────────
# MAMBA BLOCK (Vision-adapted)
# ─────────────────────────────────────────────────────────

class MambaBlock(nn.Module):
    """
    Vision Mamba block for 2D image tokens.

    Differences from VSSBlock (VM-UNet):
    - Processes ALL spatial tokens as ONE sequence
    - No FFN — pure SSM + residual
    - Designed for global representation, not local boundary

    This architectural difference is the CORE of our
    boundary-context hypothesis:
        VSSBlock (VM-UNet) + skip → boundary-aware
        MambaBlock (pure Mamba) → context-aware
    """

    def __init__(self, dim: int, d_state: int = 16,
                 drop: float = 0.0):
        super().__init__()
        self.norm    = nn.LayerNorm(dim)
        self.ssm     = BidirectionalSSM(dim, d_state)
        self.drop    = nn.Dropout(drop)

        # Light MLP after SSM
        self.norm2   = nn.LayerNorm(dim)
        self.mlp     = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(dim * 4, dim),
            nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : [B, L, dim]  (flattened spatial tokens)"""
        # SSM branch
        x = x + self.drop(self.ssm(self.norm(x)))
        # MLP branch
        x = x + self.drop(self.mlp(self.norm2(x)))
        return x


# ─────────────────────────────────────────────────────────
# PATCH EMBEDDING
# ─────────────────────────────────────────────────────────

class PatchEmbed2D(nn.Module):
    """
    Image → non-overlapping patch tokens.
    Standard ViT-style tokenization.
    """
    def __init__(self, img_size: int = 256, patch_size: int = 16,
                 in_ch: int = 3, embed_dim: int = 384):
        super().__init__()
        self.img_size   = img_size
        self.patch_size = patch_size
        self.n_patches  = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_ch, embed_dim,
                              kernel_size=patch_size,
                              stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor):
        """
        x   : [B, 3, H, W]
        out : [B, L, C]  where L = (H/P)*(W/P)
        """
        x = self.proj(x)                    # [B, C, H/P, W/P]
        B, C, H, W = x.shape
        x = rearrange(x, 'b c h w -> b (h w) c')
        x = self.norm(x)
        return x, H, W                      # return grid dims for reconstruction


# ─────────────────────────────────────────────────────────
# SEGMENTATION DECODER (lightweight — no skip connections)
# ─────────────────────────────────────────────────────────

class MambaDecoder(nn.Module):
    """
    Lightweight decoder for Vision Mamba.
    NO skip connections — this is architecturally intentional.

    Design:
        tokens [B, L, C] → reshape to [B, C, H, W]
        → progressive upsampling to [B, 1, 256, 256]

    The absence of skip connections means the model must
    reconstruct boundaries from global context alone.
    This is what the paper tests: can global SSM context
    compensate for the lack of local skip features?
    """
    def __init__(self, embed_dim: int, patch_h: int, patch_w: int):
        super().__init__()
        self.patch_h = patch_h
        self.patch_w = patch_w

        # 16×16 → 32×32 → 64×64 → 128×128 → 256×256
        self.up_blocks = nn.ModuleList([
            self._up_block(embed_dim,     embed_dim // 2),  # ×2
            self._up_block(embed_dim // 2, embed_dim // 4), # ×2
            self._up_block(embed_dim // 4, embed_dim // 8), # ×2
            self._up_block(embed_dim // 8, 32),             # ×2
        ])

        self.head = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16,  1, kernel_size=1),
        )

    @staticmethod
    def _up_block(in_ch: int, out_ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch,
                               kernel_size=2, stride=2),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch,
                      kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens : [B, L, C]"""
        B, L, C = tokens.shape
        x = rearrange(tokens,
                      'b (h w) c -> b c h w',
                      h=self.patch_h, w=self.patch_w)

        for up in self.up_blocks:
            x = up(x)

        return self.head(x)             # [B, 1, 256, 256]


# ─────────────────────────────────────────────────────────
# VISION MAMBA — MAIN MODEL
# ─────────────────────────────────────────────────────────

class VisionMamba(nn.Module):
    """
    Vision Mamba for medical image segmentation.

    Architecture:
        PatchEmbed (patch_size=16)  : [B, 256, 384]
                                       L = (256/16)² = 256 tokens
        PositionalEmbed             : learnable [1, 256, 384]
        N × MambaBlock              : [B, 256, 384]
        MambaDecoder (no skips)     : [B, 1, 256, 256]

    Paper context:
        This represents the PURE SSM baseline.
        High IIoU, Low BIoU expected → confirms global
        context strength but boundary weakness hypothesis.
    """

    def __init__(
        self,
        img_size:   int   = 256,
        patch_size: int   = 16,
        in_ch:      int   = 3,
        embed_dim:  int   = 384,
        depth:      int   = 12,
        d_state:    int   = 16,
        drop_rate:  float = 0.1,
    ):
        super().__init__()
        self.patch_size = patch_size
        patch_h = patch_w = img_size // patch_size   # 16

        # ── Tokenization ──────────────────────────────────
        self.patch_embed = PatchEmbed2D(
            img_size, patch_size, in_ch, embed_dim
        )
        n_patches = patch_h * patch_w                # 256

        # Learnable positional embedding
        self.pos_embed = nn.Parameter(
            torch.zeros(1, n_patches, embed_dim)
        )
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.pos_drop = nn.Dropout(drop_rate)

        # ── Mamba Blocks ──────────────────────────────────
        self.blocks = nn.ModuleList([
            MambaBlock(embed_dim, d_state, drop_rate)
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)

        # ── Decoder (no skip connections) ─────────────────
        self.decoder = MambaDecoder(embed_dim, patch_h, patch_w)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight,
                                        mode='fan_out',
                                        nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor
                ) -> tuple[torch.Tensor, dict]:
        """
        Returns:
            logit : [B, 1, H, W]
            feats : dict for Grad-CAM analysis
                    (token-space features for BIAR computation)
        """
        B = x.shape[0]

        # ── Tokenize ──────────────────────────────────────
        tokens, pH, pW = self.patch_embed(x)      # [B, L, C]
        tokens = tokens + self.pos_embed
        tokens = self.pos_drop(tokens)

        # ── SSM Encoding ──────────────────────────────────
        # Store intermediate features for Grad-CAM
        feats_list = []
        for i, blk in enumerate(self.blocks):
            tokens = blk(tokens)
            if i in {2, 5, 8, 11}:              # every 3 blocks
                feats_list.append(tokens.clone())

        tokens = self.norm(tokens)

        # ── Decode ────────────────────────────────────────
        logit = self.decoder(tokens)             # [B, 1, 256, 256]

        # Reshape intermediate features to 2D for Grad-CAM
        feats = {}
        for idx, f in enumerate(feats_list):
            name = f'block_{(idx+1)*3}'
            feats[name] = rearrange(f,
                          'b (h w) c -> b c h w',
                          h=pH, w=pW)

        feats['tokens_final'] = rearrange(
            tokens, 'b (h w) c -> b c h w', h=pH, w=pW)

        return logit, feats

    def predict(self, x: torch.Tensor,
                threshold: float = 0.5) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            logit, _ = self.forward(x)
            return (torch.sigmoid(logit) > threshold).float()


# ─────────────────────────────────────────────────────────
# MODEL CONFIGS
# ─────────────────────────────────────────────────────────

MAMBA_CONFIGS = {
    # Matches paper's Vim-Small for fair comparison
    'vim_small': dict(embed_dim=384, depth=12, d_state=16),
    # Lighter version for ablation / fast experiments
    'vim_tiny':  dict(embed_dim=192, depth=8,  d_state=16),
}


def get_vision_mamba(variant: str = 'vim_small') -> VisionMamba:
    cfg = MAMBA_CONFIGS[variant]
    return VisionMamba(**cfg)


def count_parameters(model: nn.Module) -> dict:
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters()
                    if p.requires_grad)
    return {'total_M': total/1e6, 'trainable_M': trainable/1e6}


# ─────────────────────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────────────────────

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device : {device}\n")

    B = 2
    x = torch.randn(B, 3, 256, 256, device=device)

    for variant in ['vim_tiny', 'vim_small']:
        print(f"{'='*52}")
        print(f"  Variant : {variant}")

        model  = get_vision_mamba(variant).to(device)
        params = count_parameters(model)
        print(f"  Params  : {params['total_M']:.2f} M")

        model.train()
        logit, feats = model(x)
        print(f"  Output  : {tuple(logit.shape)}")
        print(f"  Feats   : {list(feats.keys())}")

        # Loss test
        mask = torch.randint(0,2,(B,1,256,256),device=device).float()
        bnd  = torch.randint(0,2,(B,1,256,256),device=device).float()

        try:
            from core.loss import get_loss
        except ImportError:
            from loss import get_loss

        loss_fn     = get_loss('balanced').to(device)
        loss, comps = loss_fn(logit, mask, bnd)
        loss.backward()

        print(f"  Loss    : {comps['loss_total']:.4f}  "
              f"(dice={comps['loss_dice']:.4f}, "
              f"bnd={comps['loss_boundary']:.4f})")
        print(f"  Grad ✓")

        del model
        torch.cuda.empty_cache()

    print(f"\n  Vision Mamba tests passed.")

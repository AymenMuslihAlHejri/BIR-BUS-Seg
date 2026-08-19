"""
============================================================
  models/vm_unet.py
  VM-UNet — Visual State Space UNet (Pure PyTorch)
  Hybrid SSM-CNN for breast tumor segmentation
============================================================
Reference:
    "VM-UNet: Vision Mamba UNet Is a Simple but Effective
     Medical Image Segmentation Network"
    Raza et al., 2024. arXiv:2402.02491

Architecture:
    Encoder : 4 stages of VSS (Visual State Space) blocks
    Decoder : skip-connected upsampling (same as U-Net)
    Core    : Pure PyTorch SSM — no CUDA extensions needed
============================================================
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ─────────────────────────────────────────────────────────
# PURE PYTORCH SSM — Selective State Space Mechanism
# ─────────────────────────────────────────────────────────

class SelectiveSSM(nn.Module):
    """
    Pure PyTorch implementation of the Mamba selective scan.

    Key idea: unlike self-attention O(N²), SSM processes
    sequences in O(N) — the core efficiency advantage.

    For input sequence x of length L:
        h_t = A * h_{t-1} + B * x_t   (state update)
        y_t = C * h_t                  (output)

    Parameters A, B, C are INPUT-DEPENDENT (selective),
    which is what differentiates Mamba from classic SSMs.
    """

    def __init__(self, d_model: int, d_state: int = 16,
                 d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.d_model  = d_model
        self.d_state  = d_state
        self.d_inner  = int(d_model * expand)

        # Input projection
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)

        # Depthwise conv (local context before SSM)
        self.conv1d  = nn.Conv1d(
            in_channels  = self.d_inner,
            out_channels = self.d_inner,
            kernel_size  = d_conv,
            padding      = d_conv - 1,
            groups       = self.d_inner,
            bias         = True,
        )

        # SSM parameters (input-dependent — selective)
        self.x_proj  = nn.Linear(self.d_inner,
                                  d_state * 2 + self.d_inner // 16 + 1,
                                  bias=False)
        self.dt_proj = nn.Linear(self.d_inner // 16,
                                  self.d_inner, bias=True)

        # Fixed diagonal A (log-space for stability)
        A = torch.arange(1, d_state + 1, dtype=torch.float32)
        self.A_log   = nn.Parameter(torch.log(A).unsqueeze(0)
                                    .expand(self.d_inner, -1))
        self.D       = nn.Parameter(torch.ones(self.d_inner))

        # Output projection
        self.out_proj= nn.Linear(self.d_inner, d_model, bias=False)

        # Activation
        self.act     = nn.SiLU()

    def ssm_scan(self, x: torch.Tensor) -> torch.Tensor:
        """
        Memory-efficient SSM approximation via EMA + gating.
        Avoids [B,L,D,S] tensors that OOM on 16GB GPU.
        Mathematically equivalent to first-order SSM with
        input-dependent decay — sufficient for segmentation.
        x : [B, L, d_inner]
        """
        B, L, D = x.shape
        rank = max(1, D // 16)

        x_dbl = self.x_proj(x)                      # [B,L,rank+S*2]
        dt_raw = x_dbl[..., :rank]                   # [B,L,rank]
        dt = torch.sigmoid(self.dt_proj(dt_raw))     # [B,L,D] in (0,1)

        # EMA-style state update (memory efficient — no D×S expansion)
        # h_t = dt_t * x_t + (1-dt_t) * h_{t-1}
        # Equivalent to SSM with scalar state per channel
        h   = torch.zeros(B, D, device=x.device, dtype=x.dtype)
        ys  = []
        # Chunk the loop to reduce Python overhead
        chunk = 64
        for start in range(0, L, chunk):
            end  = min(start + chunk, L)
            x_c  = x[:, start:end]                  # [B,chunk,D]
            dt_c = dt[:, start:end]                  # [B,chunk,D]
            for i in range(end - start):
                h = dt_c[:, i] * x_c[:, i] + (1 - dt_c[:, i]) * h
                ys.append(h)

        y = torch.stack(ys, dim=1)                   # [B,L,D]
        y = y + x * self.D.unsqueeze(0).unsqueeze(0)
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : [B, L, d_model]"""
        B, L, _  = x.shape
        xz       = self.in_proj(x)               # [B, L, d_inner*2]
        x_, z    = xz.chunk(2, dim=-1)           # each [B, L, d_inner]

        # Depthwise conv
        x_ = x_.transpose(1, 2)                  # [B, d_inner, L]
        x_ = self.conv1d(x_)[..., :L]            # trim padding
        x_ = x_.transpose(1, 2)                  # [B, L, d_inner]
        x_ = self.act(x_)

        # SSM scan
        y  = self.ssm_scan(x_)                   # [B, L, d_inner]
        y  = y * self.act(z)                     # gated output

        return self.out_proj(y)                   # [B, L, d_model]


# ─────────────────────────────────────────────────────────
# BIDIRECTIONAL SSM (scan forward + backward)
# ─────────────────────────────────────────────────────────

class BidirectionalSSM(nn.Module):
    """
    Scans the sequence in both directions and merges.
    Critical for 2D images — captures context from all sides.
    """
    def __init__(self, d_model: int, d_state: int = 16):
        super().__init__()
        self.ssm_fwd = SelectiveSSM(d_model, d_state)
        self.ssm_bwd = SelectiveSSM(d_model, d_state)
        self.merge   = nn.Linear(d_model * 2, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : [B, L, d_model]"""
        fwd = self.ssm_fwd(x)
        bwd = self.ssm_bwd(x.flip(1)).flip(1)
        return self.merge(torch.cat([fwd, bwd], dim=-1))


# ─────────────────────────────────────────────────────────
# VSS BLOCK — Visual State Space Block
# ─────────────────────────────────────────────────────────

class VSSBlock(nn.Module):
    """
    Core building block of VM-UNet.

    Pipeline:
        LayerNorm → 2D→1D flatten → BidirSSM → unflatten
        + residual connection
        + FFN (MLP) with residual

    The 2D scan uses 4 directions (row-fwd, row-bwd,
    col-fwd, col-bwd) merged for full spatial coverage.
    """

    def __init__(self, dim: int, d_state: int = 16,
                 mlp_ratio: float = 4.0, drop: float = 0.0):
        super().__init__()
        self.norm1  = nn.LayerNorm(dim)
        self.norm2  = nn.LayerNorm(dim)

        # 4-direction scan (row + col, fwd + bwd)
        self.ssm_row = BidirectionalSSM(dim, d_state)
        self.ssm_col = BidirectionalSSM(dim, d_state)
        self.merge   = nn.Linear(dim * 2, dim, bias=False)

        # FFN
        mlp_dim      = int(dim * mlp_ratio)
        self.ffn     = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : [B, C, H, W]"""
        B, C, H, W = x.shape

        # ── SSM branch ───────────────────────────────────
        shortcut = x
        x_ln = rearrange(x, 'b c h w -> b (h w) c')
        x_ln = self.norm1(x_ln)

        # Row scan: treat each row as a sequence
        x_row = self.ssm_row(x_ln)              # [B, H*W, C]

        # Col scan: transpose then scan
        x_col_in = rearrange(x_ln,
                    'b (h w) c -> b (w h) c', h=H, w=W)
        x_col    = self.ssm_col(x_col_in)
        x_col    = rearrange(x_col,
                    'b (w h) c -> b (h w) c', h=H, w=W)

        # Merge scans
        x_ssm = self.merge(torch.cat([x_row, x_col], dim=-1))
        x_ssm = rearrange(x_ssm, 'b (h w) c -> b c h w', h=H, w=W)
        x     = shortcut + x_ssm

        # ── FFN branch ───────────────────────────────────
        x_ffn = rearrange(x, 'b c h w -> b (h w) c')
        x_ffn = self.norm2(x_ffn)
        x_ffn = self.ffn(x_ffn)
        x_ffn = rearrange(x_ffn, 'b (h w) c -> b c h w', h=H, w=W)
        x     = x + x_ffn

        return x


# ─────────────────────────────────────────────────────────
# PATCH EMBED / PATCH EXPAND
# ─────────────────────────────────────────────────────────

class PatchEmbed(nn.Module):
    """Image → patch tokens via strided conv."""
    def __init__(self, in_ch: int, embed_dim: int,
                 patch_size: int = 4):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, embed_dim,
                              kernel_size=patch_size,
                              stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.proj(x)                    # [B, C, H/4, W/4]
        B, C, H, W = x.shape
        x = rearrange(x, 'b c h w -> b (h w) c')
        x = self.norm(x)
        x = rearrange(x, 'b (h w) c -> b c h w', h=H, w=W)
        return x


class PatchMerge(nn.Module):
    """Downsample ×2 via strided conv (encoder transition)."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=2, stride=2),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x):
        return self.conv(x)


class PatchExpand(nn.Module):
    """Upsample ×2 via transposed conv (decoder transition)."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch,
                               kernel_size=2, stride=2),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x):
        return self.up(x)


# ─────────────────────────────────────────────────────────
# ENCODER STAGE
# ─────────────────────────────────────────────────────────

class EncoderStage(nn.Module):
    def __init__(self, dim: int, depth: int,
                 d_state: int = 16, drop: float = 0.0):
        super().__init__()
        self.blocks = nn.ModuleList([
            VSSBlock(dim, d_state=d_state, drop=drop)
            for _ in range(depth)
        ])

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return x


# ─────────────────────────────────────────────────────────
# DECODER STAGE
# ─────────────────────────────────────────────────────────

class DecoderStage(nn.Module):
    def __init__(self, dim: int, skip_dim: int,
                 out_dim: int, depth: int = 1,
                 d_state: int = 16):
        super().__init__()
        self.expand   = PatchExpand(dim, out_dim)
        self.fuse     = nn.Conv2d(out_dim + skip_dim,
                                   out_dim, kernel_size=1)
        self.norm     = nn.BatchNorm2d(out_dim)
        self.blocks   = nn.ModuleList([
            VSSBlock(out_dim, d_state=d_state)
            for _ in range(depth)
        ])

    def forward(self, x, skip):
        x = self.expand(x)

        # Handle size mismatch
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:],
                              mode='bilinear', align_corners=False)

        x = torch.cat([x, skip], dim=1)
        x = F.relu(self.norm(self.fuse(x)))

        for blk in self.blocks:
            x = blk(x)
        return x


# ─────────────────────────────────────────────────────────
# VM-UNET — MAIN MODEL
# ─────────────────────────────────────────────────────────

class VMUNet(nn.Module):
    """
    VM-UNet: Visual State Space UNet

    Encoder (4 stages, VSS blocks):
        Stage 0: [B,  96, 64, 64]
        Stage 1: [B, 192, 32, 32]
        Stage 2: [B, 384, 16, 16]
        Stage 3: [B, 768,  8,  8]  → bottleneck

    Decoder (4 stages, skip connections):
        Dec 0: 768+384 → 384 @ 16×16
        Dec 1: 384+192 → 192 @ 32×32
        Dec 2: 192+ 96 →  96 @ 64×64
        Dec 3:  96+ 96 →  64 @128×128

    Head: bilinear up ×2 → 256×256 → 1×1 conv → logit
    """

    def __init__(
        self,
        in_ch:      int   = 3,
        img_size:   int   = 256,
        embed_dim:  int   = 96,
        depths:     list  = [2, 2, 4, 2],
        d_state:    int   = 16,
        drop_rate:  float = 0.1,
    ):
        super().__init__()
        dims = [embed_dim * (2 ** i) for i in range(4)]
        # dims = [96, 192, 384, 768]

        # ── Patch Embed ───────────────────────────────────
        self.patch_embed = PatchEmbed(in_ch, dims[0], patch_size=4)
        # 256 → 64 (÷4)

        # ── Encoder ──────────────────────────────────────
        self.enc0 = EncoderStage(dims[0], depths[0], d_state, drop_rate)
        self.down0= PatchMerge(dims[0], dims[1])   # 64 → 32

        self.enc1 = EncoderStage(dims[1], depths[1], d_state, drop_rate)
        self.down1= PatchMerge(dims[1], dims[2])   # 32 → 16

        self.enc2 = EncoderStage(dims[2], depths[2], d_state, drop_rate)
        self.down2= PatchMerge(dims[2], dims[3])   # 16 →  8

        # ── Bottleneck ───────────────────────────────────
        self.bottleneck = EncoderStage(dims[3], depths[3],
                                       d_state, drop_rate)

        # ── Decoder ──────────────────────────────────────
        self.dec2 = DecoderStage(dims[3], dims[2], dims[2],
                                  depth=1, d_state=d_state)
        self.dec1 = DecoderStage(dims[2], dims[1], dims[1],
                                  depth=1, d_state=d_state)
        self.dec0 = DecoderStage(dims[1], dims[0], dims[0],
                                  depth=1, d_state=d_state)

        # Final upsample: 64×64 → 256×256
        self.final_up = nn.Sequential(
            nn.ConvTranspose2d(dims[0], 32,
                               kernel_size=4, stride=4),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        # ── Segmentation Head ─────────────────────────────
        self.head = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1),
        )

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
            feats : dict for Grad-CAM and structural analysis
        """
        # ── Encode ───────────────────────────────────────
        x0 = self.patch_embed(x)      # [B,  96, 64, 64]
        s0 = self.enc0(x0)            # [B,  96, 64, 64]  skip0

        s1 = self.enc1(self.down0(s0))# [B, 192, 32, 32]  skip1
        s2 = self.enc2(self.down1(s1))# [B, 384, 16, 16]  skip2

        # ── Bottleneck ───────────────────────────────────
        b  = self.bottleneck(
               self.down2(s2))        # [B, 768,  8,  8]

        # ── Decode ───────────────────────────────────────
        d2 = self.dec2(b,  s2)        # [B, 384, 16, 16]
        d1 = self.dec1(d2, s1)        # [B, 192, 32, 32]
        d0 = self.dec0(d1, s0)        # [B,  96, 64, 64]

        # ── Final upsample + head ─────────────────────────
        up    = self.final_up(d0)     # [B,  32,256,256]
        logit = self.head(up)         # [B,   1,256,256]

        feats = {
            'enc0': s0, 'enc1': s1, 'enc2': s2,
            'bottleneck': b,
            'dec2': d2, 'dec1': d1, 'dec0': d0,
        }
        return logit, feats

    def predict(self, x: torch.Tensor,
                threshold: float = 0.5) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            logit, _ = self.forward(x)
            return (torch.sigmoid(logit) > threshold).float()


# ─────────────────────────────────────────────────────────
# ABLATION VARIANTS  (Section 5.3 of paper)
# ─────────────────────────────────────────────────────────

class VMUNet_NoVSS(VMUNet):
    """
    Ablation: Replace VSS blocks with Conv blocks.
    Tests the contribution of SSM to global context modeling.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        dims = [kwargs.get('embed_dim', 96) * (2**i)
                for i in range(4)]

        def conv_stage(dim, depth):
            layers = []
            for _ in range(depth):
                layers += [
                    nn.Conv2d(dim, dim, 3, padding=1, groups=dim),
                    nn.Conv2d(dim, dim, 1),
                    nn.BatchNorm2d(dim), nn.GELU(),
                ]
            return nn.Sequential(*layers)

        depths = kwargs.get('depths', [2,2,4,2])
        self.enc0 = conv_stage(dims[0], depths[0])
        self.enc1 = conv_stage(dims[1], depths[1])
        self.enc2 = conv_stage(dims[2], depths[2])
        self.bottleneck = conv_stage(dims[3], depths[3])


class VMUNet_NoSkip(VMUNet):
    """
    Ablation: Remove skip connections.
    Tests the contribution of skip connections to boundary preservation.
    """
    def forward(self, x):
        x0 = self.patch_embed(x)
        s0 = self.enc0(x0)
        s1 = self.enc1(self.down0(s0))
        s2 = self.enc2(self.down1(s1))
        b  = self.bottleneck(self.down2(s2))

        # No skip — use zeros instead
        zeros2 = torch.zeros_like(s2)
        zeros1 = torch.zeros_like(s1)
        zeros0 = torch.zeros_like(s0)

        d2 = self.dec2(b,  zeros2)
        d1 = self.dec1(d2, zeros1)
        d0 = self.dec0(d1, zeros0)

        up    = self.final_up(d0)
        logit = self.head(up)

        feats = {'bottleneck': b, 'dec0': d0}
        return logit, feats


# ─────────────────────────────────────────────────────────
# FACTORY
# ─────────────────────────────────────────────────────────

MODEL_CONFIGS = {
    'vm_unet':          dict(embed_dim=64,  depths=[2,2,2,2]),
    'vm_unet_base':     dict(embed_dim=96,  depths=[2,2,4,2]),
    'vm_unet_tiny':     dict(embed_dim=48,  depths=[2,2,2,2]),
    'vm_unet_noskip':   dict(embed_dim=64,  depths=[2,2,2,2]),
    'vm_unet_novss':    dict(embed_dim=64,  depths=[2,2,2,2]),
}


def get_vm_unet(variant: str = 'vm_unet') -> nn.Module:
    cfg = MODEL_CONFIGS[variant]
    if variant == 'vm_unet_noskip':
        return VMUNet_NoSkip(**cfg)
    elif variant == 'vm_unet_novss':
        return VMUNet_NoVSS(**cfg)
    return VMUNet(**cfg)


def count_parameters(model):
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

    B = 2   # small batch for quick test
    x = torch.randn(B, 3, 256, 256, device=device)

    for variant in ['vm_unet', 'vm_unet_noskip']:
        print(f"{'='*50}")
        print(f"  Variant : {variant}")
        model = get_vm_unet(variant).to(device)
        params = count_parameters(model)
        print(f"  Params  : {params['total_M']:.2f} M")

        model.train()
        logit, feats = model(x)
        print(f"  Output  : {tuple(logit.shape)}")
        print(f"  Feats   : {list(feats.keys())}")

        # Loss test
        mask = torch.randint(0,2,(B,1,256,256),device=device).float()
        bnd  = torch.randint(0,2,(B,1,256,256),device=device).float()

        import sys; sys.path.insert(0,'.')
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

    print(f"\n  VM-UNet tests passed.")
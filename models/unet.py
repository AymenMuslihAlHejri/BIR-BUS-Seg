"""
============================================================
  models/unet.py
  U-Net with pretrained ResNet-34 encoder
  CNN Baseline for breast tumor segmentation comparison
============================================================
Architecture:
    Encoder : ResNet-34 (ImageNet pretrained)
    Decoder : 4-stage upsampling with skip connections
    Output  : binary segmentation mask [B, 1, H, W]
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


# ─────────────────────────────────────────────────────────
# DECODER BLOCK
# ─────────────────────────────────────────────────────────

class DecoderBlock(nn.Module):
    """
    Single decoder stage:
        Upsample × 2  →  Conv → BN → ReLU → Conv → BN → ReLU
    Skip connection is concatenated before convolutions.
    """
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2,
                                     kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch // 2 + skip_ch, out_ch,
                      kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch,
                      kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor,
                skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)

        # Handle size mismatch (odd input dims)
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:],
                              mode='bilinear', align_corners=False)

        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# ─────────────────────────────────────────────────────────
# BOTTLENECK BLOCK
# ─────────────────────────────────────────────────────────

class BottleneckBlock(nn.Module):
    """Bridge between encoder and decoder."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch,
                      kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch,
                      kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=0.3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


# ─────────────────────────────────────────────────────────
# SEGMENTATION HEAD
# ─────────────────────────────────────────────────────────

class SegmentationHead(nn.Module):
    """Final 1×1 conv → raw logit (no sigmoid here, use in loss)."""
    def __init__(self, in_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, in_ch // 2,
                      kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_ch // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch // 2, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


# ─────────────────────────────────────────────────────────
# MAIN MODEL
# ─────────────────────────────────────────────────────────

class ResNetUNet(nn.Module):
    """
    U-Net with pretrained ResNet-34 encoder.

    Encoder feature map sizes (input 256×256):
        stem   : [64,  128, 128]   (after maxpool → 64×64)
        layer1 : [64,   64,  64]   skip_1
        layer2 : [128,  32,  32]   skip_2
        layer3 : [256,  16,  16]   skip_3
        layer4 : [512,   8,   8]   → bottleneck

    Decoder:
        Dec4   : 512 + skip3(256) → 256  @ 16×16
        Dec3   : 256 + skip2(128) → 128  @ 32×32
        Dec2   : 128 + skip1(64)  →  64  @ 64×64
        Dec1   :  64 + stem(64)   →  32  @ 128×128
        Up     :  32              →  16  @ 256×256
        Head   :  16 → 1          @ 256×256
    """

    def __init__(self, pretrained: bool = True, freeze_encoder: bool = False):
        super().__init__()

        # ── Encoder (ResNet-34) ───────────────────────────
        backbone = models.resnet34(
            weights=models.ResNet34_Weights.IMAGENET1K_V1
            if pretrained else None
        )

        # Stem: Conv → BN → ReLU  (no maxpool yet)
        self.enc_stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
        )                           # [B, 64, 128, 128]

        self.pool     = backbone.maxpool   # → [B, 64, 64, 64]
        self.enc1     = backbone.layer1    # [B, 64,  64, 64]
        self.enc2     = backbone.layer2    # [B, 128, 32, 32]
        self.enc3     = backbone.layer3    # [B, 256, 16, 16]
        self.enc4     = backbone.layer4    # [B, 512,  8,  8]

        if freeze_encoder:
            for p in self.parameters():
                p.requires_grad = False
            # Always keep decoder trainable
            for m in [self.bottleneck, self.dec4, self.dec3,
                      self.dec2, self.dec1, self.up_final, self.head]:
                for p in m.parameters():
                    p.requires_grad = True

        # ── Bottleneck ────────────────────────────────────
        self.bottleneck = BottleneckBlock(512, 512)

        # ── Decoder ──────────────────────────────────────
        #              in_ch  skip_ch  out_ch
        self.dec4 = DecoderBlock(512,   256,    256)
        self.dec3 = DecoderBlock(256,   128,    128)
        self.dec2 = DecoderBlock(128,    64,     64)
        self.dec1 = DecoderBlock( 64,    64,     32)

        # Final upsample ×2 (64 → 128 → 256)
        self.up_final = nn.Sequential(
            nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
        )

        # ── Segmentation head ─────────────────────────────
        self.head = SegmentationHead(16)

    def forward(self, x: torch.Tensor
                ) -> tuple[torch.Tensor, dict]:
        """
        Returns:
            logit : [B, 1, H, W]  raw logit (apply sigmoid for probs)
            feats : dict of intermediate feature maps
                    (used for Grad-CAM and structural analysis)
        """
        # ── Encode ───────────────────────────────────────
        s0 = self.enc_stem(x)       # [B, 64, 128, 128]
        s1 = self.enc1(self.pool(s0))  # [B, 64,  64,  64]
        s2 = self.enc2(s1)          # [B, 128, 32,  32]
        s3 = self.enc3(s2)          # [B, 256, 16,  16]
        s4 = self.enc4(s3)          # [B, 512,  8,   8]

        # ── Bottleneck ───────────────────────────────────
        b  = self.bottleneck(s4)    # [B, 512,  8,   8]

        # ── Decode ───────────────────────────────────────
        d4 = self.dec4(b,  s3)      # [B, 256, 16,  16]
        d3 = self.dec3(d4, s2)      # [B, 128, 32,  32]
        d2 = self.dec2(d3, s1)      # [B,  64, 64,  64]
        d1 = self.dec1(d2, s0)      # [B,  32,128, 128]

        up = self.up_final(d1)      # [B,  16,256, 256]
        logit = self.head(up)       # [B,   1,256, 256]

        feats = {
            'enc1': s1, 'enc2': s2,
            'enc3': s3, 'enc4': s4,
            'dec4': d4, 'dec3': d3,
            'dec2': d2, 'dec1': d1,
            'bottleneck': b,
        }

        return logit, feats

    def predict(self, x: torch.Tensor,
                threshold: float = 0.5) -> torch.Tensor:
        """Inference-only: returns binary mask."""
        self.eval()
        with torch.no_grad():
            logit, _ = self.forward(x)
            return (torch.sigmoid(logit) > threshold).float()


# ─────────────────────────────────────────────────────────
# MODEL INFO
# ─────────────────────────────────────────────────────────

def count_parameters(model: nn.Module) -> dict:
    total    = sum(p.numel() for p in model.parameters())
    trainable= sum(p.numel() for p in model.parameters()
                   if p.requires_grad)
    return {
        'total_M':     total     / 1e6,
        'trainable_M': trainable / 1e6,
        'frozen_M':    (total - trainable) / 1e6,
    }


def model_summary(model: nn.Module,
                  input_size: tuple = (1, 3, 256, 256),
                  device: str = 'cpu'):
    """Print parameter counts and a forward-pass shape trace."""
    params = count_parameters(model)
    print(f"\n  {'='*50}")
    print(f"  Model : ResNet-34 U-Net (CNN Baseline)")
    print(f"  {'='*50}")
    print(f"  Total params    : {params['total_M']:.2f} M")
    print(f"  Trainable params: {params['trainable_M']:.2f} M")
    print(f"  Frozen params   : {params['frozen_M']:.2f} M")

    model = model.to(device)
    x     = torch.randn(*input_size, device=device)

    model.eval()
    with torch.no_grad():
        logit, feats = model(x)

    print(f"\n  Feature map shapes:")
    for name, feat in feats.items():
        print(f"    {name:<14} {tuple(feat.shape)}")
    print(f"    {'output':<14} {tuple(logit.shape)}")

    # Estimate FLOPs (rough)
    try:
        from thop import profile
        flops, _ = profile(model, inputs=(x,), verbose=False)
        print(f"\n  FLOPs : {flops/1e9:.2f} GFLOPs")
    except ImportError:
        print(f"\n  (Install thop for FLOPs: pip install thop)")
    print()


# ─────────────────────────────────────────────────────────
# FACTORY
# ─────────────────────────────────────────────────────────

def get_unet(pretrained: bool = True,
             freeze_encoder: bool = False) -> ResNetUNet:
    return ResNetUNet(pretrained=pretrained,
                      freeze_encoder=freeze_encoder)


# ─────────────────────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────────────────────

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device : {device}")

    model = get_unet(pretrained=True).to(device)
    model_summary(model, device=str(device))

    # Forward pass
    B = 4
    x       = torch.randn(B, 3, 256, 256, device=device)
    mask    = torch.randint(0, 2, (B, 1, 256, 256),
                            device=device).float()
    bnd     = torch.randint(0, 2, (B, 1, 256, 256),
                            device=device).float()

    logit, feats = model(x)
    print(f"  Input  : {tuple(x.shape)}")
    print(f"  Output : {tuple(logit.shape)}")

    # Loss test
    import sys; sys.path.insert(0, '..')
    try:
        from core.loss import get_loss
    except ImportError:
        sys.path.insert(0, '.')
        from loss import get_loss

    loss_fn = get_loss('balanced').to(device)
    loss, comps = loss_fn(logit, mask, bnd)
    loss.backward()
    print(f"\n  Loss test:")
    print(f"    Total    : {comps['loss_total']:.4f}")
    print(f"    Dice     : {comps['loss_dice']:.4f}")
    print(f"    Boundary : {comps['loss_boundary']:.4f}")

    # Gradient check
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            print(f"\n  Gradients flowing ✓ (checked: {name})")
            break

    # Inference
    pred = model.predict(x[:1])
    print(f"\n  Predict output : {tuple(pred.shape)}"
          f"  unique={pred.unique().tolist()}")

    print(f"\n  U-Net test passed.")

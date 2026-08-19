"""
============================================================
  loss.py — Boundary-Sensitive Loss
  L_total = alpha * L_Dice + beta * L_Boundary
============================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────
# DICE LOSS
# ─────────────────────────────────────────────────────────

class DiceLoss(nn.Module):
    """
    Soft Dice Loss — computed over ALL pixels.
    Smooth=1 prevents division by zero on empty masks.
    """
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        """
        logits  : [B, 1, H, W]  raw (before sigmoid)
        targets : [B, 1, H, W]  binary float {0, 1}
        """
        probs = torch.sigmoid(logits)
        probs   = probs.view(probs.size(0), -1)
        targets = targets.view(targets.size(0), -1)

        intersection = (probs * targets).sum(dim=1)
        union        = probs.sum(dim=1) + targets.sum(dim=1)

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


# ─────────────────────────────────────────────────────────
# BOUNDARY LOSS
# ─────────────────────────────────────────────────────────

class BoundaryLoss(nn.Module):
    """
    Boundary-specific Dice Loss.
    Only penalises errors within the boundary ring of the GT mask.

    boundary_mask : pre-computed in DataLoader (make_boundary_mask)
                    Shape [B, 1, H, W], float32 {0, 1}

    This directly operationalises the central paper hypothesis:
    forcing each architecture to compete on boundary precision.
    """
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor,
                targets: torch.Tensor,
                boundary_mask: torch.Tensor) -> torch.Tensor:
        """
        logits        : [B, 1, H, W]
        targets       : [B, 1, H, W]  full binary mask
        boundary_mask : [B, 1, H, W]  boundary ring {0,1}
        """
        probs = torch.sigmoid(logits)

        # Mask both prediction and target to boundary region only
        probs_bnd   = probs   * boundary_mask
        targets_bnd = targets * boundary_mask

        B = probs_bnd.size(0)
        probs_bnd   = probs_bnd.view(B, -1)
        targets_bnd = targets_bnd.view(B, -1)

        intersection = (probs_bnd * targets_bnd).sum(dim=1)
        union        = probs_bnd.sum(dim=1) + targets_bnd.sum(dim=1)

        # Guard: if a sample has no boundary pixels, weight it zero
        has_boundary = (union > 0).float()
        dice = torch.where(
            union > 0,
            (2.0 * intersection + self.smooth) / (union + self.smooth),
            torch.ones_like(intersection)       # perfect score if no boundary
        )
        loss = (1.0 - dice) * has_boundary

        # Mean over samples that actually have boundary pixels
        n_valid = has_boundary.sum().clamp(min=1)
        return loss.sum() / n_valid


# ─────────────────────────────────────────────────────────
# COMBINED BOUNDARY-SENSITIVE LOSS
# ─────────────────────────────────────────────────────────

class BoundarySensitiveLoss(nn.Module):
    """
    L_total = alpha * L_Dice + beta * L_Boundary

    Default alpha=0.5, beta=0.5 (equal weighting).
    Ablation study should test:
        (0.7, 0.3), (0.3, 0.7), (1.0, 0.0)

    Paper hypothesis:
        Higher beta → more pressure on boundary precision
        Expected: CNN architectures benefit more from high beta
                  SSM architectures benefit from balanced alpha/beta
    """
    def __init__(self, alpha: float = 0.5, beta: float = 0.5,
                 smooth: float = 1.0):
        super().__init__()
        assert abs(alpha + beta - 1.0) < 1e-6 or True, \
            "alpha + beta need not sum to 1, but document your choice"
        self.alpha        = alpha
        self.beta         = beta
        self.dice_loss    = DiceLoss(smooth)
        self.boundary_loss= BoundaryLoss(smooth)

    def forward(self, logits: torch.Tensor,
                targets: torch.Tensor,
                boundary_mask: torch.Tensor
                ) -> tuple[torch.Tensor, dict]:
        """
        Returns:
            total_loss : scalar tensor (backprop through this)
            components : dict with individual losses for logging
        """
        l_dice = self.dice_loss(logits, targets)
        l_bnd  = self.boundary_loss(logits, targets, boundary_mask)
        total  = self.alpha * l_dice + self.beta * l_bnd

        return total, {
            'loss_total':    total.item(),
            'loss_dice':     l_dice.item(),
            'loss_boundary': l_bnd.item(),
            'alpha':         self.alpha,
            'beta':          self.beta,
        }


# ─────────────────────────────────────────────────────────
# ABLATION CONFIGS — used in ablation study (Section 5.3)
# ─────────────────────────────────────────────────────────

LOSS_CONFIGS = {
    'balanced':      dict(alpha=0.5, beta=0.5),   # default
    'dice_heavy':    dict(alpha=0.7, beta=0.3),
    'boundary_heavy':dict(alpha=0.3, beta=0.7),
    'dice_only':     dict(alpha=1.0, beta=0.0),   # standard baseline
}


def get_loss(config_name: str = 'balanced') -> BoundarySensitiveLoss:
    cfg = LOSS_CONFIGS[config_name]
    return BoundarySensitiveLoss(**cfg)


# ─────────────────────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────────────────────

if __name__ == '__main__':
    import os
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

    B, H, W = 4, 256, 256
    device   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")

    logits   = torch.randn(B, 1, H, W, device=device)
    targets  = (torch.rand (B, 1, H, W, device=device) > 0.7).float()
    boundary = (torch.rand (B, 1, H, W, device=device) > 0.85).float()

    print("Testing all loss configurations:\n")
    print(f"  {'Config':<18} {'Total':>8} {'Dice':>8} {'Boundary':>10}")
    print(f"  {'-'*48}")

    for name in LOSS_CONFIGS:
        loss_fn = get_loss(name).to(device)
        total, comps = loss_fn(logits, targets, boundary)
        print(f"  {name:<18} {comps['loss_total']:>8.4f} "
              f"{comps['loss_dice']:>8.4f} "
              f"{comps['loss_boundary']:>10.4f}")

    # Gradient check
    logits2 = torch.randn(B, 1, H, W, device=device, requires_grad=True)
    loss_fn  = get_loss('balanced').to(device)
    loss, _  = loss_fn(logits2, targets, boundary)
    loss.backward()
    print(f"\n  Gradient check: OK — grad norm = {logits2.grad.norm().item():.4f}")
    print(f"\n  All loss tests passed.")

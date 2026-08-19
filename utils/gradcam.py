"""
============================================================
  utils/gradcam.py
  Grad-CAM + Boundary-Interior Activation Ratio (BIAR)
  Explainability analysis for paper Section 5.6
============================================================
Usage:
    python utils/gradcam.py --model unet
                            --ckpt experiments/results/unet_*/best.pth
                            --data "H:/BC datasets/US"
============================================================
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys
import argparse
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, '.')
try:
    from core.metrics import boundary_interior_activation_ratio
    from models.unet         import get_unet
    from models.vm_unet      import get_vm_unet
    from models.vision_mamba import get_vision_mamba
except ImportError:
    from metrics import boundary_interior_activation_ratio
    from unet         import get_unet
    from vm_unet      import get_vm_unet
    from vision_mamba import get_vision_mamba

from dataloader import build_loaders

# ─────────────────────────────────────────────────────────
# GRAD-CAM CORE
# ─────────────────────────────────────────────────────────

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping.

    For segmentation: gradients flow from the output logit
    (summed over spatial dimensions) back to the target layer.

    Key for paper:
        We compute Grad-CAM TWICE per image:
        1. Masked to boundary region  → boundary activation
        2. Masked to interior region  → interior activation
        Then BIAR = boundary_activation / interior_activation
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model        = model
        self.target_layer = target_layer
        self.gradients    = None
        self.activations  = None
        self._hooks       = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self._hooks.append(
            self.target_layer.register_forward_hook(forward_hook))
        self._hooks.append(
            self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def __call__(self, x: torch.Tensor,
                 spatial_mask: torch.Tensor = None
                 ) -> np.ndarray:
        """
        Compute Grad-CAM map.

        x            : [1, 3, H, W]  input image
        spatial_mask : [1, 1, H, W]  optional — if provided,
                       gradients flow only from masked region
                       (used for boundary/interior decomposition)

        Returns: HxW numpy array in [0, 1]
        """
        self.model.eval()
        x = x.requires_grad_(True)

        # Forward
        output, _ = self.model(x)         # [1, 1, H, W]
        prob      = torch.sigmoid(output)

        # Target: sum of logits in masked region (or all)
        if spatial_mask is not None:
            mask_resized = F.interpolate(
                spatial_mask.float(),
                size=output.shape[2:],
                mode='nearest')
            score = (output * mask_resized).sum()
        else:
            score = output.sum()

        # Backward
        self.model.zero_grad()
        score.backward()

        # Grad-CAM
        grads  = self.gradients              # [1, C, h, w]
        acts   = self.activations            # [1, C, h, w]

        # Global average pooling of gradients
        weights = grads.mean(dim=[2, 3], keepdim=True)  # [1,C,1,1]
        cam     = (weights * acts).sum(dim=1, keepdim=True)  # [1,1,h,w]
        cam     = F.relu(cam)

        # Upsample to input size
        cam = F.interpolate(cam, size=x.shape[2:],
                            mode='bilinear', align_corners=False)
        cam = cam.squeeze().detach().cpu().numpy()

        # Normalize to [0, 1]
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)

        return cam


# ─────────────────────────────────────────────────────────
# TARGET LAYER SELECTOR
# ─────────────────────────────────────────────────────────

def get_target_layer(model: nn.Module,
                     model_name: str) -> nn.Module:
    """
    Select the best layer for Grad-CAM per architecture.
    We want the deepest feature map before the decoder.
    """
    if model_name == 'unet':
        # Bottleneck — deepest encoder features
        return model.bottleneck.conv[-2]   # last BN in bottleneck

    elif model_name == 'vm_unet':
        # Last VSS block in bottleneck
        return model.bottleneck.blocks[-1].norm1

    elif model_name == 'vision_mamba':
        # Last Mamba block
        return model.blocks[-1].norm

    else:
        raise ValueError(f"Unknown model: {model_name}")


# ─────────────────────────────────────────────────────────
# BIAR COMPUTATION
# ─────────────────────────────────────────────────────────

def compute_biar(gradcam: GradCAM,
                 image: torch.Tensor,
                 gt_mask: np.ndarray,
                 boundary_width: int = 5) -> dict:
    """
    Compute BIAR for one image.

    Steps:
    1. Get boundary mask from GT
    2. Get interior mask from GT
    3. Compute Grad-CAM focused on boundary region
    4. Compute Grad-CAM focused on interior region
    5. BIAR = mean(cam_boundary) / mean(cam_interior)

    
    """
    from dataloader import make_boundary_mask

    # Get boundary and interior regions
    gt_u8    = (gt_mask * 255).astype(np.uint8)
    boundary = make_boundary_mask(gt_u8 > 127, width=boundary_width)
    kernel   = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (boundary_width*2+1, boundary_width*2+1))
    interior = cv2.erode(gt_u8 > 127, kernel).astype(np.float32)

    # Convert masks to tensors
    def to_tensor(m):
        return torch.from_numpy(m).float().unsqueeze(0).unsqueeze(0).to(
            image.device)

    bnd_t = to_tensor(boundary)
    int_t = to_tensor(interior)

    # Grad-CAM on full image (overall)
    cam_full = gradcam(image.unsqueeze(0))

    # Grad-CAM focused on boundary region
    cam_bnd  = gradcam(image.unsqueeze(0), spatial_mask=bnd_t)

    # Grad-CAM focused on interior region
    cam_int  = gradcam(image.unsqueeze(0), spatial_mask=int_t)

    # BIAR from overall cam
    biar_result = boundary_interior_activation_ratio(
        cam_full, gt_mask, boundary_width)

    return {
        'cam_full':     cam_full,
        'cam_boundary': cam_bnd,
        'cam_interior': cam_int,
        'boundary_mask':boundary,
        'interior_mask':interior,
        'bnd_activation': biar_result['bnd_activation'],
        'int_activation': biar_result['int_activation'],
        'biar':           biar_result['biar'],
    }


# ─────────────────────────────────────────────────────────
# VISUALISATION
# ─────────────────────────────────────────────────────────

MEAN = np.array([0.485, 0.456, 0.406])
STD  = np.array([0.229, 0.224, 0.225])

def denorm(img_tensor: torch.Tensor) -> np.ndarray:
    img = img_tensor.squeeze().permute(1,2,0).cpu().numpy()
    return np.clip(img * STD + MEAN, 0, 1)

def overlay_cam(image: np.ndarray, cam: np.ndarray,
                alpha: float = 0.5) -> np.ndarray:
    heatmap = cv2.applyColorMap(
        (cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0
    return np.clip(image * (1-alpha) + heatmap * alpha, 0, 1)


def plot_gradcam_comparison(results: dict, out: Path,
                             n_samples: int = 4):
    """
    Main figure for paper Section 5.6.

    Layout per row (one sample):
        Image | GT | Prediction | CAM-Full | CAM-Boundary | CAM-Interior
    """
    n_models = len(results)
    n_cols   = 6
    fig_h    = 2.8 * n_samples * n_models
    fig_w    = 2.8 * n_cols

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor='white')
    fig.suptitle('Grad-CAM Analysis: Boundary vs Interior Activation\n'
                 'BIAR > 1 = boundary-focused  |  BIAR < 1 = context-focused',
                 fontsize=13, fontweight='bold', y=1.001)

    col_titles = ['Input Image', 'GT Mask',
                  'Prediction', 'CAM (Full)',
                  'CAM (Boundary)', 'CAM (Interior)']

    total_rows = n_samples * n_models
    gs = gridspec.GridSpec(total_rows, n_cols, figure=fig,
                           hspace=0.4, wspace=0.1)

    row = 0
    for model_name, samples in results.items():
        for si, s in enumerate(samples[:n_samples]):
            img  = s['image']       # HxW×3 float [0,1]
            gt   = s['gt_mask']     # HxW float
            pred = s['pred_mask']   # HxW float
            cams = s['cams']

            plots = [
                img,
                gt,
                pred,
                overlay_cam(img, cams['cam_full']),
                overlay_cam(img, cams['cam_boundary']),
                overlay_cam(img, cams['cam_interior']),
            ]
            cmaps = [None, 'gray', 'gray', None, None, None]

            for col, (data, cmap) in enumerate(zip(plots, cmaps)):
                ax = fig.add_subplot(gs[row, col])
                ax.imshow(data, cmap=cmap)
                ax.axis('off')

                # Column headers
                if row == 0:
                    ax.set_title(col_titles[col],
                                 fontsize=9, fontweight='bold')

                # Row label
                if col == 0:
                    biar = cams['biar']
                    ax.set_ylabel(
                        f"{model_name}\n"
                        f"BIAR={biar:.3f}",
                        fontsize=8, rotation=0,
                        ha='right', va='center',
                        labelpad=60)
            row += 1

    fig.tight_layout()
    fig.savefig(str(out), dpi=150, bbox_inches='tight',
                facecolor='white')
    plt.close(fig)
    print(f"[✓] Grad-CAM figure → {out}")


def plot_biar_summary(biar_data: dict, out: Path):
    """
    Summary bar chart of BIAR per model.
    Direct visualization of paper hypothesis.
    """
    models = list(biar_data.keys())
    means  = [np.mean(biar_data[m]) for m in models]
    stds   = [np.std(biar_data[m])  for m in models]

    COLORS = {
        'U-Net':       '#1565C0',
        'VM-UNet':     '#2E7D32',
        'Vision Mamba':'#C62828',
    }
    colors = [COLORS.get(m, '#555') for m in models]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(models, means, yerr=stds,
                  color=colors, alpha=0.85,
                  capsize=6, edgecolor='white',
                  error_kw={'linewidth': 1.5})

    ax.axhline(1.0, color='black', ls='--', lw=1.5,
               label='BIAR = 1.0 (balanced)')

    # Annotate values
    for bar, mean, std in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width()/2,
                mean + std + 0.02,
                f'{mean:.3f}', ha='center',
                fontsize=10, fontweight='bold')

    ax.set_title('Boundary-Interior Activation Ratio (BIAR)\n'
                 'Higher = more boundary-focused activation',
                 fontsize=12, fontweight='bold')
    ax.set_ylabel('BIAR (mean ± std)', fontsize=11)
    ax.legend(fontsize=10)
    ax.spines[['top','right']].set_visible(False)
    ax.set_ylim(0, max(means) + max(stds) + 0.3)

    # Hypothesis annotation
    ax.annotate('← Context-focused\n  (Hypothesis: Mamba)',
                xy=(0, 0.5), xycoords='axes fraction',
                fontsize=8, color='gray',
                ha='left', va='center')
    ax.annotate('Boundary-focused →\n(Hypothesis: U-Net)',
                xy=(1, 0.9), xycoords='axes fraction',
                fontsize=8, color='gray',
                ha='right', va='center')

    fig.tight_layout()
    fig.savefig(str(out), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"[✓] BIAR summary → {out}")


# ─────────────────────────────────────────────────────────
# MAIN ANALYSIS
# ─────────────────────────────────────────────────────────

def run_gradcam_analysis(models_cfg: list[dict],
                          data_root: str,
                          out_dir: Path,
                          n_samples: int = 8,
                          boundary_width: int = 5):
    """
    Run full Grad-CAM + BIAR analysis for all models.

    models_cfg: list of dicts with keys:
        name, model_name, variant, ckpt_path
    """
    device = torch.device('cuda' if torch.cuda.is_available()
                          else 'cpu')
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load test data ─────────────────────────────────────
    print(f"\nLoading test data ...")
    _, _, test_loader, _ = build_loaders(
        root=data_root, batch_size=1,
        num_workers=0, seed=42)

    # Collect n_samples from test set
    test_samples = []
    for batch in test_loader:
        test_samples.append({
            'image': batch['image'][0],
            'mask':  batch['mask'][0],
            'cls':   batch['cls_label'][0].item(),
            'size':  batch['meta']['size_cat'][0],
        })
        if len(test_samples) >= n_samples:
            break

    all_results = {}
    biar_data   = {}

    for cfg in models_cfg:
        name       = cfg['name']
        model_name = cfg['model_name']
        variant    = cfg['variant']
        ckpt_path  = Path(cfg['ckpt_path'])

        if not ckpt_path.exists():
            print(f"  [!] Checkpoint not found: {ckpt_path}")
            continue

        print(f"\n{'─'*50}")
        print(f"  Analyzing: {name}")

        # Load model
        if model_name == 'unet':
            model = get_unet(pretrained=False)
        elif model_name == 'vm_unet':
            model = get_vm_unet(variant)
        else:
            model = get_vision_mamba(variant)

        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt['state_dict'])
        model = model.to(device).eval()

        # Get target layer
        target_layer = get_target_layer(model, model_name)
        gradcam      = GradCAM(model, target_layer)

        samples_out = []
        biars       = []

        for s in test_samples:
            image = s['image'].to(device)
            gt_np = s['mask'].squeeze().numpy()

            # Compute BIAR
            result = compute_biar(
                gradcam, image, gt_np, boundary_width)

            # Get prediction
            with torch.no_grad():
                logit, _ = model(image.unsqueeze(0))
                pred_np  = (torch.sigmoid(logit)
                            .squeeze().cpu().numpy() > 0.5
                            ).astype(np.float32)

            samples_out.append({
                'image':    denorm(image),
                'gt_mask':  gt_np,
                'pred_mask':pred_np,
                'cams':     result,
            })
            biars.append(result['biar'])

            print(f"    Sample BIAR = {result['biar']:.4f}"
                  f"  (bnd={result['bnd_activation']:.4f}"
                  f"  int={result['int_activation']:.4f})")

        mean_biar = np.mean(biars)
        print(f"\n  {name} — Mean BIAR = {mean_biar:.4f}")
        if mean_biar < 0.8:
            print(f"  → Context-dominant (global focus)")
        elif mean_biar < 1.0:
            print(f"  → Slightly context-dominant")
        elif mean_biar < 1.2:
            print(f"  → Slightly boundary-focused")
        else:
            print(f"  → Boundary-dominant")

        all_results[name] = samples_out
        biar_data[name]   = biars

        gradcam.remove_hooks()
        del model
        torch.cuda.empty_cache()

    # ── Figures ────────────────────────────────────────────
    print(f"\nGenerating figures ...")

    if all_results:
        plot_gradcam_comparison(
            all_results,
            out_dir / 'gradcam_comparison.png',
            n_samples=min(4, n_samples))

    if biar_data:
        plot_biar_summary(biar_data,
                          out_dir / 'biar_summary.png')

    # ── Save BIAR numbers ─────────────────────────────────
    import json
    biar_summary = {
        name: {
            'mean': float(np.mean(v)),
            'std':  float(np.std(v)),
            'values': [float(x) for x in v]
        }
        for name, v in biar_data.items()
    }
    with open(out_dir / 'biar_results.json', 'w') as f:
        json.dump(biar_summary, f, indent=2)
    print(f"[✓] BIAR results → {out_dir/'biar_results.json'}")

    # Print hypothesis verification
    print(f"\n{'='*52}")
    print(f"  BIAR HYPOTHESIS VERIFICATION")
    print(f"{'='*52}")
    for name, vals in biar_data.items():
        mean = np.mean(vals)
        std  = np.std(vals)
        print(f"  {name:<18} BIAR = {mean:.4f} ± {std:.4f}")

    return biar_summary


# ─────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_dir', type=str,
                        default='experiments/results')
    parser.add_argument('--data', type=str,
                        default=r'H:/BC datasets/US')
    parser.add_argument('--out', type=str,
                        default='experiments/results/gradcam')
    parser.add_argument('--samples', type=int, default=8)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)

    # Auto-detect checkpoints
    MODEL_MAP = [
        ('U-Net',        'unet',         'default'),
        ('VM-UNet',      'vm_unet',      'vm_unet'),
        ('Vision Mamba', 'vision_mamba', 'vim_small'),
    ]

    models_cfg = []
    for display, model_name, variant in MODEL_MAP:
        # Find best.pth in results_dir
        pattern = f"{model_name}_*"
        matches = list(results_dir.glob(f"{pattern}/best.pth"))
        if not matches:
            print(f"  [!] No checkpoint found for {display}")
            continue
        # Use most recent
        ckpt = sorted(matches)[-1]
        models_cfg.append({
            'name':       display,
            'model_name': model_name,
            'variant':    variant,
            'ckpt_path':  str(ckpt),
        })
        print(f"  Found: {display} → {ckpt}")

    if not models_cfg:
        print("No checkpoints found. Train models first.")
        sys.exit(0)

    run_gradcam_analysis(
        models_cfg = models_cfg,
        data_root  = args.data,
        out_dir    = Path(args.out),
        n_samples  = args.samples,
    )

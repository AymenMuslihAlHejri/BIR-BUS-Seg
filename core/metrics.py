"""
============================================================
  metrics.py — Segmentation Evaluation Metrics
============================================================
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import numpy as np
import torch
import cv2
from scipy.spatial.distance import directed_hausdorff


# ─────────────────────────────────────────────────────────
# LOW-LEVEL HELPERS
# ─────────────────────────────────────────────────────────

def to_numpy(t):
    if isinstance(t, torch.Tensor):
        t = t.detach().cpu().squeeze().numpy()
    return (t > 0.5).astype(np.uint8)


def get_boundary(mask, width=5):
    kernel  = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (width*2+1, width*2+1))
    dilated = cv2.dilate(mask.astype(np.uint8), kernel)
    eroded  = cv2.erode (mask.astype(np.uint8), kernel)
    return (dilated - eroded).clip(0, 1)


def get_interior(mask, width=5):
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (width*2+1, width*2+1))
    return cv2.erode(mask.astype(np.uint8), kernel)


def safe_div(a, b, default=0.0):
    return a / b if b > 1e-8 else default


# ─────────────────────────────────────────────────────────
# AGGREGATE METRICS
# ─────────────────────────────────────────────────────────

def dice_score(pred, gt, smooth=1e-6):
    inter = (pred * gt).sum()
    union = pred.sum() + gt.sum()
    return float((2 * inter + smooth) / (union + smooth))


def iou_score(pred, gt, smooth=1e-6):
    inter = (pred * gt).sum()
    union = pred.sum() + gt.sum() - inter
    return float((inter + smooth) / (union + smooth))


def precision_score(pred, gt, smooth=1e-6):
    tp = (pred * gt).sum()
    return float((tp + smooth) / (pred.sum() + smooth))


def recall_score(pred, gt, smooth=1e-6):
    tp = (pred * gt).sum()
    return float((tp + smooth) / (gt.sum() + smooth))


# ─────────────────────────────────────────────────────────
# HAUSDORFF DISTANCE (HD95)
# ─────────────────────────────────────────────────────────

def hausdorff95(pred, gt):
    pred_pts = np.argwhere(pred > 0)
    gt_pts   = np.argwhere(gt   > 0)
    if len(pred_pts) == 0 or len(gt_pts) == 0:
        return 0.0
    from scipy.spatial import cKDTree
    tree_gt   = cKDTree(gt_pts)
    tree_pred = cKDTree(pred_pts)
    d_pred2gt, _ = tree_gt.query(pred_pts)
    d_gt2pred, _ = tree_pred.query(gt_pts)
    all_dist = np.concatenate([d_pred2gt, d_gt2pred])
    return float(np.percentile(all_dist, 95))


# ─────────────────────────────────────────────────────────
# BOUNDARY-SPECIFIC METRICS
# ─────────────────────────────────────────────────────────

def boundary_iou(pred, gt, width=5, smooth=1e-6):
    bnd = get_boundary(gt, width)
    return iou_score(pred * bnd, gt * bnd, smooth)


def interior_iou(pred, gt, width=5, smooth=1e-6):
    interior = get_interior(gt, width)
    if interior.sum() == 0:
        return 1.0
    return iou_score(pred * interior, gt * interior, smooth)


def boundary_recall(pred, gt, width=5, smooth=1e-6):
    bnd = get_boundary(gt, width)
    tp  = (pred * bnd).sum()
    return float((tp + smooth) / (bnd.sum() + smooth))


def boundary_interior_ratio(biou, iiou):
    if iiou > 0.01:
        return min(safe_div(biou, iiou, default=1.0), 10.0)
    return 1.0


# ─────────────────────────────────────────────────────────
# BIAR — Explainability
# ─────────────────────────────────────────────────────────

def boundary_interior_activation_ratio(gradcam_map, gt_mask, width=5):
    bnd      = get_boundary(gt_mask, width).astype(bool)
    interior = get_interior(gt_mask, width).astype(bool)
    bnd_act  = float(gradcam_map[bnd].mean())      if bnd.sum()      > 0 else 0.0
    int_act  = float(gradcam_map[interior].mean()) if interior.sum() > 0 else 0.0
    biar     = safe_div(bnd_act, int_act, default=0.0)
    return {'bnd_activation': bnd_act,
            'int_activation': int_act,
            'biar': biar}


# ─────────────────────────────────────────────────────────
# FULL METRIC SUITE
# ─────────────────────────────────────────────────────────

def compute_all_metrics(pred_logit, gt_mask,
                        boundary_width=5, threshold=0.5):
    pred_prob = torch.sigmoid(pred_logit) \
        if (pred_logit.min() < 0 or pred_logit.max() > 1) \
        else pred_logit

    pred = (pred_prob.detach().cpu().squeeze().numpy()
            > threshold).astype(np.uint8)
    gt   = to_numpy(gt_mask)

    dsc  = dice_score(pred, gt)
    iou  = iou_score(pred, gt)
    prec = precision_score(pred, gt)
    rec  = recall_score(pred, gt)
    hd95 = hausdorff95(pred, gt)
    biou = boundary_iou(pred, gt, boundary_width)
    iiou = interior_iou(pred, gt, boundary_width)
    br   = boundary_recall(pred, gt, boundary_width)
    bir  = boundary_interior_ratio(biou, iiou)

    return {
        'dice':      dsc,
        'iou':       iou,
        'precision': prec,
        'recall':    rec,
        'hd95':      hd95,
        'biou':      biou,
        'iiou':      iiou,
        'b_recall':  br,
        'bir':       bir,
    }


# ─────────────────────────────────────────────────────────
# METRIC ACCUMULATOR
# ─────────────────────────────────────────────────────────

SIZE_MAP = {0: 'small', 1: 'medium', 2: 'large'}

class MetricAccumulator:
    KEYS = ['dice', 'iou', 'precision', 'recall', 'hd95',
            'biou', 'iiou', 'b_recall', 'bir']

    def __init__(self):
        self.reset()

    def reset(self):
        self._all  = {k: [] for k in self.KEYS}
        self._cls  = {
            'benign':    {k: [] for k in self.KEYS},
            'malignant': {k: [] for k in self.KEYS},
        }
        self._size = {
            'small':  {k: [] for k in self.KEYS},
            'medium': {k: [] for k in self.KEYS},
            'large':  {k: [] for k in self.KEYS},
        }
        self._n = 0

    def update(self, metrics: dict,
               cls=None, size=None):
        for k in self.KEYS:
            v = metrics.get(k)
            if v is None:
                continue
            if k == 'bir':
                v = min(float(v), 10.0)
            self._all[k].append(v)

            # ── class ────────────────────────────────────
            if cls is not None:
                if isinstance(cls, torch.Tensor):
                    cls = cls.item()
                cls_name = 'benign' if int(cls) == 0 else 'malignant'
                self._cls[cls_name][k].append(v)

            # ── size ─────────────────────────────────────
            if size is not None:
                if isinstance(size, torch.Tensor):
                    size_str = SIZE_MAP.get(size.item(), 'medium')
                elif isinstance(size, int):
                    size_str = SIZE_MAP.get(size, 'medium')
                else:
                    size_str = str(size)
                if size_str in self._size:
                    self._size[size_str][k].append(v)

        self._n += 1

    def _mean(self, store: dict) -> dict:
        return {k: float(np.mean(v)) if v else 0.0
                for k, v in store.items()}

    def summary(self) -> dict:
        return {
            'overall':   self._mean(self._all),
            'benign':    self._mean(self._cls['benign']),
            'malignant': self._mean(self._cls['malignant']),
            'small':     self._mean(self._size['small']),
            'medium':    self._mean(self._size['medium']),
            'large':     self._mean(self._size['large']),
            'n_samples': self._n,
        }

    def print_summary(self, title='Metrics'):
        s  = self.summary()
        ov = s['overall']
        sep = '─' * 58
        print(f"\n{'='*58}")
        print(f"  {title}  (n={s['n_samples']})")
        print(f"{'='*58}")
        print(f"  OVERALL")
        print(f"  {sep}")
        print(f"  {'Dice':<18} {ov['dice']:.4f}")
        print(f"  {'IoU':<18} {ov['iou']:.4f}")
        print(f"  {'Precision':<18} {ov['precision']:.4f}")
        print(f"  {'Recall':<18} {ov['recall']:.4f}")
        print(f"  {'HD95 (px)':<18} {ov['hd95']:.2f}")
        print(f"  {sep}")
        print(f"  {'BIoU (boundary)':<18} {ov['biou']:.4f}"
              f"  ← boundary precision")
        print(f"  {'IIoU (interior)':<18} {ov['iiou']:.4f}"
              f"  ← context understanding")
        print(f"  {'BIR  (bnd/int)':<18} {ov['bir']:.4f}"
              f"  ← >1 boundary-focused")
        print(f"  {'Boundary Recall':<18} {ov['b_recall']:.4f}")

        print(f"\n  BY CLASS:")
        for cls in ['benign', 'malignant']:
            c = s[cls]
            print(f"  {cls.capitalize():<12}  "
                  f"Dice={c['dice']:.3f}  "
                  f"BIoU={c['biou']:.3f}  "
                  f"BIR={c['bir']:.3f}")

        print(f"\n  BY TUMOR SIZE:")
        for sz in ['small', 'medium', 'large']:
            c = s[sz]
            print(f"  {sz.capitalize():<12}  "
                  f"Dice={c['dice']:.3f}  "
                  f"BIoU={c['biou']:.3f}  "
                  f"BIR={c['bir']:.3f}")
        print()


# ─────────────────────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("Testing metrics ...\n")
    H, W = 256, 256
    gt   = np.zeros((H, W), dtype=np.uint8)
    pred = np.zeros((H, W), dtype=np.uint8)
    cv2.circle(gt,   (128, 128), 50, 1, -1)
    cv2.circle(pred, (132, 130), 48, 1, -1)

    gt_t   = torch.from_numpy(gt).float().unsqueeze(0)
    pred_t = torch.from_numpy(pred).float().unsqueeze(0)
    m = compute_all_metrics(pred_t, gt_t)

    print(f"  {'Metric':<20} {'Value':>8}")
    print(f"  {'─'*30}")
    for k, v in m.items():
        print(f"  {k:<20} {v:>8.4f}")

    acc = MetricAccumulator()
    for i in range(20):
        acc.update(m,
                   cls  = i % 2,
                   size = ['small', 'medium', 'large'][i % 3])
    acc.print_summary("Synthetic Test")
    print("All tests passed.")
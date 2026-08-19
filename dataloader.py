"""
============================================================
  Unified DataLoader — Breast Cancer Segmentation
  Datasets: BUSI + BUS_BRA + BUS_UC
============================================================
Usage (standalone test):
    python dataloader.py --root "H:/BC datasets/US"
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import os, random, argparse
from pathlib import Path
from typing  import Literal, Optional

import numpy as np
from PIL import Image
import cv2

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import albumentations as A
from albumentations.pytorch import ToTensorV2

# ─────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────

IMG_SIZE   = 256          # resize target
SMALL_THR  = 5_175        # px²  — data-driven thresholds
LARGE_THR  = 14_503       # px²

CLASS2IDX  = {'benign': 0, 'malignant': 1}
SIZE2IDX   = {'small': 0, 'medium': 1, 'large': 2}

MEAN = [0.485, 0.456, 0.406]   # ImageNet (for pretrained encoders)
STD  = [0.229, 0.224, 0.225]

# ─────────────────────────────────────────────────────────
# STRUCTURE-AWARE FILE COLLECTORS
# ─────────────────────────────────────────────────────────

def collect_BUSI(root: Path) -> list[dict]:
    """
    Structure:
        benign/    benign (1).png   + benign (1)_mask.png
        malignant/ malignant (1).png + malignant (1)_mask.png
        normal/    (skipped — no tumor)
    """
    records = []
    for cls_dir in sorted(root.iterdir()):
        if not cls_dir.is_dir(): continue
        cls = cls_dir.name.lower()
        if cls not in CLASS2IDX:    continue        # skip normal
        pngs = list(cls_dir.glob('*.png'))
        images = [f for f in pngs if '_mask' not in f.name]
        for img in images:
            # primary mask
            mask = cls_dir / (img.stem + '_mask.png')
            if not mask.exists():
                # sometimes: benign (1)_mask_1.png
                cands = list(cls_dir.glob(img.stem + '_mask*.png'))
                mask  = cands[0] if cands else None
            if mask is None or not mask.exists():
                continue
            records.append(dict(
                img=img, mask=mask, cls=cls, dataset='BUSI'
            ))
    return records


def collect_BUS_BRA(root: Path) -> list[dict]:
    """
    Structure:
        benign/    Images/bus_XXXX-l.png   Masks/mask_XXXX-l.png
        malignant/ Images/bus_XXXX-l.png   Masks/mask_XXXX-l.png
    """
    records = []
    for cls_dir in sorted(root.iterdir()):
        if not cls_dir.is_dir(): continue
        cls = cls_dir.name.lower()
        if cls not in CLASS2IDX: continue
        img_dir  = cls_dir / 'Images'
        mask_dir = cls_dir / 'Masks'
        if not img_dir.exists():
            img_dir  = cls_dir / 'images'
            mask_dir = cls_dir / 'masks'
        if not img_dir.exists():
            print(f"  [!] BUS_BRA: missing Images in {cls_dir}")
            continue
        for img in sorted(img_dir.glob('*.png')):
            mask_name = img.name.replace('bus_', 'mask_')
            mask      = mask_dir / mask_name
            if not mask.exists():
                mask = mask_dir / img.name   # fallback: same name
            if not mask.exists():
                continue
            records.append(dict(
                img=img, mask=mask, cls=cls, dataset='BUS_BRA'
            ))
    return records


def collect_BUS_UC(root: Path) -> list[dict]:
    """
    Structure:
        Benign/    images/01.png   masks/01.png
        Malignant/ images/001.png  masks/001.png
    """
    records = []
    for cls_dir in sorted(root.iterdir()):
        if not cls_dir.is_dir(): continue
        cls = cls_dir.name.lower()
        if cls not in CLASS2IDX: continue
        img_dir = mask_dir = None
        for sub in cls_dir.iterdir():
            nl = sub.name.lower()
            if 'image' in nl: img_dir  = sub
            if 'mask'  in nl: mask_dir = sub
        if img_dir is None:
            print(f"  [!] BUS_UC: missing images/ in {cls_dir}")
            continue
        for img in sorted(img_dir.glob('*.png')):
            mask = (mask_dir / img.name) if mask_dir else None
            if mask is None or not mask.exists():
                continue
            records.append(dict(
                img=img, mask=mask, cls=cls, dataset='BUS_UC'
            ))
    return records


COLLECTORS = {
    '01': collect_BUSI,
    '04': collect_BUS_BRA,
    '05': collect_BUS_UC,
}


def collect_all(root: Path) -> list[dict]:
    """Scan root, run the right collector for each dataset folder."""
    all_records = []
    for ds_dir in sorted(root.iterdir()):
        if not ds_dir.is_dir(): continue
        prefix = ds_dir.name[:2]
        if prefix not in COLLECTORS:
            continue
        fn  = COLLECTORS[prefix]
        rec = fn(ds_dir)
        print(f"  {ds_dir.name:<35}  {len(rec):>5} paired samples")
        all_records.extend(rec)
    return all_records


# ─────────────────────────────────────────────────────────
# MASK UTILITIES
# ─────────────────────────────────────────────────────────

def mask_area_px(mask_path: Path) -> int:
    try:
        m = np.array(Image.open(mask_path).convert('L'))
        return int((m > 127).sum())
    except Exception:
        return 0


def get_size_cat(area: int) -> str:
    if   area < SMALL_THR: return 'small'
    elif area < LARGE_THR: return 'medium'
    else:                   return 'large'


def make_boundary_mask(binary_mask: np.ndarray, width: int = 5) -> np.ndarray:
    """
    Given a binary HxW mask (0/1), return a boundary mask of the same size.
    Boundary = dilated XOR eroded (ring around tumor edge).
    Used for Boundary-Sensitive Loss.
    """
    kernel   = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width*2+1, width*2+1))
    dilated  = cv2.dilate(binary_mask, kernel, iterations=1)
    eroded   = cv2.erode (binary_mask, kernel, iterations=1)
    boundary = (dilated - eroded).clip(0, 1).astype(np.float32)
    return boundary

# ─────────────────────────────────────────────────────────
# AUGMENTATION PIPELINES
# ─────────────────────────────────────────────────────────

def get_transforms(split: Literal['train', 'val', 'test'],
                   img_size: int = IMG_SIZE,
                   use_clahe: bool = True) -> A.Compose:
    """
    Returns an albumentations Compose that transforms both image and mask.
    CLAHE is applied to ultrasound images to enhance boundary contrast.
    """
    shared_kwargs = dict(additional_targets={'mask': 'mask'}, is_check_shapes=False)

    if split == 'train':
        return A.Compose([
            A.Resize(img_size, img_size),
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=15, p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2,
                                       contrast_limit=0.2, p=0.4),
            A.GaussNoise(p=0.3),
            A.ElasticTransform(alpha=30, sigma=5, p=0.3),
            A.CLAHE(clip_limit=2.0, p=0.5 if use_clahe else 0.0),
            A.Normalize(mean=MEAN, std=STD),
            ToTensorV2(),
        ], **shared_kwargs)

    else:   # val / test
        return A.Compose([
            A.Resize(img_size, img_size),
            A.CLAHE(clip_limit=2.0, p=1.0 if use_clahe else 0.0),
            A.Normalize(mean=MEAN, std=STD),
            ToTensorV2(),
        ], **shared_kwargs)

# ─────────────────────────────────────────────────────────
# DATASET CLASS
# ─────────────────────────────────────────────────────────

class BreastUSDataset(Dataset):
    """
    Unified dataset for breast ultrasound segmentation.

    Returns per sample:
        image          : FloatTensor [3, H, W]  — normalised
        mask           : FloatTensor [1, H, W]  — binary {0,1}
        boundary_mask  : FloatTensor [1, H, W]  — boundary ring
        cls_label      : int   — 0=benign, 1=malignant
        size_cat       : int   — 0=small, 1=medium, 2=large
        meta           : dict  — img path, dataset name, area
    """

    def __init__(
        self,
        records   : list[dict],
        transform : A.Compose,
        boundary_width: int = 5,
    ):
        self.records        = records
        self.transform      = transform
        self.boundary_width = boundary_width

        # Pre-compute areas & size categories (fast — just reads header)
        for r in self.records:
            if 'area' not in r:
                r['area'] = mask_area_px(r['mask'])
            r['size_cat'] = get_size_cat(r['area'])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]

        # ── Load image (RGB) ──────────────────────────────
        image = np.array(Image.open(r['img']).convert('RGB'))

        # ── Load mask (binary uint8) ──────────────────────
        raw_mask = np.array(Image.open(r['mask']).convert('L'))
        mask     = (raw_mask > 127).astype(np.uint8)

        # ── Augment (image + mask together) ──────────────
        aug = self.transform(image=image, mask=mask)
        image_t = aug['image']                            # [3,H,W] float
        mask_np  = aug['mask'].numpy().astype(np.float32) # [H,W]

        # ── Boundary mask (after resize/aug, before tensor) ─
        mask_u8  = (mask_np * 255).astype(np.uint8)
        bnd_np   = make_boundary_mask((mask_u8 > 127).astype(np.uint8),
                                      width=self.boundary_width)

        mask_t  = torch.from_numpy(mask_np).unsqueeze(0)   # [1,H,W]
        bnd_t   = torch.from_numpy(bnd_np).unsqueeze(0)    # [1,H,W]

        return {
            'image':         image_t,
            'mask':          mask_t,
            'boundary_mask': bnd_t,
            'cls_label':     CLASS2IDX[r['cls']],
            'size_cat':      SIZE2IDX[r['size_cat']],
            'meta': {
                'img_path': str(r['img']),
                'dataset':  r['dataset'],
                'area':     r['area'],
                'size_cat': r['size_cat'],
                'cls':      r['cls'],
            }
        }

# ─────────────────────────────────────────────────────────
# STRATIFIED SPLIT
# ─────────────────────────────────────────────────────────

def stratified_split(
    records: list[dict],
    train_ratio: float = 0.70,
    val_ratio:   float = 0.10,
    seed:        int   = 42,
) -> tuple[list, list, list]:
    """
    Stratified split by (dataset × class × size_cat).
    Ensures every stratum is represented in all splits.
    """
    rng = random.Random(seed)

    # Pre-compute areas for stratification
    for r in records:
        if 'area' not in r:
            r['area'] = mask_area_px(r['mask'])
        r['size_cat'] = get_size_cat(r['area'])

    # Group by stratum key
    strata: dict[tuple, list] = {}
    for r in records:
        key = (r['dataset'], r['cls'], r['size_cat'])
        strata.setdefault(key, []).append(r)

    train, val, test = [], [], []
    for key, items in strata.items():
        rng.shuffle(items)
        n     = len(items)
        n_tr  = max(1, int(n * train_ratio))
        n_val = max(1, int(n * val_ratio))
        train.extend(items[:n_tr])
        val.extend  (items[n_tr : n_tr + n_val])
        test.extend (items[n_tr + n_val :])

    rng.shuffle(train)
    return train, val, test


# ─────────────────────────────────────────────────────────
# CLASS-BALANCED SAMPLER
# ─────────────────────────────────────────────────────────

def make_balanced_sampler(records: list[dict]) -> WeightedRandomSampler:
    """Over-sample malignant to counter benign/malignant imbalance."""
    cls_counts = [0, 0]
    for r in records:
        cls_counts[CLASS2IDX[r['cls']]] += 1

    weights_per_class = [1.0 / max(c, 1) for c in cls_counts]
    sample_weights    = [weights_per_class[CLASS2IDX[r['cls']]] for r in records]

    return WeightedRandomSampler(
        weights     = sample_weights,
        num_samples = len(records),
        replacement = True
    )

# ─────────────────────────────────────────────────────────
# FACTORY — build train/val/test loaders in one call
# ─────────────────────────────────────────────────────────

def build_loaders(
    root:           str | Path,
    batch_size:     int   = 8,
    num_workers:    int   = 4,
    img_size:       int   = IMG_SIZE,
    use_clahe:      bool  = True,
    train_ratio:    float = 0.70,
    val_ratio:      float = 0.10,
    seed:           int   = 42,
    balance:        bool  = True,
    boundary_width: int   = 5,
) -> tuple[DataLoader, DataLoader, DataLoader, dict]:
    """
    Returns (train_loader, val_loader, test_loader, split_info).

    split_info keys:
        n_train, n_val, n_test,
        class_dist_train, size_dist_train
    """
    root = Path(root)
    print(f"\n{'='*55}")
    print(f"  Building DataLoaders")
    print(f"  Root : {root}")
    print(f"{'='*55}")

    all_records = collect_all(root)
    print(f"\n  Total paired samples : {len(all_records)}")

    train_rec, val_rec, test_rec = stratified_split(
        all_records, train_ratio=train_ratio,
        val_ratio=val_ratio, seed=seed
    )

    print(f"\n  Split summary:")
    print(f"    Train : {len(train_rec):>5}")
    print(f"    Val   : {len(val_rec):>5}")
    print(f"    Test  : {len(test_rec):>5}")

    # ── Transforms ────────────────────────────────────────
    tr_tf  = get_transforms('train', img_size, use_clahe)
    vt_tf  = get_transforms('val',   img_size, use_clahe)

    # ── Datasets ──────────────────────────────────────────
    train_ds = BreastUSDataset(train_rec, tr_tf, boundary_width)
    val_ds   = BreastUSDataset(val_rec,   vt_tf, boundary_width)
    test_ds  = BreastUSDataset(test_rec,  vt_tf, boundary_width)

    # ── Sampler ───────────────────────────────────────────
    sampler = make_balanced_sampler(train_rec) if balance else None

    # ── Loaders ───────────────────────────────────────────
    persistent = num_workers > 0

    train_loader = DataLoader(
        train_ds,
        batch_size  = batch_size,
        sampler     = sampler,
        shuffle     = (sampler is None),
        num_workers = num_workers,
        pin_memory  = True,
        drop_last   = True,
        persistent_workers = persistent,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size  = batch_size,
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = True,
        persistent_workers = persistent,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size  = batch_size,
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = True,
        persistent_workers = persistent,
    )

    # ── Split info ────────────────────────────────────────
    def dist(recs, key):
        from collections import Counter
        return dict(Counter(r[key] for r in recs))

    split_info = dict(
        n_train = len(train_rec),
        n_val   = len(val_rec),
        n_test  = len(test_rec),
        class_dist_train = dist(train_rec, 'cls'),
        size_dist_train  = dist(train_rec, 'size_cat'),
        dataset_dist     = dist(all_records, 'dataset'),
        thresholds = dict(small=SMALL_THR, medium=LARGE_THR),
    )

    _print_split_info(split_info)
    return train_loader, val_loader, test_loader, split_info


def _print_split_info(info: dict):
    print(f"\n  Class distribution (train):")
    for cls, cnt in sorted(info['class_dist_train'].items()):
        print(f"    {cls:<12} {cnt}")
    print(f"\n  Tumor size distribution (train):")
    for cat, cnt in sorted(info['size_dist_train'].items()):
        print(f"    {cat:<12} {cnt}")
    print(f"\n  Dataset contribution:")
    for ds, cnt in sorted(info['dataset_dist'].items()):
        print(f"    {ds:<12} {cnt}")

# ─────────────────────────────────────────────────────────
# VERIFICATION — visualise one batch
# ─────────────────────────────────────────────────────────

def verify_batch(loader: DataLoader, n: int = 4, out: str = 'batch_verify.png'):
    import matplotlib.pyplot as plt

    batch = next(iter(loader))
    imgs  = batch['image'][:n]           # [N,3,H,W]
    masks = batch['mask'][:n]            # [N,1,H,W]
    bnds  = batch['boundary_mask'][:n]   # [N,1,H,W]
    metas = batch['meta']

    fig, axes = plt.subplots(n, 3, figsize=(10, 3.5*n))
    if n == 1: axes = axes[None]

    for i in range(n):
        # Denormalise image
        img_np = imgs[i].permute(1,2,0).numpy()
        img_np = img_np * np.array(STD) + np.array(MEAN)
        img_np = np.clip(img_np, 0, 1)

        mask_np = masks[i, 0].numpy()
        bnd_np  = bnds[i, 0].numpy()

        ds  = metas['dataset'][i]
        cls = metas['cls'][i]
        sc  = metas['size_cat'][i]
        a   = metas['area'][i]
        if isinstance(a, torch.Tensor): a = a.item()

        axes[i,0].imshow(img_np); axes[i,0].axis('off')
        axes[i,0].set_title(f'{ds} | {cls} | {sc}\narea={int(a):,} px²', fontsize=8)

        axes[i,1].imshow(mask_np, cmap='gray'); axes[i,1].axis('off')
        axes[i,1].set_title('Binary Mask', fontsize=8)

        axes[i,2].imshow(bnd_np, cmap='hot'); axes[i,2].axis('off')
        axes[i,2].set_title('Boundary Mask', fontsize=8)

    fig.suptitle('Batch Verification', fontsize=12, fontweight='bold')
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f"\n[✓] Batch verification saved → {out}")


def print_batch_shapes(loader: DataLoader):
    batch = next(iter(loader))
    print(f"\n  Batch contents:")
    print(f"    image          : {tuple(batch['image'].shape)}  dtype={batch['image'].dtype}")
    print(f"    mask           : {tuple(batch['mask'].shape)}  dtype={batch['mask'].dtype}")
    print(f"    boundary_mask  : {tuple(batch['boundary_mask'].shape)}")
    print(f"    cls_label      : {tuple(batch['cls_label'].shape)}  → {batch['cls_label'].tolist()}")
    print(f"    size_cat       : {tuple(batch['size_cat'].shape)}  → {batch['size_cat'].tolist()}")
    print(f"    meta[dataset]  : {batch['meta']['dataset']}")
    print(f"    meta[cls]      : {batch['meta']['cls']}")

# ─────────────────────────────────────────────────────────
# MAIN — standalone test
# ─────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',    default=r'H:/BC datasets/US')
    parser.add_argument('--batch',   type=int, default=8)
    parser.add_argument('--workers', type=int, default=0,   # 0 = safe on Windows
                        help='Set 0 on Windows to avoid multiprocessing issues')
    parser.add_argument('--verify',  action='store_true', default=True)
    args = parser.parse_args()

    train_loader, val_loader, test_loader, info = build_loaders(
        root        = args.root,
        batch_size  = args.batch,
        num_workers = args.workers,
        use_clahe   = True,
        balance     = True,
    )

    print(f"\n  Loader sizes:")
    print(f"    Train batches : {len(train_loader)}")
    print(f"    Val batches   : {len(val_loader)}")
    print(f"    Test batches  : {len(test_loader)}")

    print_batch_shapes(train_loader)

    if args.verify:
        verify_batch(train_loader, n=4, out='batch_verify.png')

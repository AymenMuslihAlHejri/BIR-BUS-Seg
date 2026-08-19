"""
============================================================
  external_validation.py
  Evaluates all three trained models on external datasets
============================================================
Usage:
    python external_validation.py
============================================================
"""

import os, sys
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
sys.path.insert(0, '.')

import json
import numpy as np
import cv2
from pathlib import Path
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import albumentations as A
from albumentations.pytorch import ToTensorV2

from core.metrics import compute_all_metrics, MetricAccumulator

# ─────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────

DATA_ROOT   = Path(r'H:/BC datasets/US')
RESULTS_DIR = Path('experiments/results')
OUT_DIR     = Path('experiments/results/external_validation')
OUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE  = 256
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]
CLASS2IDX = {'benign': 0, 'malignant': 1}
SIZE_MAP  = {0: 'small', 1: 'medium', 2: 'large'}
SMALL_THR = 5_175
LARGE_THR = 14_503

# ─────────────────────────────────────────────────────────
# EXTERNAL COLLECTORS
# ─────────────────────────────────────────────────────────

def collect_BrEaST(root: Path) -> list:
    """
    Structure:
        Benign/    case001.png + case001_tumor.png
        Malignant/ case005.png + case005_tumor.png
    """
    records = []
    for cls_dir in sorted(root.iterdir()):
        if not cls_dir.is_dir(): continue
        cls = cls_dir.name.lower()
        if cls not in CLASS2IDX: continue
        for img in cls_dir.glob('*.png'):
            if '_tumor' in img.name or '_mask' in img.name:
                continue
            # find mask
            mask = None
            for suffix in ['_tumor', '_mask', '_lesion']:
                cand = cls_dir / (img.stem + suffix + img.suffix)
                if cand.exists():
                    mask = cand; break
            if mask is None: continue
            records.append(dict(img=img, mask=mask, cls=cls,
                                dataset='BrEaST'))
    return records


def collect_Iran(root: Path) -> list:
    """
    Structure:
        Benign/    1 Benign Image.BMP + 1 Benign Lesion.BMP
        Malignant/ 1 Malignant Image.BMP + 1 Malignant Lesion.BMP
    """
    records = []
    for cls_dir in sorted(root.iterdir()):
        if not cls_dir.is_dir(): continue
        cls = cls_dir.name.lower()
        if cls not in CLASS2IDX: continue
        images = [f for f in cls_dir.glob('*')
                  if f.suffix.upper() in ('.BMP', '.PNG', '.JPG')
                  and 'lesion' not in f.name.lower()
                  and 'mask'   not in f.name.lower()]
        for img in images:
            parts = img.stem.split()
            mask_stem = ' '.join(parts[:-1] + ['Lesion'])
            candidates = list(cls_dir.glob(mask_stem + '.*'))
            if not candidates: continue
            mask = candidates[0]
            records.append(dict(img=img, mask=mask, cls=cls,
                                dataset='Iran'))
    return records


def collect_UCLM(root: Path) -> list:
    """
    Structure:
        images/ ALWI_000.png
        masks/  ALWI_000.png  (green=benign, red=malignant)
    Only use non-empty masks (264 samples).
    """
    records = []
    img_dir  = root / 'images'
    mask_dir = root / 'masks'
    if not img_dir.exists():
        img_dir  = root / 'Images'
        mask_dir = root / 'Masks'

    for img in sorted(img_dir.glob('*.png')):
        mask_path = mask_dir / img.name
        if not mask_path.exists(): continue
        # detect class from colour
        try:
            m = np.array(Image.open(mask_path).convert('RGB'))
            R, G, B = m[:,:,0].astype(int), m[:,:,1].astype(int), m[:,:,2].astype(int)
            n_green = int(((G>200)&(R<50)&(B<50)).sum())
            n_red   = int(((R>200)&(G<50)&(B<50)).sum())
            if n_green == 0 and n_red == 0:
                continue  # normal/empty — skip
            cls = 'benign' if n_green >= n_red else 'malignant'
        except Exception:
            continue
        records.append(dict(img=img, mask=mask_path,
                            cls=cls, dataset='BUS-UCLM'))
    return records


# ─────────────────────────────────────────────────────────
# DATASET CLASS
# ─────────────────────────────────────────────────────────

def get_val_transform():
    return A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.CLAHE(clip_limit=2.0, p=1.0),
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2(),
    ], additional_targets={'mask': 'mask'},
       is_check_shapes=False)


def mask_area(path: Path) -> int:
    try:
        m = np.array(Image.open(path).convert('L'))
        return int((m > 127).sum())
    except Exception:
        return 0


def size_cat(area: int) -> str:
    if area < SMALL_THR:  return 'small'
    if area < LARGE_THR:  return 'medium'
    return 'large'


def load_mask_binary(path: Path, dataset: str) -> np.ndarray:
    """Load mask as binary uint8, handling UCLM colour masks."""
    if dataset == 'BUS-UCLM':
        m = np.array(Image.open(path).convert('RGB'))
        R, G, B = m[:,:,0].astype(int), m[:,:,1].astype(int), m[:,:,2].astype(int)
        green = ((G>200)&(R<50)&(B<50)).astype(np.uint8)
        red   = ((R>200)&(G<50)&(B<50)).astype(np.uint8)
        return (green | red)
    else:
        m = np.array(Image.open(path).convert('L'))
        return (m > 10).astype(np.uint8)


class ExternalDataset(Dataset):
    def __init__(self, records: list, transform):
        self.records   = records
        self.transform = transform
        for r in self.records:
            if 'area' not in r:
                r['area'] = mask_area(r['mask'])
            r['size_cat'] = size_cat(r['area'])

    def __len__(self): return len(self.records)

    def __getitem__(self, idx):
        r   = self.records[idx]
        img = np.array(Image.open(r['img']).convert('RGB'))
        msk = load_mask_binary(r['mask'], r['dataset'])

        aug    = self.transform(image=img, mask=msk)
        img_t  = aug['image']
        msk_np = aug['mask'].numpy().astype(np.float32)

        return {
            'image': img_t,
            'mask':  torch.from_numpy(msk_np).unsqueeze(0),
            'cls_label':  CLASS2IDX.get(r['cls'], 0),
            'size_cat':   r['size_cat'],
            'dataset':    r['dataset'],
        }


# ─────────────────────────────────────────────────────────
# MODEL LOADER
# ─────────────────────────────────────────────────────────

def load_unet(ckpt_path: Path, device):
    from models.unet import get_unet
    model = get_unet(pretrained=False).to(device)
    ckpt  = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    print(f"  U-Net loaded (epoch {ckpt.get('epoch','?')})")
    return model


def load_vm_unet(ckpt_path: Path, device):
    # VM-UNet was trained with official Mamba on Kaggle
    # We load its weights but need the architecture
    # Use our local vm_unet with compatible config
    from models.vm_unet import get_vm_unet
    model = get_vm_unet('vm_unet').to(device)
    ckpt  = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    print(f"  VM-UNet loaded (epoch {ckpt.get('epoch','?')})")
    return model


def load_vision_mamba(ckpt_path: Path, device):
    from models.vision_mamba import get_vision_mamba
    model = get_vision_mamba('vim_tiny').to(device)
    ckpt  = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    print(f"  Vision Mamba loaded (epoch {ckpt.get('epoch','?')})")
    return model


# ─────────────────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────────────────

SIZE_MAP_INT = {0: 'small', 1: 'medium', 2: 'large'}

@torch.no_grad()
def evaluate_external(model, loader, device, ds_name: str) -> dict:
    acc = MetricAccumulator()

    for batch in loader:
        image    = batch['image'].to(device, non_blocking=True)
        mask     = batch['mask'].to(device, non_blocking=True)
        cls_lbl  = batch['cls_label']
        size_lbl = batch['size_cat']

        logit, _ = model(image)

        for b in range(image.size(0)):
            m = compute_all_metrics(logit[b], mask[b])
            if 'bir' in m:
                m['bir'] = min(m['bir'], 10.0)

            cls_val = int(cls_lbl[b].item()
                          if isinstance(cls_lbl[b], torch.Tensor)
                          else cls_lbl[b])

            size_val = size_lbl[b] if isinstance(
                size_lbl, (list, tuple)) else str(size_lbl)

            acc.update(m, cls=cls_val, size=size_val)

    s  = acc.summary()
    ov = s['overall']

    print(f"\n  {ds_name}  (n={s['n_samples']})")
    print(f"  {'─'*52}")
    print(f"  Dice={ov['dice']:.4f}  IoU={ov['iou']:.4f}  "
          f"HD95={ov['hd95']:.2f}")
    print(f"  BIoU={ov['biou']:.4f}  IIoU={ov['iiou']:.4f}  "
          f"BIR={ov['bir']:.4f}")
    for cls in ['benign','malignant']:
        c = s.get(cls,{})
        print(f"  {cls:<12} Dice={c.get('dice',0):.3f}  "
              f"BIoU={c.get('biou',0):.3f}  "
              f"BIR={c.get('bir',0):.3f}")
    for sz in ['small','medium','large']:
        c = s.get(sz,{})
        print(f"  {sz:<12} Dice={c.get('dice',0):.3f}  "
              f"BIoU={c.get('biou',0):.3f}  "
              f"BIR={c.get('bir',0):.3f}")
    return s


# ─────────────────────────────────────────────────────────
# FIND CHECKPOINTS
# ─────────────────────────────────────────────────────────

def find_best_ckpt(pattern: str) -> Path | None:
    matches = sorted(RESULTS_DIR.glob(f"{pattern}*/best.pth"))
    return matches[-1] if matches else None


# ─────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────

def main():
    device = torch.device('cuda' if torch.cuda.is_available()
                          else 'cpu')
    print(f"\nDevice : {device}")

    # ── Collect external records ──────────────────────────
    print(f"\nCollecting external datasets ...")
    breast_rec = collect_BrEaST(DATA_ROOT / '03 BrEaST')
    iran_rec   = collect_Iran  (DATA_ROOT / '02 Ultrasound dataset Iran')
    uclm_rec   = collect_UCLM  (DATA_ROOT / '06 BUS-UCLM')

    print(f"  BrEaST   : {len(breast_rec)} samples")
    print(f"  Iran     : {len(iran_rec)} samples")
    print(f"  BUS-UCLM : {len(uclm_rec)} samples")

    tf = get_val_transform()

    datasets = {
        'BrEaST':   DataLoader(ExternalDataset(breast_rec, tf),
                               batch_size=8, shuffle=False,
                               num_workers=0, pin_memory=True),
        'Iran':     DataLoader(ExternalDataset(iran_rec,   tf),
                               batch_size=8, shuffle=False,
                               num_workers=0, pin_memory=True),
        'BUS-UCLM': DataLoader(ExternalDataset(uclm_rec,  tf),
                               batch_size=8, shuffle=False,
                               num_workers=0, pin_memory=True),
    }

    # ── Model configs ─────────────────────────────────────
    model_cfgs = [
        ('U-Net',        'unet_default',        load_unet),
        ('Vision-Mamba', 'vision_mamba_vim_tiny', load_vision_mamba),
    ]

    # VM-UNet checkpoint (downloaded from Kaggle)
    vm_ckpt_candidates = [
        Path('experiments/results/vm_unet_official/best.pth'),
        Path('vm_unet_best.pth'),
        find_best_ckpt('vm_unet'),
    ]
    vm_ckpt = next((p for p in vm_ckpt_candidates
                    if p and p.exists()), None)
    if vm_ckpt:
        model_cfgs.append(('VM-UNet', None, load_vm_unet))

    # ── Run evaluation ────────────────────────────────────
    all_results = {}

    for model_label, pattern, loader_fn in model_cfgs:
        print(f"\n{'='*58}")
        print(f"  Model: {model_label}")
        print(f"{'='*58}")

        # Find checkpoint
        if model_label == 'VM-UNet':
            ckpt = vm_ckpt
        else:
            if model_label == 'Vision-Mamba':
                ckpt = Path('experiments/results/vm_unet_official/vim_best.pth')
            
            else:
                ckpt = find_best_ckpt(pattern)
            if ckpt is None:
                print(f"  [!] No checkpoint found for {pattern}")
                continue

        print(f"  Checkpoint: {ckpt}")

        try:
            model = loader_fn(ckpt, device)
        except Exception as e:
            print(f"  [!] Failed to load {model_label}: {e}")
            continue

        all_results[model_label] = {}

        for ds_name, dl in datasets.items():
            print(f"\n  --- {ds_name} ---")
            try:
                r = evaluate_external(model, dl, device, ds_name)
                all_results[model_label][ds_name] = r
            except Exception as e:
                print(f"  [!] Error on {ds_name}: {e}")

        del model
        torch.cuda.empty_cache()

    # ── Print summary table ───────────────────────────────
    print(f"\n{'='*72}")
    print(f"  EXTERNAL VALIDATION SUMMARY")
    print(f"{'='*72}")
    print(f"  {'Model':<16} {'Dataset':<12} {'Dice':>7} "
          f"{'IoU':>7} {'HD95':>7} {'BIoU':>7} "
          f"{'IIoU':>7} {'BIR':>7}")
    print(f"  {'-'*72}")

    for model_name, ds_results in all_results.items():
        for ds_name, r in ds_results.items():
            ov = r['overall']
            print(f"  {model_name:<16} {ds_name:<12} "
                  f"{ov['dice']:>7.4f} "
                  f"{ov['iou']:>7.4f} "
                  f"{ov['hd95']:>7.2f} "
                  f"{ov['biou']:>7.4f} "
                  f"{ov['iiou']:>7.4f} "
                  f"{ov['bir']:>7.4f}")

    # ── Save JSON ─────────────────────────────────────────
    save = {}
    for mn, ds_r in all_results.items():
        save[mn] = {}
        for dn, r in ds_r.items():
            save[mn][dn] = {
                k: {m: round(v, 4) for m, v in vd.items()}
                if isinstance(vd, dict) else round(vd, 4)
                for k, vd in r.items()
                if k != 'n_samples'
            }
            save[mn][dn]['n_samples'] = r['n_samples']

    out_path = OUT_DIR / 'external_validation_results.json'
    with open(out_path, 'w') as f:
        json.dump(save, f, indent=2)
    print(f"\n[✓] Results saved → {out_path}")


if __name__ == '__main__':
    main()

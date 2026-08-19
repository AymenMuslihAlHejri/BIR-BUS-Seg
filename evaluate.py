"""
============================================================
  evaluate.py — Paper Results Generator
============================================================
Usage:
    python evaluate.py --model unet --ckpt experiments/results/unet_*/best.pth
    python evaluate.py --all --results_dir experiments/results
============================================================
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys
import json
import argparse
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, '.')
try:
    from core.loss    import get_loss
    from core.metrics import compute_all_metrics, MetricAccumulator
    from models.unet         import get_unet
    from models.vm_unet      import get_vm_unet
    from models.vision_mamba import get_vision_mamba
except ImportError:
    from loss    import get_loss
    from metrics import compute_all_metrics, MetricAccumulator
    from unet         import get_unet
    from vm_unet      import get_vm_unet
    from vision_mamba import get_vision_mamba

from dataloader import build_loaders

SIZE_MAP = {0: 'small', 1: 'medium', 2: 'large'}

def load_model(model_name, variant, ckpt_path, device):
    if model_name == 'unet':
        model = get_unet(pretrained=False)
    elif model_name == 'vm_unet':
        v = variant if variant != 'default' else 'vm_unet'
        model = get_vm_unet(v)
    elif model_name == 'vision_mamba':
        v = variant if variant != 'default' else 'vim_small'
        model = get_vision_mamba(v)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt['state_dict'])
    model = model.to(device).eval()
    print(f"  Loaded {model_name} ({variant}) from epoch {ckpt.get('epoch','?')}")
    return model


@torch.no_grad()
def evaluate_model(model, loader, device, boundary_width=5):
    acc = MetricAccumulator()
    for batch in loader:
        image    = batch['image'].to(device, non_blocking=True)
        mask     = batch['mask'].to(device, non_blocking=True)
        cls_lbl  = batch['cls_label']
        size_lbl = batch['meta']['size_cat']
        logit, _ = model(image)
        for b in range(image.size(0)):
            m = compute_all_metrics(logit[b], mask[b],
                                    boundary_width=boundary_width)
            if 'bir' in m:
                m['bir'] = min(m['bir'], 10.0)
            # cls: Tensor -> int
            cls_val = cls_lbl[b]
            if isinstance(cls_val, torch.Tensor):
                cls_val = cls_val.item()
            cls_val = int(cls_val)
            # size: list of strings
            if isinstance(size_lbl, (list, tuple)):
                size_val = size_lbl[b]
            elif isinstance(size_lbl, torch.Tensor):
                size_val = SIZE_MAP.get(size_lbl[b].item(), 'medium')
            else:
                size_val = str(size_lbl)
            acc.update(m, cls=cls_val, size=size_val)
    return acc.summary()


def print_main_table(results):
    print(f"\n{'='*72}")
    print(f"  TABLE 1 — Main Quantitative Results")
    print(f"{'='*72}")
    print(f"  {'Model':<18} {'Dice':>7} {'IoU':>7} {'HD95':>7} "
          f"{'BIoU':>7} {'IIoU':>7} {'BIR':>7}")
    print(f"  {'-'*72}")
    for name, r in results.items():
        ov = r['overall']
        print(f"  {name:<18} "
              f"{ov['dice']:>7.4f} {ov['iou']:>7.4f} "
              f"{ov['hd95']:>7.2f} {ov['biou']:>7.4f} "
              f"{ov['iiou']:>7.4f} {ov['bir']:>7.4f}")


def print_class_table(results):
    print(f"\n{'='*72}\n  TABLE — Results by Class\n{'='*72}")
    for cls in ['benign', 'malignant']:
        print(f"\n  {cls.upper()}")
        print(f"  {'Model':<18} {'Dice':>7} {'BIoU':>7} {'IIoU':>7} {'BIR':>7}")
        print(f"  {'-'*55}")
        for name, r in results.items():
            c = r.get(cls, {})
            print(f"  {name:<18} "
                  f"{c.get('dice',0):>7.4f} {c.get('biou',0):>7.4f} "
                  f"{c.get('iiou',0):>7.4f} {c.get('bir',0):>7.4f}")


def print_size_table(results):
    print(f"\n{'='*72}\n  TABLE — Results by Tumor Size\n{'='*72}")
    for sz in ['small', 'medium', 'large']:
        print(f"\n  {sz.upper()} TUMORS")
        print(f"  {'Model':<18} {'Dice':>7} {'BIoU':>7} {'IIoU':>7} {'BIR':>7} {'HD95':>7}")
        print(f"  {'-'*60}")
        for name, r in results.items():
            c = r.get(sz, {})
            print(f"  {name:<18} "
                  f"{c.get('dice',0):>7.4f} {c.get('biou',0):>7.4f} "
                  f"{c.get('iiou',0):>7.4f} {c.get('bir',0):>7.4f} "
                  f"{c.get('hd95',0):>7.2f}")


def print_bir_hypothesis(results):
    print(f"\n{'='*72}\n  BOUNDARY-INTERIOR RATIO ANALYSIS\n{'='*72}")
    bir_vals = {n: r['overall'].get('bir',0) for n,r in results.items()}
    for name, bir in sorted(bir_vals.items(), key=lambda x: x[1]):
        if   bir < 0.7: interp = "context-dominant"
        elif bir < 0.9: interp = "balanced"
        else:           interp = "boundary-aware"
        print(f"  {name:<18} {bir:>8.4f}  <- {interp}")


def plot_training_curves(log_dirs, out):
    COLORS = {'U-Net':'#1565C0','VM-UNet':'#2E7D32','Vision Mamba':'#C62828'}
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('Training Curves', fontsize=13, fontweight='bold')
    for ax, (key, ylabel) in zip(axes, [('dice','Dice'),('biou','BIoU'),('bir','BIR')]):
        for mn, lp in log_dirs.items():
            if not Path(lp).exists(): continue
            with open(lp) as f: log = json.load(f)
            epochs = [r['epoch'] for r in log]
            vals   = [min(r['val'].get(key,0),10.0) for r in log]
            ax.plot(epochs, vals, label=mn,
                    color=COLORS.get(mn,'#555'), linewidth=2)
        ax.set_ylabel(ylabel); ax.set_xlabel('Epoch')
        ax.legend(fontsize=9); ax.grid(alpha=0.3)
        ax.spines[['top','right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(str(out), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"[+] Training curves -> {out}")


def plot_bir_comparison(results, out):
    models = list(results.keys())
    sizes  = ['small','medium','large','overall']
    colors = ['#66BB6A','#FFA726','#EF5350','#1565C0']
    x = np.arange(len(models)); width = 0.2
    fig, ax = plt.subplots(figsize=(10,5))
    for i,(sz,col) in enumerate(zip(sizes,colors)):
        vals = [min(results[n].get(sz,results[n]['overall']).get('bir',0),5.0)
                for n in models]
        ax.bar(x+i*width, vals, width, label=sz.capitalize(),
               color=col, alpha=0.85, edgecolor='white')
    ax.axhline(1.0, color='black', ls='--', lw=1.5, label='BIR=1.0')
    ax.set_xticks(x+width*1.5); ax.set_xticklabels(models, fontsize=10)
    ax.set_ylabel('BIR'); ax.legend(fontsize=9)
    ax.spines[['top','right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(str(out), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"[+] BIR comparison -> {out}")


def plot_metrics_radar(results, out):
    keys   = ['dice','iou','biou','iiou','b_recall']
    labels = ['Dice','IoU','BIoU','IIoU','B-Recall']
    N = len(keys)
    angles = [n/float(N)*2*np.pi for n in range(N)] + [0]
    COLORS = ['#1565C0','#2E7D32','#C62828','#7B1FA2']
    fig, ax = plt.subplots(figsize=(7,7), subplot_kw=dict(polar=True))
    fig.suptitle('Model Comparison Radar', fontsize=12, fontweight='bold')
    for (name,r),color in zip(results.items(),COLORS):
        ov = r['overall']
        vals = [ov.get(k,0) for k in keys] + [ov.get(keys[0],0)]
        ax.plot(angles, vals, 'o-', lw=2, label=name, color=color)
        ax.fill(angles, vals, alpha=0.1, color=color)
    ax.set_xticks(angles[:-1]); ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0,1)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3,1.1), fontsize=10)
    fig.tight_layout()
    fig.savefig(str(out), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"[+] Radar chart -> {out}")


def save_paper_tables(results, out_dir):
    paper = {'table1_main':{},'table2_class':{},'table3_size':{},'bir_analysis':{}}
    for name, r in results.items():
        ov = r['overall']
        paper['table1_main'][name] = {
            k: round(ov.get(k,0),4)
            for k in ['dice','iou','hd95','biou','iiou','bir','precision','recall']}
        paper['table2_class'][name] = {
            cls:{k:round(v,4) for k,v in r.get(cls,{}).items()}
            for cls in ['benign','malignant']}
        paper['table3_size'][name] = {
            sz:{k:round(v,4) for k,v in r.get(sz,{}).items()}
            for sz in ['small','medium','large']}
        paper['bir_analysis'][name] = {
            sz:round(r.get(sz,ov).get('bir',0),4)
            for sz in ['small','medium','large','overall']}
    path = out_dir / 'paper_tables.json'
    with open(path,'w') as f: json.dump(paper,f,indent=2)
    print(f"[+] Paper tables -> {path}")
    return paper


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',
        choices=['unet','vm_unet','vision_mamba'], default=None)
    parser.add_argument('--variant',     default='default')
    parser.add_argument('--ckpt',        type=str, default=None)
    parser.add_argument('--all',         action='store_true')
    parser.add_argument('--results_dir', default='experiments/results')
    parser.add_argument('--data', default=r'H:/BC datasets/US')
    parser.add_argument('--batch',  type=int, default=8)
    parser.add_argument('--workers',type=int, default=0)
    parser.add_argument('--out', default='experiments/results/paper_figures')
    args = parser.parse_args()

    device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nDevice : {device}")

    print(f"\nBuilding test loader ...")
    _, _, test_loader, _ = build_loaders(
        root=args.data, batch_size=args.batch,
        num_workers=args.workers, seed=42)

    all_results = {}

    if args.ckpt and args.model:
        model = load_model(args.model, args.variant,
                           Path(args.ckpt), device)
        print(f"\nEvaluating {args.model} ...")
        r = evaluate_model(model, test_loader, device)
        label = f"{args.model}_{args.variant}"
        all_results[label] = r

        # Print full summary
        acc = MetricAccumulator()
        for k in acc.KEYS:
            v = r['overall'].get(k)
            if v is not None: acc._all[k].append(v)
        acc._cls['benign']    = {k:[r['benign'].get(k,0)]    for k in acc.KEYS}
        acc._cls['malignant'] = {k:[r['malignant'].get(k,0)] for k in acc.KEYS}
        for sz in ['small','medium','large']:
            acc._size[sz] = {k:[r[sz].get(k,0)] for k in acc.KEYS}
        acc._n = r['n_samples']
        acc.print_summary(f"{args.model} ({args.variant})")

    elif args.all:
        results_dir = Path(args.results_dir)
        MODEL_MAP = {
            'unet':          ('unet',        'default'),
            'vm_unet':       ('vm_unet',     'vm_unet'),
            'vision_mamba':  ('vision_mamba','vim_small'),
            'vm_unet_noskip':('vm_unet',     'vm_unet_noskip'),
            'vm_unet_novss': ('vm_unet',     'vm_unet_novss'),
        }
        DISPLAY = {
            'unet':'U-Net','vm_unet':'VM-UNet',
            'vision_mamba':'Vision Mamba',
            'vm_unet_noskip':'VM-UNet (no skip)',
            'vm_unet_novss':'VM-UNet (no VSS)',
        }
        log_dirs = {}
        for run_dir in sorted(results_dir.iterdir()):
            if not run_dir.is_dir(): continue
            best_ckpt = run_dir / 'best.pth'
            if not best_ckpt.exists(): continue
            matched = None
            for key,(mn,v) in MODEL_MAP.items():
                if key in run_dir.name.lower():
                    matched=(key,mn,v); break
            if matched is None: continue
            key,model_name,variant = matched
            display = DISPLAY.get(key,key)
            print(f"\n{'─'*55}\n  Evaluating: {display}")
            model = load_model(model_name, variant, best_ckpt, device)
            r = evaluate_model(model, test_loader, device)
            all_results[display] = r
            log_path = run_dir/'log.json'
            if log_path.exists(): log_dirs[display]=str(log_path)
            del model; torch.cuda.empty_cache()

        if all_results:
            print_main_table(all_results)
            print_class_table(all_results)
            print_size_table(all_results)
            print_bir_hypothesis(all_results)
            if log_dirs:
                plot_training_curves(log_dirs, out_dir/'training_curves.png')
            plot_bir_comparison(all_results, out_dir/'bir_comparison.png')
            if len(all_results) >= 2:
                plot_metrics_radar(all_results, out_dir/'radar_chart.png')
            save_paper_tables(all_results, out_dir)
    else:
        print("  Use --ckpt + --model for single, or --all for all models")


if __name__ == '__main__':
    main()
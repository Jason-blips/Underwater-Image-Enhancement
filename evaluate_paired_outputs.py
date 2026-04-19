"""
Compare predicted images to reference (same filenames). Reports mean PSNR / SSIM.
Use after infer_tra.py: both dirs resized to --size for fair comparison (default 128, same as infer_tra).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from tqdm import tqdm

from utils.metrics import psnr_batch, ssim_batch

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--pred_dir", type=str, required=True, help="Folder from infer_tra / infer.py")
    p.add_argument("--ref_dir", type=str, required=True, help="Usually data/images/reference-890")
    p.add_argument("--size", type=int, default=128, help="Resize both to H=W (match infer_tra)")
    p.add_argument("--batch_size", type=int, default=8)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    pred_root = Path(args.pred_dir)
    ref_root = Path(args.ref_dir)
    if not pred_root.is_dir() or not ref_root.is_dir():
        raise FileNotFoundError(f"Need dirs: {pred_root}, {ref_root}")

    pred_files = sorted(
        p for p in pred_root.iterdir() if p.suffix.lower() in _IMAGE_EXTS and p.is_file()
    )
    pairs: list[tuple[Path, Path]] = []
    for pp in pred_files:
        rr = ref_root / pp.name
        if rr.is_file():
            pairs.append((pp, rr))

    if not pairs:
        raise FileNotFoundError(f"No matching filenames between {pred_root} and {ref_root}")

    device = torch.device("cpu")
    sum_psnr = 0.0
    sum_ssim = 0.0
    n_img = 0

    for i in tqdm(range(0, len(pairs), args.batch_size), desc="evaluate"):
        batch = pairs[i : i + args.batch_size]
        preds: list[torch.Tensor] = []
        refs: list[torch.Tensor] = []
        for pp, rr in batch:
            p_img = Image.open(pp).convert("RGB").resize((args.size, args.size), Image.BICUBIC)
            r_img = Image.open(rr).convert("RGB").resize((args.size, args.size), Image.BICUBIC)
            preds.append(TF.to_tensor(p_img))
            refs.append(TF.to_tensor(r_img))
        pred_t = torch.stack(preds, dim=0).to(device)
        ref_t = torch.stack(refs, dim=0).to(device)
        b = pred_t.size(0)
        sum_psnr += psnr_batch(pred_t, ref_t) * b
        sum_ssim += ssim_batch(pred_t, ref_t) * b
        n_img += b

    mean_psnr = sum_psnr / n_img
    mean_ssim = sum_ssim / n_img
    print(f"Images evaluated: {len(pairs)} (skipped if missing in ref: {len(pred_files) - len(pairs)})")
    print(f"Mean PSNR: {mean_psnr:.4f} dB")
    print(f"Mean SSIM: {mean_ssim:.4f}")


if __name__ == "__main__":
    main()

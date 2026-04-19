"""Run trained DnCNN on images in a folder and save enhanced results."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from tqdm import tqdm

from models.dncnn import DnCNN


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, default="checkpoints/last.pt")
    p.add_argument("--input_dir", type=str, required=True)
    p.add_argument("--output_dir", type=str, default="outputs/denoised")
    p.add_argument(
        "--dncnn_depth", type=int, default=17, help="Must match training"
    )
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(ckpt_path)

    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt["model"]
    depth = ckpt.get("args", {}).get("dncnn_depth", args.dncnn_depth)
    model = DnCNN(channels=3, features=64, depth=depth).to(device)
    model.load_state_dict(state)
    model.eval()

    inp = Path(args.input_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    paths = sorted([p for p in inp.rglob("*") if p.suffix.lower() in exts and p.is_file()])

    for p in tqdm(paths, desc="infer"):
        img = Image.open(p).convert("RGB")
        t = TF.to_tensor(img).unsqueeze(0).to(device)
        with torch.no_grad():
            den = model(t).clamp(0.0, 1.0)
        den_np = (den.squeeze(0).cpu() * 255.0).byte().numpy()
        den_np = np.transpose(den_np, (1, 2, 0))
        Image.fromarray(den_np).save(out / p.name)

    print(f"Wrote {len(paths)} images to {out}")


if __name__ == "__main__":
    main()

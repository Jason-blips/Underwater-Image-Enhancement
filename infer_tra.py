"""Run trained PatchTransformerRestorer on images (resize to training patch_size)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from tqdm import tqdm

from models.patch_transformer import PatchTransformerRestorer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, default="checkpoints/transformer/last.pt")
    p.add_argument("--input_dir", type=str, required=True)
    p.add_argument("--output_dir", type=str, default="outputs/transformer_denoised")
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

    saved = ckpt.get("args", {})
    patch_size = saved.get("patch_size", 128)
    tf_patch = saved.get("tf_patch", 8)
    embed_dim = saved.get("tf_embed_dim", 384)
    depth = saved.get("tf_depth", 6)
    heads = saved.get("tf_heads", 8)
    dropout = saved.get("tf_dropout", 0.0)
    mlp_ratio = saved.get("tf_mlp_ratio", 4.0)
    use_se = saved.get("use_se", True)
    unfold_stride = saved.get("unfold_stride", "half")
    num_res_blocks = saved.get("num_res_blocks", 4)

    model = PatchTransformerRestorer(
        channels=3,
        img_size=patch_size,
        patch_p=tf_patch,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=heads,
        mlp_ratio=mlp_ratio,
        dropout=dropout,
        use_se=use_se,
        unfold_stride_mode=unfold_stride,
        num_res_blocks=num_res_blocks,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    inp = Path(args.input_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    paths = sorted([p for p in inp.rglob("*") if p.suffix.lower() in exts and p.is_file()])

    for p in tqdm(paths, desc="infer_tra"):
        img = Image.open(p).convert("RGB")
        img = img.resize((patch_size, patch_size), Image.BICUBIC)
        t = TF.to_tensor(img).unsqueeze(0).to(device)
        with torch.no_grad():
            den = model(t).clamp(0.0, 1.0)
        den_np = (den.squeeze(0).cpu() * 255.0).byte().numpy()
        den_np = np.transpose(den_np, (1, 2, 0))
        Image.fromarray(den_np).save(out / p.name)

    print(f"Wrote {len(paths)} images to {out} (resized to {patch_size}x{patch_size})")


if __name__ == "__main__":
    main()

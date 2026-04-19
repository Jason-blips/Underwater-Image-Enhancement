"""
Load images from a folder; build (noisy, clean) pairs by adding synthetic noise to RGB.
Use when no real clean/underwater pairs are available (common for course projects).
For UIEB etc.: download images into --data_root and train this pipeline for a reproducible baseline.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

_IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})


def _list_images(root: str | Path) -> list[Path]:
    root = Path(root)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    out: list[Path] = []
    for p in root.rglob("*"):
        if p.suffix.lower() in exts and p.is_file():
            out.append(p)
    out.sort()
    if not out:
        raise FileNotFoundError(f"No images under {root}")
    return out


def _apply_geometric_augmentation(
    img_a: Image.Image,
    img_b: Image.Image | None,
    rng: random.Random,
) -> tuple[Image.Image, Image.Image | None]:
    """Apply paired-safe augmentation: flips + 90-degree rotations."""
    if rng.random() < 0.5:
        img_a = img_a.transpose(Image.FLIP_LEFT_RIGHT)
        if img_b is not None:
            img_b = img_b.transpose(Image.FLIP_LEFT_RIGHT)
    if rng.random() < 0.5:
        img_a = img_a.transpose(Image.FLIP_TOP_BOTTOM)
        if img_b is not None:
            img_b = img_b.transpose(Image.FLIP_TOP_BOTTOM)
    rot_k = rng.randint(0, 3)
    if rot_k:
        rotations = {
            1: Image.ROTATE_90,
            2: Image.ROTATE_180,
            3: Image.ROTATE_270,
        }
        img_a = img_a.transpose(rotations[rot_k])
        if img_b is not None:
            img_b = img_b.transpose(rotations[rot_k])
    return img_a, img_b


class SyntheticNoiseDataset(Dataset):
    """clean = original image tensor [0,1]; noisy = clean + noise (clipped)."""

    def __init__(
        self,
        root: str | Path,
        patch_size: int = 128,
        noise_sigma: float = 25.0,
        jpeg_range: tuple[int, int] | None = (60, 95),
        rng_seed: int | None = None,
        deterministic_noise: bool = False,
        augment: bool = False,
    ) -> None:
        self.paths = _list_images(root)
        self.patch_size = patch_size
        self.noise_sigma = noise_sigma
        self.jpeg_range = jpeg_range
        self.deterministic_noise = deterministic_noise
        self.augment = augment
        self._rng = random.Random(rng_seed)

        self.to_tensor = transforms.ToTensor()

    def __len__(self) -> int:
        return len(self.paths)

    def _add_noise(self, clean: torch.Tensor, idx: int) -> torch.Tensor:
        # Gaussian noise (DnCNN-style sigma on [0,255] scale -> scale to [0,1])
        sigma = self.noise_sigma / 255.0
        if self.deterministic_noise:
            g = torch.Generator(device=clean.device)
            g.manual_seed(idx)
            noise = torch.randn(clean.shape, generator=g, device=clean.device, dtype=clean.dtype)
            noise = noise * sigma
        else:
            noise = torch.randn_like(clean) * sigma
        noisy = (clean + noise).clamp(0.0, 1.0)
        return noisy

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        path = self.paths[idx]
        img = Image.open(path).convert("RGB")
        if self.jpeg_range is not None:
            lo, hi = self.jpeg_range
            q = self._rng.randint(lo, hi)
            import io

            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=q)
            buf.seek(0)
            img = Image.open(buf).convert("RGB")

        w, h = img.size
        ps = self.patch_size
        if w >= ps and h >= ps:
            i = self._rng.randint(0, h - ps)
            j = self._rng.randint(0, w - ps)
            img = img.crop((j, i, j + ps, i + ps))
        else:
            img = img.resize((ps, ps), Image.BICUBIC)

        if self.augment:
            img, _ = _apply_geometric_augmentation(img, None, self._rng)

        clean = self.to_tensor(img)
        noisy = self._add_noise(clean, idx)
        return {"noisy": noisy, "clean": clean}


def split_indices(n: int, val_ratio: float, seed: int = 42) -> tuple[list[int], list[int]]:
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    if n <= 1:
        return idx.tolist(), []
    n_val = int(n * val_ratio)
    n_val = max(1, min(n_val, n - 1))
    val_idx = idx[:n_val].tolist()
    train_idx = idx[n_val:].tolist()
    if not train_idx:
        raise ValueError("val_ratio too large: no training samples")
    return train_idx, val_idx


def find_uieb_like_pair_dirs(data_root: str | Path) -> tuple[Path, Path] | None:
    """
    If data_root contains UIEB-style raw/reference folders (same filenames), return them.
    """
    root = Path(data_root)
    candidates = [
        (root / "raw-890", root / "reference-890"),
        (root / "raw", root / "reference"),
    ]
    for raw_d, ref_d in candidates:
        if raw_d.is_dir() and ref_d.is_dir():
            return raw_d, ref_d
    return None


class PairedRawReferenceDataset(Dataset):
    """UIEB-style: input = raw underwater patch, target = reference patch (same crop)."""

    def __init__(
        self,
        raw_dir: str | Path,
        ref_dir: str | Path,
        patch_size: int = 128,
        rng_seed: int | None = None,
        deterministic_crop: bool = False,
        augment: bool = False,
    ) -> None:
        raw_dir = Path(raw_dir)
        ref_dir = Path(ref_dir)
        self.raw_paths = sorted(
            p for p in raw_dir.iterdir() if p.suffix.lower() in _IMAGE_EXTS and p.is_file()
        )
        if not self.raw_paths:
            raise FileNotFoundError(f"No images in {raw_dir}")
        self.ref_paths: list[Path] = []
        for p in self.raw_paths:
            pair = ref_dir / p.name
            if not pair.is_file():
                raise FileNotFoundError(f"Missing reference for {p.name}: {pair}")
            self.ref_paths.append(pair)

        self.patch_size = patch_size
        self.deterministic_crop = deterministic_crop
        self.augment = augment
        self._rng = random.Random(rng_seed)
        self.to_tensor = transforms.ToTensor()

    def __len__(self) -> int:
        return len(self.raw_paths)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        raw_img = Image.open(self.raw_paths[idx]).convert("RGB")
        ref_img = Image.open(self.ref_paths[idx]).convert("RGB")
        if raw_img.size != ref_img.size:
            ref_img = ref_img.resize(raw_img.size, Image.BICUBIC)

        w, h = raw_img.size
        ps = self.patch_size
        if w >= ps and h >= ps:
            if self.deterministic_crop:
                g = random.Random(idx + 1337)
                i = g.randint(0, h - ps)
                j = g.randint(0, w - ps)
            else:
                i = self._rng.randint(0, h - ps)
                j = self._rng.randint(0, w - ps)
            raw_img = raw_img.crop((j, i, j + ps, i + ps))
            ref_img = ref_img.crop((j, i, j + ps, i + ps))
        else:
            raw_img = raw_img.resize((ps, ps), Image.BICUBIC)
            ref_img = ref_img.resize((ps, ps), Image.BICUBIC)

        if self.augment:
            raw_img, ref_img = _apply_geometric_augmentation(raw_img, ref_img, self._rng)

        raw_t = self.to_tensor(raw_img)
        ref_t = self.to_tensor(ref_img)
        return {"noisy": raw_t, "clean": ref_t}

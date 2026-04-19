from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from data.dataset import (
    PairedRawReferenceDataset,
    SyntheticNoiseDataset,
    find_uieb_like_pair_dirs,
    split_indices,
)
from models.patch_transformer import PatchTransformerRestorer
from utils.metrics import psnr_batch, ssim_batch
from utils.plot_training import plot_metrics_csv
from utils.training_log import (
    append_epoch,
    append_training_text_log,
    finish_training_text_log,
    init_training_text_log,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class CombinedLoss(nn.Module):
    """Auxiliary multi-term loss for training only. Does NOT match logged val_ssim."""

    def __init__(self) -> None:
        super().__init__()
        self.l1 = nn.L1Loss()
        self.mse = nn.MSELoss()

    def rgb_mean(self, img: torch.Tensor, dim: int = 1) -> torch.Tensor:
        return img.mean(dim=dim, keepdim=True)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss_l1 = self.l1(pred, target)
        loss_mse = self.mse(pred, target)
        loss_ssim = 1 - self.ssim_train_proxy(pred, target)
        pred_mean = self.rgb_mean(pred)
        targ_mean = self.rgb_mean(target)
        loss_color = torch.abs(pred_mean - targ_mean).mean()
        return loss_l1 + 0.05 * loss_mse + 0.1 * loss_ssim + 0.05 * loss_color

    def ssim_train_proxy(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        c1 = 0.01**2
        c2 = 0.03**2
        mu1 = F.avg_pool2d(img1, 3, 1, 1)
        mu2 = F.avg_pool2d(img2, 3, 1, 1)
        sigma1 = F.avg_pool2d(img1**2, 3, 1, 1) - mu1**2
        sigma2 = F.avg_pool2d(img2**2, 3, 1, 1) - mu2**2
        sigma12 = F.avg_pool2d(img1 * img2, 3, 1, 1) - mu1 * mu2
        ssim_map = ((2 * mu1 * mu2 + c1) * (2 * sigma12 + c2)) / (
            (mu1**2 + mu2**2 + c1) * (sigma1 + sigma2 + c2)
        )
        return ssim_map.mean()


def build_training_loss_fn(loss_type: str) -> nn.Module:
    if loss_type == "l1":
        return nn.L1Loss()
    if loss_type == "mse":
        return nn.MSELoss()
    if loss_type == "combined":
        return CombinedLoss()
    raise ValueError(f"unknown loss_type: {loss_type}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, default="data/images")
    p.add_argument(
        "--epochs",
        type=int,
        default=150,
        help="Longer run + cosine decay helps final PSNR; use 100 if time allows",
    )
    p.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Lower to 8 if GPU OOM (deeper/wider model)",
    )
    p.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Slightly higher than 1e-4 with cosine decay; lower if training unstable",
    )
    p.add_argument(
        "--weight_decay",
        type=float,
        default=5e-5,
        help="Milder than 1e-4 on ~800 patches to avoid under-fitting the mapping",
    )
    p.add_argument(
        "--scheduler_type",
        type=str,
        default="cosine",
        choices=("none", "step", "cosine"),
    )
    p.add_argument("--scheduler_step_size", type=int, default=10)
    p.add_argument("--scheduler_gamma", type=float, default=0.5)
    p.add_argument(
        "--cosine_eta_min",
        type=float,
        default=1e-6,
        help="Floor LR for CosineAnnealingLR (only when scheduler_type=cosine)",
    )
    p.add_argument(
        "--loss_type",
        type=str,
        default="combined",
        choices=("l1", "mse", "combined"),
        help="l1/mse align with PSNR; combined = L1 + weighted MSE/SSIM/color (see CombinedLoss)",
    )
    p.add_argument(
        "--grad_clip",
        type=float,
        default=1.0,
        help="0 disables; typical 0.5-1.0 for Transformer stability",
    )
    p.add_argument(
        "--patch_size",
        type=int,
        default=128,
        help="Spatial size of training crops (H=W); must be divisible by --tf_patch",
    )
    p.add_argument(
        "--tf_patch",
        type=int,
        default=8,
        help="Patch edge length P; stride set by --unfold_stride",
    )
    p.add_argument(
        "--unfold_stride",
        type=str,
        default="half",
        choices=("half", "full"),
        help="half: stride P//2 (overlapping); full: stride P (non-overlapping, fewer tokens)",
    )
    p.add_argument(
        "--no_se",
        action="store_true",
        help="Disable SE block (ablation; default: SE enabled)",
    )
    p.add_argument(
        "--num_res_blocks",
        type=int,
        default=4,
        help="Number of ResBlock(64) in conv_in (ablation: fewer blocks = lighter local path)",
    )
    p.add_argument("--seed", type=int, default=42, help="Reproducibility (numpy/torch/cuda)")
    p.add_argument(
        "--tf_embed_dim",
        type=int,
        default=384,
        help="Must be divisible by --tf_heads",
    )
    p.add_argument(
        "--tf_depth",
        type=int,
        default=6,
        help="Deeper encoder improves capacity vs old default of 4",
    )
    p.add_argument("--tf_heads", type=int, default=8)
    p.add_argument(
        "--tf_dropout",
        type=float,
        default=0.0,
        help="Keep 0 for small UIEB split; add 0.05+ only if clear overfit",
    )
    p.add_argument("--tf_mlp_ratio", type=float, default=4.0)
    p.add_argument("--noise_sigma", type=float, default=25.0)
    p.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--save_dir", type=str, default="checkpoints/transformer")
    p.add_argument("--results_dir", type=str, default="results/transformer")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--force_synthetic", action="store_true")
    p.add_argument("--resume", type=str, default=None)
    return p.parse_args()


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_fn: nn.Module,
) -> tuple[float, float, float, float, float]:
    """Returns train_loss (same criterion as optimization), val_l1, val_mse, val_psnr, val_ssim."""
    model.eval()
    l1_metric = nn.L1Loss()
    mse_metric = nn.MSELoss()
    total_loss = 0.0
    total_l1 = 0.0
    total_mse = 0.0
    total_psnr = 0.0
    total_ssim = 0.0
    n = 0
    for batch in loader:
        noisy = batch["noisy"].to(device)
        clean = batch["clean"].to(device)
        out = model(noisy)
        bs = noisy.size(0)
        loss = loss_fn(out, clean)
        total_loss += loss.item() * bs
        total_l1 += l1_metric(out, clean).item() * bs
        total_mse += mse_metric(out, clean).item() * bs
        total_psnr += psnr_batch(out, clean) * bs
        total_ssim += ssim_batch(out, clean) * bs
        n += bs
    return total_loss / n, total_l1 / n, total_mse / n, total_psnr / n, total_ssim / n


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    data_root = Path(args.data_root)
    if not data_root.is_dir():
        raise FileNotFoundError(data_root)

    if args.tf_patch < 2 or args.tf_patch % 2 != 0:
        raise ValueError("--tf_patch must be even and >= 2 (half-stride mode needs P//2)")
    if args.patch_size % args.tf_patch != 0:
        raise ValueError(f"--patch_size {args.patch_size} must be divisible by --tf_patch {args.tf_patch}")
    stride = args.tf_patch // 2 if args.unfold_stride == "half" else args.tf_patch
    if (args.patch_size - args.tf_patch) % stride != 0:
        raise ValueError(
            f"incompatible patch_size={args.patch_size}, tf_patch={args.tf_patch}, "
            f"unfold_stride={args.unfold_stride} (need (patch_size - tf_patch) % stride == 0)"
        )

    pair_dirs = None if args.force_synthetic else find_uieb_like_pair_dirs(data_root)
    data_mode_line = ""
    if pair_dirs is not None:
        raw_d, ref_d = pair_dirs
        data_mode_line = f"paired UIEB: {raw_d} -> {ref_d}"
        print(f"Paired UIEB-style folders: {raw_d} -> {ref_d}")
        full = PairedRawReferenceDataset(
            raw_d,
            ref_d,
            patch_size=args.patch_size,
            rng_seed=42,
            deterministic_crop=False,
            augment=args.augment,
        )
        train_idx, val_idx = split_indices(len(full), args.val_ratio, seed=42)
        train_set = Subset(full, train_idx)
        val_base = PairedRawReferenceDataset(
            raw_d,
            ref_d,
            patch_size=args.patch_size,
            rng_seed=0,
            deterministic_crop=True,
            augment=False,
        )
        val_set = Subset(val_base, val_idx)
    else:
        data_mode_line = f"synthetic noise (sigma={args.noise_sigma})"
        full = SyntheticNoiseDataset(
            data_root,
            patch_size=args.patch_size,
            noise_sigma=args.noise_sigma,
            jpeg_range=(60, 95),
            rng_seed=42,
            deterministic_noise=False,
            augment=args.augment,
        )
        train_idx, val_idx = split_indices(len(full), args.val_ratio, seed=42)
        train_set = Subset(full, train_idx)
        val_base = SyntheticNoiseDataset(
            data_root,
            patch_size=args.patch_size,
            noise_sigma=args.noise_sigma,
            jpeg_range=None,
            rng_seed=0,
            deterministic_noise=True,
            augment=False,
        )
        val_set = Subset(val_base, val_idx)

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = PatchTransformerRestorer(
        channels=3,
        img_size=args.patch_size,
        patch_p=args.tf_patch,
        embed_dim=args.tf_embed_dim,
        depth=args.tf_depth,
        num_heads=args.tf_heads,
        mlp_ratio=args.tf_mlp_ratio,
        dropout=args.tf_dropout,
        use_se=not args.no_se,
        unfold_stride_mode=args.unfold_stride,
        num_res_blocks=args.num_res_blocks,
    ).to(device)
    opt = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = build_training_loss_fn(args.loss_type)
    scheduler = None
    if args.scheduler_type == "step":
        scheduler = StepLR(opt, step_size=args.scheduler_step_size, gamma=args.scheduler_gamma)
    elif args.scheduler_type == "cosine":
        scheduler = CosineAnnealingLR(
            opt, T_max=args.epochs, eta_min=args.cosine_eta_min
        )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    start_epoch = 0
    best_psnr = float("-inf")
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_file():
            raise FileNotFoundError(resume_path)
        try:
            loaded = torch.load(resume_path, map_location=device, weights_only=False)
        except TypeError:
            loaded = torch.load(resume_path, map_location=device)
        model.load_state_dict(loaded["model"])
        if "optimizer" in loaded:
            opt.load_state_dict(loaded["optimizer"])
        if scheduler is not None and loaded.get("scheduler") is not None:
            scheduler.load_state_dict(loaded["scheduler"])
        start_epoch = int(loaded.get("epoch", 0))
        best_psnr = float(loaded.get("best_val_psnr", float("-inf")))
        best_ckpt = save_dir / "best.pt"
        if best_psnr == float("-inf") and best_ckpt.is_file():
            try:
                b = torch.load(best_ckpt, map_location="cpu", weights_only=False)
            except TypeError:
                b = torch.load(best_ckpt, map_location="cpu")
            best_psnr = float(b.get("best_val_psnr", float("-inf")))
        print(
            f"Resumed from {resume_path} (epoch {start_epoch}). "
            f"Training {args.epochs} more epochs -> {start_epoch + 1} .. {start_epoch + args.epochs}."
        )
        if best_psnr > float("-inf"):
            print(f"  (restored best val PSNR so far: {best_psnr:.2f} dB — best.pt will not be overwritten by worse epochs)")
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics_csv = results_dir / "metrics.csv"
    run_config_json = results_dir / "run_config.json"
    training_log_txt = results_dir / "training_log.txt"
    curve_png = results_dir / "training_curves.png"
    if not args.resume:
        for p in (metrics_csv, training_log_txt, run_config_json, curve_png):
            if p.exists():
                p.unlink()

    dev_detail = (
        f"{device} ({torch.cuda.get_device_name(device)})"
        if device.type == "cuda" and torch.cuda.is_available()
        else str(device)
    )
    header_lines = [
        "model=PatchTransformerRestorer",
        "model_version=hybrid_conv_transformer_v1",
        f"device={dev_detail}",
        f"data_root={data_root.resolve()}",
        f"data_mode={data_mode_line}",
        f"train_samples={len(train_set)} val_samples={len(val_set)} batch_size={args.batch_size}",
        f"lr={args.lr} weight_decay={args.weight_decay} scheduler={args.scheduler_type} "
        f"cosine_eta_min={args.cosine_eta_min} grad_clip={args.grad_clip} loss_type={args.loss_type}",
        f"augment={args.augment} patch_size={args.patch_size} tf_patch={args.tf_patch} "
        f"unfold_stride={args.unfold_stride} use_se={not args.no_se} num_res_blocks={args.num_res_blocks} "
        f"tf_embed={args.tf_embed_dim} tf_depth={args.tf_depth} tf_heads={args.tf_heads} val_ratio={args.val_ratio}",
        f"seed={args.seed}",
        f"epoch_plan: {start_epoch + 1} .. {start_epoch + args.epochs} (this run: {args.epochs})",
        f"resume={args.resume or 'none'}",
    ]
    init_training_text_log(training_log_txt, resume=bool(args.resume), header_lines=header_lines)
    run_config = {
        "script": "train_transformer.py",
        "model": "PatchTransformerRestorer",
        "model_version": "hybrid_conv_transformer_v1",
        "experiment_name": results_dir.name,
        "results_dir": str(results_dir.resolve()),
        "save_dir": str(save_dir.resolve()),
        "data_root": str(data_root.resolve()),
        "data_mode": data_mode_line,
        "device": dev_detail,
        "epochs_this_run": args.epochs,
        "start_epoch": start_epoch,
        "final_epoch_planned": start_epoch + args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "scheduler_type": args.scheduler_type,
        "scheduler_step_size": args.scheduler_step_size,
        "scheduler_gamma": args.scheduler_gamma,
        "cosine_eta_min": args.cosine_eta_min,
        "grad_clip": args.grad_clip,
        "loss_type": args.loss_type,
        "seed": args.seed,
        "unfold_stride": args.unfold_stride,
        "use_se": not args.no_se,
        "num_res_blocks": args.num_res_blocks,
        "augment": args.augment,
        "patch_size": args.patch_size,
        "tf_patch": args.tf_patch,
        "tf_embed_dim": args.tf_embed_dim,
        "tf_depth": args.tf_depth,
        "tf_heads": args.tf_heads,
        "tf_dropout": args.tf_dropout,
        "tf_mlp_ratio": args.tf_mlp_ratio,
        "val_ratio": args.val_ratio,
        "resume": args.resume,
        "train_samples": len(train_set),
        "val_samples": len(val_set),
    }
    run_config_json.write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    final_epoch = start_epoch + args.epochs
    last_epoch = start_epoch
    for epoch in range(start_epoch + 1, start_epoch + 1 + args.epochs):
        model.train()
        pbar = tqdm(train_loader, desc=f"[Transformer] epoch {epoch}/{final_epoch}")
        epoch_loss = 0.0
        m_batches = 0
        for batch in pbar:
            noisy = batch["noisy"].to(device)
            clean = batch["clean"].to(device)
            opt.zero_grad(set_to_none=True)
            out = model(noisy)
            loss = loss_fn(out, clean)
            loss.backward()
            if args.grad_clip and args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            epoch_loss += loss.item()
            m_batches += 1
            pbar.set_postfix(loss=loss.item(), lr=opt.param_groups[0]["lr"])
        train_loss = epoch_loss / max(m_batches, 1)
        current_lr = opt.param_groups[0]["lr"]
        val_psnr_epoch: float | None = None
        if len(val_loader.dataset) == 0:
            line = (
                f"epoch {epoch}/{final_epoch} lr={current_lr:.6g} "
                f"train_loss={train_loss:.6f} | val skipped"
            )
            print(line)
            append_training_text_log(training_log_txt, line)
            append_epoch(metrics_csv, epoch, train_loss, None, None, None)
        else:
            val_loss, val_l1, val_mse, val_psnr, val_ssim = validate(
                model, val_loader, device, loss_fn
            )
            val_psnr_epoch = val_psnr
            line = (
                f"epoch {epoch}/{final_epoch} lr={current_lr:.6g} train_loss={train_loss:.6f} | "
                f"val_loss={val_loss:.6f} val_l1={val_l1:.6f} val_mse={val_mse:.6f} "
                f"val_psnr={val_psnr:.2f} dB val_ssim={val_ssim:.4f}"
            )
            print(line)
            append_training_text_log(training_log_txt, line)
            append_epoch(
                metrics_csv,
                epoch,
                train_loss,
                val_loss,
                val_psnr,
                val_ssim,
                val_l1,
                val_mse,
            )
        last_epoch = epoch
        if scheduler is not None:
            scheduler.step()
        improved_best = (
            val_psnr_epoch is not None and val_psnr_epoch > best_psnr
        )
        if improved_best:
            best_psnr = float(val_psnr_epoch)
        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": None if scheduler is None else scheduler.state_dict(),
            "args": vars(args),
            "best_val_psnr": best_psnr if best_psnr > float("-inf") else None,
        }
        torch.save(ckpt, save_dir / "last.pt")
        if improved_best:
            torch.save(ckpt, save_dir / "best.pt")
            print(f"  -> saved best val PSNR {best_psnr:.2f} dB to {save_dir / 'best.pt'}")

    if plot_metrics_csv(metrics_csv, curve_png):
        print(f"Saved metrics table to {metrics_csv}")
        print(f"Saved training curves to {curve_png}")
    else:
        print(f"Saved metrics table to {metrics_csv}")
        print("(Install matplotlib and re-run, or run: python plot_metrics.py)")

    finish_training_text_log(
        training_log_txt,
        last_epoch=last_epoch,
        metrics_csv=metrics_csv.resolve(),
        curve_png=curve_png.resolve(),
    )
    print(f"Saved training log to {training_log_txt.resolve()}")
    print(f"Saved run config to {run_config_json.resolve()}")
    print(f"Saved checkpoint to {save_dir / 'last.pt'}")
    if best_psnr > float("-inf"):
        print(f"Best val PSNR {best_psnr:.2f} dB -> {save_dir / 'best.pt'}")


if __name__ == "__main__":
    main()

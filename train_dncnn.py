"""
Train DnCNN.
Outputs: checkpoints/last.pt, results/metrics.csv, results/training_curves.png,
results/training_log.txt, results/run_config.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from data.dataset import (
    PairedRawReferenceDataset,
    SyntheticNoiseDataset,
    find_uieb_like_pair_dirs,
    split_indices,
)
from models.dncnn import DnCNN
from utils.metrics import psnr_batch, ssim_batch
from utils.plot_training import plot_metrics_csv
from utils.training_log import (
    append_epoch,
    append_training_text_log,
    finish_training_text_log,
    init_training_text_log,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, default="data/images", help="Directory of training images")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument(
        "--weight_decay",
        type=float,
        default=1e-4,
        help="L2 regularization strength passed to Adam",
    )
    p.add_argument(
        "--scheduler_type",
        type=str,
        default="step",
        choices=("none", "step", "cosine"),
        help="Learning rate scheduler to apply each epoch",
    )
    p.add_argument(
        "--scheduler_step_size",
        type=int,
        default=5,
        help="For step scheduler: decay LR every N epochs",
    )
    p.add_argument(
        "--scheduler_gamma",
        type=float,
        default=0.5,
        help="For step scheduler: multiply LR by gamma",
    )
    p.add_argument(
        "--loss_type",
        type=str,
        default="l1",
        choices=("mse", "l1"),
        help="Training loss for raw->reference supervision",
    )
    p.add_argument("--patch_size", type=int, default=128)
    p.add_argument("--noise_sigma", type=float, default=25.0, help="Gaussian sigma on 0-255 scale")
    p.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable paired-safe geometric augmentation during training only",
    )
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--dncnn_depth", type=int, default=17)
    p.add_argument("--save_dir", type=str, default="checkpoints")
    p.add_argument(
        "--results_dir",
        type=str,
        default="results",
        help="Writes metrics.csv, training_curves.png, training_log.txt here",
    )
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--force_synthetic",
        action="store_true",
        help="Ignore raw/reference folders and use synthetic noise on all images under data_root",
    )
    p.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint (e.g. checkpoints/last.pt). Trains for --epochs MORE epochs; appends metrics.csv",
    )
    return p.parse_args()


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_fn: nn.Module,
) -> tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    total_psnr = 0.0
    total_ssim = 0.0
    n = 0
    for batch in loader:
        noisy = batch["noisy"].to(device)
        clean = batch["clean"].to(device)
        out = model(noisy)
        loss = loss_fn(out, clean)
        total_loss += loss.item() * noisy.size(0)
        total_psnr += psnr_batch(out, clean) * noisy.size(0)
        total_ssim += ssim_batch(out, clean) * noisy.size(0)
        n += noisy.size(0)
    return total_loss / n, total_psnr / n, total_ssim / n


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    data_root = Path(args.data_root)
    if not data_root.is_dir():
        raise FileNotFoundError(
            f"Missing {data_root}. Create it and add underwater .jpg/.png images (e.g. from UIEB)."
        )

    pair_dirs = None if args.force_synthetic else find_uieb_like_pair_dirs(data_root)
    data_mode_line = ""
    if pair_dirs is not None:
        raw_d, ref_d = pair_dirs
        data_mode_line = f"paired UIEB: {raw_d} -> {ref_d} (MSE on patches)"
        print(f"Paired UIEB-style folders found: {raw_d} -> {ref_d} (train: raw -> reference, MSE on patches)")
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

    model = DnCNN(channels=3, features=64, depth=args.dncnn_depth).to(device)
    opt = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.MSELoss() if args.loss_type == "mse" else nn.L1Loss()
    scheduler = None
    if args.scheduler_type == "step":
        scheduler = StepLR(opt, step_size=args.scheduler_step_size, gamma=args.scheduler_gamma)
    elif args.scheduler_type == "cosine":
        scheduler = CosineAnnealingLR(opt, T_max=args.epochs)

    start_epoch = 0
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
        if scheduler is not None and "scheduler" in loaded:
            scheduler.load_state_dict(loaded["scheduler"])
        start_epoch = int(loaded.get("epoch", 0))
        print(
            f"Resumed from {resume_path} (completed epoch {start_epoch}). "
            f"Training {args.epochs} more epochs -> global epochs {start_epoch + 1} .. {start_epoch + args.epochs}."
        )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics_csv = results_dir / "metrics.csv"
    run_config_json = results_dir / "run_config.json"
    if not args.resume and metrics_csv.exists():
        metrics_csv.unlink()

    training_log_txt = results_dir / "training_log.txt"
    dev_detail = (
        f"{device} ({torch.cuda.get_device_name(device)})"
        if device.type == "cuda" and torch.cuda.is_available()
        else str(device)
    )
    header_lines = [
        f"device={dev_detail}",
        f"data_root={data_root.resolve()}",
        f"data_mode={data_mode_line}",
        f"train_samples={len(train_set)} val_samples={len(val_set)} batch_size={args.batch_size}",
        f"lr={args.lr} weight_decay={args.weight_decay} scheduler={args.scheduler_type} loss_type={args.loss_type}",
        f"augment={args.augment} patch_size={args.patch_size} dncnn_depth={args.dncnn_depth} val_ratio={args.val_ratio}",
        f"epoch_plan: {start_epoch + 1} .. {start_epoch + args.epochs} (this run: {args.epochs} epochs)",
        f"resume={args.resume or 'none'}",
    ]
    init_training_text_log(training_log_txt, resume=bool(args.resume), header_lines=header_lines)
    run_config = {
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
        "loss_type": args.loss_type,
        "augment": args.augment,
        "patch_size": args.patch_size,
        "dncnn_depth": args.dncnn_depth,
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
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{final_epoch}")
        epoch_loss = 0.0
        m_batches = 0
        for batch in pbar:
            noisy = batch["noisy"].to(device)
            clean = batch["clean"].to(device)
            opt.zero_grad(set_to_none=True)
            out = model(noisy)
            loss = loss_fn(out, clean)
            loss.backward()
            opt.step()
            epoch_loss += loss.item()
            m_batches += 1
            pbar.set_postfix(loss=loss.item(), lr=opt.param_groups[0]["lr"])
        train_loss = epoch_loss / max(m_batches, 1)
        current_lr = opt.param_groups[0]["lr"]
        if len(val_loader.dataset) == 0:
            line = (
                f"epoch {epoch}/{final_epoch} lr={current_lr:.6g} "
                f"train_loss={train_loss:.6f} | val skipped (no val images)"
            )
            print(line)
            append_training_text_log(training_log_txt, line)
            append_epoch(metrics_csv, epoch, train_loss, None, None, None)
        else:
            val_loss, val_psnr, val_ssim = validate(model, val_loader, device, loss_fn)
            line = (
                f"epoch {epoch}/{final_epoch} lr={current_lr:.6g} train_loss={train_loss:.6f} | val_loss={val_loss:.6f} "
                f"val_psnr={val_psnr:.2f} dB val_ssim={val_ssim:.4f}"
            )
            print(line)
            append_training_text_log(training_log_txt, line)
            append_epoch(metrics_csv, epoch, train_loss, val_loss, val_psnr, val_ssim)
        last_epoch = epoch
        if scheduler is not None:
            scheduler.step()
        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": None if scheduler is None else scheduler.state_dict(),
            "args": vars(args),
        }
        torch.save(ckpt, save_dir / "last.pt")

    curve_png = results_dir / "training_curves.png"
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


if __name__ == "__main__":
    main()

"""Plot training curves from metrics CSV (needs matplotlib)."""

from __future__ import annotations

import csv
from pathlib import Path


def plot_metrics_csv(csv_path: Path, out_png: Path) -> bool:
    """
    Read results/metrics.csv and save a figure. Returns True if written.
    """
    if not csv_path.is_file():
        return False

    epochs: list[int] = []
    train_loss: list[float] = []
    val_loss: list[float | None] = []
    val_psnr: list[float | None] = []
    val_ssim: list[float | None] = []

    with csv_path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row["epoch"]))
            train_loss.append(float(row["train_loss"]))
            vl = row.get("val_loss", "").strip()
            vp = row.get("val_psnr", "").strip()
            vs = row.get("val_ssim", "").strip()
            val_loss.append(float(vl) if vl else None)
            val_psnr.append(float(vp) if vp else None)
            val_ssim.append(float(vs) if vs else None)

    if not epochs:
        return False

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    out_png.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    ax_tl, ax_tr, ax_bl, ax_br = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    ax_tl.plot(epochs, train_loss, "b-", label="train")
    ax_tl.set_title("Train loss")
    ax_tl.set_xlabel("epoch")
    ax_tl.grid(True, alpha=0.3)

    vl_valid = [(e, v) for e, v in zip(epochs, val_loss) if v is not None]
    if vl_valid:
        ex, vy = zip(*vl_valid)
        ax_tr.plot(ex, vy, "g-", label="val")
    ax_tr.set_title("Validation loss")
    ax_tr.set_xlabel("epoch")
    ax_tr.grid(True, alpha=0.3)

    vp_valid = [(e, v) for e, v in zip(epochs, val_psnr) if v is not None]
    if vp_valid:
        ex, vy = zip(*vp_valid)
        ax_bl.plot(ex, vy, "r-", label="PSNR")
    ax_bl.set_title("Validation PSNR (dB)")
    ax_bl.set_xlabel("epoch")
    ax_bl.grid(True, alpha=0.3)

    vs_valid = [(e, v) for e, v in zip(epochs, val_ssim) if v is not None]
    if vs_valid:
        ex, vy = zip(*vs_valid)
        ax_br.plot(ex, vy, "m-", label="SSIM")
    ax_br.set_title("Validation SSIM")
    ax_br.set_xlabel("epoch")
    ax_br.grid(True, alpha=0.3)

    fig.suptitle("Training metrics", fontsize=14)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return True

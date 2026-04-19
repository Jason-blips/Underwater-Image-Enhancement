"""Append per-epoch metrics to CSV for reports and plotting + human-readable training_log.txt."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

CSV_HEADER = (
    "epoch",
    "train_loss",
    "val_loss",
    "val_psnr",
    "val_ssim",
    "val_l1",
    "val_mse",
)


def ensure_metrics_csv(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(CSV_HEADER)


def append_epoch(
    path: Path,
    epoch: int,
    train_loss: float,
    val_loss: float | None,
    val_psnr: float | None,
    val_ssim: float | None,
    val_l1: float | None = None,
    val_mse: float | None = None,
) -> None:
    ensure_metrics_csv(path)
    row = [
        epoch,
        f"{train_loss:.8f}",
        "" if val_loss is None else f"{val_loss:.8f}",
        "" if val_psnr is None else f"{val_psnr:.6f}",
        "" if val_ssim is None else f"{val_ssim:.8f}",
        "" if val_l1 is None else f"{val_l1:.8f}",
        "" if val_mse is None else f"{val_mse:.8f}",
    ]
    with path.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(row)


def _now_ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def init_training_text_log(path: Path, *, resume: bool, header_lines: list[str]) -> None:
    """Create or append a section in training_log.txt for this run / resume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if resume:
        block = [
            "",
            "=" * 72,
            f"[{_now_ts()}] RESUME",
            *header_lines,
            "=" * 72,
            "",
        ]
        with path.open("a", encoding="utf-8") as f:
            f.write("\n".join(block))
            f.flush()
    else:
        block = [
            "=" * 72,
            f"[{_now_ts()}] TRAINING START",
            *header_lines,
            "=" * 72,
            "",
        ]
        with path.open("w", encoding="utf-8") as f:
            f.write("\n".join(block))
            f.flush()


def append_training_text_log(path: Path, message: str) -> None:
    """One line with timestamp (use for epoch summaries; flush for live tail)."""
    line = f"[{_now_ts()}] {message}\n"
    with path.open("a", encoding="utf-8") as f:
        f.write(line)
        f.flush()


def finish_training_text_log(path: Path, *, last_epoch: int, metrics_csv: Path, curve_png: Path) -> None:
    append_training_text_log(
        path,
        f"DONE last_epoch={last_epoch} | metrics={metrics_csv} | curves={curve_png}",
    )

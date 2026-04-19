"""Re-generate training_curves.png from an existing metrics.csv (no training needed)."""

from __future__ import annotations

import argparse
from pathlib import Path

from utils.plot_training import plot_metrics_csv


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=str, default="results/metrics.csv")
    p.add_argument("--out", type=str, default="results/training_curves.png")
    args = p.parse_args()
    csv_path = Path(args.csv)
    out_path = Path(args.out)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing {csv_path} — run training (e.g. train_dncnn.py) first.")
    if plot_metrics_csv(csv_path, out_path):
        print(f"Wrote {out_path}")
    else:
        raise RuntimeError("matplotlib not installed: pip install matplotlib")


if __name__ == "__main__":
    main()

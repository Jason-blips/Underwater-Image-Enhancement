"""
Run predefined PatchTransformerRestorer ablations (sequential subprocess calls).

Each experiment gets its own results_dir / save_dir under a base folder.
After all runs, use: python ablation_transformer.py summarize --base_results ...

Ablation ideas (same seed/data/epochs for fair comparison):
  baseline      — full model
  no_se         — remove SE gating
  unfold_full   — non-overlapping patches (stride P, fewer tokens)
  depth4        — shallower Transformer
  resblocks2    — fewer local ResBlocks
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

# (name, extra_cli_args)
ABLATION_PRESETS: list[tuple[str, list[str]]] = [
    ("baseline", []),
    ("no_se", ["--no_se"]),
    ("unfold_full", ["--unfold_stride", "full"]),
    ("depth4", ["--tf_depth", "4"]),
    ("resblocks2", ["--num_res_blocks", "2"]),
]


def _project_root() -> Path:
    return Path(__file__).resolve().parent


def run_ablations(args: argparse.Namespace) -> None:
    root = _project_root()
    py = sys.executable
    train = root / "train_transformer.py"
    base_res = Path(args.base_results)
    base_ckpt = Path(args.base_ckpt)
    base_res.mkdir(parents=True, exist_ok=True)
    base_ckpt.mkdir(parents=True, exist_ok=True)
    selected = ABLATION_PRESETS
    if args.only:
        only = set(args.only)
        selected = [(n, a) for n, a in ABLATION_PRESETS if n in only]
        missing = only - {n for n, _ in selected}
        if missing:
            raise SystemExit(f"Unknown experiment name(s): {missing}")

    for name, extra in selected:
        results_dir = base_res / name
        save_dir = base_ckpt / name
        cmd = [
            py,
            str(train),
            "--data_root",
            args.data_root,
            "--epochs",
            str(args.epochs),
            "--batch_size",
            str(args.batch_size),
            "--lr",
            str(args.lr),
            "--loss_type",
            args.loss_type,
            "--seed",
            str(args.seed),
            "--results_dir",
            str(results_dir),
            "--save_dir",
            str(save_dir),
            *extra,
        ]
        print("\n" + "=" * 72)
        print("RUN:", " ".join(cmd))
        print("=" * 72 + "\n")
        if args.dry_run:
            continue
        subprocess.run(cmd, cwd=str(root), check=True)


def summarize(args: argparse.Namespace) -> None:
    base = Path(args.base_results)
    if not base.is_dir():
        print(f"No directory {base} yet. Run: python ablation_transformer.py run ...")
        return

    rows: list[dict[str, str | float | None]] = []
    for sub in sorted(p for p in base.iterdir() if p.is_dir()):
        metrics_csv = sub / "metrics.csv"
        run_cfg = sub / "run_config.json"
        best_psnr: float | None = None
        last_psnr: float | None = None
        if metrics_csv.is_file():
            with metrics_csv.open(encoding="utf-8") as f:
                reader = csv.DictReader(f)
                psnrs: list[float] = []
                for row in reader:
                    vp = row.get("val_psnr", "").strip()
                    if vp:
                        psnrs.append(float(vp))
                if psnrs:
                    last_psnr = psnrs[-1]
                    best_psnr = max(psnrs)
        # Prefer best from training_log or best.pt
        best_pt = Path(args.base_ckpt) / sub.name / "best.pt"
        if best_pt.is_file():
            try:
                import torch

                ck = torch.load(best_pt, map_location="cpu", weights_only=False)
            except TypeError:
                import torch

                ck = torch.load(best_pt, map_location="cpu")
            v = ck.get("best_val_psnr")
            if v is not None:
                best_psnr = float(v)

        cfg: dict = {}
        if run_cfg.is_file():
            cfg = json.loads(run_cfg.read_text(encoding="utf-8"))

        rows.append(
            {
                "experiment": sub.name,
                "best_val_psnr_db": best_psnr,
                "last_val_psnr_db": last_psnr,
                "tf_depth": cfg.get("tf_depth"),
                "use_se": cfg.get("use_se"),
                "unfold_stride": cfg.get("unfold_stride"),
                "num_res_blocks": cfg.get("num_res_blocks"),
            }
        )

    out_csv = base / "ablation_summary.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"Wrote {out_csv}")
    for r in rows:
        print(
            f"  {r['experiment']}: best_val_psnr ≈ {r['best_val_psnr_db']} dB"
            if r["best_val_psnr_db"] is not None
            else f"  {r['experiment']}: (no metrics)"
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Transformer ablation runner / summary")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="Run all preset ablations")
    r.add_argument("--data_root", default="data/images")
    r.add_argument("--epochs", type=int, default=80)
    r.add_argument("--batch_size", type=int, default=16)
    r.add_argument("--lr", type=float, default=1e-4)
    r.add_argument("--loss_type", default="l1", choices=("l1", "mse", "combined"))
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--base_results", default="results/ablation_transformer")
    r.add_argument("--base_ckpt", default="checkpoints/ablation_transformer")
    r.add_argument("--dry_run", action="store_true")
    r.add_argument("--only", nargs="*", help="Only run named presets, e.g. baseline no_se")

    s = sub.add_parser("summarize", help="Collect best PSNR from each subfolder")
    s.add_argument("--base_results", default="results/ablation_transformer")
    s.add_argument("--base_ckpt", default="checkpoints/ablation_transformer")

    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "run":
        run_ablations(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()

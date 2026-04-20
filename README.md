# Underwater Image Restoration（水下图像复原）  
### DnCNN & Patch-Transformer

**Languages / 语言：** [English](#english) · [中文](#中文)

---

## English
 
Baseline and experiments for **underwater image enhancement** (e.g. UIEB raw → reference) with **PSNR / SSIM** on the validation set. The repo fits a typical course spec: CNN-style denoising/restoration, comparable metrics, and clear run artifacts.

> **Course context** (York `pl1028.012`–style): the brief points to **DnCNN / U-Net** and **PSNR/SSIM**; survey papers (e.g. Raveendran et al., 2021) help you justify datasets and metrics—not fixed tables to reproduce line-by-line.

### Features

| Component | Script | Role |
|-----------|--------|------|
| **DnCNN** (residual: `output = noisy − noisê`) | `train_dncnn.py` | Fast CNN baseline |
| **PatchTransformerRestorer** (conv + Transformer + optional SE) | `train_transformer.py` | Hybrid model |
| Inference (DnCNN) | `infer.py` | Load checkpoint, run on a folder |
| Inference (Transformer) | `infer_tra.py` | Architecture from checkpoint `args` |
| Paired evaluation | `evaluate_paired_outputs.py` | Mean PSNR/SSIM vs reference folder |
| Ablation batch runs | `ablation_transformer.py` | Preset Transformer ablations + summary CSV |
| Re-plot from CSV | `plot_metrics.py` | If matplotlib was missing during training |

**Metrics:** validation uses `utils/metrics.py`—**PSNR** with `data_range=1` on **[0,1]** tensors, **SSIM** via `skimage.metrics.structural_similarity` (Wang et al., 2004).

### Repository layout

```text
data/images/          # UIEB raw/reference (see Data)
models/               # dncnn.py, patch_transformer.py
utils/
train_dncnn.py
train_transformer.py
infer.py / infer_tra.py
evaluate_paired_outputs.py
ablation_transformer.py
requirements.txt
```

Large artifacts are **gitignored** (see `.gitignore`): `checkpoints/`, `results/`, `*.pt`, etc. Commit **code + configs**; share weights via releases or cloud storage if needed.

### Setup

```bash
cd underwater_experiment
pip install -r requirements.txt
```

**Dependencies:** PyTorch, torchvision, numpy, Pillow, tqdm, scikit-image, matplotlib, opencv-python (see `requirements.txt`).

### Data (UIEB-style, recommended)

Under `data/images/`:

- `raw-890/` — degraded / underwater inputs  
- `reference-890/` — same filenames, references  

Training **auto-detects** this layout and learns **raw → reference**. Otherwise, use **synthetic noise** (`--force_synthetic` in training scripts).

### Train DnCNN

```bash
python train_dncnn.py --data_root data/images --epochs 50 --results_dir results/dncnn_run --save_dir checkpoints/dncnn_run
```

**Resume:**

```bash
python train_dncnn.py --data_root data/images --resume checkpoints/dncnn_run/last.pt --epochs 20 --results_dir results/dncnn_run --save_dir checkpoints/dncnn_run
```

`python train_dncnn.py --help` for all options.

### Train Patch-Transformer

Saves `last.pt`, **`best.pt`**, `metrics.csv`, `training_log.txt`, `run_config.json`, `training_curves.png` under `--results_dir`.

```bash
python train_transformer.py --data_root data/images --epochs 80 --loss_type l1 --results_dir results/tf_run --save_dir checkpoints/tf_run --seed 42
```

Flags (examples): `--no_se`, `--unfold_stride half|full`, `--num_res_blocks N`, `--loss_type l1|mse|combined`.

`combined` currently means: **L1 + 0.05*MSE + 0.05*color-mean term** (no custom SSIM loss).

### Ablation (Transformer)

```bash
python ablation_transformer.py run --data_root data/images --epochs 80 --seed 42
python ablation_transformer.py summarize
```

### Inference

```bash
python infer.py --input_dir data/images/raw-890 --output_dir outputs/dncnn --ckpt checkpoints/dncnn_run/best.pt
python infer_tra.py --input_dir data/images/raw-890 --output_dir outputs/tf --ckpt checkpoints/tf_run/best.pt
```

### Evaluate (paired folders)

```bash
python evaluate_paired_outputs.py --pred_dir outputs/tf --ref_dir data/images/reference-890 --size 128
```

### Outputs per run

| File | Content |
|------|---------|
| `metrics.csv` | Losses, PSNR, SSIM; Transformer also val L1/MSE |
| `training_curves.png` | Plots (needs matplotlib) |
| `training_log.txt` | Text log |
| `run_config.json` | Hyperparameters |

```bash
python plot_metrics.py --csv results/tf_run/metrics.csv --out results/tf_run/training_curves.png
```

### Presentation tips

- **PSNR/SSIM:** full-reference; optional NR metrics (UIQM/UCIQE) for extension.  
- **DnCNN:** residual noise learning.  
- **Synthetic noise:** baseline without pairs; paired UIEB is stronger for enhancement.

### References

- Zhang et al., **DnCNN**.  
- Wang et al., **SSIM** (via scikit-image here).  
- Anwar & Barnes, **Real Image Denoising with Feature Attention**, ICCV 2019.

### License

Add a `LICENSE` file if you open-source (e.g. MIT).

---

## 中文

面向**水下图像增强**（例如 UIEB：raw → reference）的基线与实验，在验证集上报告 **PSNR / SSIM**。仓库结构适合常见课程要求：类 CNN 去噪/复原、可对比指标、每次训练产出清晰日志与配置。

> **课程背景**（约克 `pl1028.012` 一类）：任务说明通常要求 **DnCNN / U-Net** 与 **PSNR/SSIM**；综述文献（如 Raveendran et al., 2021）用于说明数据集与指标选型——**不是**逐表复现某篇论文的固定数字。

### 功能概览

| 组件 | 脚本 | 作用 |
|------|------|------|
| **DnCNN**（残差：`输出 = 原图 − 预测噪声`） | `train_dncnn.py` | 轻量 CNN 基线 |
| **PatchTransformerRestorer**（卷积 + Transformer + 可选 SE） | `train_transformer.py` | 混合结构模型 |
| 推理（DnCNN） | `infer.py` | 加载权重，批量推理 |
| 推理（Transformer） | `infer_tra.py` | 从 checkpoint 的 `args` 恢复结构 |
| 成对评测 | `evaluate_paired_outputs.py` | 与参考文件夹对比，平均 PSNR/SSIM |
| 消融批量实验 | `ablation_transformer.py` | 预设多组消融并汇总 CSV |
| 从 CSV 重画曲线 | `plot_metrics.py` | 训练时未装 matplotlib 时可后补 |

**指标：** 验证使用 `utils/metrics.py`——**[0,1]** 张量上 **`data_range=1`** 的 **PSNR**，**SSIM** 使用 `skimage.metrics.structural_similarity`（Wang et al., 2004）。

### 目录结构

与英文节相同；大文件见 **`.gitignore`**（`checkpoints/`、`results/`、`*.pt` 等），建议只提交代码与配置，权重另存 Release 或网盘。

### 环境安装

```bash
cd underwater_experiment
pip install -r requirements.txt
```

依赖见 `requirements.txt`：PyTorch、torchvision、numpy、Pillow、tqdm、scikit-image、matplotlib、opencv-python。

### 数据（推荐 UIEB 成对）

在 `data/images/` 下放置：

- `raw-890/` — 退化 / 水下输入  
- `reference-890/` — **文件名一一对应**的参考图  

脚本**自动识别**并学习 **raw → reference**。若无成对目录，可使用合成噪声（各训练脚本中的 `--force_synthetic`）。

### 训练 DnCNN

```bash
python train_dncnn.py --data_root data/images --epochs 50 --results_dir results/dncnn_run --save_dir checkpoints/dncnn_run
```

**断点续训：**

```bash
python train_dncnn.py --data_root data/images --resume checkpoints/dncnn_run/last.pt --epochs 20 --results_dir results/dncnn_run --save_dir checkpoints/dncnn_run
```

完整参数：`python train_dncnn.py --help`。

### 训练 Patch-Transformer

在 `--results_dir` 下保存 `last.pt`、**`best.pt`**（验证 PSNR 最佳）、`metrics.csv`、`training_log.txt`、`run_config.json`、`training_curves.png`。

```bash
python train_transformer.py --data_root data/images --epochs 80 --loss_type l1 --results_dir results/tf_run --save_dir checkpoints/tf_run --seed 42
```

常用参数：`--no_se`、`--unfold_stride half|full`、`--num_res_blocks N`、`--loss_type l1|mse|combined`。

其中 `combined` 当前定义为：**L1 + 0.05*MSE + 0.05*颜色均值项**（不含自定义 SSIM 损失）。

### 消融实验（Transformer）

```bash
python ablation_transformer.py run --data_root data/images --epochs 80 --seed 42
python ablation_transformer.py summarize
```

汇总文件：`results/ablation_transformer/ablation_summary.csv`。

### 推理

```bash
python infer.py --input_dir data/images/raw-890 --output_dir outputs/dncnn --ckpt checkpoints/dncnn_run/best.pt
python infer_tra.py --input_dir data/images/raw-890 --output_dir outputs/tf --ckpt checkpoints/tf_run/best.pt
```

### 评测（成对文件夹）

```bash
python evaluate_paired_outputs.py --pred_dir outputs/tf --ref_dir data/images/reference-890 --size 128
```

### 每次训练的输出

| 文件 | 内容 |
|------|------|
| `metrics.csv` | 各 epoch 损失、PSNR、SSIM；Transformer 另含 val L1/MSE |
| `training_curves.png` | 曲线（需 matplotlib） |
| `training_log.txt` | 文本日志 |
| `run_config.json` | 超参与路径 |

```bash
python plot_metrics.py --csv results/tf_run/metrics.csv --out results/tf_run/training_curves.png
```

### 报告 / 答辩提示

- **PSNR/SSIM：** 全参考指标，偏重像素一致性；主观水下色彩可辅以无参考指标（UIQM/UCIQE）。  
- **DnCNN：** 残差噪声学习。  
- **合成噪声：** 无配对数据时的基线；成对 UIEB 通常更贴近增强任务。  
- **U-Net：** 复原常用，换结构即可，训练流程类似。

### 参考文献

- Zhang 等，**DnCNN**（残差去噪）。  
- Wang 等，**SSIM**（本仓库经 scikit-image 实现）。  
- Anwar & Barnes，**Real Image Denoising with Feature Attention**，ICCV 2019。

### 开源许可

公开发布时建议添加 `LICENSE`（如 MIT）。

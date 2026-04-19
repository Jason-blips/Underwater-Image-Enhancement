"""Standard PSNR / SSIM for tensors in [0, 1], shape (N, C, H, W).

These functions are used for **logging and evaluation only** (not necessarily as
training loss). Definitions match common practice in CVPR/ICCV/ICLR restoration papers.

PSNR (peak signal-to-noise ratio)
---------------------------------
For each image pair, compute MSE over all channels and pixels, then::

    PSNR = 10 * log10(data_range**2 / MSE)

With images normalized to [0, 1], ``data_range = 1`` (equivalent to using uint8
[0, 255] with ``data_range = 255`` if MSE is computed in the same scale).

``psnr_batch`` returns the **mean of per-image PSNR** over the batch (macro average
over images). This matches how many papers report validation PSNR.

A small ``eps`` lower-bounds MSE so PSNR stays finite when MSE == 0 (numerical
convention only).

SSIM (structural similarity)
----------------------------
Implemented via ``skimage.metrics.structural_similarity`` (Wang et al., 2004),
with **channel-wise** processing (``channel_axis=2``) and ``data_range=1.0``.
This is the usual multi-channel SSIM used in Python evaluation stacks.

For **training**, ``train_transformer.CombinedLoss`` may use a simplified
differentiable SSIM-like term; that value is **not** the same as ``ssim_batch``
here and must not be compared to logged ``val_ssim``.
"""

from __future__ import annotations

import numpy as np
import torch


def psnr_batch(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    data_range: float = 1.0,
    eps: float = 1e-8,
) -> float:
    """
    Mean PSNR over batch: for each sample i, MSE_i = mean((pred_i - target_i)^2),
    PSNR_i = 10 * log10(data_range^2 / max(MSE_i, eps)), then mean_i PSNR_i.

    ``pred`` and ``target`` must be ``[0, 1]`` floats; use ``data_range=1.0``.
    """
    if data_range <= 0:
        raise ValueError("data_range must be positive")
    mse = torch.mean((pred - target) ** 2, dim=(1, 2, 3))
    mse = torch.clamp(mse, min=eps)
    dr2 = data_range * data_range
    psnr = 10.0 * torch.log10(dr2 / mse)
    return float(psnr.mean().item())


def ssim_batch(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    data_range: float = 1.0,
) -> float:
    """
    Mean SSIM over batch using scikit-image's implementation (Wang et al., 2004),
    per image, then averaged. SSIM is symmetric in (ref, pred); we pass
    reference ``target`` first to match ``skimage`` conventions.
    """
    from skimage.metrics import structural_similarity as ssim_fn

    pred_np = pred.detach().cpu().numpy()
    tgt_np = target.detach().cpu().numpy()
    scores = []
    for i in range(pred_np.shape[0]):
        x_pred = np.transpose(pred_np[i], (1, 2, 0))
        y_ref = np.transpose(tgt_np[i], (1, 2, 0))
        scores.append(
            ssim_fn(y_ref, x_pred, channel_axis=2, data_range=data_range)
        )
    return float(np.mean(scores))

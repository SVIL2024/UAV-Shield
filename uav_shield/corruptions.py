"""Official natural corruption and bidirectional adversarial operators."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def apply_gaussian_noise(x: torch.Tensor, sigma: float = 0.20) -> torch.Tensor:
    """Add isotropic Gaussian noise on normalized [-1, 1] frames."""
    return torch.clamp(x + torch.randn_like(x) * sigma, -1.0, 1.0)


def apply_horizontal_blur(x: torch.Tensor, kernel_size: int = 9) -> torch.Tensor:
    """Apply zero-padded 1 x kernel_size horizontal box motion blur."""
    pad = kernel_size // 2
    kernel = torch.ones((x.shape[1], 1, 1, kernel_size), device=x.device, dtype=x.dtype) / float(kernel_size)
    return torch.clamp(F.conv2d(x, kernel, padding=(0, pad), groups=x.shape[1]), -1.0, 1.0)


def deterministic_30pct_mask(video_idx: int, frame_idx: int) -> bool:
    """Deterministic ~30% per-frame schedule matching the benchmark evaluation."""
    return ((video_idx * 73856093) ^ (frame_idx * 19349663)) % 10 < 3


def bidirectional_wb_fgsm(
    model: nn.Module,
    x: torch.Tensor,
    labels: torch.Tensor,
    eps_01: float = 4.0 / 255.0,
) -> torch.Tensor:
    """Bidirectional white-box FGSM on the differentiable raw anomaly score e_t.

    Suppresses raw anomaly score on anomalous frames (y=1) and inflates it on normal frames (y=0).
    eps_01 = 4/255 on [0, 1] corresponds to 8/255 on normalized [-1, 1] inputs.
    """
    eps_m11 = eps_01 * 2.0
    x_adv = x.detach().clone().requires_grad_(True)
    raw_scores, _ = model(x_adv)
    # (1 - 2*y): +1 for normal (y=0, maximize e_t), -1 for anomalous (y=1, minimize e_t)
    direction = (1.0 - 2.0 * labels.float().to(x.device))
    loss = (direction * raw_scores).sum()
    loss.backward()
    perturbed = torch.clamp(x + eps_m11 * x_adv.grad.sign(), -1.0, 1.0)
    return perturbed.detach()

"""Shared differentiable 2D-FFT Gaussian low-pass front-end (Spectral-Shield)."""

import torch


def spectral_lowpass(x: torch.Tensor, cutoff_ratio: float = 0.40) -> torch.Tensor:
    """Apply an isotropic differentiable 2D-FFT Gaussian low-pass filter per channel.

    Args:
        x: Input tensor of shape (B, C, H, W) normalized to [-1, 1].
        cutoff_ratio: Cutoff parameter c in cycles/pixel (c <= 0 disables filtering).

    Returns:
        Filtered tensor clipped to [-1, 1] with the same shape as x.
    """
    if cutoff_ratio is None or cutoff_ratio <= 0.0:
        return x
    _, _, H, W = x.shape
    fft = torch.fft.rfft2(x.float(), norm="ortho")
    fy = torch.fft.fftfreq(H, device=x.device).view(-1, 1)
    fx = torch.fft.rfftfreq(W, device=x.device).view(1, -1)
    radius = torch.sqrt(fy ** 2 + fx ** 2)
    sigma = cutoff_ratio * 0.5
    mask = torch.exp(-0.5 * (radius / (sigma + 1e-8)) ** 2).view(1, 1, H, -1)
    filtered = torch.fft.irfft2(fft * mask, s=(H, W), norm="ortho")
    return torch.clamp(filtered, -1.0, 1.0)

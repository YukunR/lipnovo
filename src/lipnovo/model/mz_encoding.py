"""Continuous m/z encodings for peak embeddings.

Two interchangeable schemes (config ``model.mz_encoding``):

``fourier`` (default)
    Multi-scale sinusoidal features of the scalar m/z over a geometric spread of
    wavelengths, à la Casanovo (Yilmaz et al., 2022). Parameter-free, projected
    into ``d_model`` by the caller. Good inductive bias for a physical quantity.

``rope``
    Rotary encoding applied *inside* attention, with the rotation angle driven by
    the continuous m/z value (not a token index). No published precedent for m/z,
    provided as a benchmarkable alternative.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class FourierMZ(nn.Module):
    """Sinusoidal features of a scalar (m/z) -> ``dim`` vector.

    Uses ``dim/2`` sine and ``dim/2`` cosine components with wavelengths spaced
    geometrically in ``[min_wavelength, max_wavelength]``.
    """

    def __init__(self, dim: int, min_wavelength: float = 1e-3,
                 max_wavelength: float = 1e4) -> None:
        super().__init__()
        assert dim % 2 == 0, "FourierMZ dim must be even"
        n = dim // 2
        # angular frequencies omega_k; lambda from max..min geometrically
        k = torch.arange(n, dtype=torch.float32)
        wavelengths = max_wavelength * (min_wavelength / max_wavelength) ** (k / max(n - 1, 1))
        omega = 2 * math.pi / wavelengths
        self.register_buffer("omega", omega, persistent=False)
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: (...,) scalar values -> (..., dim)."""
        ang = x.unsqueeze(-1) * self.omega  # (..., n)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


def build_rope_cache(mz: torch.Tensor, head_dim: int, base: float = 1.0):
    """Rotary cos/sin tables driven by continuous m/z values.

    Parameters
    ----------
    mz : (B, L) float
        Per-peak m/z (and 0 for conditioning tokens).
    head_dim : int
        Per-head dimension (must be even).
    base : float
        Scales the m/z before computing angles (m/z are large; ``base`` tunes the
        effective wavelength range).

    Returns
    -------
    cos, sin : (B, L, head_dim)
    """
    assert head_dim % 2 == 0
    half = head_dim // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32,
                                               device=mz.device) / half))
    ang = (mz * base).unsqueeze(-1) * inv_freq  # (B, L, half)
    cos = torch.cos(ang).repeat_interleave(2, dim=-1)
    sin = torch.sin(ang).repeat_interleave(2, dim=-1)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embedding to ``x`` (B, H, L, Dh) with cos/sin (B, L, Dh)."""
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    rot = torch.stack((-x2, x1), dim=-1).flatten(-2)
    return x * cos + rot * sin

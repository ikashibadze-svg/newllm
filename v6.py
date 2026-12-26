"""V6 local-drift / global-tension / macroscopic-projection reference solver.

This concrete realization uses the periodic incompressible-vector-field case:
local drift creates a tentative velocity field; divergence is the global
constraint violation; a spectral Poisson solve creates the tension potential;
subtracting its gradient projects the whole field onto div(u)=0.
"""
from __future__ import annotations

import torch


def _wave_numbers(h: int, w: int, device, dtype):
    """Periodic spectral wave numbers; set even-grid Nyquist derivatives to zero."""
    fy = 2.0 * torch.pi * torch.fft.fftfreq(h, device=device, dtype=dtype)
    fx = 2.0 * torch.pi * torch.fft.fftfreq(w, device=device, dtype=dtype)
    if h % 2 == 0:
        fy[h // 2] = 0
    if w % 2 == 0:
        fx[w // 2] = 0
    return torch.meshgrid(fy, fx, indexing="ij")


def divergence(field: torch.Tensor) -> torch.Tensor:
    """Spectral periodic-grid divergence for field shape (2, H, W)."""
    if field.ndim != 3 or field.shape[0] != 2:
        raise ValueError("field must have shape (2, H, W)")
    _, h, w = field.shape
    ky, kx = _wave_numbers(h, w, field.device, field.dtype)
    u_hat = torch.fft.fft2(field[0])
    v_hat = torch.fft.fft2(field[1])
    return torch.fft.ifft2(1j * kx * u_hat + 1j * ky * v_hat).real


def spectral_poisson(rhs: torch.Tensor) -> torch.Tensor:
    """Solve Laplacian(phi)=rhs on a periodic grid, with zero-mean gauge."""
    if rhs.ndim != 2:
        raise ValueError("rhs must have shape (H, W)")
    h, w = rhs.shape
    ky, kx = _wave_numbers(h, w, rhs.device, rhs.dtype)
    lap_symbol = -(kx.square() + ky.square())
    rhs_hat = torch.fft.fft2(rhs)
    phi_hat = torch.zeros_like(rhs_hat)
    nonzero = lap_symbol != 0
    phi_hat[nonzero] = rhs_hat[nonzero] / lap_symbol[nonzero]
    # k=0 is fixed to zero; periodic Poisson has a gauge freedom.
    return torch.fft.ifft2(phi_hat).real


def gradient_periodic(phi: torch.Tensor) -> torch.Tensor:
    """Spectral gradient, shape (2,H,W)."""
    h, w = phi.shape
    ky, kx = _wave_numbers(h, w, phi.device, phi.dtype)
    phi_hat = torch.fft.fft2(phi)
    gx = torch.fft.ifft2(1j * kx * phi_hat).real
    gy = torch.fft.ifft2(1j * ky * phi_hat).real
    return torch.stack((gx, gy), dim=0)


def local_drift(state: torch.Tensor, drift: torch.Tensor) -> torch.Tensor:
    if state.shape != drift.shape:
        raise ValueError("state and drift must have identical shapes")
    return state + drift


def macroscopic_projection(tentative: torch.Tensor):
    """Return projected field, tension potential, and residual divergence.

    Solves Δphi=div(tentative), then P(u)=u-grad(phi).
    """
    residual = divergence(tentative)
    phi = spectral_poisson(residual)
    projected = tentative - gradient_periodic(phi)
    return projected, phi, divergence(projected)


def v6_step(state: torch.Tensor, drift: torch.Tensor):
    tentative = local_drift(state, drift)
    return macroscopic_projection(tentative)


def iterate(state: torch.Tensor, drift_fn, steps: int = 20, tolerance: float = 1e-6):
    """Apply x[n+1]=P(A(x[n])) until fixed-point residual is small."""
    current = state
    history = []
    for _ in range(steps):
        drift = drift_fn(current)
        next_state, phi, residual = v6_step(current, drift)
        delta = torch.linalg.vector_norm(next_state - current).item()
        violation = torch.linalg.vector_norm(residual).item()
        history.append({"delta": delta, "constraint_residual": violation})
        current = next_state
        if delta <= tolerance and violation <= tolerance:
            break
    return current, history

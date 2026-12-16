"""
Local Fourier analysis of MgNet's smoothers ([2]{Section 11.3.1}; smoothing property [2]{Section 11.6.2}).

Convolutions are stencils, so the linear part of a smoothing step can be analysed in Fourier space
as for a discretised PDE. The operator A and the correction convolution B of a level have symbols
A^(theta), B^(theta) (C x C complex matrices for C channels). In evaluation mode a batch
normalisation is an affine map whose linear part is the diagonal D = weight / sqrt(running_var + eps).
Treating every ReLU as the identity (i.e. linearising around inputs where all units are active), the
error of one Jacobi-type step u <- u + w S(f - A u) is multiplied by

    M^(theta) = I - w D_B B^(theta) D_A A^(theta).

The smoothing factor is the largest spectral radius of M^(theta) over the high frequencies
max(|theta_1|, |theta_2|) >= pi / 2, which the coarse grid cannot represent; the asymptotic factor is
the largest over all frequencies. A factor below 1 means the step damps those error components.

References as in mgnet.model: [2] Hackbusch, Iterative Solution of Large Sparse Systems of Equations.
"""

import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from mgnet.model import MGNet

__all__ = ('stencil', 'symbol', 'amplification', 'smoothing_analysis', 'model_smoothing_analysis')


def stencil(operator: nn.Module, channels: int, radius: int = 2) -> torch.Tensor:
    """
    Stencil of a translation-invariant linear operator (stride 1), from its impulse responses.

    :param operator: Maps (N, channels, H, W) to (N, C_out, H, W), e.g. a 3x3 convolution or a
        PositiveDefiniteOperator (whose stencil is 5x5)
    :param channels: Number of input channels
    :param radius: Largest stencil offset; 1 for 3x3 kernels, 2 for compositions of two of them
    :return: S with shape (C_out, channels, 2 radius + 1, 2 radius + 1), (A u)(x) = sum_d S[:, :, d] u(x - d),
        in double precision on the operator's device
    """
    size = 4 * radius + 1
    centre = 2 * radius
    param = next(operator.parameters())
    deltas = torch.zeros(channels, channels, size, size, device=param.device, dtype=param.dtype)
    deltas[torch.arange(channels), torch.arange(channels), centre, centre] = 1
    with torch.no_grad():
        response = operator(deltas)  # (channels in, C_out, size, size)
    window = response[:, :, centre - radius : centre + radius + 1, centre - radius : centre + radius + 1]
    return window.permute(1, 0, 2, 3).detach().double()


def symbol(s: torch.Tensor, thetas: torch.Tensor) -> torch.Tensor:
    """
    Fourier symbols sum_d S[:, :, d] exp(-i theta . d) of a stencil at the given frequencies.

    :param s: Stencil (C_out, C_in, 2r + 1, 2r + 1)
    :param thetas: Frequencies (n, 2)
    :return: Symbols (n, C_out, C_in), complex
    """
    radius = s.shape[-1] // 2
    thetas = thetas.to(s.device)
    offsets = torch.arange(-radius, radius + 1, dtype=torch.float64, device=s.device)
    phase_y = torch.exp(-1j * thetas[:, 0, None] * offsets[None, :])  # (n, k)
    phase_x = torch.exp(-1j * thetas[:, 1, None] * offsets[None, :])
    return torch.einsum('oiyx,ny,nx->noi', s.to(torch.complex128), phase_y, phase_x)


def _bn_diagonal(bn: nn.BatchNorm2d) -> torch.Tensor:
    scale = bn.weight.detach() / torch.sqrt(bn.running_var + bn.eps)
    return torch.diag(scale.double()).to(torch.complex128)


def _grid(n: int, device: torch.device | str = 'cpu') -> torch.Tensor:
    theta = -math.pi + 2 * math.pi * (torch.arange(n, dtype=torch.float64, device=device) + 0.5) / n
    t1, t2 = torch.meshgrid(theta, theta, indexing='ij')
    return torch.stack([t1.flatten(), t2.flatten()], dim=1)


def amplification(steps: List[nn.Module], thetas: torch.Tensor) -> torch.Tensor:
    """
    Linearised error amplification M^(theta) of consecutive Jacobi-type steps of one level.

    Each step needs A, B, batch_normA, batch_normB and step_factor() (MGBlockJacobiSmoother,
    MGBlockDampedJacobiSmoother, MGBlockChebyshevSmoothingSmoother).
    """
    channels = steps[0].B.in_channels
    radius = 2 if hasattr(steps[0].A, 'C') else 1
    a_hat = symbol(stencil(steps[0].A, steps[0].A.weight.shape[1], radius), thetas)
    eye = torch.eye(a_hat.shape[-1], dtype=torch.complex128, device=a_hat.device)
    total = eye.expand(len(thetas), -1, -1)
    for step in steps:
        if not hasattr(step, 'step_factor'):
            raise TypeError(f'{type(step).__name__} is not a one-step Jacobi-type smoother')
        b_hat = symbol(stencil(step.B, channels, 1), thetas)
        w = float(step.step_factor())
        m = eye - w * (
            _bn_diagonal(step.batch_normB) @ b_hat @ _bn_diagonal(step.batch_normA) @ a_hat
        )
        total = m @ total
    return total


def smoothing_analysis(steps: List[nn.Module], n: int = 32) -> Dict[str, float]:
    """
    Smoothing and asymptotic factors of a level's steps, per step and for all of them.

    :param steps: The level's smoothers, in order
    :param n: Frequencies per dimension
    The analysis runs on the smoothers' device (including the eigenvalues).
    :return: 'smoothing' (max spectral radius over high frequencies, all steps), 'asymptotic' (over all
        frequencies), and the same per step averaged geometrically ('smoothing_per_step',
        'asymptotic_per_step'); 'smoothing_norm', the largest singular value of the product over the
        high frequencies (the worst one-pass amplification of a high-frequency mode, at least
        'smoothing'), and 'smoothing_norm_per_step', its geometric mean per step
    """
    thetas = _grid(n, device=steps[0].B.weight.device)
    high = thetas.abs().max(dim=1).values >= math.pi / 2
    product = amplification(steps, thetas)
    radius = torch.linalg.eigvals(product).abs().max(dim=1).values
    norm = torch.linalg.matrix_norm(product, ord=2)
    smoothing = float(radius[high].max())
    smoothing_norm = float(norm[high].max())
    asymptotic = float(radius.max())
    k = len(steps)
    return {
        'smoothing': smoothing,
        'asymptotic': asymptotic,
        'smoothing_per_step': smoothing ** (1 / k),
        'asymptotic_per_step': asymptotic ** (1 / k),
        'smoothing_norm': smoothing_norm,
        'smoothing_norm_per_step': smoothing_norm ** (1 / k),
    }


def model_smoothing_analysis(model: MGNet, n: int = 32) -> List[Optional[Dict[str, float]]]:
    """
    smoothing_analysis of every level's (pre-)smoothers; None for a level without them or with a
    smoother that is not a one-step Jacobi-type smoother. The model should be in evaluation mode.
    """
    out = []
    for layer in model.mg_blocks:
        steps = [m for m in layer if hasattr(m, 'B') and hasattr(m, 'step_factor')]
        smoothers = [m for m in layer if hasattr(m, 'A') and hasattr(m, 'B')]
        out.append(smoothing_analysis(steps, n) if steps and len(steps) == len(smoothers) else None)
    return out

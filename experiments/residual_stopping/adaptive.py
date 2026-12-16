"""
Residual-guided adaptive smoothing for MgNet (Jacobi or minimal residual smoother).

`forward` runs a trained `mgnet.model.MGNet` level by level and exposes what the library's
`forward` keeps hidden: the residual r = f - A u after every smoothing step. With it, it can

- stop smoothing a level per input once ||r_k|| / ||r_0|| <= tau (evaluation only),
- truncate every level to a given number of steps (uniform truncation, or random during training),
- return the residual norms for the contraction penalty.

The residual that decides stopping is the one the next step (or the restriction) needs anyway,
so the stopping rule adds one norm per step and no convolution.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import torch
from torch import Tensor

from mgnet.model import (
    MGBlockJacobiSmoother,
    MGBlockMinimalResidualSmoother,
    MGBlockProjection,
    MGBlockRestriction,
    MGNet,
)

SMOOTHERS = (MGBlockJacobiSmoother, MGBlockMinimalResidualSmoother)


@dataclass
class LevelStats:
    """Per-input statistics of one grid level."""

    # Residual norms ||r_0||, ||r_1||, ... (one column per step that ran for anyone), shape (B, k + 1).
    norms: Tensor
    # Number of smoothing steps each input ran, shape (B,).
    steps: Tensor
    # Spatial size (height * width) of the level, for the cost model.
    pixels: int


@dataclass
class ForwardResult:
    logits: Tensor
    levels: List[LevelStats] = field(default_factory=list)


def _residual_norm(r: Tensor) -> Tensor:
    return r.float().flatten(1).norm(dim=1)


def forward(
    model: MGNet,
    x: Tensor,
    *,
    tau: Optional[float] = None,
    steps: Optional[Sequence[int]] = None,
    limits: Optional[Tensor] = None,
    min_steps: int = 0,
    trajectory: Optional[list] = None,
) -> ForwardResult:
    """
    Run `model` and return its logits and per-level residual statistics.

    :param model: An MGNet built with the Jacobi or the minimal residual smoother. The minimal residual
        step updates the residual by its recurrence r <- r - alpha A d, which costs one A per step,
        as the Jacobi step's r = f - A u does; an input that has stopped gets alpha = 0
    :param x: Input images
    :param tau: Stop smoothing an input on a level once ||r_k|| / ||r_0|| <= tau (eval mode only)
    :param steps: Maximum number of smoothing steps per level (default: all of them)
    :param limits: Per-input maximum number of steps, shape (B, levels): the shuffled-allocation control
    :param min_steps: Steps every input runs on every level before the stopping rule applies
    :param trajectory: If given, a dict per level is appended with the level's data f, iterates u_0..u_k
        and residuals r_0..r_k (detached), for the frequency audit
    :return: The logits and the statistics of every level
    """
    if tau is not None and model.training:
        raise ValueError('per-input stopping needs eval mode: batch statistics would mix the inputs')
    f = model.maxpool(model.relu(model.bn1(model.conv1(x))))
    batch, _, height, width = f.shape
    u = f.new_zeros((batch, model.n_chan_u, height, width))
    result = ForwardResult(logits=f)
    for level, layer in enumerate(model.mg_blocks):
        smoothers = [m for m in layer if isinstance(m, SMOOTHERS)]
        projection = next((m for m in layer if isinstance(m, MGBlockProjection)), None)
        restriction = next((m for m in layer if isinstance(m, MGBlockRestriction)), None)
        A = smoothers[0].A
        r = f - A(u)
        r0 = _residual_norm(r)
        norms = [r0]
        us, rs = ([u.detach()], [r.detach()]) if trajectory is not None else (None, None)
        active = torch.ones(batch, dtype=torch.bool, device=x.device)
        done = torch.zeros(batch, dtype=torch.long, device=x.device)
        limit = len(smoothers) if steps is None else min(len(smoothers), steps[level])
        for i, smoother in enumerate(smoothers[:limit]):
            if tau is not None and i >= min_steps:
                active = active & (norms[-1] > tau * r0)
            if limits is not None:
                active = active & (limits[:, level] > i)
            if (tau is not None or limits is not None) and not bool(active.any()):
                break
            du = torch.relu(smoother.batch_normB(smoother.B(torch.relu(smoother.batch_normA(r)))))
            masked = tau is not None or limits is not None
            if isinstance(smoother, MGBlockMinimalResidualSmoother):
                q = A(du)
                alpha = (r * q).flatten(1).sum(1) / (q * q).flatten(1).sum(1).clamp_min(smoother.eps)
                if masked:
                    alpha = alpha * active.to(alpha.dtype)
                alpha = alpha.view(-1, 1, 1, 1)
                u = u + alpha * du
                r = r - alpha * q
            else:
                u = torch.where(active[:, None, None, None], u + du, u) if masked else u + du
                r = f - A(u)
            done = done + active.long()
            norms.append(_residual_norm(r))
            if trajectory is not None:
                us.append(u.detach())
                rs.append(r.detach())
        if trajectory is not None:
            trajectory.append({'A': A, 'f': f.detach(), 'u': us, 'r': rs})
        result.levels.append(LevelStats(norms=torch.stack(norms, dim=1), steps=done, pixels=f.shape[2] * f.shape[3]))
        if projection is not None and restriction is not None:
            # Same as MGBlockProjection + MGBlockRestriction, reusing r = f - A u instead of recomputing A u.
            u_coarse = torch.relu(projection.batch_norm(projection.pi(u)))
            f = torch.relu(restriction.batch_norm(restriction.R(r) + restriction.A_l(u_coarse)))
            u = u_coarse
    u = torch.flatten(model.avgpool(u), start_dim=1)
    result.logits = model.fc(u)
    return result


def contraction_penalty(levels: List[LevelStats], gamma: float) -> Tensor:
    """
    Hinge penalty on smoothing steps that do not shrink the residual by at least `gamma`.

    Each step k of each level contributes max(0, ||r_{k+1}|| / ||r_k|| - gamma), averaged over
    inputs, steps and levels. The ratio is scale-free, so the network cannot satisfy it by
    shrinking f or u.

    :param levels: Statistics from `forward` (training mode, no stopping)
    :param gamma: Contraction factor each step should reach
    :return: The penalty, a scalar
    """
    terms = []
    for level in levels:
        n = level.norms
        if n.shape[1] < 2:
            continue
        ratio = n[:, 1:] / (n[:, :-1] + 1e-6)
        terms.append(torch.relu(ratio - gamma).mean())
    return torch.stack(terms).mean()


def level_costs(model: MGNet, image_size: int = 32) -> dict:
    """
    Multiply-accumulate counts of the network's parts at batch size 1.

    A level that runs k steps computes A u k + 1 times (r_0 ... r_k, the last one reused by the
    restriction) and B k times, for the fixed-depth network and the adaptive one alike.

    :return: `fixed` (stem, transfers, classifier) and `per_level` entries with the cost of A and B
    """
    c_u, c_f = model.n_chan_u, model.n_chan_f
    stem = model.conv1.in_channels * c_f * 9 * image_size * image_size
    size = image_size // 2  # after the max pool
    fixed = stem
    per_level = []
    for level, layer in enumerate(model.mg_blocks):
        pixels = size * size
        per_level.append({'A': c_u * c_f * 9 * pixels, 'B': c_f * c_u * 9 * pixels, 'pixels': pixels})
        if any(isinstance(m, MGBlockRestriction) for m in layer):
            coarse = (size // 2) * (size // 2)
            fixed += c_u * c_u * 9 * coarse  # Pi
            fixed += c_f * c_f * 9 * coarse  # R
            fixed += c_u * c_f * 9 * coarse  # A_{l+1} u_{l+1}
            size //= 2
    fixed += model.fc.in_features * model.fc.out_features
    return {'fixed': fixed, 'per_level': per_level}


def macs_per_input(costs: dict, levels: List[LevelStats]) -> Tensor:
    """Multiply-accumulates each input used, from the steps it ran on every level."""
    total = torch.full_like(levels[0].steps, costs['fixed'], dtype=torch.float64)
    for cost, level in zip(costs['per_level'], levels):
        k = level.steps.to(torch.float64)
        total = total + (k + 1) * cost['A'] + k * cost['B']
    return total

"""
MGNet model in PyTorch.

This code is based on
[1] `MgNet: A Unified Framework of Multigrid and Convolutional Neural Network` by Juncai He, Jinchao Xu
[2] `Iterative Solution of Large Sparse Systems of Equations` by Wolfgang Hackbusch, 2nd ed., Springer 2016
[3] `Optimal polynomial smoothers for multigrid V-cycles` by James Lottes

LICENSE:
    MIT License
    Copyright (c) 2022 AKJ7
"""

import math
from typing import List, Optional, Tuple, Any
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.hub import load_state_dict_from_url
import logging

__all__ = ('mgnet', 'MGNet', 'default_device')

MODEL_URLS = {'mgnet': 'https://download.pytorch.org/models/'}
logger = logging.getLogger(__name__)


def default_device() -> torch.device:
    """
    Get the device to train and run on: the available accelerator (an Intel GPU through XPU,
    an NVIDIA GPU through CUDA, Apple's MPS, ...), else the CPU.

    XPU needs PyTorch's XPU build (`uv sync --group xpu`); the default build only has CUDA.
    :return: The accelerator's device, or the CPU
    """
    try:
        accelerator = torch.accelerator.current_accelerator(check_available=True)
    except (AttributeError, TypeError):  # PyTorch without torch.accelerator or its check_available argument
        if torch.cuda.is_available():
            accelerator = torch.device('cuda')
        elif hasattr(torch, 'xpu') and torch.xpu.is_available():
            accelerator = torch.device('xpu')
        else:
            accelerator = None
    return accelerator if accelerator is not None else torch.device('cpu')


def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):
    """
    Create a convolutional 3x3 kernel without any padding
    :param in_planes: Input channel count
    :param out_planes: Output channel count
    :param stride: Horizontal shift
    :param groups: Groups
    :param dilation: Dilation
    :return:
    """
    return nn.Conv2d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=dilation,
        groups=groups,
        bias=False,
        dilation=dilation,
    )


def conv1x1(in_planes, out_planes, stride=1):
    """
    Create a convolutional 1x1 kernel without any padding
    :param in_planes: Input channel count
    :param out_planes: Output channel count
    :param stride: Horizontal shift
    :param groups: Groups
    :param dilation: Dilation
    :return:
    """
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class MGBlockJacobiSmoother(nn.Module):
    """
    Smoother based on the Jacobi algorithm.

    Refer to [2]{Section 3.2.2} or [1]{6}
    """

    # A step that carries no state to the next one, so a level's steps can run in reverse order
    # (MGNet's symmetric_post).
    REVERSIBLE = True

    def step_factor(self) -> torch.Tensor | float:
        """Factor of the correction S(r) in u <- u + factor * S(r) (for the Fourier analysis)"""
        return 1.0

    def __init__(self, A: nn.Conv2d, n_chan_f: int, n_chan_u: int, index: int = 0):
        super().__init__()
        self.A = A
        self.B = nn.Conv2d(n_chan_f, n_chan_u, kernel_size=3, padding=1, stride=1, bias=False)  # B
        self.batch_normA = nn.BatchNorm2d(num_features=A.weight.size(0))
        self.batch_normB = nn.BatchNorm2d(num_features=self.B.weight.size(0))

    def forward(
        self, x: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u, _, f = x
        out = f - self.A(u)
        out = torch.relu(self.batch_normA(out))
        out = u + torch.relu(self.batch_normB(self.B(out)))
        out = (out, out, f)
        return out


class MGBlockDampedJacobiSmoother(MGBlockJacobiSmoother):
    """
    Smoother based on the Damped Jacobi algorithm.

    The acceleration is for a simple 2-level smoother optimal
    only when it is set to 1.

    The acceleration is kept between 0 and 1 by a sigmoid, and its value is learned. It scales
    the correction after the batch normalization: scaling before it would have no effect, since
    batch normalization divides out any positive factor.

    See: [2]{Sections 5.2 and 5.2.2}
    """

    def __init__(self, A: nn.Conv2d, n_chan_f: int, n_chan_u: int, index: int = 0):
        super().__init__(A, n_chan_f=n_chan_f, n_chan_u=n_chan_u, index=index)
        self.acceleration = nn.Parameter(torch.ones((1, 1)))

    def forward(
        self, x: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u, _, f = x
        out = f - self.A(u)
        out = torch.relu(self.batch_normA(out))
        out = u + self.acceleration.sigmoid() * torch.relu(self.batch_normB(self.B(out)))
        out = (out, out, f)
        return out

    def step_factor(self) -> torch.Tensor:
        return self.acceleration.sigmoid().reshape(())


class MGMultiStepLayer(nn.Module):
    """
    One Jacobi-like step of the multistep smoother, applied to one earlier iterate.
    """

    def __init__(self, A: nn.Conv2d, batch_normA: nn.BatchNorm2d, n_chan_f: int, n_chan_u: int):
        super().__init__()
        self.A = A
        self.batch_normA = batch_normA
        self.B_i_j = nn.Conv2d(n_chan_f, n_chan_u, kernel_size=3, padding=1, stride=1, bias=False)  # B
        self.batch_normB = nn.BatchNorm2d(num_features=self.B_i_j.weight.size(0))

    def forward(self, u: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        out = f - self.A(u)
        out = torch.relu(self.batch_normA(out))
        out = u + torch.relu(self.batch_normB(self.B_i_j(out)))
        return out


class MGBlockMultiStepSmoother(nn.Module):
    """
    Multistep (semi-iterative) smoother.

    The i-th smoothing step of a level combines a step from each of the i + 1 iterates of that
    level so far: u^{i+1} = sum_j c_j S_j(u^j), with the weights c = softmax(coef) summing to 1.
    The iterates are passed along in the middle element of the tuple; a tensor there (from the
    network's input or from a restriction) starts a new history.

    Refer to [2]{Section 8.2.1} or [1]{6}
    """

    def __init__(self, A: nn.Conv2d, n_chan_f: int, n_chan_u: int, index: int):
        super().__init__()
        batch_normA = nn.BatchNorm2d(num_features=A.weight.size(0))
        n_layer = index + 1
        self.steps = nn.ModuleList(
            MGMultiStepLayer(A, batch_normA, n_chan_f=n_chan_f, n_chan_u=n_chan_u) for _ in range(n_layer)
        )
        # Zeros give equal weights at the start; softmax keeps them positive and summing to 1.
        self.coef = nn.Parameter(torch.zeros(n_layer))

    def forward(
        self, x: Tuple[torch.Tensor, torch.Tensor | List[torch.Tensor], torch.Tensor]
    ) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor]:
        u, history, f = x
        if not isinstance(history, list):
            history = [u]
        history = history[-len(self.steps) :]
        weights = torch.softmax(self.coef, dim=0)
        out = torch.zeros_like(u)
        for weight, step, u_j in zip(weights, self.steps, history):
            out = out + weight * step(u_j, f)
        return out, history + [out], f


class MGBlockChebyshevSmoother(nn.Module):
    """
    Two-step (Chebyshev-like semi-iterative) smoother:
    u^{k+1} = w (u^k + S(f - A u^k)) + (1 - w) u^{k-1}.

    With w = 1 (its initial value) it is the Jacobi smoother. The first step of a level has no
    earlier iterate, so u^{k-1} = u^k there.

    Each step learns its own, unconstrained w, so the steps do not follow the Chebyshev
    recurrence; MGBlockChebyshevPolySmoother does.

    Refer to [2]{Sections 2.2.8 and 8.3.8 (two-step iterations)} or [1]{6}
    """

    def __init__(self, A: nn.Conv2d, n_chan_f: int, n_chan_u: int, index: int = 0):
        super().__init__()
        self.A = A
        self.B = nn.Conv2d(n_chan_f, n_chan_u, kernel_size=3, padding=1, stride=1, bias=False)
        self.batch_normA = nn.BatchNorm2d(num_features=A.weight.size(0))
        self.batch_normB = nn.BatchNorm2d(num_features=self.B.weight.size(0))
        self.w = nn.Parameter(torch.ones(1))

    def forward(
        self, x: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u, u_old, f = x
        out = f - self.A(u)
        out = torch.relu(self.batch_normA(out))
        w = self.weight()
        out = w * (u + torch.relu(self.batch_normB(self.B(out)))) + (1 - w) * u_old
        out = (out, u, f)
        return out

    def weight(self) -> torch.Tensor:
        return self.w


class MGBlockBoundedChebyshevSmoother(MGBlockChebyshevSmoother):
    """
    MGBlockChebyshevSmoother with its factor kept in (0, 2): w = 2 sigmoid(a), starting at w = 1
    (the Jacobi smoother).

    The two-step iteration is stable for w in (0, 2). Below 1 it damps the step towards the
    previous iterate, above 1 it extrapolates. Weight decay on `a` pulls w towards 1, not 0.
    """

    def __init__(self, A: nn.Conv2d, n_chan_f: int, n_chan_u: int, index: int = 0):
        super().__init__(A, n_chan_f=n_chan_f, n_chan_u=n_chan_u, index=index)
        del self.w
        self.a = nn.Parameter(torch.zeros(1))

    def weight(self) -> torch.Tensor:
        return 2 * torch.sigmoid(self.a)


class MGBlockChebyshev4Smoother(nn.Module):
    """
    Fourth-kind Chebyshev polynomial smoother (Lottes, "Optimal polynomial smoothers for
    multigrid V-cycles", [3]):
        d^0 = 4/3 S(r^0),
        d^i = (2i - 1) / (2i + 3) d^{i-1} + (8i + 4) / (2i + 3) S(r^i),   u^{i+1} = u^i + d^i,
    with S the Jacobi-type correction of MGBlockJacobiSmoother standing in for the scaled
    preconditioner M^{-1} / lambda_max. For a linear S whose spectrum lies in (0, 1], k steps
    reduce lambda * error by a factor 1 / (2k + 1) uniformly: a smoother that needs no lower
    eigenvalue bound and no learned schedule.

    The previous correction d^{i-1} travels in the middle element of the tuple. The first step of
    a level (index 0) ignores it, so it also restarts after a restriction or for post-smoothing.
    Batch normalization in S can rescale the constants; the momentum factors (2i - 1) / (2i + 3)
    are what make it a fourth-kind Chebyshev iteration.
    """

    def __init__(self, A: nn.Conv2d, n_chan_f: int, n_chan_u: int, index: int = 0):
        super().__init__()
        self.A = A
        self.B = nn.Conv2d(n_chan_f, n_chan_u, kernel_size=3, padding=1, stride=1, bias=False)
        self.batch_normA = nn.BatchNorm2d(num_features=A.weight.size(0))
        self.batch_normB = nn.BatchNorm2d(num_features=self.B.weight.size(0))
        self.index = index

    @staticmethod
    def coefficients(index: int) -> Tuple[float, float]:
        """(momentum, correction) factors of step `index`"""
        if index == 0:
            return 0.0, 4.0 / 3.0
        return (2 * index - 1) / (2 * index + 3), (8 * index + 4) / (2 * index + 3)

    def forward(
        self, x: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u, d_old, f = x
        correction = torch.relu(self.batch_normB(self.B(torch.relu(self.batch_normA(f - self.A(u))))))
        momentum, scale = self.coefficients(self.index)
        d = scale * correction if self.index == 0 else momentum * d_old + scale * correction
        return u + d, d, f


class MGBlockMinimalResidualSmoother(nn.Module):
    """
    Minimal-residual smoother: the Jacobi-type correction d = S(r) with, per input, the step
    length that minimizes the new residual:
        q = A d,   alpha = <r, q> / <q, q>,   u <- u + alpha d,   r <- r - alpha q.
    Since alpha = 0 is admissible, ||f - A u|| never grows (in exact arithmetic), whatever S has
    learned; alpha may be negative or below 1, so the step can change sign or damp.

    A is linear without bias, so the new residual is r - alpha q exactly. It travels to the
    level's next step in the middle element of the tuple, which therefore computes A only once
    (on d), like the Jacobi smoother. The first step of a level (index 0) computes r = f - A u.

    [2]{Section 9.4} uses the residual r itself as the search direction; this smoother uses the learned
    correction S(r) instead, as the gradient method does with other basic iterations in [2]{Section 9.2.4}.
    The monotone decrease of ||r|| holds either way; [2]{Theorem 9.28} adds a convergence rate when
    A + A^H > 0.
    """

    def __init__(self, A: nn.Conv2d, n_chan_f: int, n_chan_u: int, index: int = 0, eps: float = 1e-12):
        super().__init__()
        self.A = A
        self.B = nn.Conv2d(n_chan_f, n_chan_u, kernel_size=3, padding=1, stride=1, bias=False)
        self.batch_normA = nn.BatchNorm2d(num_features=A.weight.size(0))
        self.batch_normB = nn.BatchNorm2d(num_features=self.B.weight.size(0))
        self.index = index
        self.eps = eps

    def forward(
        self, x: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u, r, f = x
        if self.index == 0:
            r = f - self.A(u)
        d = torch.relu(self.batch_normB(self.B(torch.relu(self.batch_normA(r)))))
        q = self.A(d)
        alpha = (r * q).flatten(1).sum(1) / (q * q).flatten(1).sum(1).clamp_min(self.eps)
        alpha = alpha.view(-1, *([1] * (u.dim() - 1)))
        return u + alpha * d, r - alpha * q, f


class MGBlockRedBlackGaussSeidelSmoother(nn.Module):
    """
    Red-black (checkerboard) Gauss-Seidel-type smoother: one step updates the red pixels
    ((i + j) even) from the current residual, recomputes the residual, then updates the black
    pixels from it, so the black update sees the new red values. Both half-steps use the same
    correction S (shared B and batch normalizations), so it has the parameters of the Jacobi
    smoother and twice its convolutions.

    It is exact Gauss-Seidel ordering for a 5-point stencil only: the learned 3x3 convolutions also
    couple diagonal neighbours, which have the same colour.

    Refer to [2]{Section 3.2.3 (chequer-board Gauss-Seidel) and Fig. 1.2}
    """

    REVERSIBLE = True

    def __init__(self, A: nn.Conv2d, n_chan_f: int, n_chan_u: int, index: int = 0):
        super().__init__()
        self.A = A
        self.B = nn.Conv2d(n_chan_f, n_chan_u, kernel_size=3, padding=1, stride=1, bias=False)
        self.batch_normA = nn.BatchNorm2d(num_features=A.weight.size(0))
        self.batch_normB = nn.BatchNorm2d(num_features=self.B.weight.size(0))

    @staticmethod
    def red_mask(u: torch.Tensor) -> torch.Tensor:
        """1 on the red pixels ((i + j) even) of u's grid, 0 on the black ones, shape (1, 1, H, W)"""
        height, width = u.shape[-2:]
        i = torch.arange(height, device=u.device)[:, None]
        j = torch.arange(width, device=u.device)[None, :]
        return ((i + j) % 2 == 0).to(u.dtype)[None, None]

    def forward(
        self, x: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u, _, f = x
        red = self.red_mask(u)
        for mask in (red, 1 - red):
            correction = torch.relu(self.batch_normB(self.B(torch.relu(self.batch_normA(f - self.A(u))))))
            u = u + mask * correction
        return u, u, f


class ChebyshevSchedule(nn.Module):
    """
    Extrapolation factors of the Chebyshev semi-iteration on one grid level.

    For a base iteration whose spectral radius is at most rho (real eigenvalues in [-rho, rho]),
    the Chebyshev semi-iteration u^{k+1} = w_{k+1} (u^k + S(f - A u^k)) + (1 - w_{k+1}) u^{k-1}
    uses
        w_1 = 1,  w_2 = 2 / (2 - rho^2),  w_{k+1} = 1 / (1 - rho^2 w_k / 4),
    which makes the error after k steps T_k(T / rho) / T_k(1 / rho) times the initial one, T_k the
    Chebyshev polynomial of degree k: the smallest maximum over [-rho, rho] of any polynomial
    method. All factors lie in [1, 2) and follow from rho alone, which is learned as
    rho = sigmoid(logit_rho), so it stays in (0, 1).

    One schedule is shared by all smoothers of a level (pre- and post-smoothing).

    These are the factors sigma_m of the three-term recursion [2]{(8.31)} for the spectral interval
    [-rho, rho] ([2]{Conclusion 8.27(a) and Exercise 8.28(b)}): an optimal polynomial for the error.
    [2]{Section 11.8.1} points out that a smoother should minimise ||A P(S)|| instead, which
    MGBlockChebyshev4Smoother does ([3]).

    Refer to [2]{Section 8.3.4}
    """

    def __init__(self, rho: float = 0.5):
        super().__init__()
        if not 0.0 < rho < 1.0:
            raise ValueError(f'rho must be in (0, 1), got {rho}')
        self.logit_rho = nn.Parameter(torch.logit(torch.tensor(float(rho))))

    @property
    def rho(self) -> torch.Tensor:
        return torch.sigmoid(self.logit_rho)

    def omega(self, step: int) -> torch.Tensor:
        """
        Extrapolation factor of step `step` (0 for the first step of a level, whose factor is 1)
        """
        rho2 = self.rho.square()
        w = torch.ones((), dtype=rho2.dtype, device=rho2.device)
        for k in range(step):
            w = 2 / (2 - rho2) if k == 0 else 1 / (1 - rho2 * w / 4)
        return w


class MGBlockChebyshevPolySmoother(nn.Module):
    """
    Chebyshev semi-iterative smoother whose extrapolation factors follow the Chebyshev recurrence:
    u^{k+1} = w_{k+1} (u^k + S(f - A u^k)) + (1 - w_{k+1}) u^{k-1},
    with S the Jacobi-type correction of MGBlockJacobiSmoother and w_{k+1} from the level's
    ChebyshevSchedule. The level's steps thus form a Chebyshev polynomial, with one learned
    spectral bound rho per level instead of one free factor per step.

    The first step of a level (or of its post-smoothing) has w_1 = 1 and is a Jacobi step. Since
    S is nonlinear (batch normalization and ReLU), the polynomial's optimality holds for its
    linear part only.

    Refer to [2]{Section 8.3.4} or [1]{6}
    """

    # MGNet creates one per level and passes it to each of that level's smoothers as level_state.
    LEVEL_STATE = ChebyshevSchedule

    def __init__(
        self,
        A: nn.Conv2d,
        n_chan_f: int,
        n_chan_u: int,
        index: int = 0,
        level_state: Optional[ChebyshevSchedule] = None,
    ):
        super().__init__()
        self.A = A
        self.B = nn.Conv2d(n_chan_f, n_chan_u, kernel_size=3, padding=1, stride=1, bias=False)
        self.batch_normA = nn.BatchNorm2d(num_features=A.weight.size(0))
        self.batch_normB = nn.BatchNorm2d(num_features=self.B.weight.size(0))
        self.index = index
        self.schedule = level_state if level_state is not None else ChebyshevSchedule()

    def forward(
        self, x: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u, u_old, f = x
        out = torch.relu(self.batch_normA(f - self.A(u)))
        out = u + torch.relu(self.batch_normB(self.B(out)))
        if self.index > 0:
            w = self.schedule.omega(self.index).to(out.dtype)
            out = w * out + (1 - w) * u_old
        return out, u, f


class MGBlockChebyshevSmoothingSmoother(MGBlockJacobiSmoother):
    """
    Smoothing-optimal polynomial smoother ([2]{Section 11.8.1, Theorem 11.63}): the nu steps of a
    level are damped Jacobi-type steps u <- u + w_mu S(f - A u) with the fixed factors
        w_mu = (1 + cos(pi / (2 nu + 2))) / (cos(pi / (2 nu + 2)) - cos((2 mu + 1) pi / (2 nu + 2))),
    mu = 1, ..., nu. For a linear S = I - A / ||A|| they give the polynomial P_nu that minimises
    ||A P_nu(S)||, the residual after smoothing, rather than the error, with
    ||A P_nu(S)|| <= eta(nu) ||A||, eta(nu) = O(1 / (nu + 1)^2).

    Unlike the error-optimal Chebyshev polynomials of [2]{Section 8.3}, which the section warns
    against for smoothing, these factors need no spectral bound and have no learned parameter.
    The steps run in increasing order of w_mu (the product is the same in any order for a linear S).
    """

    # MGNet passes the number of steps of the level as n_steps.
    NEEDS_STEP_COUNT = True

    def __init__(self, A: nn.Module, n_chan_f: int, n_chan_u: int, index: int = 0, n_steps: int = 1):
        super().__init__(A, n_chan_f=n_chan_f, n_chan_u=n_chan_u, index=index)
        if not 0 <= index < n_steps:
            raise ValueError(f'index {index} must be in [0, n_steps = {n_steps})')
        self.index = index
        self.n_steps = n_steps
        self.omega = self.factors(n_steps)[n_steps - 1 - index]

    @staticmethod
    def factors(nu: int) -> List[float]:
        """w_1, ..., w_nu of [2]{Theorem 11.63}, decreasing"""
        c = math.cos(math.pi / (2 * nu + 2))
        return [(1 + c) / (c - math.cos((2 * mu + 1) * math.pi / (2 * nu + 2))) for mu in range(1, nu + 1)]

    def step_factor(self) -> float:
        return self.omega

    def forward(
        self, x: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u, _, f = x
        out = torch.relu(self.batch_normA(f - self.A(u)))
        out = u + self.omega * torch.relu(self.batch_normB(self.B(out)))
        return out, out, f


class ChebyshevIntervalSchedule(nn.Module):
    """
    Chebyshev semi-iteration for a general spectral interval sigma(M) in [a, b], a < b < 1
    ([2]{Section 8.3.4, recursion (8.31)}):
        y^1 = y^0 + theta S(r^0),
        y^m = sigma_m (y^{m-1} + theta S(r^{m-1})) + (1 - sigma_m) y^{m-2},
    with the damping theta = 2 / (2 - a - b) of the base step and
        sigma_1 = 2,  sigma_m = 4 / (4 - c^2 sigma_{m-1}),  c = (Gamma - gamma) / (Gamma + gamma),
    gamma = 1 - b, Gamma = 1 - a. Unlike the symmetric interval of ChebyshevSchedule, the interval
    may extend below -1 (a base step that overshoots), and theta < 1 then damps it.

    a and b are learned through gamma = softplus(p) > 0 and Gamma = gamma + softplus(q) > gamma.
    The default [-0.5, 0.5] starts as ChebyshevSchedule(0.5). One schedule is shared per level.
    """

    def __init__(self, a: float = -0.5, b: float = 0.5):
        super().__init__()
        if not a < b < 1:
            raise ValueError(f'need a < b < 1, got a = {a}, b = {b}')
        inverse_softplus = lambda y: math.log(math.expm1(y))
        self.p = nn.Parameter(torch.tensor(inverse_softplus(1 - b)))
        self.q = nn.Parameter(torch.tensor(inverse_softplus(b - a)))

    def gammas(self) -> Tuple[torch.Tensor, torch.Tensor]:
        gamma = F.softplus(self.p)
        return gamma, gamma + F.softplus(self.q)

    def interval(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """(a, b)"""
        gamma, Gamma = self.gammas()
        return 1 - Gamma, 1 - gamma

    def damping(self) -> torch.Tensor:
        gamma, Gamma = self.gammas()
        return 2 / (gamma + Gamma)

    def omega(self, step: int) -> torch.Tensor:
        """Extrapolation factor sigma of step `step` (0 for the first step, whose factor is 1)"""
        gamma, Gamma = self.gammas()
        c2 = ((Gamma - gamma) / (Gamma + gamma)).square()
        if step == 0:
            return torch.ones_like(c2)
        sigma = 2 * torch.ones_like(c2)
        for _ in range(step):
            sigma = 4 / (4 - c2 * sigma)
        return sigma


class MGBlockChebyshevIntervalSmoother(nn.Module):
    """
    Chebyshev semi-iterative smoother for a learned spectral interval [a, b] per level
    (ChebyshevIntervalSchedule): u^{k+1} = sigma_{k+1} (u^k + theta S(f - A u^k)) + (1 - sigma_{k+1}) u^{k-1}.

    The damping theta lets it express both damping (theta < 1, which a free two-step smoother
    learns on MgNet) and Chebyshev extrapolation. It is still an error-optimal polynomial; see
    [2]{Section 11.8.1} and MGBlockChebyshevSmoothingSmoother for the smoothing-optimal one.

    Refer to [2]{Section 8.3.4}
    """

    LEVEL_STATE = ChebyshevIntervalSchedule

    def __init__(
        self,
        A: nn.Module,
        n_chan_f: int,
        n_chan_u: int,
        index: int = 0,
        level_state: Optional[ChebyshevIntervalSchedule] = None,
    ):
        super().__init__()
        self.A = A
        self.B = nn.Conv2d(n_chan_f, n_chan_u, kernel_size=3, padding=1, stride=1, bias=False)
        self.batch_normA = nn.BatchNorm2d(num_features=A.weight.size(0))
        self.batch_normB = nn.BatchNorm2d(num_features=self.B.weight.size(0))
        self.index = index
        self.schedule = level_state if level_state is not None else ChebyshevIntervalSchedule()

    def forward(
        self, x: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u, u_old, f = x
        correction = torch.relu(self.batch_normB(self.B(torch.relu(self.batch_normA(f - self.A(u))))))
        out = u + self.schedule.damping().to(u.dtype) * correction
        if self.index > 0:
            sigma = self.schedule.omega(self.index).to(out.dtype)
            out = sigma * out + (1 - sigma) * u_old
        return out, u, f


class PositiveDefiniteOperator(nn.Module):
    """
    A grid operator whose symmetric part is positive definite:
        A u = eps u + C^T (C u) + K u - K^T u,
    with C and K learned 3x3 convolutions and C^T, K^T their adjoints (transposed convolutions).
    Then <u, A u> = eps ||u||^2 + ||C u||^2 > 0 for u != 0, i.e. A + A^T > 0: the assumption under
    which the minimal residual iteration converges with a fixed rate ([2]{Theorem 9.28}) and Richardson
    or Jacobi-type steps converge for a small enough step ([2]{Chapter 3}). A is invertible, so the
    coarsest-grid system can be solved exactly.

    eps = exp(log_eps) > 0 is learned. It maps n channels to n channels, so MGNet needs
    n_chan_u = n_chan_f with it. It costs four convolutions per application instead of one.
    """

    def __init__(self, channels: int, eps: float = 0.1):
        super().__init__()
        self.C = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.K = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.log_eps = nn.Parameter(torch.tensor(math.log(eps)))

    @property
    def weight(self) -> torch.Tensor:
        """A weight whose first dimension is the number of output channels, as for nn.Conv2d"""
        return self.C.weight

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        symmetric = F.conv_transpose2d(self.C(u), self.C.weight, padding=1)
        skew = self.K(u) - F.conv_transpose2d(u, self.K.weight, padding=1)
        return self.log_eps.exp() * u + symmetric + skew


class MGCoarseSolver(nn.Module):
    """
    Exact solution of the coarsest-grid system A_0 u = f ([2]{(11.33a)}), instead of smoothing.

    The operator is assembled as a dense (C H W) x (C H W) matrix by applying A_0 to the unit
    vectors (256 unknowns for 64 channels on the 2x2 grid of a 32x32 image), then solved per input.
    With a PositiveDefiniteOperator A_0 is invertible and the system is solved directly. A plain
    convolution may be singular (and maps n_chan_u to n_chan_f channels), so it gets the
    regularised least-squares solution (M^T M + delta I) u = M^T f, delta = 1e-4 trace(M^T M) / n.
    Gradients flow through the solve into A_0.
    """

    def __init__(self, A: nn.Module, n_chan_u: int, exact: bool, max_unknowns: int = 8192):
        super().__init__()
        self.A = A
        self.n_chan_u = n_chan_u
        self.exact = exact
        self.max_unknowns = max_unknowns

    def matrix(self, height: int, width: int, device: torch.device) -> torch.Tensor:
        n = self.n_chan_u * height * width
        if n > self.max_unknowns:
            raise ValueError(f'the coarsest grid has {n} unknowns, more than max_unknowns = {self.max_unknowns}')
        dtype = next(self.A.parameters()).dtype
        basis = torch.eye(n, device=device, dtype=dtype).view(n, self.n_chan_u, height, width)
        return self.A(basis).flatten(1).T  # column j is A e_j

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        height, width = f.shape[-2:]
        M = self.matrix(height, width, f.device)
        dtype = torch.promote_types(M.dtype, torch.float32)  # at least single precision for the solve
        M = M.to(dtype)
        b = f.flatten(1).to(dtype).T
        if self.exact:
            u = torch.linalg.solve(M, b)
        else:
            normal = M.T @ M
            delta = 1e-4 * normal.diagonal().mean()
            identity = torch.eye(normal.shape[0], device=f.device, dtype=dtype)
            u = torch.linalg.solve(normal + delta * identity, M.T @ b)
        return u.T.reshape(f.shape[0], self.n_chan_u, height, width).to(f.dtype)


class MGBlockProjection(nn.Module):
    """
    Projection of the solution u onto the coarser grid (Pi^{l+1}_l in [1]).

    This goes from fine to coarse. It keeps the fine-grid u in the middle element for the
    restriction of f. In a V-, W- or F-cycle, MGBlockProlongation brings the coarse-grid
    correction back.

    It plays the part of the coarse approximation x~_{l-1} in the nonlinear two-grid method of
    [2]{Section 11.9.5.3}.

    Refer to [2]{Sections 11.1.4 and 11.9.5.3} and [1]{Chapter 6}
    """

    def __init__(self, n_chan_u: int):
        super().__init__()
        self.pi = nn.Conv2d(n_chan_u, n_chan_u, kernel_size=3, padding=1, stride=2, bias=False)
        self.batch_norm = nn.BatchNorm2d(num_features=n_chan_u)

    def forward(
        self, x: Tuple[torch.Tensor, torch.Tensor | List[torch.Tensor], torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u, _, f = x
        u_coarse = torch.relu(self.batch_norm(self.pi(u)))
        return u_coarse, u, f


class MGBlockRestriction(nn.Module):
    """
    Restriction of the data: f^{l+1} = R (f^l - A^l u^l) + A^{l+1} u^{l+1}.

    Its output carries the coarse u as the previous iterate as well, so the next level's
    smoothers start a fresh history.

    With b~_{l-1} = A^{l+1} u^{l+1}, this is the coarse right-hand side of the nonlinear two-grid
    method of [2]{Section 11.9.5.3} with s = 1.

    Refer to [2]{Sections 11.1.4 and 11.9.5.3} and [1]{6}
    """

    def __init__(
        self,
        A_old: nn.Module,
        n_chan_u: int,
        n_chan_f: int,
        A_next: Optional[nn.Module] = None,
        coarse_scaling: bool = False,
    ):
        """
        :param A_old: The operator of this (finer) level
        :param A_next: The operator of the coarser level (default: a new 3x3 convolution)
        :param coarse_scaling: Learn the scaling s of [2]{Section 11.9.5.3}:
            f^{l+1} = s R (f^l - A^l u^l) + A^{l+1} u^{l+1}, with s = exp(log_s) starting at 1
        """
        super().__init__()
        self.A_old = A_old
        self.R = nn.Conv2d(n_chan_f, n_chan_f, kernel_size=3, padding=1, stride=2, bias=False)  # R
        if A_next is None:
            A_next = nn.Conv2d(n_chan_u, n_chan_f, kernel_size=3, padding=1, stride=1, bias=False)
        self.A_l = A_next  # A_{l+1}
        self.batch_norm = nn.BatchNorm2d(n_chan_f)
        self.log_s = nn.Parameter(torch.zeros(())) if coarse_scaling else None

    def scale(self) -> Optional[torch.Tensor]:
        """The scaling s, or None without coarse scaling"""
        return None if self.log_s is None else self.log_s.exp()

    def forward(
        self, x: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u_coarse, u_fine, f = x
        restricted = self.R(f - self.A_old(u_fine))
        s = self.scale()
        if s is not None:
            restricted = s * restricted
        f = torch.relu(self.batch_norm(restricted + self.A_l(u_coarse)))
        return u_coarse, u_coarse, f


class MGBlockProlongation(nn.Module):
    """
    Prolongation of the coarse-grid correction onto the finer grid (P^l_{l+1}):
    u^l <- u^l + P (u^{l+1} - Pi u^l).

    The coarse level starts from u^{l+1,0} = Pi u^l and solves for the full coarse solution, as in
    a full approximation scheme: the restriction already gives it the right-hand side
    f^{l+1} = R (f^l - A^l u^l) + A^{l+1} u^{l+1,0}. Only the change u^{l+1} - u^{l+1,0} is
    prolonged. P is a learned transposed convolution; it is linear and has no normalization, since
    the correction is signed and should shrink to zero as the coarse problem is solved.

    This is the coarse-grid correction x <- x - p (xi - x~) / s of the nonlinear two-grid method in
    [2]{Section 11.9.5.3}, with s = 1 and x~ = Pi u^l (MGNet's coarse_scaling learns s).

    Refer to [2]{Sections 11.1.3, 11.1.5 and 11.9.5.3}

    With `tied_to` set to the restriction's R, P = R^T: the prolongation is the adjoint of the
    restriction, the standard choice r = p* of [2]{Sections 11.1.4 and 11.7} (it needs
    n_chan_u = n_chan_f). With `A` given, the correction is optimally damped per input
    ([2]{Section 11.8.2}): u <- u + lambda P e with lambda = <r, A P e> / <A P e, A P e>, r = f - A u,
    which minimises the new residual. (11.94) minimises the energy norm instead, which needs A > 0.
    """

    def __init__(
        self,
        n_chan_u: int,
        tied_to: Optional[nn.Conv2d] = None,
        A: Optional[nn.Module] = None,
        eps: float = 1e-12,
    ):
        super().__init__()
        if tied_to is None:
            self.P = nn.ConvTranspose2d(n_chan_u, n_chan_u, kernel_size=3, padding=1, stride=2, bias=False)
        else:
            self.P = None
            self.R = tied_to
        self.A = A
        self.eps = eps

    def prolong(self, x: torch.Tensor, size: Tuple[int, int] | torch.Size) -> torch.Tensor:
        """P x on a fine grid of the given (height, width)"""
        if self.P is not None:
            return self.P(x, output_size=list(size))
        output_padding = [s - (2 * n - 1) for s, n in zip(size, x.shape[-2:])]
        return F.conv_transpose2d(x, self.R.weight, stride=2, padding=1, output_padding=output_padding)

    def forward(
        self, u_fine: torch.Tensor, correction: torch.Tensor, f: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        c = self.prolong(correction, u_fine.shape[-2:])
        if self.A is None:
            return u_fine + c
        if f is None:
            raise ValueError('a damped coarse-grid correction needs the right-hand side f')
        r = f - self.A(u_fine)
        q = self.A(c)
        lam = (r * q).flatten(1).sum(1) / (q * q).flatten(1).sum(1).clamp_min(self.eps)
        return u_fine + lam.view(-1, *([1] * (c.dim() - 1))) * c


class MGNet(nn.Module):

    SUPPORTED_SMOOTHERS = {
        'jacobi': MGBlockJacobiSmoother,
        'multistep': MGBlockMultiStepSmoother,
        'chebyshev': MGBlockChebyshevSmoother,
        'chebyshev_poly': MGBlockChebyshevPolySmoother,
        'chebyshev_bounded': MGBlockBoundedChebyshevSmoother,
        'chebyshev4': MGBlockChebyshev4Smoother,
        'minimal_residual': MGBlockMinimalResidualSmoother,
        'red_black_gs': MGBlockRedBlackGaussSeidelSmoother,
        'damped_jacobi': MGBlockDampedJacobiSmoother,
        'chebyshev_smoothing': MGBlockChebyshevSmoothingSmoother,
        'chebyshev_interval': MGBlockChebyshevIntervalSmoother,
    }

    # 'down': smooth and restrict from the finest to the coarsest grid only, as in [1]; the
    # classifier reads the coarsest u. 'v', 'w', 'f': full multigrid cycles that return to the
    # finest grid; the classifier reads the finest u. 'fmg': nested iteration ([2]{Section 11.5}):
    # solve on the coarsest grid, then prolong and run a V-cycle on every finer level.
    SUPPORTED_CYCLES = ('down', 'v', 'w', 'f', 'fmg')
    SUPPORTED_OPERATORS = ('conv', 'positive')

    def __init__(
        self,
        smoother: nn.Module,
        n_iter: List[int],
        n_chan_u: int,
        n_chan_f: int,
        in_channels: int,
        n_classes: int,
        norm_layer: Optional[torch.nn.Module] = None,
        cycle: str = 'down',
        n_post_iter: Optional[List[int]] = None,
        n_cycles: int = 1,
        operator: str = 'conv',
        coarse_solve: bool = False,
        damped_correction: bool = False,
        tie_prolongation: bool = False,
        symmetric_post: bool = False,
        coarse_scaling: bool = False,
    ) -> None:
        """
        Instantiate a MGNet model ... Obviously, the model should be moved onto the appropriate device.
        :param smoother: Class of the smoother to use
        :param n_iter: Number of (pre-)smoothing iterations per level, finest first
        :param n_chan_u: Number of features channels
        :param n_chan_f: Number of data channels
        :param in_channels: Number of image channels
        :param n_classes: Number of classes
        :param norm_layer: Module to use to create normalization
        :param cycle: 'down' (the MgNet of [1]), or a 'v', 'w' or 'f' multigrid cycle
        :param n_post_iter: Post-smoothing iterations per level except the coarsest, for the
            cycles (default: n_iter without its last entry)
        :param n_cycles: Number of cycles to run, each starting from the last one's solution;
            they share their weights (cycles only; for 'fmg', V-cycles after the nested iteration)
        :param operator: 'conv' (a 3x3 convolution per level) or 'positive' (PositiveDefiniteOperator,
            A + A^T > 0; needs n_chan_u = n_chan_f)
        :param coarse_solve: Solve the coarsest-grid system exactly (MGCoarseSolver) instead of
            smoothing; n_iter[-1] must be 0
        :param damped_correction: Optimally damp each coarse-grid correction (cycles only)
        :param tie_prolongation: Prolongation P = R^T, the restriction's adjoint (cycles only; needs
            n_chan_u = n_chan_f)
        :param symmetric_post: Post-smooth with the level's pre-smoothers in reverse order, the
            adjoint smoother of a symmetric multigrid method ([2]{Section 11.7}); no post-smoothing
            parameters (cycles only; smoothers whose steps carry no state)
        :param coarse_scaling: Learn the scaling s of the nonlinear coarse-grid correction
            ([2]{Section 11.9.5.3}) per level (cycles only)
        """
        super(MGNet, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self.norm_layer = norm_layer
        self.n_chan_u = n_chan_u
        self.n_chan_f = n_chan_f
        self.conv1 = nn.Conv2d(in_channels, self.n_chan_f, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = norm_layer(self.n_chan_f)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.numb_blocks = len(n_iter)
        self.iter = n_iter
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(self.n_chan_u, n_classes)
        self._smoother = smoother
        if cycle not in self.SUPPORTED_CYCLES:
            raise ValueError(f'unknown cycle {cycle!r}, expected one of {self.SUPPORTED_CYCLES}')
        if n_cycles < 1 or (cycle == 'down' and n_cycles != 1):
            raise ValueError(f'n_cycles must be 1 for the down cycle and at least 1 otherwise, got {n_cycles}')
        if cycle == 'down' and n_post_iter is not None:
            raise ValueError('n_post_iter needs a v, w or f cycle')
        if operator not in self.SUPPORTED_OPERATORS:
            raise ValueError(f'unknown operator {operator!r}, expected one of {self.SUPPORTED_OPERATORS}')
        square = n_chan_u == n_chan_f
        if operator == 'positive' and not square:
            raise ValueError('a positive definite operator needs n_chan_u = n_chan_f')
        if coarse_solve and n_iter[-1] != 0:
            raise ValueError('coarse_solve replaces the coarsest smoothing: n_iter[-1] must be 0')
        cycle_options = {
            'damped_correction': damped_correction,
            'tie_prolongation': tie_prolongation,
            'symmetric_post': symmetric_post,
            'coarse_scaling': coarse_scaling,
        }
        for name, enabled in cycle_options.items():
            if enabled and cycle == 'down':
                raise ValueError(f'{name} needs a v, w, f or fmg cycle')
        if tie_prolongation and not square:
            raise ValueError('tie_prolongation needs n_chan_u = n_chan_f')
        if symmetric_post and (n_post_iter is not None or not getattr(smoother, 'REVERSIBLE', False)):
            raise ValueError('symmetric_post needs a smoother whose steps carry no state, and no n_post_iter')
        self.cycle = cycle
        self.n_cycles = n_cycles
        self.operator = operator
        self.symmetric_post = symmetric_post
        self.mg_blocks = nn.Sequential()
        A = self._make_operator()
        level_operators, level_states = [], []
        for l, smooth_count in enumerate(n_iter):
            last_layer = l == (len(n_iter) - 1)
            level_operators.append(A)
            # Smoothers with a LEVEL_STATE (the Chebyshev schedule) share one per level.
            level_state = self._smoother.LEVEL_STATE() if hasattr(self._smoother, 'LEVEL_STATE') else None
            level_states.append(level_state)
            layer, A_l_1 = self._make_layer(
                self.n_chan_u,
                self.n_chan_f,
                smooth_count=smooth_count,
                A=A,
                only_smooth=last_layer,
                level_state=level_state,
                coarse_scaling=coarse_scaling,
            )
            A = A_l_1
            self.mg_blocks.add_module(f'layer{l}', layer)
        self.coarse_solver = (
            MGCoarseSolver(level_operators[-1], self.n_chan_u, exact=operator == 'positive') if coarse_solve else None
        )
        # Cycles only: post-smoothers and prolongations of every level but the coarsest. A 'down'
        # network has neither, so its parameters and state dict keys are unchanged.
        self.post_blocks = nn.ModuleList()
        self.prolongations = nn.ModuleList()
        if cycle != 'down':
            post = list(n_iter[:-1]) if n_post_iter is None else list(n_post_iter)
            if len(post) != len(n_iter) - 1:
                raise ValueError(f'n_post_iter needs {len(n_iter) - 1} entries (one per level but the coarsest)')
            self.post_iter = post
            for l, count in enumerate(post):
                if not symmetric_post:
                    self.post_blocks.append(
                        nn.Sequential(
                            *(
                                self._smoother(
                                    level_operators[l],
                                    n_chan_f=self.n_chan_f,
                                    n_chan_u=self.n_chan_u,
                                    index=i,
                                    **self._smoother_kwargs(level_states[l], count),
                                )
                                for i in range(count)
                            )
                        )
                    )
                self.prolongations.append(
                    MGBlockProlongation(
                        self.n_chan_u,
                        tied_to=self.mg_blocks[l][-1].R if tie_prolongation else None,
                        A=level_operators[l] if damped_correction else None,
                    )
                )

    @property
    def parameters_count(self) -> int:
        """
        Get the number of trainable parameters in the model
        :return: Trainable parameters count
        """
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    @property
    def loaded_device(self):
        """
        Get the device onto which the model is already loaded
        :return: Torch device used
        """
        return next(self.parameters()).device

    @staticmethod
    def supported_cycles() -> List[str]:
        """
        Get the available cycle types
        :return: Cycle types available
        """
        return list(MGNet.SUPPORTED_CYCLES)

    @staticmethod
    def supported_smoothers() -> List[str]:
        """
        Get the available Multigrid smoothers
        :return: Smoothers available
        """
        return list(MGNet.SUPPORTED_SMOOTHERS.keys())

    def _forward_impl(self, x: Tensor) -> Tensor:
        f = self.conv1(x)
        f = self.bn1(f)
        f = self.relu(f)
        f = self.maxpool(f)
        batch_size, _, height, width = f.shape
        u = f.new_zeros((batch_size, self.n_chan_u, height, width))
        if self.cycle == 'down':
            u, _, f_coarsest = self.mg_blocks((u, u, f))
            if self.coarse_solver is not None:
                u = self.coarse_solver(f_coarsest)
        elif self.cycle == 'fmg':
            u = self._nested_iteration(f)
            for _ in range(self.n_cycles - 1):
                u = self._cycle(0, u, f, 'v')
        else:
            for _ in range(self.n_cycles):
                u = self._cycle(0, u, f, self.cycle)
        u = self.avgpool(u)
        u = torch.flatten(u, start_dim=1)
        u = self.fc(u)
        return u

    def forward(self, x: Tensor) -> Tensor:
        return self._forward_impl(x)

    def _cycle(self, level: int, u: Tensor, f: Tensor, kind: str) -> Tensor:
        """
        One multigrid cycle on `level`, in full approximation scheme form.

        Pre-smooth, restrict to the coarser grid, cycle there (once for V, twice for W, an F-cycle
        then a V-cycle for F), prolong the coarse correction, post-smooth. The coarsest level only
        smooths; [2]{(11.33a)} solves exactly there instead. Every visit to a level reuses that level's
        smoothers.

        V and W are the multigrid iteration [2]{(11.33)} with gamma = 1 and gamma = 2, in the nonlinear
        form of [2]{Section 11.9.5.3}. The F-cycle is not described in [2].

        Refer to [2]{Section 11.4.1}
        :param level: Grid level, 0 being the finest
        :param u: Initial solution on this level
        :param f: Right-hand side on this level
        :param kind: 'v', 'w' or 'f'
        :return: The improved solution on this level
        """
        layer = self.mg_blocks[level]
        if level == self.numb_blocks - 1:
            if self.coarse_solver is not None:
                return self.coarse_solver(f)
            u, _, _ = layer((u, u, f))
            return u
        smoothers, transfer = layer[:-2], layer[-2:]
        u, _, _ = smoothers((u, u, f))
        u_coarse_start, _, f_coarse = transfer((u, u, f))
        s = transfer[-1].scale()
        u_coarse = u_coarse_start
        if kind == 'v':
            u_coarse = self._cycle(level + 1, u_coarse, f_coarse, 'v')
        elif kind == 'w':
            for _ in range(2):
                u_coarse = self._cycle(level + 1, u_coarse, f_coarse, 'w')
        elif kind == 'f':
            u_coarse = self._cycle(level + 1, u_coarse, f_coarse, 'f')
            u_coarse = self._cycle(level + 1, u_coarse, f_coarse, 'v')
        else:
            raise ValueError(f'unknown cycle {kind!r}')
        correction = u_coarse - u_coarse_start
        if s is not None:
            correction = correction / s
        u = self.prolongations[level](u, correction, f)
        post = nn.Sequential(*reversed(list(smoothers))) if self.symmetric_post else self.post_blocks[level]
        u, _, _ = post((u, u, f))
        return u

    def _nested_iteration(self, f: Tensor) -> Tensor:
        """
        Nested iteration ([2]{Section 11.5.2}; nonlinear form [2]{(11.102)}): restrict the data to
        every level (with u = 0), solve or smooth on the coarsest grid starting from 0, then on
        each finer level start from the prolonged coarse solution and run one V-cycle.
        """
        fs = [f]
        for level in range(self.numb_blocks - 1):
            restriction = self.mg_blocks[level][-1]
            fine = fs[-1]
            u_fine = fine.new_zeros((fine.shape[0], self.n_chan_u, *fine.shape[-2:]))
            coarse_size = [(n + 1) // 2 for n in fine.shape[-2:]]
            u_coarse = fine.new_zeros((fine.shape[0], self.n_chan_u, *coarse_size))
            fs.append(restriction((u_coarse, u_fine, fine))[2])
        coarsest = fs[-1]
        u = self._cycle(
            self.numb_blocks - 1, coarsest.new_zeros((coarsest.shape[0], self.n_chan_u, *coarsest.shape[-2:])), coarsest, 'v'
        )
        for level in reversed(range(self.numb_blocks - 1)):
            u = self.prolongations[level].prolong(u, fs[level].shape[-2:])
            u = self._cycle(level, u, fs[level], 'v')
        return u

    def _make_operator(self) -> nn.Module:
        if self.operator == 'positive':
            return PositiveDefiniteOperator(self.n_chan_u)
        return nn.Conv2d(self.n_chan_u, self.n_chan_f, kernel_size=3, stride=1, padding=1, bias=False)

    def _smoother_kwargs(self, level_state: Optional[nn.Module], n_steps: int) -> dict:
        kwargs = {} if level_state is None else {'level_state': level_state}
        if getattr(self._smoother, 'NEEDS_STEP_COUNT', False):
            kwargs['n_steps'] = n_steps
        return kwargs

    def _make_layer(
        self,
        n_chan_u: int,
        n_chan_f: int,
        smooth_count: int,
        A: nn.Conv2d,
        only_smooth: bool = False,
        level_state: Optional[nn.Module] = None,
        coarse_scaling: bool = False,
    ) -> Tuple[nn.Sequential, nn.Conv2d]:
        restriction_block = None
        layer = nn.Sequential()
        for i in range(smooth_count):
            block = self._smoother(
                A, n_chan_f=n_chan_f, n_chan_u=n_chan_u, index=i, **self._smoother_kwargs(level_state, smooth_count)
            )
            layer.append(block)
        if not only_smooth:
            projection_block = MGBlockProjection(n_chan_u)
            # A plain convolution is created inside the restriction, as before, so 'conv' networks keep
            # their parameter order and state dict keys.
            restriction_block = MGBlockRestriction(
                A,
                n_chan_u=n_chan_u,
                n_chan_f=n_chan_f,
                A_next=None if self.operator == 'conv' else self._make_operator(),
                coarse_scaling=coarse_scaling,
            )
            layer.append(projection_block)
            layer.append(restriction_block)
        A_l = None if restriction_block is None else restriction_block.A_l
        return layer, A_l


def _mgnet(*, arch: str, block, pretrained: bool, progress: bool, **kwargs: Any):
    model = MGNet(block, **kwargs)
    if pretrained:
        state_dict = load_state_dict_from_url(MODEL_URLS[arch], progress=progress)
        model.load_state_dict(state_dict)
    return model


def mgnet(smoother: str, pretrained=False, progress=True, **kwargs):
    """
    Create MGNet model from given smoother
    :param smoother: Name of the smoother from which to create the model
    :param pretrained: Fetch pretrained model from torchHub
    :param progress: Show download progress
    :param kwargs: See Keyword arguments

    :keyword Arguments
        * smoother*: Class of the smoother to use
        * n_iter*: Number of smoothing iterations
        * *n_chan_u*: Number of features channels
        * *n_chan_f*: Number of data channels
        * *in_channels*: Number of image channels
        * *n_classes*: Number of classes
        * *norm_layer*: Module to use to create normalization
        * *cycle*: 'down' (default, as in [1]), 'v', 'w' or 'f'
        * *n_post_iter*: Post-smoothing iterations per level except the coarsest (cycles only)
        * *n_cycles*: Number of weight-sharing cycles to run (cycles only)
        * *operator*: 'conv' (default) or 'positive' (A + A^T > 0)
        * *coarse_solve*: Solve the coarsest grid exactly (n_iter[-1] must be 0)
        * *damped_correction*, *tie_prolongation*, *symmetric_post*, *coarse_scaling*: cycle options,
          see MGNet
    :return: Instance of the constructed MGNet class
    """
    smoother_block = MGNet.SUPPORTED_SMOOTHERS.get(smoother)
    return _mgnet(arch=smoother, block=smoother_block, pretrained=pretrained, progress=progress, **kwargs)

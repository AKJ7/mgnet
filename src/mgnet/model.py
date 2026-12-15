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

from typing import List, Optional, Tuple, Any
import torch
import torch.nn as nn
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
    accelerator = torch.accelerator.current_accelerator(check_available=True)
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

    def __init__(self, A_old: nn.Conv2d, n_chan_u: int, n_chan_f: int):
        super().__init__()
        self.A_old = A_old
        self.R = nn.Conv2d(n_chan_f, n_chan_f, kernel_size=3, padding=1, stride=2, bias=False)  # R
        self.A_l = nn.Conv2d(n_chan_u, n_chan_f, kernel_size=3, padding=1, stride=1, bias=False)  # A_{l+1}
        self.batch_norm = nn.BatchNorm2d(n_chan_f)

    def forward(
        self, x: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u_coarse, u_fine, f = x
        f = torch.relu(self.batch_norm(self.R(f - self.A_old(u_fine)) + self.A_l(u_coarse)))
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
    [2]{Section 11.9.5.3}, with s = 1 and x~ = Pi u^l.

    Refer to [2]{Sections 11.1.3, 11.1.5 and 11.9.5.3}
    """

    def __init__(self, n_chan_u: int):
        super().__init__()
        self.P = nn.ConvTranspose2d(n_chan_u, n_chan_u, kernel_size=3, padding=1, stride=2, bias=False)

    def forward(self, u_fine: torch.Tensor, correction: torch.Tensor) -> torch.Tensor:
        return u_fine + self.P(correction, output_size=list(u_fine.shape[-2:]))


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
    }

    # 'down': smooth and restrict from the finest to the coarsest grid only, as in [1]; the
    # classifier reads the coarsest u. 'v', 'w', 'f': full multigrid cycles that return to the
    # finest grid; the classifier reads the finest u.
    SUPPORTED_CYCLES = ('down', 'v', 'w', 'f')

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
            they share their weights (cycles only)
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
        self.cycle = cycle
        self.n_cycles = n_cycles
        self.mg_blocks = nn.Sequential()
        A = nn.Conv2d(self.n_chan_u, self.n_chan_f, kernel_size=3, stride=1, padding=1, bias=False)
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
            )
            A = A_l_1
            self.mg_blocks.add_module(f'layer{l}', layer)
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
                self.post_blocks.append(
                    nn.Sequential(
                        *(
                            self._smoother(
                                level_operators[l],
                                n_chan_f=self.n_chan_f,
                                n_chan_u=self.n_chan_u,
                                index=i,
                                **self._level_kwargs(level_states[l]),
                            )
                            for i in range(count)
                        )
                    )
                )
                self.prolongations.append(MGBlockProlongation(self.n_chan_u))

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
            u, _, _ = self.mg_blocks((u, u, f))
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
            u, _, _ = layer((u, u, f))
            return u
        smoothers, transfer = layer[:-2], layer[-2:]
        u, _, _ = smoothers((u, u, f))
        u_coarse_start, _, f_coarse = transfer((u, u, f))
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
        u = self.prolongations[level](u, u_coarse - u_coarse_start)
        u, _, _ = self.post_blocks[level]((u, u, f))
        return u

    @staticmethod
    def _level_kwargs(level_state: Optional[nn.Module]) -> dict:
        return {} if level_state is None else {'level_state': level_state}

    def _make_layer(
        self,
        n_chan_u: int,
        n_chan_f: int,
        smooth_count: int,
        A: nn.Conv2d,
        only_smooth: bool = False,
        level_state: Optional[nn.Module] = None,
    ) -> Tuple[nn.Sequential, nn.Conv2d]:
        restriction_block = None
        layer = nn.Sequential()
        for i in range(smooth_count):
            block = self._smoother(A, n_chan_f=n_chan_f, n_chan_u=n_chan_u, index=i, **self._level_kwargs(level_state))
            layer.append(block)
        if not only_smooth:
            projection_block = MGBlockProjection(n_chan_u)
            restriction_block = MGBlockRestriction(A, n_chan_u=n_chan_u, n_chan_f=n_chan_f)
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
    :return: Instance of the constructed MGNet class
    """
    smoother_block = MGNet.SUPPORTED_SMOOTHERS.get(smoother)
    return _mgnet(arch=smoother, block=smoother_block, pretrained=pretrained, progress=progress, **kwargs)

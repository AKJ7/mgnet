"""
MGNet model in PyTorch.

This code is based on
[1] `MgNet: A Unified Framework of Multigrid and Convolutional Neural Network` by Juncai He, Jinchao Xu
[2] `Iterative Solutions of Large Sparse Systems of Equations` by Wolfgang Hackbusch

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

    Refer to [2]{Chapter 3.2.2} or [1]{6}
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

    See: [2]{Chapter 5.2 and 5.2.2}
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

    Refer to [2]{Chapter 8.2.1} or [1]{6}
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

    Refer to [2]{Chapter 8.3.3} or [1]{6}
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
        out = self.w * (u + torch.relu(self.batch_normB(self.B(out)))) + (1 - self.w) * u_old
        out = (out, u, f)
        return out


class MGBlockProjection(nn.Module):
    """
    Projection of the solution u onto the coarser grid (Pi^{l+1}_l in [1]).

    This goes from fine to coarse. It keeps the fine-grid u in the middle element for the
    restriction of f. In a V-, W- or F-cycle, MGBlockProlongation brings the coarse-grid
    correction back.

    Refer to [2]{Chapter 11.1.3} and [1]{Chapter 6}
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

    Refer to [2]{Chapter 11.1.4} and [1]{6}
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

    Refer to [2]{Chapter 11.1.5 and 11.6}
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
        level_operators = []
        for l, smooth_count in enumerate(n_iter):
            last_layer = l == (len(n_iter) - 1)
            level_operators.append(A)
            layer, A_l_1 = self._make_layer(
                self.n_chan_u, self.n_chan_f, smooth_count=smooth_count, A=A, only_smooth=last_layer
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
                            self._smoother(level_operators[l], n_chan_f=self.n_chan_f, n_chan_u=self.n_chan_u, index=i)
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
        smooths. Every visit to a level reuses that level's smoothers.

        Refer to [2]{Chapter 11.1 and 11.6}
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

    def _make_layer(
        self, n_chan_u: int, n_chan_f: int, smooth_count: int, A: nn.Conv2d, only_smooth: bool = False
    ) -> Tuple[nn.Sequential, nn.Conv2d]:
        restriction_block = None
        layer = nn.Sequential()
        for i in range(smooth_count):
            block = self._smoother(A, n_chan_f=n_chan_f, n_chan_u=n_chan_u, index=i)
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

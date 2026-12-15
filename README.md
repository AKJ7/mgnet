# MGNet  

<div align="center">

![PyPI](https://img.shields.io/badge/-PyPI-blue.svg?logo=pypi&labelColor=555555&style=for-the-badge)
![Download count](https://img.shields.io/pypi/dm/mgnet?color=brightgreen&style=for-the-badge)
![PyPI license](https://img.shields.io/pypi/l/mgnet?color=brightgreen&style=for-the-badge)
![Latest version](https://img.shields.io/github/v/tag/AKJ7/mgnet?color=brightgreen&style=for-the-badge)
</div>

<div style="text-align: center">
MultiGrid Methods + Neural Networks = MgNet  
</div>

## Description  
In this repository, MGNet as introduced in this [paper][2], is introduced.

Its main idea revolves around the usage of multigrid theories to extract features from data.
With the appropriate configuration, it can be proven that this type of network resembles the 
ResNet, DenseNet and various other networks. 
Unlike other previous CNNs, however, this network is not based on trial and errors, rather, on 
strict mathematical principles. 
Refer to the [literature](#literature) for more information.

**Features:**

- Support for various types of smoothers: 
  - Jacobi
  - Accelerated-Jacobi
  - Chebyshev-like (`chebyshev`): a free extrapolation factor per step
  - Bounded Chebyshev-like (`chebyshev_bounded`): the same, with the factor kept in (0, 2)
  - Chebyshev semi-iteration (`chebyshev_poly`): factors from the Chebyshev recurrence, with one
    learned spectral bound per level
  - Fourth-kind Chebyshev (`chebyshev4`): Lottes' polynomial smoother, with fixed factors
  - Minimal residual (`minimal_residual`): a per-input step length that never lets the residual
    `f - A u` grow
  - Red-black Gauss-Seidel (`red_black_gs`): checkerboard half-steps, twice the convolutions
  - Multistep
- Separate channel counts for the solution `u` (`n_chan_u`) and the data `f` (`n_chan_f`)
- Multigrid cycles (`cycle=`):
  - `'down'` (default): as in the paper, each level smooths, then projects `u` and restricts `f`
    to the next coarser level, and the classifier reads the coarsest `u`
  - `'v'`, `'w'`, `'f'`: V-, W- and F-cycles that prolong the coarse-grid correction back with a
    learned transposed convolution and post-smooth, so the classifier reads the finest `u`.
    Every visit to a level reuses its smoothers, so all three have the same parameters.
    `n_post_iter` sets the post-smoothing steps per level (default: the pre-smoothing ones) and
    `n_cycles` repeats the cycle with shared weights.

## Usage

```python
from mgnet.model import mgnet, MGNet
import torch

supported_smoothers = MGNet.supported_smoothers()
print(f'{supported_smoothers=} {MGNet.supported_cycles()=}')
n_image_chan = 3
batch_size = 1
image_width = 28
image_height = 28
model = mgnet(smoother=supported_smoothers[0],
              pretrained=False,
              progress=False,
              in_channels=n_image_chan,
              n_chan_u=128,
              n_chan_f=128,
              n_classes=10,
              n_iter=[2,2,2,2],
              cycle='v',  # or 'down' (default), 'w', 'f'
              )
x = torch.rand((batch_size, n_image_chan, image_width, image_height))
y = model(x)
print(f'{y=} {model.parameters_count=}')
```

## Background  

I first came up with the idea of using multigrid methods in deep learning 
after attending the seminar algebraic multigrid, in which we studied the 
[publication](https://arxiv.org/abs/1611.01917?context=math) by Jinchao Xu 
and Ludmil Zikatanov. 
> If multigrid methods are one of the fastest solvers 
for partial differential equality problems by use of grids, then knowing that
 images are functions on grids, multigrid methods can be used in machine 
learning, especially in FNNs and CNNs ...

i thought. Unfortunately, Sir Xu 
beat me up to the idea and published a [paper][2] 2 years before.  

As I couldn't find a ready-to-use implementation of the paper, the work in this 
repository came to be.  


## Theory of operation  
This type of network generalizes multiple preexisting models like the famous ResNet 
and DenseNet into a single configurable system.

The premise is built upon the idea of multigrid: the solution `u` is smoothened and 
its errors are projected on layers of various sizes.

A single step consists of three phases:
1. **Relaxation:** Given a smooth `S`, the solution of the problem `u` is computed
using `S(u) = f` several time, to obtain an improved solution `v`.
The residuum of the equation is computed `r = f - S(v)`
2. **Restriction:** the residuum `r` is transferred on a layer of lower size and the
approximation of the error `A_{r}e_{r} = r` is computed
3. **Prolongation or interpolation**: the error `e` is projected back on the original
layer `A_{p}e_{r} = r_{p}` and the original solution updated: `v = v + e_{r}`

```mermaid
---
title: Basic multigrid
---
flowchart TD;
    s[Start: v<sup>h</sup> = 0] --> v1    
    subgraph "Relaxation"
        v1["Solve: S<sup>h</sup> * u<sup>h</sup> = f<sup>h</sup>"]--> v["Compute residuum: r = f - S * v"]
    end
    subgraph Restriction 
        v["Compute residuum: r<sup>h</sup> = f<sup>h</sup> - S<sup>h</sup>v<sup>h</sup>"] --> r1
        r1["Project residuum on coarse layer: G<sup>2h</sup>: r<sup>2h</sup>"] --> r2
    end
    subgraph Prolongation
        r2["Compute error: S<sup>2h</sup> * e<sup>2h</sup>= r<sup>2h</sup>"] --> r3
    end
    r3["Project error on finer layer: G<sup>h</sup>: e<sup>h</sup>"] --> p1["Updated solution: v<sup>h</sub> = v<sup>h</sub> + e<sup>h</sub>"]

```


## Testing
**Local:**  
Install dependencies:
```shell
uv sync --dev
```
On an Intel GPU, install PyTorch's XPU build instead of the default (CUDA) one. It needs
Intel's GPU driver with Level Zero:
```shell
uv sync --group xpu
```
`mgnet.model.default_device()` returns the available accelerator (XPU, CUDA, MPS) or the CPU,
and the training script uses it unless `--device` is given.

Run the unit tests:
```shell
uv run python -m unittest tests/test_model.py
```
Run inference test (default values already set. Use `--help` option for help):  
```shell
PYTHONPATH="${PYTHONPATH}:${PWD}" uv run tests/test_inference.py
```
**Docker:**  
Build image:
```shell
docker build . -t mgnet
```  
Run image in container:
```shell
docker run mgnet --help
```

## Literature
- "[Algebraic Multigrid Methods][1]", Jinchao Xu, Ludmil T Zikatanov
- "[MgNet: A Unified Framework of Multigrid and Convolutional Neural Network][2]", Juncai He, Jinchao Xu
- "[Iterative Solution of Large Sparse Systems of Equations][3]", Wolfgang Hackbusch


[1]: https://arxiv.org/abs/1611.01917?context=math
[2]: http://arxiv.org/abs/1901.10415
[3]: https://link.springer.com/book/10.1007/978-3-319-28483-5

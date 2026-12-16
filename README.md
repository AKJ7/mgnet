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
  - Smoothing-optimal polynomial (`chebyshev_smoothing`): fixed damping factors that minimise the
    residual after smoothing (Hackbusch, Theorem 11.63)
  - Chebyshev for a learned spectral interval (`chebyshev_interval`): damping plus extrapolation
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
  - `'fmg'`: nested iteration (full multigrid): solve on the coarsest grid, then prolong and run a
    V-cycle on every finer level
- Options from Hackbusch's *Iterative Solution of Large Sparse Systems of Equations* (all off by default):
  - `operator='positive'`: grid operators with `A + Aᵀ > 0` (needs `n_chan_u == n_chan_f`)
  - `coarse_solve=True`: solve the coarsest-grid system exactly instead of smoothing (`n_iter[-1] = 0`)
  - cycles only: `damped_correction` (optimally damped coarse-grid correction),
    `tie_prolongation` (`P = Rᵀ`), `symmetric_post` (post-smooth with the pre-smoothers in reverse),
    `coarse_scaling` (learned scaling of the nonlinear coarse-grid correction)
- `mgnet.analysis`: local Fourier analysis of the smoothers' linear part (smoothing factors per level)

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

Each grid level `ℓ` (finest `ℓ = 0`) has a learned operator `A` (a convolution) and a learned
smoother `S`, e.g. the Jacobi type `S(r) = σ(B·σ(r))` with `σ` = batch normalization + ReLU:
1. **Smoothing:** `ν` steps `u ← u + S(f − A·u)` improve the solution `u` for the data `f`.
2. **Restriction:** `u` is projected onto the coarser grid, `ũ = σ(Π·u)`, and the residual
`f − A·u` is restricted into the coarse data `f_c = σ(R·(f − A·u) + A_c·ũ)`.
3. **Coarse-grid correction** (V-, W-, F-cycles only): the coarser level improves `ũ` to `u_c`,
the change is prolonged back, `u ← u + P·(u_c − ũ)`, and `u` is post-smoothed.

The MgNet of the paper (`cycle='down'`) stops after step 2 on every level and classifies the
coarsest `u`; the cycles return to the finest grid and classify the finest `u`.

```mermaid
---
title: One MgNet level ℓ
---
flowchart TD
    stem["Image → stem: conv, BN, ReLU, max pool<br/>f₀ = stem(image), u₀ = 0"] --> pre
    subgraph level["Level ℓ"]
        pre["Pre-smoothing, ν times:<br/>u ← u + S(f − A·u)"] --> proj
        proj["Projection: ũ = σ(Π·u)"] --> restr
        restr["Restriction: f_c = σ(s·R·(f − A·u) + A_c·ũ)"]
    end
    restr --> choice{"cycle"}
    choice -->|"'down' (MgNet paper)"| down["Level ℓ+1 starts from ũ and f_c<br/>coarsest u → average pool → classifier"]
    choice -->|"'v', 'w', 'f'"| coarse["Cycle on level ℓ+1: V once, W twice, F an F- then a V-cycle<br/>coarsest level: smooth, or solve A·u = f exactly"]
    coarse --> prol["Prolongation: u ← u + λ·P·(u_c − ũ) / s"]
    prol --> post["Post-smoothing: u ← u + S(f − A·u)"]
    post --> back["Return u to level ℓ−1<br/>finest u → average pool → classifier"]
```

`s = 1` and `λ = 1` unless `coarse_scaling` (learned `s`) or `damped_correction` (`λ` minimizes
the new residual) is set; `tie_prolongation` uses `P = Rᵀ`. The `'fmg'` cycle first restricts `f` to
every level, solves on the coarsest grid, then prolongs that solution and runs one V-cycle per finer
level.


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
uv run python -m unittest tests/test_model.py tests/test_book_methods.py
```
Run inference test (default values already set. Use `--help` option for help):  
```shell
PYTHONPATH="${PYTHONPATH}:${PWD}" uv run tests/test_inference.py
```
**Kaggle GPUs:**  
`experiments/kaggle/make_bundle.sh` packs the code into `dist/mgnet-kaggle.zip`. Upload it as a private Kaggle
dataset, add it to `experiments/kaggle/mgnet_kaggle.ipynb` (GPU and Internet on), and run the notebook: it
benchmarks one epoch, then runs one queue of experiments per GPU and archives the results. The scripts read
`MGNET_DATA` (data directory) and `MGNET_SEED` (seed of the comparison scripts) from the environment.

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

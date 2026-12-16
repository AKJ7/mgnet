#!/usr/bin/env python3
"""
Frequency-resolved audit of a trained MgNet: what its smoothing steps actually do to the
features u, the residual r = f - A u and the error e = u* - u, split into high and low frequencies.

For every level the network runs at full depth (eval mode, test images) and records its data f, iterates
u_0..u_nu and residuals r_0..r_nu. The level's operator A is a convolution with zero padding on a finite
grid; it is assembled densely and factorized once, and the reference solution u* = A^{-1} f of every input
gives the error e_k = u* - u_k. Its condition number is estimated, since an error is meaningful only for
a well-conditioned A.

Frequencies are those of the 2-D DFT of each channel on the level's grid, theta in [-pi, pi)^2, and
"high" means max_j |theta_j| >= pi / 2, the modes standard coarsening cannot represent (as in the
local Fourier analysis). For x in {r, e} we report, per level and step, the medians over inputs of
||P_H x_k|| / ||P_H x_0|| and ||P_L x_k|| / ||P_L x_0||; for x in {u, e, r} the median high-frequency energy
fraction ||P_H x_k||^2 / ||x_k||^2 (white noise has 3/4).

Usage: frequency_audit.py --checkpoint results/baseline.pt --name baseline [--smoother jacobi] [--n 2000]
Writes results/frequency/<name>.json.
"""

import argparse
import math
import time
from pathlib import Path

import torch

import adaptive
from common import build_model, load_cifar10, normalize, write_json

ROOT = Path(__file__).resolve().parent


def high_mask(height: int, width: int) -> torch.Tensor:
    ty = torch.fft.fftfreq(height, dtype=torch.float64).abs() * 2 * math.pi
    tx = torch.fft.fftfreq(width, dtype=torch.float64).abs() * 2 * math.pi
    return torch.maximum(ty[:, None], tx[None, :]) >= math.pi / 2


def split_norms(x: torch.Tensor, high: torch.Tensor):
    """||P_H x|| and ||P_L x|| per input (Parseval), for x of shape (B, C, H, W)."""
    energy = torch.fft.fft2(x.double()).abs() ** 2 / (x.shape[-2] * x.shape[-1])
    h = (energy * high).flatten(1).sum(1)
    low = (energy * ~high).flatten(1).sum(1)
    return h.sqrt(), low.sqrt()


def dense(A: torch.nn.Module, shape, dtype=torch.float64, chunk: int = 512) -> torch.Tensor:
    """The matrix of the linear map u -> A u on a (C, H, W) grid (computed in float64, stored as `dtype`)."""
    c, h, w = shape
    n = c * h * w
    matrix = torch.empty(n, n, dtype=dtype)
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        basis = torch.zeros(stop - start, n, dtype=torch.float64)
        basis[torch.arange(stop - start), torch.arange(start, stop)] = 1
        with torch.no_grad():
            matrix[:, start:stop] = A(basis.view(-1, c, h, w)).flatten(1).T.to(dtype)
    return matrix


class Solver:
    """
    u* = A^{-1} f with a dense LU. Grids above `limit` unknowns factorize in float32 (half the memory) and
    refine the solution in float64 with the exact operator; the refinement converges while
    cond(A) * 6e-8 < 1, and the reported relative residual of u* says whether it did.
    """

    def __init__(self, A: torch.nn.Module, shape, limit: int = 8192):
        self.A, self.shape = A, shape
        self.n = math.prod(shape)
        self.low_precision = self.n > limit
        matrix = dense(A, shape, torch.float32 if self.low_precision else torch.float64)
        self.lu, self.piv = torch.linalg.lu_factor(matrix)
        del matrix
        self.dtype = self.lu.dtype

    def _solve(self, rhs: torch.Tensor, adjoint: bool = False) -> torch.Tensor:
        out = torch.linalg.lu_solve(self.lu, self.piv, rhs.T.to(self.dtype), adjoint=adjoint)
        return out.T.double()

    def apply(self, u: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.A(u.view(-1, *self.shape)).flatten(1)

    def solve(self, f: torch.Tensor, sweeps: int = 5) -> torch.Tensor:
        f = f.flatten(1).double()
        u = self._solve(f)
        if self.low_precision:
            for _ in range(sweeps):
                u = u + self._solve(f - self.apply(u))
        return u

    def condition(self, iterations: int = 60) -> dict:
        """sigma_max by power iteration on A^T A, sigma_min by inverse power iteration with the LU."""
        gen = torch.Generator().manual_seed(0)
        v = torch.randn(1, self.n, generator=gen, dtype=torch.float64)
        conv = self.A
        for _ in range(iterations):
            v = v / v.norm()
            av = self.apply(v)
            # A^T (A v) through autograd: the adjoint of a convolution is its transposed convolution.
            x = v.view(-1, *self.shape).clone().requires_grad_(True)
            (grad,) = torch.autograd.grad(conv(x).flatten(1), x, av)
            v = grad.flatten(1).detach()
        sigma_max = float(v.norm().sqrt())
        w = torch.randn(1, self.n, generator=gen, dtype=torch.float64)
        for _ in range(iterations):
            w = w / w.norm()
            w = self._solve(self._solve(w, adjoint=True))  # (A^T A)^{-1} w
        sigma_min = 1.0 / float(w.norm().sqrt())
        return {'sigma_max': sigma_max, 'sigma_min': sigma_min, 'cond': sigma_max / sigma_min}


def median(x: torch.Tensor) -> float:
    x = x[torch.isfinite(x)]
    return float(x.median()) if x.numel() else float('nan')


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--smoother', default='jacobi', choices=('jacobi', 'minimal_residual'))
    p.add_argument('--data', type=Path, default=ROOT.parents[1] / 'data')
    p.add_argument('--n', type=int, default=2000, help='test images (the first n)')
    p.add_argument('--out', type=Path, default=ROOT / 'results' / 'frequency')
    p.add_argument('--double', action='store_true', help='factorize every level in float64 (about 4.3 GB on the finest level)')
    a = p.parse_args()
    model = build_model(64, 4, smoother=a.smoother).double()
    model.load_state_dict(torch.load(a.checkpoint, map_location='cpu'))
    model.eval()
    _, _, x_test, _ = load_cifar10(a.data)
    x = normalize(x_test[: a.n]).double()
    # Factorize every level's operator once; it does not depend on the input.
    with torch.no_grad():
        probe = []
        adaptive.forward(model, x[:2], trajectory=probe)
    solvers, conds, highs = [], [], []
    for level in probe:
        t0 = time.time()
        shape = tuple(level['f'].shape[1:])
        solvers.append(Solver(level['A'], shape, limit=10**9 if a.double else 8192))
        conds.append(solvers[-1].condition())
        highs.append(high_mask(*shape[1:]))
        print(f"[{a.name}] {shape}: cond {conds[-1]['cond']:.3g} ({time.time() - t0:.0f}s)", flush=True)
    del probe
    # Per input and step: high- and low-frequency norms of r, e and u, and the error's geometry.
    stats = [dict(r=[], e=[], u=[], check=[], u_star=[], moved=[], cosine=[]) for _ in solvers]
    with torch.no_grad():
        for b in range(0, a.n, 250):
            part = []
            adaptive.forward(model, x[b : b + 250], trajectory=part)
            for level, (rec, solver, high, st) in enumerate(zip(part, solvers, highs, stats)):
                f = rec['f']
                u_star = solver.solve(f)
                st['check'].append((solver.apply(u_star) - f.flatten(1)).norm(dim=1) / f.flatten(1).norm(dim=1))
                u_star = u_star.view_as(f)
                for key, seq in (('r', rec['r']), ('e', [u_star - u for u in rec['u']]), ('u', rec['u'])):
                    st[key].append(torch.stack([torch.stack(split_norms(x_k, high), 1) for x_k in seq], 1))  # (B, k+1, 2)
                e0 = (u_star - rec['u'][0]).flatten(1)
                du = (rec['u'][-1] - rec['u'][0]).flatten(1)
                st['u_star'].append(u_star.flatten(1).norm(dim=1) / rec['u'][-1].flatten(1).norm(dim=1).clamp_min(1e-300))
                st['moved'].append(du.norm(dim=1) / e0.norm(dim=1))
                st['cosine'].append((du * e0).sum(1) / (du.norm(dim=1) * e0.norm(dim=1)).clamp_min(1e-300))
            del part
    levels = []
    for level, (st, cond, high) in enumerate(zip(stats, conds, highs)):
        st = {k: torch.cat(v) for k, v in st.items()}
        entry = {'grid': list(high.shape), 'unknowns': solvers[level].n, **cond, 'solve_rel_residual_max': float(st['check'].max())}
        for key in ('r', 'e', 'u'):
            h, low = st[key][..., 0], st[key][..., 1]
            entry[f'{key}_high_fraction'] = [median(hk**2 / (hk**2 + lk**2)) for hk, lk in zip(h.T, low.T)]
            if key != 'u':
                total = (h**2 + low**2).sqrt()
                entry[f'{key}_high_ratio'] = [median(hk / h[:, 0]) for hk in h.T]
                entry[f'{key}_low_ratio'] = [median(lk / low[:, 0]) for lk in low.T]
                entry[f'{key}_ratio'] = [median(tk / total[:, 0]) for tk in total.T]
                entry[f'{key}_high_contracting'] = float((h[:, -1] < h[:, 0]).double().mean())
                # Smoothing in the multigrid sense: the high-frequency part shrinks more than the low one.
                entry[f'{key}_smoothing_share'] = float((h[:, -1] / h[:, 0] < low[:, -1] / low[:, 0]).double().mean())
        # Feature smoothing: does the high-frequency fraction of u fall over the steps (from step 1 on
        # the finest level, where u_0 = 0)?
        frac = st['u'][..., 0] ** 2 / (st['u'][..., 0] ** 2 + st['u'][..., 1] ** 2)
        first = 1 if not torch.isfinite(frac[:, 0]).any() else 0
        entry['u_first_step'] = first
        entry['u_high_fraction_falls'] = float((frac[:, -1] < frac[:, first]).double().mean())
        entry['u_star_over_u'] = median(st['u_star'])
        entry['moved_over_error'] = median(st['moved'])
        entry['cosine_step_error'] = median(st['cosine'])
        levels.append(entry)
        print(f"[{a.name}] level {level + 1}: e {[round(v, 4) for v in entry['e_ratio']]} "
              f"|u*|/|u| {entry['u_star_over_u']:.3g} moved/|e0| {entry['moved_over_error']:.3g} cos {entry['cosine_step_error']:.3f} "
              f"r_H {[round(v, 3) for v in entry['r_high_ratio']]} r_L {[round(v, 3) for v in entry['r_low_ratio']]} "
              f"u_hf {[round(v, 3) for v in entry['u_high_fraction']]} falls {entry['u_high_fraction_falls']:.2f}", flush=True)
    write_json(a.out / f'{a.name}.json', {'name': a.name, 'checkpoint': str(a.checkpoint), 'n': a.n, 'levels': levels})

if __name__ == '__main__':
    main()

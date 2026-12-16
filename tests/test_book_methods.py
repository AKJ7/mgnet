#!/usr/bin/env python3
"""
Unit tests of the methods taken from Hackbusch, Iterative Solution of Large Sparse Systems of Equations:
smoothing-optimal and interval Chebyshev smoothers, the positive definite operator, the exact
coarsest-grid solve, damped and tied coarse-grid corrections, symmetric post-smoothing, the learned
coarse scaling, nested iteration and the local Fourier analysis.

Run with: uv run python -m unittest tests/test_book_methods.py
"""

import math
import unittest

import torch

from mgnet.analysis import model_smoothing_analysis, smoothing_analysis, stencil, symbol
from mgnet.model import (
    ChebyshevIntervalSchedule,
    ChebyshevSchedule,
    MGBlockChebyshevSmoothingSmoother,
    MGBlockJacobiSmoother,
    MGBlockProlongation,
    MGCoarseSolver,
    MGNet,
    PositiveDefiniteOperator,
    default_device,
    mgnet,
)


def _model(smoother: str = 'jacobi', n_chan: int = 8, n_iter=(2, 2, 2), **kwargs) -> MGNet:
    return mgnet(smoother, in_channels=3, n_chan_u=n_chan, n_chan_f=n_chan, n_classes=10, n_iter=list(n_iter), **kwargs)


def _train_step(model: MGNet, x: torch.Tensor) -> None:
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    loss = model(x).square().mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def _chebyshev_t(m: int, x: torch.Tensor) -> torch.Tensor:
    inside = x.abs() <= 1
    out = torch.cosh(m * torch.arccosh(x.abs().clamp_min(1))) * torch.sign(x) ** m
    return torch.where(inside, torch.cos(m * torch.arccos(x.clamp(-1, 1))), out)


class TestSmoothers(unittest.TestCase):
    def test_smoothing_polynomial_attains_eta(self) -> None:
        # Theorem 11.63: max over tau in [0, 1] of |tau P(1 - tau)| = eta(nu).
        tau = torch.linspace(0, 1, 20001, dtype=torch.float64)
        for nu in range(1, 7):
            p = torch.ones_like(tau)
            for w in MGBlockChebyshevSmoothingSmoother.factors(nu):
                p = p * (1 - w * tau)
            c = math.pi / (2 * nu + 2)
            eta = math.sin(c) / ((nu + 1) * (1 + math.cos(c)))
            with self.subTest(nu=nu):
                self.assertAlmostEqual(float((tau * p).abs().max()), eta, places=5)
                self.assertLess(float((tau * p).abs().max()), 1 / (nu + 1))

    def test_smoothing_smoother_uses_the_level_step_count(self) -> None:
        model = _model('chebyshev_smoothing', n_iter=(3, 2, 1))
        for layer, nu in zip(model.mg_blocks, (3, 2, 1)):
            omegas = [m.omega for m in layer if isinstance(m, MGBlockChebyshevSmoothingSmoother)]
            self.assertEqual(len(omegas), nu)
            self.assertEqual(sorted(omegas), omegas)
            self.assertEqual(sorted(omegas), sorted(MGBlockChebyshevSmoothingSmoother.factors(nu)))

    def test_interval_schedule_reproduces_the_chebyshev_polynomial(self) -> None:
        # (8.27a): after m steps the error is T_m((2 z - a - b) / (b - a)) / T_m((2 - a - b) / (b - a)).
        for a, b in ((-2.5, 0.6), (-0.3, 0.8), (-0.9, -0.2)):
            schedule = ChebyshevIntervalSchedule(a, b).double()
            a_, b_ = (float(v) for v in schedule.interval())
            self.assertAlmostEqual(a_, a, places=5)
            self.assertAlmostEqual(b_, b, places=5)
            theta = float(schedule.damping())
            a, b = a_, b_  # the stored (float32-initialised) interval
            z = torch.linspace(a, b, 101, dtype=torch.float64)
            base = 1 - theta * (1 - z)
            e_old = e = torch.ones_like(z)
            for m in range(1, 8):
                sigma = float(schedule.omega(m - 1))
                e, e_old = sigma * base * e + (1 - sigma) * e_old, e
                scale = (2 - a - b) / (b - a)
                expected = _chebyshev_t(m, (2 * z - a - b) / (b - a)) / _chebyshev_t(m, torch.tensor(scale))
                with self.subTest(a=a, b=b, m=m):
                    torch.testing.assert_close(e, expected, rtol=1e-6, atol=1e-9)

    def test_interval_schedule_default_is_the_symmetric_schedule(self) -> None:
        interval, symmetric = ChebyshevIntervalSchedule().double(), ChebyshevSchedule(0.5).double()
        self.assertAlmostEqual(float(interval.damping()), 1.0, places=6)
        for k in range(6):
            self.assertAlmostEqual(float(interval.omega(k)), float(symmetric.omega(k)), places=6)


class TestOperatorAndCoarseSolve(unittest.TestCase):
    def test_positive_definite_operator(self) -> None:
        torch.manual_seed(0)
        A = PositiveDefiniteOperator(6).double()
        u = torch.randn(5, 6, 7, 9, dtype=torch.float64)
        quadratic = (u * A(u)).flatten(1).sum(1)
        eps = float(A.log_eps.exp())
        expected = eps * u.flatten(1).square().sum(1) + A.C(u).flatten(1).square().sum(1)
        torch.testing.assert_close(quadratic, expected)
        # In Fourier space the Hermitian part of the symbol is at least eps.
        thetas = torch.rand(50, 2, dtype=torch.float64) * 2 * math.pi - math.pi
        a_hat = symbol(stencil(A, 6, radius=2), thetas)
        hermitian = (a_hat + a_hat.conj().transpose(1, 2)) / 2
        self.assertGreater(float(torch.linalg.eigvalsh(hermitian).min()), eps - 1e-9)

    def test_coarse_solver_solves_the_system(self) -> None:
        torch.manual_seed(1)
        A = PositiveDefiniteOperator(4)
        f = torch.randn(3, 4, 2, 2)
        u = MGCoarseSolver(A, 4, exact=True)(f)
        torch.testing.assert_close(A(u), f, rtol=1e-3, atol=1e-4)
        # A plain convolution gets the regularised least-squares solution:
        # M^T (M u - f) + delta u = 0 for every input.
        conv = torch.nn.Conv2d(4, 4, 3, padding=1, bias=False).double()
        solver = MGCoarseSolver(conv, 4, exact=False)
        f = f.double()
        u = solver(f)
        M = solver.matrix(2, 2, f.device)
        delta = 1e-4 * (M.T @ M).diagonal().mean()
        gradient = M.T @ (M @ u.flatten(1).T - f.flatten(1).T) + delta * u.flatten(1).T
        self.assertLess(float(gradient.abs().max()), 1e-3 * float((M.T @ f.flatten(1).T).abs().max()))

    def test_models_with_positive_operator_and_coarse_solve(self) -> None:
        x = torch.rand(4, 3, 32, 32)
        for kwargs in (
            {'operator': 'positive'},
            {'operator': 'positive', 'coarse_solve': True, 'n_iter': (2, 2, 0)},
            {'coarse_solve': True, 'n_iter': (2, 2, 0)},
            {'coarse_solve': True, 'n_iter': (2, 2, 0), 'cycle': 'v'},
            {'smoother': 'minimal_residual', 'operator': 'positive', 'cycle': 'w'},
        ):
            with self.subTest(**{k: str(v) for k, v in kwargs.items()}):
                model = _model(**kwargs)
                _train_step(model, x)
                model.eval()
                y = model(x)
                self.assertEqual(tuple(y.shape), (4, 10))
                self.assertTrue(torch.isfinite(y).all())

    def test_coarse_solve_trains_the_coarsest_operator(self) -> None:
        model = _model(coarse_solve=True, n_iter=(1, 1, 0), operator='positive')
        model(torch.rand(2, 3, 32, 32)).square().mean().backward()
        grad = model.coarse_solver.A.C.weight.grad
        self.assertIsNotNone(grad)
        self.assertGreater(float(grad.abs().max()), 0.0)


class TestCycleOptions(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.x = torch.rand(4, 3, 32, 32)

    def test_damped_correction_never_increases_the_residual(self) -> None:
        torch.manual_seed(2)
        A = torch.nn.Conv2d(4, 4, 3, padding=1, bias=False)
        damped = MGBlockProlongation(4, A=A)
        plain = MGBlockProlongation(4)
        plain.P = damped.P
        u, f, e = torch.randn(3, 4, 8, 8), torch.randn(3, 4, 8, 8), torch.randn(3, 4, 4, 4)
        norm = lambda v: (f - A(v)).flatten(1).norm(dim=1)
        self.assertTrue(bool((norm(damped(u, e, f)) <= norm(u) + 1e-5).all()))
        self.assertTrue(bool((norm(damped(u, e, f)) <= norm(plain(u, e)) + 1e-5).all()))

    def test_tied_prolongation_is_the_adjoint_of_the_restriction(self) -> None:
        R = torch.nn.Conv2d(4, 4, 3, padding=1, stride=2, bias=False).double()
        P = MGBlockProlongation(4, tied_to=R)
        for size in ((8, 8), (7, 9)):
            x = torch.randn(2, 4, *size, dtype=torch.float64)
            y = torch.randn(2, 4, (size[0] + 1) // 2, (size[1] + 1) // 2, dtype=torch.float64)
            with self.subTest(size=size):
                torch.testing.assert_close((R(x) * y).sum(), (x * P.prolong(y, size)).sum())

    def test_tied_and_symmetric_cycles_have_fewer_parameters(self) -> None:
        plain = _model(cycle='v').parameters_count
        tied = _model(cycle='v', tie_prolongation=True).parameters_count
        symmetric = _model(cycle='v', symmetric_post=True).parameters_count
        both = _model(cycle='v', tie_prolongation=True, symmetric_post=True).parameters_count
        self.assertLess(tied, plain)
        self.assertLess(symmetric, plain)
        self.assertEqual(both, _model().parameters_count)

    def test_symmetric_post_reuses_the_pre_smoothers_in_reverse(self) -> None:
        model = _model(cycle='v', symmetric_post=True, n_iter=(2, 2, 2))
        self.assertEqual(len(model.post_blocks), 0)
        order = []
        for i, block in enumerate(model.mg_blocks[0][:2]):
            block.register_forward_hook(lambda *_, i=i: order.append(i))
        model(self.x)
        self.assertEqual(order, [0, 1, 1, 0])
        with self.assertRaises(ValueError):
            _model('minimal_residual', cycle='v', symmetric_post=True)

    def test_coarse_scaling_starts_at_one_and_is_learned(self) -> None:
        torch.manual_seed(3)
        plain = _model(cycle='v').eval()
        scaled = _model(cycle='v', coarse_scaling=True).eval()
        missing = scaled.load_state_dict(plain.state_dict(), strict=False).missing_keys
        self.assertTrue(missing and all(k.endswith('log_s') for k in missing))
        torch.testing.assert_close(plain(self.x), scaled(self.x))
        scaled.train()
        scaled(self.x).square().mean().backward()
        grads = [p.grad for n, p in scaled.named_parameters() if n.endswith('log_s')]
        self.assertEqual(len(grads), 2)
        self.assertTrue(all(g is not None and float(g.abs()) > 0 for g in grads))

    def test_nested_iteration(self) -> None:
        model = _model(cycle='fmg', n_iter=(1, 1, 1))
        calls = []
        model.mg_blocks[-1].register_forward_hook(lambda *_: calls.append(1))
        model(self.x)
        # Once to start, then once in the V-cycle of each finer level.
        self.assertEqual(len(calls), 3)
        for kwargs in ({}, {'n_cycles': 2}, {'damped_correction': True, 'tie_prolongation': True}):
            with self.subTest(**kwargs):
                model = _model(cycle='fmg', **kwargs)
                _train_step(model, self.x)
                model.eval()
                for x in (self.x, torch.rand(2, 3, 28, 28)):
                    y = model(x)
                    self.assertEqual(tuple(y.shape), (x.shape[0], 10))
                    self.assertTrue(torch.isfinite(y).all())

    def test_cycle_options_need_a_cycle(self) -> None:
        for name in ('damped_correction', 'tie_prolongation', 'symmetric_post', 'coarse_scaling'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                _model(**{name: True})
        with self.assertRaises(ValueError):
            _model(coarse_solve=True)  # n_iter[-1] != 0
        with self.assertRaises(ValueError):
            mgnet('jacobi', in_channels=3, n_chan_u=8, n_chan_f=12, n_classes=10, n_iter=[1, 1], operator='positive')

    def test_everything_together_on_the_accelerator(self) -> None:
        device = default_device()
        if device.type == 'cpu':
            self.skipTest('no accelerator (for Intel GPUs, install the XPU build: uv sync --group xpu)')
        x = self.x.to(device)
        for smoother in ('chebyshev_smoothing', 'chebyshev_interval', 'minimal_residual'):
            for cycle in ('v', 'fmg'):
                kwargs = dict(
                    cycle=cycle, operator='positive', coarse_solve=True, n_iter=(2, 2, 0),
                    damped_correction=True, tie_prolongation=True, coarse_scaling=True,
                )
                if smoother == 'chebyshev_smoothing':
                    kwargs['symmetric_post'] = True
                with self.subTest(smoother=smoother, cycle=cycle):
                    model = _model(smoother, **kwargs).to(device)
                    _train_step(model, x)
                    model.eval()
                    y = model(x)
                    self.assertEqual(y.device.type, device.type)
                    self.assertTrue(torch.isfinite(y).all())


class TestFourierAnalysis(unittest.TestCase):
    def test_damped_jacobi_for_the_laplacian(self) -> None:
        # Five-point Laplacian with damped Jacobi, omega = 4/5: smoothing factor 3/5.
        A = torch.nn.Conv2d(1, 1, 3, padding=1, bias=False)
        A.weight.data = torch.tensor([[[[0.0, -1, 0], [-1, 4, -1], [0, -1, 0]]]])
        step = MGBlockJacobiSmoother(A, 1, 1).eval()
        step.B.weight.data.zero_()
        step.B.weight.data[0, 0, 1, 1] = 0.8 / 4
        for bn in (step.batch_normA, step.batch_normB):
            bn.eps = 0.0
        result = smoothing_analysis([step], n=64)
        self.assertAlmostEqual(result['smoothing'], 0.6, delta=0.01)
        self.assertAlmostEqual(result['asymptotic'], 1.0, delta=0.01)
        two = smoothing_analysis([step, step], n=64)
        self.assertAlmostEqual(two['smoothing_per_step'], 0.6, delta=0.01)
        # One channel: the symbol is a scalar, so its norm is its spectral radius.
        self.assertAlmostEqual(result['smoothing_norm'], result['smoothing'], places=10)

    def test_norm_bounds_radius_for_nonnormal_symbols(self) -> None:
        # Two channels with a strictly upper-triangular coupling in B: M^ is nonnormal, so the largest
        # singular value over the high frequencies exceeds the spectral radius.
        A = torch.nn.Conv2d(2, 2, 3, padding=1, bias=False)
        A.weight.data.zero_()
        A.weight.data[0, 0, 1, 1] = A.weight.data[1, 1, 1, 1] = 1.0
        step = MGBlockJacobiSmoother(A, 2, 2).eval()
        step.B.weight.data.zero_()
        step.B.weight.data[0, 0, 1, 1] = step.B.weight.data[1, 1, 1, 1] = 0.5
        step.B.weight.data[0, 1, 1, 1] = -4.0
        for bn in (step.batch_normA, step.batch_normB):
            bn.eps = 0.0
        result = smoothing_analysis([step], n=16)
        self.assertAlmostEqual(result['smoothing'], 0.5, delta=1e-9)
        self.assertGreater(result['smoothing_norm'], 1.0)

    def test_model_analysis(self) -> None:
        for smoother, analysed in (('jacobi', True), ('chebyshev_smoothing', True), ('minimal_residual', False)):
            with self.subTest(smoother=smoother):
                model = _model(smoother).eval()
                for level in model_smoothing_analysis(model, n=8):
                    if analysed:
                        self.assertGreater(level['smoothing'], 0.0)
                    else:
                        self.assertIsNone(level)
        model = _model(operator='positive').eval()
        self.assertTrue(all(level is not None for level in model_smoothing_analysis(model, n=8)))


if __name__ == '__main__':
    unittest.main()

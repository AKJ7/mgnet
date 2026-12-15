#!/usr/bin/env python3
"""
Unit tests of the MGNet model: shapes, training steps and the smoothers' learned parameters.

Run with: uv run python -m unittest tests/test_model.py
"""

import unittest

import torch

import math

from mgnet.model import (
    ChebyshevSchedule,
    MGBlockChebyshev4Smoother,
    MGBlockChebyshevPolySmoother,
    MGBlockMinimalResidualSmoother,
    MGBlockRedBlackGaussSeidelSmoother,
    MGNet,
    default_device,
    mgnet,
)


def _model(smoother: str, n_chan_u: int = 8, n_chan_f: int = 8, n_iter=(2, 2, 2), **kwargs) -> MGNet:
    return mgnet(
        smoother, in_channels=3, n_chan_u=n_chan_u, n_chan_f=n_chan_f, n_classes=10, n_iter=list(n_iter), **kwargs
    )


def _train_step(model: MGNet, x: torch.Tensor) -> None:
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loss = model(x).square().mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


class TestMGNet(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.x = torch.rand(4, 3, 32, 32)

    def test_every_smoother_trains_and_evaluates(self) -> None:
        for smoother in MGNet.supported_smoothers():
            for n_chan_u, n_chan_f in ((8, 8), (8, 12)):
                with self.subTest(smoother=smoother, n_chan_u=n_chan_u, n_chan_f=n_chan_f):
                    model = _model(smoother, n_chan_u, n_chan_f)
                    _train_step(model, self.x)
                    _train_step(model, self.x)
                    model.eval()
                    y = model(self.x)
                    self.assertEqual(tuple(y.shape), (4, 10))
                    self.assertTrue(torch.isfinite(y).all())

    def test_smoother_parameters_get_gradients(self) -> None:
        names = {'damped_jacobi': 'acceleration', 'chebyshev': '.w', 'multistep': 'coef', 'chebyshev_poly': 'logit_rho', 'chebyshev_bounded': '.a'}
        for smoother, suffix in names.items():
            with self.subTest(smoother=smoother):
                model = _model(smoother)
                model(self.x).square().mean().backward()
                grads = [p.grad for n, p in model.named_parameters() if n.endswith(suffix)]
                self.assertTrue(grads)
                # The first multistep block has a single weight, whose softmax is constant. The
                # threshold is well above the ~1e-6 that leaks through batch normalization's eps
                # when a factor is (wrongly) applied before it.
                self.assertTrue(any(g is not None and g.abs().max() > 1e-4 for g in grads))

    def test_multistep_parameters_stay_registered(self) -> None:
        model = _model('multistep')
        before = {n: id(p) for n, p in model.named_parameters()}
        _train_step(model, self.x)
        after = {n: id(p) for n, p in model.named_parameters()}
        self.assertEqual(before, after)

    def test_multistep_weights_are_learned(self) -> None:
        model = _model('multistep', n_iter=(3, 1))
        coef = dict(model.named_parameters())['mg_blocks.layer0.2.coef']
        start = coef.detach().clone()
        _train_step(model, self.x)
        self.assertFalse(torch.equal(start, coef.detach()))

    def test_default_device_is_the_accelerator(self) -> None:
        accelerator = torch.accelerator.current_accelerator(check_available=True)
        expected = accelerator.type if accelerator is not None else 'cpu'
        self.assertEqual(default_device().type, expected)

    def test_every_smoother_runs_on_the_accelerator(self) -> None:
        device = default_device()
        if device.type == 'cpu':
            self.skipTest('no accelerator (for Intel GPUs, install the XPU build: uv sync --group xpu)')
        x = self.x.to(device)
        for smoother in MGNet.supported_smoothers():
            with self.subTest(smoother=smoother, device=device.type):
                model = _model(smoother, n_chan_u=8, n_chan_f=12).to(device)
                _train_step(model, x)
                model.eval()
                y = model(x)
                self.assertEqual(y.device.type, device.type)
                self.assertTrue(torch.isfinite(y).all())

    def test_every_cycle_with_every_smoother_trains_and_evaluates(self) -> None:
        for cycle in ('v', 'w', 'f'):
            for smoother in MGNet.supported_smoothers():
                with self.subTest(cycle=cycle, smoother=smoother):
                    model = _model(smoother, n_chan_u=8, n_chan_f=12, cycle=cycle)
                    _train_step(model, self.x)
                    model.eval()
                    y = model(self.x)
                    self.assertEqual(tuple(y.shape), (4, 10))
                    self.assertTrue(torch.isfinite(y).all())

    def test_cycles_visit_the_coarsest_level_as_expected(self) -> None:
        # Three levels: a V-cycle visits the coarsest grid once, a W-cycle 2^2 times and an
        # F-cycle once per level below the finest plus once (F(1) = F(2) + V(2), then V(1)).
        for cycle, visits in (('v', 1), ('w', 4), ('f', 3)):
            with self.subTest(cycle=cycle):
                model = _model('jacobi', cycle=cycle, n_iter=(1, 1, 1))
                calls = []
                model.mg_blocks[-1].register_forward_hook(lambda *_: calls.append(1))
                model(self.x)
                self.assertEqual(len(calls), visits)

    def test_cycles_share_weights_across_visits(self) -> None:
        counts = {cycle: _model('jacobi', cycle=cycle).parameters_count for cycle in ('v', 'w', 'f')}
        self.assertEqual(len(set(counts.values())), 1)
        self.assertGreater(counts['v'], _model('jacobi').parameters_count)
        self.assertEqual(_model('jacobi', cycle='v', n_cycles=3).parameters_count, counts['v'])

    def test_cycles_handle_odd_grid_sizes(self) -> None:
        # 28 x 28 images give grids of 14, 7, 4 and 2 pixels: the prolongation must restore 7 from 4.
        x = torch.rand(2, 3, 28, 28)
        for cycle in ('v', 'w', 'f'):
            with self.subTest(cycle=cycle):
                model = _model('jacobi', cycle=cycle, n_iter=(1, 1, 1, 1))
                self.assertEqual(tuple(model(x).shape), (2, 10))

    def test_coarse_levels_reach_the_output_through_the_prolongation(self) -> None:
        model = _model('jacobi', cycle='v')
        model(self.x).square().mean().backward()
        for name, p in model.named_parameters():
            if name.startswith('prolongations.') or name.startswith('mg_blocks.layer2.'):
                with self.subTest(name=name):
                    self.assertIsNotNone(p.grad)
                    self.assertGreater(float(p.grad.abs().max()), 0.0)

    def test_more_cycles_change_the_output(self) -> None:
        torch.manual_seed(2)
        one = _model('jacobi', cycle='v').eval()
        two = _model('jacobi', cycle='v', n_cycles=2).eval()
        two.load_state_dict(one.state_dict())
        self.assertFalse(torch.allclose(one(self.x), two(self.x)))

    def test_custom_post_smoothing_counts(self) -> None:
        model = _model('jacobi', cycle='v', n_iter=(2, 2, 2), n_post_iter=[0, 3])
        self.assertEqual([len(block) for block in model.post_blocks], [0, 3])
        self.assertEqual(tuple(model(self.x).shape), (4, 10))

    def test_down_cycle_keeps_the_original_network(self) -> None:
        torch.manual_seed(3)
        default = _model('jacobi')
        torch.manual_seed(3)
        down = _model('jacobi', cycle='down')
        self.assertEqual(list(default.state_dict()), list(down.state_dict()))
        self.assertFalse(any(k.startswith(('post_blocks', 'prolongations')) for k in down.state_dict()))
        default.eval()
        down.eval()
        torch.testing.assert_close(default(self.x), down(self.x))

    def test_invalid_cycle_arguments_are_rejected(self) -> None:
        for kwargs in (
            {'cycle': 'x'},
            {'cycle': 'down', 'n_cycles': 2},
            {'cycle': 'down', 'n_post_iter': [1, 1]},
            {'cycle': 'v', 'n_cycles': 0},
            {'cycle': 'v', 'n_post_iter': [1]},
        ):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                _model('jacobi', **kwargs)

    def test_every_cycle_runs_on_the_accelerator(self) -> None:
        device = default_device()
        if device.type == 'cpu':
            self.skipTest('no accelerator (for Intel GPUs, install the XPU build: uv sync --group xpu)')
        x = self.x.to(device)
        for cycle in ('v', 'w', 'f'):
            for smoother in MGNet.supported_smoothers():
                with self.subTest(cycle=cycle, smoother=smoother, device=device.type):
                    model = _model(smoother, n_chan_u=8, n_chan_f=12, cycle=cycle).to(device)
                    _train_step(model, x)
                    model.eval()
                    y = model(x)
                    self.assertEqual(y.device.type, device.type)
                    self.assertTrue(torch.isfinite(y).all())

    def test_chebyshev_schedule_reproduces_the_chebyshev_polynomial(self) -> None:
        # Run the semi-iteration on a linear base iteration e <- T e whose eigenvalues fill
        # [-rho, rho]: after k steps the error must be T_k(lambda / rho) / T_k(1 / rho) e_0.
        for rho in (0.3, 0.7, 0.95):
            schedule = ChebyshevSchedule(rho)
            lam = torch.linspace(-rho, rho, 41, dtype=torch.float64)
            e_old = e = torch.ones_like(lam)
            for k in range(1, 9):
                w = schedule.omega(k - 1).double().detach()
                e, e_old = w * (lam * e) + (1 - w) * e_old, e
                with self.subTest(rho=rho, k=k):
                    expected = torch.cos(k * torch.arccos(lam / rho)) / math.cosh(k * math.acosh(1 / rho))
                    torch.testing.assert_close(e, expected, rtol=1e-4, atol=1e-6)
                    # The Chebyshev bound beats k plain steps, whose error is rho^k.
                    self.assertLess(float(e.abs().max()), rho**k + 1e-12)

    def test_chebyshev_factors_stay_in_range_and_converge(self) -> None:
        for rho in (0.1, 0.5, 0.9, 0.99):
            schedule = ChebyshevSchedule(rho)
            factors = [float(schedule.omega(k).detach()) for k in range(200)]
            with self.subTest(rho=rho):
                self.assertEqual(factors[0], 1.0)
                self.assertTrue(all(1.0 <= w < 2.0 for w in factors))
                rho = float(schedule.rho)
                self.assertAlmostEqual(factors[-1], 2 / (1 + math.sqrt(1 - rho**2)), places=4)
        with self.assertRaises(ValueError):
            ChebyshevSchedule(1.0)

    def test_chebyshev_poly_shares_one_schedule_per_level(self) -> None:
        model = _model('chebyshev_poly', n_iter=(3, 2, 2), cycle='v')
        schedules = []
        for level, layer in enumerate(model.mg_blocks):
            blocks = [m for m in layer if isinstance(m, MGBlockChebyshevPolySmoother)]
            if level < len(model.post_blocks):
                blocks += list(model.post_blocks[level])
            with self.subTest(level=level):
                self.assertEqual(len({id(b.schedule) for b in blocks}), 1)
            schedules.append(blocks[0].schedule)
        self.assertEqual(len({id(s) for s in schedules}), 3)
        rhos = [n for n, _ in model.named_parameters() if n.endswith('logit_rho')]
        self.assertEqual(len(rhos), 3)

    def test_chebyshev_poly_first_steps_are_jacobi(self) -> None:
        # With one step per level, every step has w_1 = 1 and the network is the Jacobi one.
        torch.manual_seed(4)
        jacobi = _model('jacobi', n_iter=(1, 1, 1)).eval()
        torch.manual_seed(4)
        poly = _model('chebyshev_poly', n_iter=(1, 1, 1)).eval()
        torch.testing.assert_close(jacobi(self.x), poly(self.x))

    def test_minimal_residual_never_increases_the_residual(self) -> None:
        model = _model('minimal_residual', n_iter=(4, 4, 4))
        _train_step(model, self.x)
        for training in (True, False):
            model.train(training)
            norms = []
            hooks = [
                block.register_forward_hook(
                    lambda m, inp, out: norms.append(
                        ((inp[0][2] - m.A(inp[0][0])).flatten(1).norm(dim=1), (out[2] - m.A(out[0])).flatten(1).norm(dim=1))
                    )
                )
                for layer in model.mg_blocks
                for block in layer
                if isinstance(block, MGBlockMinimalResidualSmoother)
            ]
            with torch.no_grad():
                model(self.x)
            for h in hooks:
                h.remove()
            self.assertEqual(len(norms), 12)
            for before, after in norms:
                with self.subTest(training=training):
                    self.assertTrue(bool((after <= before * (1 + 1e-4) + 1e-6).all()))

    def test_minimal_residual_carries_the_exact_residual(self) -> None:
        A = torch.nn.Conv2d(8, 8, 3, padding=1, bias=False).double()
        first = MGBlockMinimalResidualSmoother(A, 8, 8, index=0).double().eval()
        second = MGBlockMinimalResidualSmoother(A, 8, 8, index=1).double().eval()
        u, f = torch.rand(2, 8, 6, 6, dtype=torch.float64), torch.rand(2, 8, 6, 6, dtype=torch.float64)
        u1, r1, _ = first((u, u, f))
        torch.testing.assert_close(r1, f - A(u1))
        u2, r2, _ = second((u1, r1, f))
        torch.testing.assert_close(r2, f - A(u2))

    def test_chebyshev4_reduces_the_smoothing_measure_by_one_over_2k_plus_1(self) -> None:
        # Linear problem: A = diag(lambda), lambda in (0, 1], S(r) = r. After k steps the error is
        # p_k(lambda) e_0 with max |lambda p_k(lambda)| = 1 / (2k + 1) and |p_k| <= 1.
        lam = torch.linspace(1e-4, 1.0, 4001, dtype=torch.float64)
        e, d = torch.ones_like(lam), None
        for i in range(10):
            momentum, scale = MGBlockChebyshev4Smoother.coefficients(i)
            s = lam * e
            d = scale * s if i == 0 else momentum * d + scale * s
            e = e - d
            with self.subTest(k=i + 1):
                self.assertAlmostEqual(float((lam * e).abs().max()), 1 / (2 * i + 3), places=4)
                self.assertLessEqual(float(e.abs().max()), 1.0)

    def test_red_black_mask_and_parameters(self) -> None:
        mask = MGBlockRedBlackGaussSeidelSmoother.red_mask(torch.zeros(1, 1, 3, 4))
        expected = torch.tensor([[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]], dtype=torch.float32)
        torch.testing.assert_close(mask[0, 0], expected)
        self.assertEqual(_model('red_black_gs').parameters_count, _model('jacobi').parameters_count)

    def test_red_black_black_pixels_see_the_new_red_values(self) -> None:
        # Undo the ordering (both colours from the old residual) and the result must change.
        torch.manual_seed(5)
        A = torch.nn.Conv2d(4, 4, 3, padding=1, bias=False)
        block = MGBlockRedBlackGaussSeidelSmoother(A, 4, 4).eval()
        u, f = torch.rand(1, 4, 6, 6), torch.rand(1, 4, 6, 6) * 3
        out, _, _ = block((u, u, f))
        correction = torch.relu(block.batch_normB(block.B(torch.relu(block.batch_normA(f - A(u))))))
        torch.testing.assert_close(out * block.red_mask(u), (u + correction) * block.red_mask(u))
        self.assertFalse(torch.allclose(out, u + correction))

    def test_bounded_chebyshev_starts_as_jacobi_and_stays_in_range(self) -> None:
        torch.manual_seed(6)
        jacobi = _model('jacobi').eval()
        torch.manual_seed(6)
        bounded = _model('chebyshev_bounded').eval()
        torch.testing.assert_close(jacobi(self.x), bounded(self.x))
        for name, p in bounded.named_parameters():
            if name.endswith('.a'):
                p.data.fill_(50.0)
        for block in (m for layer in bounded.mg_blocks for m in layer if hasattr(m, 'weight') and callable(m.weight)):
            self.assertLess(float(block.weight()), 2.0 + 1e-6)
            self.assertGreater(float(block.weight()), 0.0)

    def test_chebyshev_starts_as_jacobi(self) -> None:
        torch.manual_seed(1)
        jacobi = _model('jacobi')
        torch.manual_seed(1)
        chebyshev = _model('chebyshev')
        jacobi.eval()
        chebyshev.eval()
        torch.testing.assert_close(jacobi(self.x), chebyshev(self.x))


if __name__ == '__main__':
    unittest.main()

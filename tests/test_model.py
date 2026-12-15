#!/usr/bin/env python3
"""
Unit tests of the MGNet model: shapes, training steps and the smoothers' learned parameters.

Run with: uv run python -m unittest tests/test_model.py
"""

import unittest

import torch

from mgnet.model import MGNet, default_device, mgnet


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
        names = {'damped_jacobi': 'acceleration', 'chebyshev': '.w', 'multistep': 'coef'}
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

#!/usr/bin/env python3
"""
Evaluate a trained model: uniform truncation (k steps on every level) against residual-guided
stopping (per input and level, ||r_k|| / ||r_0|| <= tau), as test accuracy against compute.
"""

import argparse
from pathlib import Path

import torch

import adaptive
from common import build_model, device, load_cifar10, normalize, write_json

SHUFFLES = 5  # random permutations per operating point for the shuffled control
FLOOR_TAUS = [0.99, 0.97, 0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5]
TAUS = [0.99, 0.98, 0.97, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05, 0.0]


def run(model, costs, x_test, y_test, limits=None, norms_out=None, **kw):
    correct, macs, steps, confidence, hits = [], [], [], [], []
    with torch.no_grad():
        for b in range(0, x_test.shape[0], 500):
            lim = None if limits is None else limits[b : b + 500].to(model.loaded_device)
            res = adaptive.forward(model, normalize(x_test[b : b + 500].to(model.loaded_device)), limits=lim, **kw)
            if norms_out is not None:
                norms_out.append([lv.norms.cpu() for lv in res.levels])
            prob = res.logits.float().softmax(1)
            ok = res.logits.argmax(1).cpu() == y_test[b : b + 500]
            hits.append(ok)
            confidence.append(prob.max(1).values.cpu())
            macs.append(adaptive.macs_per_input(costs, res.levels).cpu())
            steps.append(torch.stack([lv.steps for lv in res.levels], dim=1).cpu())
    hits, macs, steps, confidence = torch.cat(hits), torch.cat(macs), torch.cat(steps), torch.cat(confidence)
    return hits, macs, steps, confidence


def shuffled_control(entry, model, costs, x_test, y_test, steps, full, gen):
    """
    The same per-level step counts as `steps`, handed to randomly permuted inputs. If the residual picks
    which inputs need more steps, it must beat this at the same cost. Averaged over SHUFFLES permutations.
    """
    if steps.float().std(0).max() == 0:
        return
    accs = []
    for _ in range(SHUFFLES):
        shuffled = steps[torch.randperm(steps.shape[0], generator=gen)]
        hc, mc, sc, _ = run(model, costs, x_test, y_test, limits=shuffled)
        accs.append(100 * float(hc.float().mean()))
    entry['shuffled'] = summary(hc, mc, sc, full)  # cost and steps are the same for every permutation
    entry['shuffled']['acc'] = sum(accs) / len(accs)
    entry['shuffled']['acc_runs'] = accs


def summary(hits, macs, steps, full_macs):
    return {
        'acc': 100 * float(hits.float().mean()),
        'macs_m': float(macs.mean()) / 1e6,
        'cost': float(macs.mean()) / full_macs,
        'mean_steps_per_level': [float(s) for s in steps.float().mean(0)],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--channels', type=int, default=64)
    p.add_argument('--steps', type=int, default=4)
    p.add_argument('--smoother', default='jacobi', choices=('jacobi', 'minimal_residual'))
    a = p.parse_args()
    dev = device()
    _, _, x_test, y_test = load_cifar10(a.data)
    model = build_model(a.channels, a.steps, smoother=a.smoother).to(dev)
    model.load_state_dict(torch.load(a.out / f'{a.name}.pt', map_location=dev))
    model.eval()
    costs = adaptive.level_costs(model)
    norms = []
    hits, macs, steps, _ = run(model, costs, x_test, y_test, norms_out=norms)
    full = float(macs.mean())
    result = {'name': a.name, 'device': str(dev), 'full_macs_m': full / 1e6, 'uniform': [], 'adaptive': []}
    # Does smoothing shrink the residual? Median ||r_{k+1}|| / ||r_k|| per level and step, at full depth.
    per_level = [torch.cat([n[level] for n in norms]) for level in range(len(model.mg_blocks))]
    result['median_step_ratio'] = [
        [float((n[:, k + 1] / n[:, k]).median()) for k in range(n.shape[1] - 1)] for n in per_level
    ]
    result['frac_contracting'] = [float((n[:, -1] < n[:, 0]).float().mean()) for n in per_level]
    gen = torch.Generator().manual_seed(0)
    for k in range(1, a.steps + 1):
        h, m, s, _ = run(model, costs, x_test, y_test, steps=[k] * len(model.mg_blocks))
        result['uniform'].append({'k': k, **summary(h, m, s, full)})
        print(f"[{a.name}] uniform k={k}: {result['uniform'][-1]}", flush=True)
    for tau in TAUS:
        h, m, s, c = run(model, costs, x_test, y_test, tau=tau)
        entry = {'tau': tau, **summary(h, m, s, full)}
        # Do inputs that the residual sends through more steps tend to be the harder ones?
        total = s.sum(1).float()
        entry['acc_by_steps_quartile'] = []
        if total.std() > 0:
            edges = torch.quantile(total, torch.tensor([0.25, 0.5, 0.75]))
            bins = torch.bucketize(total, edges, right=True)
            for q in range(4):
                sel = bins == q
                if sel.any():
                    entry['acc_by_steps_quartile'].append(
                        {'q': q, 'n': int(sel.sum()), 'acc': 100 * float(h[sel].float().mean()), 'steps': float(total[sel].mean())}
                    )
            entry['corr_steps_wrong'] = float(torch.corrcoef(torch.stack([total, (~h).float()]))[0, 1])
            entry['corr_steps_confidence'] = float(torch.corrcoef(torch.stack([total, c]))[0, 1])
        # Control: the same step counts, handed to randomly chosen inputs. If the residual picks which
        # inputs need more steps, it must beat this at the same cost.
        shuffled_control(entry, model, costs, x_test, y_test, s, full, gen)
        result['adaptive'].append(entry)
        print(f"[{a.name}] tau={tau}: acc {entry['acc']:.2f} cost {entry['cost']:.3f} steps {entry['mean_steps_per_level']} "
              f"shuffled {entry.get('shuffled', {}).get('acc', float('nan')):.2f}", flush=True)
    # Residual stopping on top of a floor: every input runs `m` steps on every level, and the residual
    # only decides the steps beyond them. Compared with uniform truncation at k = m and k = m + 1.
    result['floor'] = []
    for m in range(1, a.steps):
        for tau in FLOOR_TAUS:
            h, ms, s, _ = run(model, costs, x_test, y_test, tau=tau, min_steps=m)
            entry = {'min_steps': m, 'tau': tau, **summary(h, ms, s, full)}
            shuffled_control(entry, model, costs, x_test, y_test, s, full, gen)
            result['floor'].append(entry)
            print(f"[{a.name}] floor m={m} tau={tau}: acc {entry['acc']:.2f} cost {entry['cost']:.3f} "
                  f"shuffled {entry.get('shuffled', {}).get('acc', float('nan')):.2f}", flush=True)
    write_json(a.out / f'{a.name}.eval.json', result)


if __name__ == '__main__':
    main()

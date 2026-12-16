"""Compare the book-based MgNet methods: 5 epochs on CIFAR-10, batch 512, everything on the XPU. One JSON line per run."""
import sys, time, json
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments' / 'residual_stopping'))
from common import load_cifar10, normalize, cosine_lr, data_root, seed, synchronize
import torch.nn.functional as F
from mgnet.model import mgnet, MGBlockProjection, MGBlockRestriction

from mgnet.model import default_device
dev = default_device()
SEED = seed(0)
xtr, ytr, xte, yte = load_cifar10(data_root(ROOT / 'data'))
# The whole data set (180 MB as uint8) lives on the XPU; augmentation and normalisation run there too.
xtr, ytr, xte, yte = xtr.to(dev), ytr.to(dev), xte.to(dev), yte.to(dev)
BASE = torch.arange(32, device=dev)


def augment_xpu(images, gen):
    """Random 32x32 crop of the 4-pixel padded image and a horizontal flip, on the XPU (offsets from a CPU generator)."""
    n = images.shape[0]
    dx = torch.randint(0, 9, (n,), generator=gen).to(dev)
    dy = torch.randint(0, 9, (n,), generator=gen).to(dev)
    flip = (torch.rand(n, generator=gen) < 0.5).to(dev)
    padded = F.pad(images, (4, 4, 4, 4))
    rows = (dy[:, None] + BASE[None, :])[:, :, None].expand(n, 32, 32)
    cols = (dx[:, None] + BASE[None, :])[:, None, :].expand(n, 32, 32)
    idx = torch.arange(n, device=dev)[:, None, None]
    out = padded.permute(0, 2, 3, 1)[idx, rows, cols].permute(0, 3, 1, 2)
    return torch.where(flip[:, None, None, None], out.flip(3), out)
EPOCHS, B, LR, EVAL_B = 5, 512, 0.2, 1000  # lr 0.1 at batch 128, scaled by sqrt(4)
ALL = dict(damped_correction=True, tie_prolongation=True, symmetric_post=True, coarse_scaling=True)
RUNS = [  # label, smoother, steps per level (list), contraction penalty, extra model kwargs
    # Smoothers and operators (down cycle, 4 steps per level)
    ('jacobi', 'jacobi', [4] * 4, 0.0, {}),
    ('chebyshev_smoothing', 'chebyshev_smoothing', [4] * 4, 0.0, {}),
    ('chebyshev_interval', 'chebyshev_interval', [4] * 4, 0.0, {}),
    ('jacobi, positive A', 'jacobi', [4] * 4, 0.0, dict(operator='positive')),
    ('minimal_residual, positive A', 'minimal_residual', [4] * 4, 0.0, dict(operator='positive')),
    ('jacobi, coarse solve', 'jacobi', [4, 4, 4, 0], 0.0, dict(coarse_solve=True)),
    ('jacobi, positive A, coarse solve', 'jacobi', [4, 4, 4, 0], 0.0, dict(operator='positive', coarse_solve=True)),
    # Cycles (2 steps per level)
    ('down (2 steps)', 'jacobi', [2] * 4, 0.0, {}),
    ('V', 'jacobi', [2] * 4, 0.0, dict(cycle='v')),
    ('V, damped correction', 'jacobi', [2] * 4, 0.0, dict(cycle='v', damped_correction=True)),
    ('V, tied P + symmetric post', 'jacobi', [2] * 4, 0.0, dict(cycle='v', tie_prolongation=True, symmetric_post=True)),
    ('V, coarse scaling', 'jacobi', [2] * 4, 0.0, dict(cycle='v', coarse_scaling=True)),
    ('FMG', 'jacobi', [2] * 4, 0.0, dict(cycle='fmg')),
    ('V, all options + coarse solve', 'jacobi', [2, 2, 2, 0], 0.0, dict(cycle='v', coarse_solve=True, **ALL)),
    # Ablations of the tied/symmetric run, and nested iteration at the batch-128 learning rate
    ('V, tied P', 'jacobi', [2] * 4, 0.0, dict(cycle='v', tie_prolongation=True)),
    ('V, symmetric post', 'jacobi', [2] * 4, 0.0, dict(cycle='v', symmetric_post=True)),
    ('FMG, lr 0.1', 'jacobi', [2] * 4, 0.0, dict(cycle='fmg', lr=0.1)),
]
# Optional: run only the labels given on the command line (results are appended to stdout as before).
if len(sys.argv) > 1:
    wanted = set(sys.argv[1:])
    unknown = wanted - {r[0] for r in RUNS}
    if unknown:
        raise SystemExit(f'unknown run labels: {sorted(unknown)}')
    RUNS = [r for r in RUNS if r[0] in wanted]
GAMMA = 0.8


def attach_residual_hooks(model, store):
    """Record ||f - A u|| per input before each level's first smoother and after every smoother."""
    hooks = []
    for level, layer in enumerate(model.mg_blocks):
        smoothers = [m for m in layer if not isinstance(m, (MGBlockProjection, MGBlockRestriction))]
        if not smoothers:
            continue
        A = smoothers[0].A
        def pre(mod, inp, lvl=level, A=A):
            u, _, f = inp[0]
            store[lvl] = [(f - A(u)).flatten(1).norm(dim=1)]
        def post(mod, inp, out, lvl=level, A=A):
            u, _, f = out
            store[lvl].append((f - A(u)).flatten(1).norm(dim=1))
        hooks.append(smoothers[0].register_forward_pre_hook(pre))
        hooks += [m.register_forward_hook(post) for m in smoothers]
    return hooks


def penalty(store):
    terms = []
    for norms in store.values():
        n = torch.stack(norms, 1)
        terms.append(torch.relu(n[:, 1:] / (n[:, :-1] + 1e-6) - GAMMA).mean())
    return torch.stack(terms).mean()


for label, smoother, steps, lam, extra_kwargs in RUNS:
    extra_kwargs = dict(extra_kwargs)
    lr = extra_kwargs.pop('lr', LR)
    torch.manual_seed(SEED); gen = torch.Generator().manual_seed(SEED)
    model = mgnet(smoother, in_channels=3, n_chan_u=64, n_chan_f=64, n_classes=10, n_iter=steps, **extra_kwargs).to(dev)
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.SGD([{'params': decay, 'weight_decay': 5e-4}, {'params': no_decay, 'weight_decay': 0.0}],
                          lr=0.1, momentum=0.9, nesterov=True)
    store = {}
    hooks = attach_residual_hooks(model, store) if lam > 0 else []
    nb = xtr.shape[0] // B; step = 0; train_time = 0.0; curve = []
    diverged = None
    for ep in range(EPOCHS):
        if diverged:
            break
        model.train(); perm = torch.randperm(xtr.shape[0], generator=gen).to(dev); t0 = time.time()
        for b in range(nb):
            idx = perm[b * B:(b + 1) * B]
            x = normalize(augment_xpu(xtr[idx], gen)); y = ytr[idx]
            for g in opt.param_groups: g['lr'] = cosine_lr(step, EPOCHS * nb, lr, nb)
            loss = torch.nn.functional.cross_entropy(model(x), y)
            if lam > 0:
                loss = loss + lam * penalty(store)
            if not torch.isfinite(loss):
                diverged = (ep + 1, b)
                break
            opt.zero_grad(); loss.backward(); opt.step(); step += 1
        synchronize(dev); train_time += time.time() - t0
        model.eval(); correct = 0
        with torch.no_grad():
            for b in range(0, 10000, EVAL_B):
                correct += int((model(normalize(xte[b:b + EVAL_B])).argmax(1) == yte[b:b + EVAL_B]).sum())
        curve.append(correct / 100)
        print(f'{label} epoch {ep + 1}: {correct / 100:.2f}%', file=sys.stderr, flush=True)
    for h in hooks:
        h.remove()
    if diverged:
        # The weights are not finite; the diagnostics (and LAPACK in the Fourier analysis) would fail on them.
        print(json.dumps({'label': label, 'seed': SEED, 'device': str(dev), 'batch': B, 'lr': lr, 'params': model.parameters_count, 'diverged': True,
                          'diverged_at': {'epoch': diverged[0], 'batch': diverged[1]}, 'curve': curve,
                          'acc': curve[-1] if curve else None}), flush=True)
        continue
    # Residual diagnostics on the test set: median final / initial ratio per level, share of inputs contracting.
    ratios = {}
    hooks = attach_residual_hooks(model, store)
    with torch.no_grad():
        for b in range(0, 10000, EVAL_B):
            model(normalize(xte[b:b + EVAL_B]))
            for lvl, norms in store.items():
                ratios.setdefault(lvl, []).append(norms[-1] / norms[0])
    for h in hooks:
        h.remove()
    ratios = [torch.cat(ratios[l]) for l in sorted(ratios)]
    extra = {}
    try:
        from mgnet.analysis import model_smoothing_analysis
        lfa = model_smoothing_analysis(model, n=24)
        extra['lfa_smoothing_per_step'] = [None if r is None else round(r['smoothing_per_step'], 3) for r in lfa]
    except Exception as exc:  # the analysis covers one-step Jacobi-type smoothers only
        extra['lfa_error'] = str(exc)[:80]
    if smoother == 'chebyshev_interval':
        extra['interval'] = [[round(float(v), 3) for v in layer[0].schedule.interval()] for layer in model.mg_blocks]
    if 'coarse_scaling' in extra_kwargs or extra_kwargs.get('coarse_scaling'):
        extra['s'] = [round(float(layer[-1].scale()), 3) for layer in list(model.mg_blocks)[:-1]]
    if smoother == 'chebyshev_poly':
        extra['rho'] = [round(float(layer[0].schedule.rho), 3) for layer in model.mg_blocks]
    if smoother in ('chebyshev', 'chebyshev_bounded'):
        extra['w'] = [[round(float(m.weight()), 3) for m in layer if hasattr(m, 'weight') and callable(m.weight)] for layer in model.mg_blocks]
    print(json.dumps({'label': label, 'seed': SEED, 'device': str(dev), 'batch': B, 'lr': lr, 'params': model.parameters_count, 'acc': curve[-1], 'curve': curve,
                      's_per_epoch': round(train_time / EPOCHS, 1),
                      'median_ratio': [round(float(r.median()), 3) for r in ratios],
                      'contracting': [round(float((r < 1).float().mean()), 3) for r in ratios], **extra}), flush=True)

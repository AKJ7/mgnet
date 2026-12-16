"""Compare MgNet smoothers: 5 epochs on CIFAR-10 on the XPU. One JSON line per run."""
import sys, time, json
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments' / 'residual_stopping'))
from common import load_cifar10, normalize, augment, cosine_lr, data_root, seed, synchronize
from mgnet.model import mgnet, MGBlockProjection, MGBlockRestriction

from mgnet.model import default_device
dev = default_device()
SEED = seed(0)
xtr, ytr, xte, yte = load_cifar10(data_root(ROOT / 'data'))
EPOCHS, B = 5, 128
RUNS = [  # label, smoother, steps per level, contraction penalty
    ('jacobi', 'jacobi', 4, 0.0),
    ('minimal_residual', 'minimal_residual', 4, 0.0),
    ('red_black_gs', 'red_black_gs', 4, 0.0),
    ('red_black_gs (2 steps)', 'red_black_gs', 2, 0.0),
    ('chebyshev', 'chebyshev', 4, 0.0),
    ('chebyshev_bounded', 'chebyshev_bounded', 4, 0.0),
    ('chebyshev_poly', 'chebyshev_poly', 4, 0.0),
    ('chebyshev4', 'chebyshev4', 4, 0.0),
    ('jacobi + penalty', 'jacobi', 4, 0.1),
    ('chebyshev_poly + penalty', 'chebyshev_poly', 4, 0.1),
    ('chebyshev4 + penalty', 'chebyshev4', 4, 0.1),
]
GAMMA = 0.8


def attach_residual_hooks(model, store):
    """Record ||f - A u|| per input before each level's first smoother and after every smoother."""
    hooks = []
    for level, layer in enumerate(model.mg_blocks):
        smoothers = [m for m in layer if not isinstance(m, (MGBlockProjection, MGBlockRestriction))]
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


for label, smoother, steps, lam in RUNS:
    torch.manual_seed(SEED); gen = torch.Generator().manual_seed(SEED)
    model = mgnet(smoother, in_channels=3, n_chan_u=64, n_chan_f=64, n_classes=10, n_iter=[steps] * 4).to(dev)
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.SGD([{'params': decay, 'weight_decay': 5e-4}, {'params': no_decay, 'weight_decay': 0.0}],
                          lr=0.1, momentum=0.9, nesterov=True)
    store = {}
    hooks = attach_residual_hooks(model, store) if lam > 0 else []
    nb = xtr.shape[0] // B; step = 0; train_time = 0.0; curve = []
    for ep in range(EPOCHS):
        model.train(); perm = torch.randperm(xtr.shape[0], generator=gen); t0 = time.time()
        for b in range(nb):
            idx = perm[b * B:(b + 1) * B]
            x = normalize(augment(xtr[idx], gen).to(dev)); y = ytr[idx].to(dev)
            for g in opt.param_groups: g['lr'] = cosine_lr(step, EPOCHS * nb, 0.1, nb)
            loss = torch.nn.functional.cross_entropy(model(x), y)
            if lam > 0:
                loss = loss + lam * penalty(store)
            opt.zero_grad(); loss.backward(); opt.step(); step += 1
        synchronize(dev); train_time += time.time() - t0
        model.eval(); correct = 0
        with torch.no_grad():
            for b in range(0, 10000, 500):
                correct += int((model(normalize(xte[b:b + 500].to(dev))).argmax(1).cpu() == yte[b:b + 500]).sum())
        curve.append(correct / 100)
        print(f'{label} epoch {ep + 1}: {correct / 100:.2f}%', file=sys.stderr, flush=True)
    for h in hooks:
        h.remove()
    # Residual diagnostics on the test set: median final / initial ratio per level, share of inputs contracting.
    ratios = {}
    hooks = attach_residual_hooks(model, store)
    with torch.no_grad():
        for b in range(0, 10000, 500):
            model(normalize(xte[b:b + 500].to(dev)))
            for lvl, norms in store.items():
                ratios.setdefault(lvl, []).append((norms[-1] / norms[0]).cpu())
    for h in hooks:
        h.remove()
    ratios = [torch.cat(ratios[l]) for l in sorted(ratios)]
    extra = {}
    if smoother == 'chebyshev_poly':
        extra['rho'] = [round(float(layer[0].schedule.rho), 3) for layer in model.mg_blocks]
    if smoother in ('chebyshev', 'chebyshev_bounded'):
        extra['w'] = [[round(float(m.weight()), 3) for m in layer if hasattr(m, 'weight') and callable(m.weight)] for layer in model.mg_blocks]
    print(json.dumps({'label': label, 'seed': SEED, 'device': str(dev), 'params': model.parameters_count, 'acc': curve[-1], 'curve': curve,
                      's_per_epoch': round(train_time / EPOCHS, 1),
                      'median_ratio': [round(float(r.median()), 3) for r in ratios],
                      'contracting': [round(float((r < 1).float().mean()), 3) for r in ratios], **extra}), flush=True)

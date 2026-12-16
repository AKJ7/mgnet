"""Compare jacobi / chebyshev / chebyshev_poly smoothers: 5 epochs on CIFAR-10 on the XPU, 4 steps per level."""
import sys, time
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
EPOCHS, B = int(sys.argv[1]), 128


def residual_ratios(model):
    """Median ||f - A u_last|| / ||f - A u_first|| per level on the test set (hooks on the smoothers)."""
    store = {}
    hooks = []
    for level, layer in enumerate(model.mg_blocks):
        smoothers = [m for m in layer if not isinstance(m, (MGBlockProjection, MGBlockRestriction))]
        A = smoothers[0].A
        def first(mod, inp, lvl=level, A=A):
            u, _, f = inp[0]
            store.setdefault(lvl, [[], []])[0].append((f - A(u)).flatten(1).norm(dim=1).cpu())
        def last(mod, inp, out, lvl=level, A=A):
            u, _, f = out
            store[lvl][1].append((f - A(u)).flatten(1).norm(dim=1).cpu())
        hooks += [smoothers[0].register_forward_pre_hook(first), smoothers[-1].register_forward_hook(last)]
    with torch.no_grad():
        for b in range(0, 10000, 500):
            model(normalize(xte[b:b + 500].to(dev)))
    for h in hooks:
        h.remove()
    return [float((torch.cat(store[l][1]) / torch.cat(store[l][0])).median()) for l in sorted(store)]


for smoother in sys.argv[2:]:
    torch.manual_seed(SEED); gen = torch.Generator().manual_seed(SEED)
    model = mgnet(smoother, in_channels=3, n_chan_u=64, n_chan_f=64, n_classes=10, n_iter=[4] * 4).to(dev)
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.SGD([{'params': decay, 'weight_decay': 5e-4}, {'params': no_decay, 'weight_decay': 0.0}],
                          lr=0.1, momentum=0.9, nesterov=True)
    nb = xtr.shape[0] // B; step = 0; train_time = 0.0
    for ep in range(EPOCHS):
        model.train(); perm = torch.randperm(xtr.shape[0], generator=gen); t0 = time.time()
        for b in range(nb):
            idx = perm[b * B:(b + 1) * B]
            x = normalize(augment(xtr[idx], gen).to(dev)); y = ytr[idx].to(dev)
            for g in opt.param_groups: g['lr'] = cosine_lr(step, EPOCHS * nb, 0.1, nb)
            loss = torch.nn.functional.cross_entropy(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step(); step += 1
        synchronize(dev); train_time += time.time() - t0
        model.eval(); correct = 0
        with torch.no_grad():
            for b in range(0, 10000, 500):
                correct += int((model(normalize(xte[b:b + 500].to(dev))).argmax(1).cpu() == yte[b:b + 500]).sum())
        print(f'{smoother:>15} epoch {ep + 1}: test acc {correct / 100:.2f}%', flush=True)
    extra = ''
    if smoother == 'chebyshev_poly':
        scheds = [layer[0].schedule for layer in model.mg_blocks]
        extra = ' rho ' + str([round(float(s.rho), 3) for s in scheds]) + ' omega(l=1) ' + str([round(float(scheds[0].omega(k)), 3) for k in range(4)])
    if smoother == 'chebyshev':
        extra = ' w ' + str([[round(float(m.w), 3) for m in layer if hasattr(m, 'w')] for layer in model.mg_blocks])
    print(f'{smoother:>15}: params {model.parameters_count}  final {correct / 100:.2f}%  {train_time / EPOCHS:.0f}s/epoch  '
          f'residual ratio per level {[round(r, 3) for r in residual_ratios(model)]}{extra}', flush=True)

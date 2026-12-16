#!/usr/bin/env python3
"""
Why do symmetric post-smoothing and nested iteration fail? Train one epoch (batch 512, lr 0.1) and evaluate the
test set twice: with batch normalization's stored running statistics (eval mode, as in every reported accuracy) and
with each test batch's own statistics (train-mode normalization, no parameter update). A large gap means the stored
statistics do not fit the inputs, which happens when one normalization layer sees differently distributed inputs
in different calls (pre- and post-smoothing; restriction of f alone and inside a cycle).
Writes results/bn_diagnostic.json.
"""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments' / 'residual_stopping'))
from common import cosine_lr, data_root, load_cifar10, normalize  # noqa: E402
from mgnet.model import default_device, mgnet  # noqa: E402

dev = default_device()
xtr, ytr, xte, yte = (t.to(dev) for t in load_cifar10(data_root(ROOT / 'data')))
B, LR = 512, 0.1
CONFIGS = {'V': dict(cycle='v'), 'V, symmetric post': dict(cycle='v', symmetric_post=True), 'FMG': dict(cycle='fmg')}


def accuracy(model, batch_stats: bool) -> float:
    model.train(batch_stats)
    saved = {k: v.clone() for k, v in model.state_dict().items()}  # train-mode BN updates running stats
    correct = 0
    with torch.no_grad():
        for b in range(0, 10000, 1000):
            correct += int((model(normalize(xte[b:b + 1000])).argmax(1) == yte[b:b + 1000]).sum())
    model.load_state_dict(saved)
    return correct / 100


out = {}
for label, kwargs in CONFIGS.items():
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    model = mgnet('jacobi', in_channels=3, n_chan_u=64, n_chan_f=64, n_classes=10, n_iter=[2] * 4, **kwargs).to(dev)
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.SGD([{'params': decay, 'weight_decay': 5e-4}, {'params': no_decay, 'weight_decay': 0.0}],
                          lr=LR, momentum=0.9, nesterov=True)
    nb = xtr.shape[0] // B
    perm = torch.randperm(xtr.shape[0], generator=gen).to(dev)
    model.train()
    correct = seen = 0
    for b in range(nb):
        idx = perm[b * B:(b + 1) * B]
        x, y = normalize(xtr[idx]), ytr[idx]
        for g in opt.param_groups:
            g['lr'] = cosine_lr(b, nb, LR, nb // 5)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
        correct += int((logits.argmax(1) == y).sum()); seen += y.shape[0]
    out[label] = {'train_acc': 100 * correct / seen, 'test_acc_running_stats': accuracy(model, False),
                  'test_acc_batch_stats': accuracy(model, True)}
    print(label, out[label], flush=True)
(Path(__file__).resolve().parent / 'results' / 'bn_diagnostic.json').write_text(
    json.dumps({'device': str(dev), 'epochs': 1, 'batch': B, 'lr': LR, 'runs': out}, indent=1))

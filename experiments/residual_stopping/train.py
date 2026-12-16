#!/usr/bin/env python3
"""
Train an MgNet (Jacobi or minimal residual smoother) for the residual-stopping experiments.

Variants:
- baseline: cross-entropy only
- --penalty L --gamma G: adds L * contraction_penalty (every step should shrink ||r|| by G)
- --truncate P: with probability P per batch and level, run a random number of steps (1..K)
"""

import argparse
import random
import time
from pathlib import Path

import torch

import adaptive
from common import augment, build_model, cosine_lr, device, load_cifar10, normalize, synchronize, write_json


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--name', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--channels', type=int, default=64)
    p.add_argument('--steps', type=int, default=4, help='smoothing steps per level (the maximum)')
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--lr', type=float, default=0.1)
    p.add_argument('--penalty', type=float, default=0.0)
    p.add_argument('--gamma', type=float, default=0.8)
    p.add_argument('--truncate', type=float, default=0.0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--smoother', default='jacobi', choices=('jacobi', 'minimal_residual'))
    p.add_argument('--bf16', action='store_true', help='autocast to bfloat16 on the accelerator')
    p.add_argument('--max-batches', type=int, default=0, help='stop each epoch early (timing runs)')
    p.add_argument('--data-on-device', action='store_true', help='keep the data set and augmentation on the accelerator')
    a = p.parse_args()

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    dev = device()
    x_train, y_train, x_test, y_test = load_cifar10(a.data)
    if a.data_on_device:
        x_train, y_train, x_test, y_test = (t.to(dev) for t in (x_train, y_train, x_test, y_test))
    model = build_model(a.channels, a.steps, smoother=a.smoother).to(dev)
    decay = [q for n, q in model.named_parameters() if q.ndim > 1]
    no_decay = [q for n, q in model.named_parameters() if q.ndim <= 1]
    opt = torch.optim.SGD(
        [{'params': decay, 'weight_decay': 5e-4}, {'params': no_decay, 'weight_decay': 0.0}],
        lr=a.lr,
        momentum=0.9,
        nesterov=True,
    )
    gen = torch.Generator().manual_seed(a.seed)
    n_batches = x_train.shape[0] // a.batch
    if a.max_batches:
        n_batches = min(n_batches, a.max_batches)
    total = a.epochs * n_batches
    levels = len(model.mg_blocks)
    log = {'args': {k: str(v) for k, v in vars(a).items()}, 'device': str(dev), 'params': model.parameters_count}
    history = []
    step = 0
    for epoch in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(x_train.shape[0], generator=gen).to(x_train.device)
        t0 = time.time()
        seen = correct = 0
        ce_sum = pen_sum = 0.0
        for b in range(n_batches):
            idx = perm[b * a.batch : (b + 1) * a.batch]
            x = normalize(augment(x_train[idx], gen).to(dev, non_blocking=True))
            y = y_train[idx].to(dev, non_blocking=True)
            steps = None
            if a.truncate > 0:
                steps = [random.randint(1, a.steps) if random.random() < a.truncate else a.steps for _ in range(levels)]
            for g in opt.param_groups:
                g['lr'] = cosine_lr(step, total, a.lr, warmup=n_batches)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=a.bf16):
                res = adaptive.forward(model, x, steps=steps)
                ce = torch.nn.functional.cross_entropy(res.logits.float(), y)
            loss = ce
            pen = torch.zeros((), device=dev)
            if a.penalty > 0:
                pen = adaptive.contraction_penalty(res.levels, a.gamma)
                loss = loss + a.penalty * pen
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            seen += y.shape[0]
            correct += int((res.logits.argmax(1) == y).sum())
            ce_sum += float(ce) * y.shape[0]
            pen_sum += float(pen) * y.shape[0]
        synchronize(dev)
        train_time = time.time() - t0
        model.eval()
        test_correct = 0
        ratios = [[] for _ in range(levels)]
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=a.bf16):
            for b in range(0, x_test.shape[0], 500):
                res = adaptive.forward(model, normalize(x_test[b : b + 500].to(dev)))
                test_correct += int((res.logits.argmax(1).cpu() == y_test[b : b + 500].cpu()).sum())
                for lv, st in enumerate(res.levels):
                    ratios[lv].append((st.norms[:, -1] / st.norms[:, 0]).cpu())
        final_ratio = [float(torch.cat(r).median()) for r in ratios]
        entry = {
            'epoch': epoch,
            'train_acc': 100 * correct / seen,
            'train_ce': ce_sum / seen,
            'train_penalty': pen_sum / seen,
            'test_acc': 100 * test_correct / x_test.shape[0],
            'median_final_residual_ratio': final_ratio,
            'epoch_s': train_time,
        }
        history.append(entry)
        print(
            f"[{a.name}] epoch {epoch}/{a.epochs} train {entry['train_acc']:.2f}% test {entry['test_acc']:.2f}% "
            f"pen {entry['train_penalty']:.3f} ratio {[round(r, 3) for r in final_ratio]} {train_time:.0f}s",
            flush=True,
        )
        log['history'] = history
        write_json(a.out / f'{a.name}.train.json', log)
        torch.save(model.state_dict(), a.out / f'{a.name}.pt')


if __name__ == '__main__':
    main()

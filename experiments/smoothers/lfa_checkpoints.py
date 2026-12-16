#!/usr/bin/env python3
"""
Local Fourier analysis (mgnet.analysis) of the trained residual-stopping checkpoints (Jacobi smoother,
4 steps per level): linearised smoothing and asymptotic factors per step and level.
Writes results/lfa_checkpoints.json (or results/lfa_<dir>.json for other checkpoints).
"""
import json
from pathlib import Path

import torch

from mgnet.analysis import model_smoothing_analysis
from mgnet.model import default_device, mgnet

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = ROOT / 'experiments' / 'residual_stopping' / 'results'
OUT = Path(__file__).resolve().parent / 'results' / 'lfa_checkpoints.json'

import sys

# Optional: analyse other checkpoints, e.g. `lfa_checkpoints.py long baseline_long` reads
# results/long/baseline_long.pt and writes results/lfa_long.json.
if len(sys.argv) > 2:
    CHECKPOINTS = CHECKPOINTS / sys.argv[1]
    NAMES = tuple(sys.argv[2:])
    OUT = OUT.with_name(f'lfa_{sys.argv[1]}.json')
else:
    NAMES = ('baseline', 'penalty', 'truncate', 'both')

result = {}
dev = default_device()
for name in NAMES:
    model = mgnet('jacobi', in_channels=3, n_chan_u=64, n_chan_f=64, n_classes=10, n_iter=[4] * 4).to(dev)
    model.load_state_dict(torch.load(CHECKPOINTS / f'{name}.pt', map_location=dev))
    model.eval()
    result[name] = model_smoothing_analysis(model, n=32)
    print(name, [round(r['smoothing_per_step'], 3) for r in result[name]], flush=True)
OUT.write_text(json.dumps({'device': str(dev), 'n_frequencies': 32, 'levels': result}, indent=1))

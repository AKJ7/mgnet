#!/usr/bin/env python3
"""
Turn the experiment results (experiments/residual_stopping/results/*.json) into the paper's
generated files: LaTeX macros and tables (generated/*.tex) and plot data (generated/*.csv).

Every number in the paper's results comes from here, so the PDF cannot disagree with the runs.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / 'experiments' / 'residual_stopping' / 'results'
OUT = HERE / 'generated'
VARIANTS = [
    ('baseline', 'Baseline', 'Baseline'),
    ('penalty', 'Penalty', 'Contraction penalty'),
    ('truncate', 'Truncate', 'Truncation training'),
    ('both', 'Both', 'Penalty + truncation'),
]
# The minimal residual smoother (Jacobi-type correction with a per-input step length), results/mr/seed<k>/.
MR_VARIANTS = [
    ('mr', 'MR', 'Minimal residual'),
    ('mr_truncate', 'MRTruncate', 'Minimal residual + truncation'),
]
TOLERANCE = 0.5  # accuracy points below full depth that still count as "the same accuracy"
MAX_COST = 0.99  # operating points above this cost are full depth in all but name


def load(name: str, kind: str, directory: Path = RESULTS):
    path = directory / f'{name}.{kind}.json'
    return json.loads(path.read_text()) if path.exists() else None


def seed_dirs() -> list:
    """Seed 0 in results/ (this machine), further seeds in results/seed<k>/ (e.g. from Kaggle)."""
    extra = sorted((d for d in RESULTS.glob('seed*') if d.is_dir()), key=lambda d: int(d.name[4:]))
    return [RESULTS] + extra


def mr_seed_dirs() -> list:
    """The minimal residual runs: results/mr/seed<k>/, all trained on this machine."""
    return sorted((d for d in (RESULTS / 'mr').glob('seed*') if d.is_dir()), key=lambda d: int(d.name[4:]))


def aggregate(values):
    """(mean, sample standard deviation) of scalars, or elementwise of equal-length lists; None entries skipped."""
    if isinstance(values[0], list):
        cols = list(zip(*values))
        return [aggregate(list(c))[0] for c in cols], [aggregate(list(c))[1] for c in cols]
    xs = [v for v in values if v is not None]
    if not xs:
        return None, None
    m = sum(xs) / len(xs)
    sd = (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 if len(xs) > 1 else 0.0
    return m, sd


def variant_stats(tr: dict, ev: dict) -> dict:
    """The numbers the paper reports for one trained network (one seed)."""
    uniform = sorted(ev['uniform'], key=lambda u: u['k'])
    full_acc = uniform[-1]['acc']
    target = full_acc - TOLERANCE
    adaptive = sorted(ev['adaptive'], key=lambda a: a['cost'])
    points = [a for a in adaptive if a['cost'] < MAX_COST and 'shuffled' in a]
    vs_shuffled = [a['acc'] - a['shuffled']['acc'] for a in points]
    vs_uniform = [a['acc'] - interp_uniform(uniform, a['cost']) for a in points if interp_uniform(uniform, a['cost']) is not None]
    floor = {}
    floor_points = [f for f in ev.get('floor', []) if 'shuffled' in f and f['cost'] < MAX_COST]
    for m in sorted({f['min_steps'] for f in floor_points}):
        pts = [f for f in floor_points if f['min_steps'] == m]
        shuf = [f['acc'] - f['shuffled']['acc'] for f in pts]
        uni = [f['acc'] - interp_uniform(uniform, f['cost']) for f in pts]
        floor[m] = {
            'n': len(pts), 'shuf': mean(shuf), 'shuf_best': max(shuf), 'uni': mean(uni), 'uni_best': max(uni),
            'spread': mean([max(f['shuffled']['acc_runs']) - min(f['shuffled']['acc_runs']) for f in pts]),
        }
    return {
        'full_acc': full_acc,
        'uniform_acc': [u['acc'] for u in uniform],
        'uniform_cost': [u['cost'] for u in uniform],
        'final_ratio': tr['history'][-1]['median_final_residual_ratio'],
        'contracting': ev['frac_contracting'],
        'step_ratio_l1': ev['median_step_ratio'][0],
        'n_points': len(points),
        'vs_shuffled': mean(vs_shuffled),
        'best_shuf': max(vs_shuffled) if vs_shuffled else None,
        'vs_uniform': mean(vs_uniform),
        'cost_res': min_cost_within(adaptive, target),
        'cost_uni': uniform_min_cost_within(uniform, target),
        'floor': floor,
    }


def write_plot_data(name: str, ev: dict) -> None:
    """Uniform truncation, residual-guided stopping, the shuffled control and the floor variant (one seed)."""
    uniform = sorted(ev['uniform'], key=lambda u: u['k'])
    adaptive = sorted(ev['adaptive'], key=lambda a: a['cost'])
    points = [a for a in adaptive if a['cost'] < MAX_COST and 'shuffled' in a]
    (OUT / f'uniform_{name}.csv').write_text('cost,acc,k\n' + ''.join(f"{u['cost']:.4f},{u['acc']:.3f},{u['k']}\n" for u in uniform))
    (OUT / f'adaptive_{name}.csv').write_text(
        'cost,acc,tau\n' + ''.join(f"{a['cost']:.4f},{a['acc']:.3f},{a['tau']}\n" for a in adaptive if a['cost'] > 0.3))
    (OUT / f'shuffled_{name}.csv').write_text(
        'cost,acc,tau\n' + ''.join(f"{a['shuffled']['cost']:.4f},{a['shuffled']['acc']:.3f},{a['tau']}\n" for a in points if a['cost'] > 0.3))
    floor = [f for f in ev.get('floor', []) if 'shuffled' in f and f['cost'] < MAX_COST]
    (OUT / f'floor_{name}.csv').write_text(
        'cost,acc,m,tau\n' + ''.join(f"{f['cost']:.4f},{f['acc']:.3f},{f['min_steps']},{f['tau']}\n" for f in floor))


def interp_uniform(uniform, cost):
    """Accuracy of uniform truncation at `cost`, linearly interpolated between its k points."""
    pts = sorted((u['cost'], u['acc']) for u in uniform)
    if cost < pts[0][0]:
        return None
    for (c0, a0), (c1, a1) in zip(pts, pts[1:]):
        if c0 <= cost <= c1:
            return a0 + (a1 - a0) * (cost - c0) / (c1 - c0)
    return pts[-1][1]


def min_cost_within(points, target):
    ok = [p['cost'] for p in points if p['acc'] >= target]
    return min(ok) if ok else None


def uniform_min_cost_within(uniform, target):
    """Smallest cost on the piecewise-linear uniform curve whose accuracy reaches `target`."""
    pts = sorted((u['cost'], u['acc']) for u in uniform)
    if pts[0][1] >= target:
        return pts[0][0]
    for (c0, a0), (c1, a1) in zip(pts, pts[1:]):
        if a1 >= target > a0:
            return c0 + (c1 - c0) * (target - a0) / (a1 - a0)
    return None


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def fmt(x, nd=1, sign=False):
    if x is None:
        return '--'
    if round(x, nd) == 0:
        x = 0.0  # no "-0.00"
    text = f'{x:+.{nd}f}' if sign else f'{x:.{nd}f}'
    return text.replace('-', '$-$')


def pct(x, nd=0):
    return None if x is None else 100 * x


def main() -> int:
    OUT.mkdir(exist_ok=True)
    macros, have = [], []
    rows_uniform, rows_residual, rows_adaptive, rows_floor = [], [], [], []
    seeds = seed_dirs()
    macros.append(f'\\newcommand{{\\nSeeds}}{{{len(seeds)}}}')
    sd_max_ratio = 0.0
    for name, macro, label in VARIANTS + MR_VARIANTS:
        per_seed = []
        if name == MR_VARIANTS[0][0] and mr_seed_dirs():
            # A rule between the Jacobi variants and the minimal residual ones in every table.
            for rows in (rows_uniform, rows_residual, rows_adaptive):
                rows.append('\\midrule')
        for directory in (mr_seed_dirs() if name.startswith('mr') else seeds):
            tr, ev = load(name, 'train', directory), load(name, 'eval', directory)
            if tr is None or ev is None or 'shuffled' not in json.dumps(ev):
                print(f'missing or outdated results for {name} in {directory}', file=sys.stderr)
                continue
            per_seed.append((tr, ev, variant_stats(tr, ev)))
        if not per_seed:
            continue
        have.append((name, macro, label))
        tr0, ev0, _ = per_seed[0]  # seed 0 (this machine): plot data, timing, model size
        write_plot_data(name, ev0)
        stats = [st for _, _, st in per_seed]
        agg = {k: aggregate([st[k] for st in stats]) for k in stats[0] if k != 'floor'}
        m_, sd_ = (lambda k: agg[k][0]), (lambda k: agg[k][1])
        sd_max_ratio = max(sd_max_ratio, max(sd_('final_ratio')))
        macros += [
            f'\\newcommand{{\\accFull{macro}}}{{{m_("full_acc"):.2f}}}',
            f'\\newcommand{{\\accFullSD{macro}}}{{{sd_("full_acc"):.2f}}}',
            f'\\newcommand{{\\epochs{macro}}}{{{len(tr0["history"])}}}',
            f'\\newcommand{{\\epochTime{macro}}}{{{sum(h["epoch_s"] for h in tr0["history"]) / len(tr0["history"]):.0f}}}',
            f'\\newcommand{{\\nSeeds{macro}}}{{{len(per_seed)}}}',
        ]
        for k, (acc, sd) in enumerate(zip(m_('uniform_acc'), sd_('uniform_acc'))):
            macros.append(f'\\newcommand{{\\accUniform{macro}{"ABCD"[k]}}}{{{acc:.2f}}}')
            macros.append(f'\\newcommand{{\\accUniformSD{macro}{"ABCD"[k]}}}{{{sd:.2f}}}')
        lo = min(st['uniform_acc'][1] for st in stats)
        hi = max(st['uniform_acc'][1] for st in stats)
        macros += [f'\\newcommand{{\\accUniformLo{macro}B}}{{{lo:.2f}}}', f'\\newcommand{{\\accUniformHi{macro}B}}{{{hi:.2f}}}']
        macros += [
            f'\\newcommand{{\\ratioMax{macro}}}{{{max(m_("final_ratio")):.2f}}}',
            f'\\newcommand{{\\ratioMin{macro}}}{{{min(m_("final_ratio")):.2f}}}',
            f'\\newcommand{{\\nPoints{macro}}}{{{m_("n_points"):.0f}}}',
            f'\\newcommand{{\\gainShufMean{macro}}}{{{fmt(m_("vs_shuffled"), 2, True)}}}',
            f'\\newcommand{{\\gainShufMeanSD{macro}}}{{{fmt(sd_("vs_shuffled"), 2)}}}',
            f'\\newcommand{{\\gainShufMax{macro}}}{{{fmt(m_("best_shuf"), 2, True)}}}',
            # The per-run means of the gain over the shuffled control, lowest and highest run.
            f'\\newcommand{{\\gainShufLo{macro}}}{{{fmt(min(st["vs_shuffled"] for st in stats), 2, True)}}}',
            f'\\newcommand{{\\gainShufHi{macro}}}{{{fmt(max(st["vs_shuffled"] for st in stats), 2, True)}}}',
            f'\\newcommand{{\\gainUniMean{macro}}}{{{fmt(m_("vs_uniform"), 2, True)}}}',
            f'\\newcommand{{\\costRes{macro}}}{{{fmt(pct(m_("cost_res")), 0)}}}',
            f'\\newcommand{{\\costUni{macro}}}{{{fmt(pct(m_("cost_uni")), 0)}}}',
        ]
        pm = lambda k, nd=2, sign=False: f'{fmt(m_(k), nd, sign)} $\\pm$ {fmt(sd_(k), nd)}'
        rows_uniform.append(
            f'{label} & '
            + ' & '.join(f'{a:.2f} $\\pm$ {d:.2f}' for a, d in zip(m_('uniform_acc'), sd_('uniform_acc')))
            + f' & {fmt(pct(m_("cost_uni")), 0)} \\\\'
        )
        rows_residual.append(
            f'{label} & ' + ' & '.join(f'{r:.2f}' for r in m_('final_ratio')) + ' & '
            + ' & '.join(f'{100 * c:.0f}' for c in m_('contracting')) + ' \\\\'
        )
        rows_adaptive.append(
            f'{label} & {m_("n_points"):.0f} & {pm("vs_shuffled", 2, True)} & {fmt(m_("best_shuf"), 2, True)} & '
            f'{pm("vs_uniform", 2, True)} & {fmt(pct(m_("cost_res")), 0)} \\\\'
        )
        # Floor: per m, aggregated over the seeds that have points for it.
        all_shuf, all_uni = [], []
        ms = sorted({m for st in stats for m in st['floor']})
        for m in ms:
            fs = [st['floor'][m] for st in stats if m in st['floor']]
            f_agg = {k: aggregate([f[k] for f in fs]) for k in fs[0]}
            fm = lambda k: f_agg[k][0]
            all_shuf.append(fm('shuf'))
            all_uni.append(fm('uni'))
            rows_floor.append(
                f'{label if m == ms[0] else ""} & {m} & {fm("n"):.0f} & {fmt(fm("shuf"), 2, True)} $\\pm$ {fmt(f_agg["shuf"][1], 2)} & '
                f'{fmt(fm("shuf_best"), 2, True)} & {fmt(fm("spread"), 2)} & {fmt(fm("uni"), 2, True)} & {fmt(fm("uni_best"), 2, True)} \\\\'
            )
            mm = macro + 'ABC'[m - 1]
            macros += [
                f'\\newcommand{{\\fShufMean{mm}}}{{{fmt(fm("shuf"), 2, True)}}}',
                f'\\newcommand{{\\fShufMeanSD{mm}}}{{{fmt(f_agg["shuf"][1], 2)}}}',
                f'\\newcommand{{\\fShufMax{mm}}}{{{fmt(fm("shuf_best"), 2, True)}}}',
                f'\\newcommand{{\\fRange{mm}}}{{{fmt(fm("spread"), 2)}}}',
                f'\\newcommand{{\\fUniMean{mm}}}{{{fmt(fm("uni"), 2, True)}}}',
                f'\\newcommand{{\\fUniMax{mm}}}{{{fmt(fm("uni_best"), 2, True)}}}',
            ]
        rows_floor.append('\\addlinespace')
        macros += [
            f'\\newcommand{{\\floorShufMean{macro}}}{{{fmt(mean(all_shuf), 2, True)}}}',
            f'\\newcommand{{\\floorUniMean{macro}}}{{{fmt(mean(all_uni), 2, True)}}}',
        ]
        macros.append(f'\\newcommand{{\\stepRatioL{macro}}}{{{", ".join(f"{r:.2f}" for r in m_("step_ratio_l1"))}}}')
        if len(have) == 1:
            macros += [f'\\newcommand{{\\costK{"ABCD"[k]}}}{{{100 * c:.0f}}}' for k, c in enumerate(m_('uniform_cost'))]
            macros += [
                f'\\newcommand{{\\params}}{{{tr0["params"] / 1e3:.0f}k}}',
                f'\\newcommand{{\\fullMacs}}{{{ev0["full_macs_m"]:.1f}}}',
            ]
    macros.append(f'\\newcommand{{\\ratioSDMax}}{{{sd_max_ratio:.2f}}}')
    if not have:
        print('no results', file=sys.stderr)
        return 1
    n_levels = len(load(have[0][0], 'eval')['frac_contracting'])
    macros.append(f'\\newcommand{{\\accTolerance}}{{{TOLERANCE}}}')

    (OUT / 'table_uniform.tex').write_text(
        '\\begin{table}[t]\n\\centering\n'
        '\\caption{Test accuracy (\\%, mean $\\pm$ standard deviation over the seeds) when every level runs the same $k$ smoothing steps (uniform truncation), and '
        f'the smallest cost, as a percentage of full-depth MACs, that stays within {TOLERANCE} points of the '
        'variant\'s own full-depth accuracy (interpolated between step counts).}\n'
        '\\label{tab:uniform}\n'
        '\\small\\setlength{\\tabcolsep}{4pt}\n'
        '\\begin{tabular}{l cccc c}\n\\toprule\n'
        'Variant & $k=1$ & $k=2$ & $k=3$ & $k=4$ & Cost (\\%) \\\\\n\\midrule\n'
        + '\n'.join(rows_uniform)
        + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n'
    )
    (OUT / 'table_residual.tex').write_text(
        '\\begin{table}[t]\n\\centering\n'
        '\\caption{Does smoothing shrink the residual? Left: median relative residual $\\rho^\\ell_\\nu = '
        '\\norm{r^{\\ell,\\nu}}/\\norm{r^{\\ell,0}}$ after the last step of each level; values above 1 mean the '
        'residual grew. Right: percentage of test inputs whose residual ends below its starting value. Means over the seeds; '
        f'the standard deviation of the ratios is at most {sd_max_ratio:.2f}.}}\n'
        '\\label{tab:residual}\n'
        f'\\begin{{tabular}}{{l {"c" * n_levels} {"c" * n_levels}}}\n\\toprule\n'
        f' & \\multicolumn{{{n_levels}}}{{c}}{{Median $\\rho^\\ell_\\nu$}} & \\multicolumn{{{n_levels}}}{{c}}{{Contracting (\\%)}} \\\\\n'
        f'\\cmidrule(lr){{2-{n_levels + 1}}}\\cmidrule(lr){{{n_levels + 2}-{2 * n_levels + 1}}}\n'
        'Variant & '
        + ' & '.join(f'$\\ell={l + 1}$' for l in range(n_levels))
        + ' & '
        + ' & '.join(f'$\\ell={l + 1}$' for l in range(n_levels))
        + ' \\\\\n\\midrule\n'
        + '\n'.join(rows_residual)
        + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n'
    )
    (OUT / 'table_adaptive.tex').write_text(
        '\\begin{table}[t]\n\\centering\n'
        '\\caption{Residual-guided stopping against two controls at equal average cost (means over the seeds, $\\pm$ standard deviation of the per-seed means), over the operating points '
        f'($\\tau$ values) whose cost is below {int(100 * MAX_COST)}\\% of full depth. \\emph{{Shuffled}}: the same '
        'per-level step counts handed to randomly permuted inputs. \\emph{Uniform}: uniform truncation interpolated '
        'to the same cost. Gains are in accuracy points; the last column is the smallest cost (\\% of MACs) at '
        f'which residual-guided stopping stays within {TOLERANCE} points of full depth.}}\n'
        '\\label{tab:adaptive}\n'
        '\\begin{tabular}{l c c c c c}\n\\toprule\n'
        ' & & \\multicolumn{2}{c}{vs.\\ shuffled} & vs.\\ uniform & \\\\\n'
        '\\cmidrule(lr){3-4}\\cmidrule(lr){5-5}\n'
        'Variant & Points & Mean & Best & Mean & Cost (\\%) \\\\\n\\midrule\n'
        + '\n'.join(rows_adaptive)
        + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n'
    )
    (OUT / 'table_floor.tex').write_text(
        '\\begin{table}[t]\n\\centering\n'
        '\\caption{Residual-guided stopping above a floor (means over the seeds): every input runs $m$ steps on every level, and the '
        'residual decides only the steps beyond. Gains in accuracy points at equal cost over the shuffled control '
        '(with the mean range across its five permutations) and over uniform truncation interpolated between '
        f'$k = m$ and $k = m + 1$. Operating points above {int(100 * MAX_COST)}\\% cost are left out.}}\n'
        '\\label{tab:floor}\n'
        '\\small\\setlength{\\tabcolsep}{4pt}\n'
        '\\begin{tabular}{l c c c c c c c}\n\\toprule\n'
        ' & & & \\multicolumn{3}{c}{vs.\\ shuffled} & \\multicolumn{2}{c}{vs.\\ uniform} \\\\\n'
        '\\cmidrule(lr){4-6}\\cmidrule(lr){7-8}\n'
        'Variant & $m$ & Points & Mean & Best & Range & Mean & Best \\\\\n\\midrule\n'
        + '\n'.join(rows_floor[:-1])
        + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n'
    )
    (OUT / 'results.tex').write_text('% Generated by make_results.py; do not edit.\n' + '\n'.join(macros) + '\n')
    (OUT / 'variants.tex').write_text(
        '% Generated by make_results.py; do not edit.\n'
        + '\n'.join(f'\\def\\variant{macro}{{1}}' for _, macro, _ in have)
        + '\n'
    )
    print('variants:', [h[0] for h in have])
    smoother_results()
    frequency_results()
    return 0


FREQUENCY = RESULTS / 'frequency'
# Audited networks: (file prefix, macro key, label); Jacobi and minimal residual ones aggregate over seeds.
FREQUENCY_ROWS = [
    ('baseline', 'Baseline', 'Baseline'),
    ('penalty', 'Penalty', 'Contraction penalty'),
    ('truncate', 'Truncate', 'Truncation training'),
    ('both', 'Both', 'Penalty + truncation'),
    ('baseline_long', 'Long', 'Baseline, 200 epochs'),
    ('mr', 'MR', 'Minimal residual'),
    ('mr_truncate', 'MRTruncate', 'Minimal residual + truncation'),
]
FREQUENCY_LEVELS = 2  # the 16x16 and 8x8 grids; the DFT of a 4x4 or 2x2 grid has too few modes


def frequency_results() -> None:
    """Table and macros of the frequency-resolved audit (experiments/residual_stopping/frequency_audit.py)."""
    runs = {}
    for prefix, macro, label in FREQUENCY_ROWS:
        files = [FREQUENCY / f'{prefix}.json'] if prefix.endswith('long') else sorted(FREQUENCY.glob(f'{prefix}_seed*.json'))
        data = [json.loads(f.read_text())['levels'] for f in files if f.exists()]
        if data:
            runs[prefix] = (macro, label, data)
    if not runs:
        return
    def level_mean(data, level, key, index=None):
        values = [d[level][key] if index is None else d[level][key][index] for d in data]
        return sum(values) / len(values)
    macros, rows = [], []
    for prefix, (macro, label, data) in runs.items():
        if prefix == 'mr' and rows:
            rows.append('\\midrule')
        cells = []
        for level in range(FREQUENCY_LEVELS):
            first = data[0][level]['u_first_step']
            cells += [
                f'{level_mean(data, level, "r_high_ratio", -1):.2f}',
                f'{level_mean(data, level, "r_low_ratio", -1):.2f}',
                f'{level_mean(data, level, "u_high_fraction", first):.2f}$\\to${level_mean(data, level, "u_high_fraction", -1):.2f}',
                f'{100 * level_mean(data, level, "u_high_fraction_falls"):.0f}',
            ]
            key = macro + 'AB'[level]
            macros += [
                f'\\newcommand{{\\freqRHigh{key}}}{{{level_mean(data, level, "r_high_ratio", -1):.2f}}}',
                f'\\newcommand{{\\freqRLow{key}}}{{{level_mean(data, level, "r_low_ratio", -1):.2f}}}',
                f'\\newcommand{{\\freqRSmooth{key}}}{{{100 * level_mean(data, level, "r_smoothing_share"):.0f}}}',
                f'\\newcommand{{\\freqUFalls{key}}}{{{100 * level_mean(data, level, "u_high_fraction_falls"):.0f}}}',
                f'\\newcommand{{\\freqURises{key}}}{{{100 - 100 * level_mean(data, level, "u_high_fraction_falls"):.0f}}}',
                f'\\newcommand{{\\freqUFirst{key}}}{{{level_mean(data, level, "u_high_fraction", first):.2f}}}',
                f'\\newcommand{{\\freqULast{key}}}{{{level_mean(data, level, "u_high_fraction", -1):.2f}}}',
                f'\\newcommand{{\\freqEHigh{key}}}{{{100 * level_mean(data, level, "e_high_fraction", 0):.0f}}}',
                f'\\newcommand{{\\freqRHighFirst{key}}}{{{100 * level_mean(data, level, "r_high_fraction", 0):.0f}}}',
                f'\\newcommand{{\\freqUstar{key}}}{{{grouped(level_mean(data, level, "u_star_over_u"))}}}',
            ]
        rows.append(f'{label} & ' + ' & '.join(cells) + ' \\\\')
    # Ranges over every audited network and seed, on the levels of the table.
    every = [d[level] for _, _, data in runs.values() for d in data for level in range(FREQUENCY_LEVELS)]
    # The 20-epoch Jacobi networks, finest level (the 200-epoch baseline is reported on its own).
    short = [d[0] for p, (_, _, data) in runs.items() if p in ('baseline', 'penalty', 'truncate', 'both') for d in data]
    pick = lambda key, rows_=every: [e[key] for e in rows_]
    macros += [
        f'\\newcommand{{\\freqNetworks}}{{{sum(len(data) for _, _, data in runs.values())}}}',
        f'\\newcommand{{\\freqCondMin}}{{{fmt_sci(min(pick("cond")))}}}',
        f'\\newcommand{{\\freqCondMax}}{{{fmt_sci(max(pick("cond")))}}}',
        f'\\newcommand{{\\freqSolveMax}}{{{fmt_sci(max(pick("solve_rel_residual_max")))}}}',
        f'\\newcommand{{\\freqUstarMin}}{{{grouped(min(pick("u_star_over_u")))}}}',
        f'\\newcommand{{\\freqUstarMax}}{{{grouped(max(pick("u_star_over_u")))}}}',
        f'\\newcommand{{\\freqUstarMaxJacobi}}{{{grouped(max(e["u_star_over_u"] for p, (_, _, data) in runs.items() if not p.startswith("mr") for d in data for e in d[:FREQUENCY_LEVELS]))}}}',
        f'\\newcommand{{\\freqMovedMax}}{{{100 * max(pick("moved_over_error")):.1f}}}',
        f'\\newcommand{{\\freqCosMax}}{{{max(abs(c) for c in pick("cosine_step_error")):.2f}}}',
        f'\\newcommand{{\\freqErrDevMax}}{{{100 * max(abs(e["e_ratio"][-1] - 1) for e in every):.2f}}}',
        f'\\newcommand{{\\freqEHighMin}}{{{100 * min(e["e_high_fraction"][0] for e in every):.0f}}}',
        f'\\newcommand{{\\freqUFallsMinShort}}{{{100 * min(pick("u_high_fraction_falls", short)):.0f}}}',
        f'\\newcommand{{\\freqUFallsMaxShort}}{{{100 * max(pick("u_high_fraction_falls", short)):.0f}}}',
    ]
    (OUT / 'table_frequency.tex').write_text(
        '\\begin{table}[t]\n\\centering\n'
        '\\caption{Frequency-resolved audit on the two finest levels (first 2000 test images, full depth; means over the '
        'runs). $\\rho_H$, $\\rho_L$: median ratio of the high- and low-frequency parts of the residual after and before the '
        'level\\textquotesingle s steps; a smoother has $\\rho_H < \\rho_L$. HF: median high-frequency energy fraction of the '
        'features $u$ after the first and the last step (3/4 for white noise). Falls: percentage of inputs whose fraction '
        'falls over the steps. The error $u^* - u$ is not shown: no step changes its norm by more than '
        '\\freqErrDevMax\\,\\% (\\cref{sec:results-frequency}).}\n'
        '\\label{tab:frequency}\n'
        '\\small\\setlength{\\tabcolsep}{4pt}\n'
        '\\begin{tabular}{l cccc cccc}\n\\toprule\n'
        ' & \\multicolumn{4}{c}{$\\ell = 1$ ($16\\times16$)} & \\multicolumn{4}{c}{$\\ell = 2$ ($8\\times8$)} \\\\\n'
        '\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n'
        'Network & $\\rho_H$ & $\\rho_L$ & HF & Falls & $\\rho_H$ & $\\rho_L$ & HF & Falls \\\\\n\\midrule\n'
        + '\n'.join(rows)
        + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n'
    )
    (OUT / 'frequency.tex').write_text('% Generated by make_results.py; do not edit.\n' + '\n'.join(macros) + '\n')
    print('frequency audit:', {p: len(d) for p, (_, _, d) in runs.items()})


def grouped(x: float) -> str:
    """An integer with thin spaces between groups of three digits from 10000 on."""
    text = f'{x:.0f}'
    return text if len(text) < 5 else f'{x:,.0f}'.replace(',', '\\,')


def fmt_sci(x: float) -> str:
    """x as $m \\cdot 10^{e}$ with one significant decimal."""
    exponent = int(f'{x:.1e}'.split('e')[1])
    return f'${x / 10**exponent:.1f} \\cdot 10^{{{exponent}}}$'


SMOOTHERS = HERE.parent / 'experiments' / 'smoothers' / 'results'
# Run label -> (macro key, label in the paper)
SMOOTHER_RUNS = {
    'jacobi': ('SJacobi', 'Jacobi'),
    'red_black_gs': ('SRBGS', 'Red-black Gauss--Seidel'),
    'red_black_gs (2 steps)': ('SRBGSTwo', 'Red-black Gauss--Seidel, 2 steps'),
    'chebyshev': ('SCheb', 'Two-step, free $w$'),
    'chebyshev_bounded': ('SChebBounded', 'Two-step, $w \\in (0, 2)$'),
    'chebyshev_poly': ('SChebPoly', 'Chebyshev, $[-\\rho, \\rho]$'),
    'chebyshev4': ('SChebFour', 'Chebyshev, fourth kind'),
    'minimal_residual': ('SMR', 'Minimal residual'),
    'jacobi + penalty': ('SJacobiPen', 'Jacobi + penalty'),
    'chebyshev_poly + penalty': ('SChebPolyPen', 'Chebyshev, $[-\\rho, \\rho]$ + penalty'),
    'chebyshev4 + penalty': ('SChebFourPen', 'Chebyshev, fourth kind + penalty'),
}
BOOK_RUNS = {
    'jacobi': ('BJacobi', 'Jacobi', False),
    'chebyshev_smoothing': ('BChebSmooth', 'Smoothing-optimal polynomial', False),
    'chebyshev_interval': ('BChebInterval', 'Chebyshev, learned $[a, b]$', False),
    'jacobi, positive A': ('BPos', 'Jacobi, $A + A^\\top > 0$', False),
    'minimal_residual, positive A': ('BMRPos', 'Minimal residual, $A + A^\\top > 0$', False),
    'jacobi, coarse solve': ('BCoarse', 'Jacobi, exact coarse solve', False),
    'jacobi, positive A, coarse solve': ('BPosCoarse', 'Jacobi, $A + A^\\top > 0$, exact coarse solve', False),
    'down (2 steps)': ('BDown', 'Down only (MgNet)', True),
    'V': ('BV', 'V-cycle', True),
    'V, damped correction': ('BVDamped', 'V, damped correction', True),
    'V, tied P': ('BVTiedOnly', 'V, $P = R^\\top$', True),
    'V, symmetric post': ('BVSym', 'V, symmetric post-smoothing', True),
    'V, tied P + symmetric post': ('BVTied', 'V, $P = R^\\top$ and symmetric post-smoothing', True),
    'V, coarse scaling': ('BVScaled', 'V, learned scaling $s$', True),
    'FMG': ('BFMG', 'Nested iteration (FMG)', True),
    'FMG, lr 0.1': ('BFMGLow', 'Nested iteration (FMG), learning rate 0.1', True),
    'V, all options + coarse solve': ('BVAll', 'V, all options, exact coarse solve', True),
}


def read_jsonl(path: Path) -> list:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def run_macros(key: str, run: dict) -> list:
    if run.get('diverged'):
        at = run['diverged_at']
        return [f'\\newcommand{{\\divergedEpoch{key}}}{{{at["epoch"]}}}',
                f'\\newcommand{{\\params{key}}}{{{run["params"] / 1e3:.0f}k}}']
    macros = [
        f'\\newcommand{{\\acc{key}}}{{{run["acc"]:.2f}}}',
        f'\\newcommand{{\\time{key}}}{{{run["s_per_epoch"]:.0f}}}',
        f'\\newcommand{{\\params{key}}}{{{run["params"] / 1e3:.0f}k}}',
    ]
    for level, (r, c) in enumerate(zip(run['median_ratio'], run['contracting'])):  # levels with smoothers
        macros.append(f'\\newcommand{{\\ratio{key}{"ABCD"[level]}}}{{{r:.2f}}}')
        macros.append(f'\\newcommand{{\\contract{key}{"ABCD"[level]}}}{{{100 * c:.0f}}}')
    macros.append(f'\\newcommand{{\\ratioMin{key}}}{{{min(run["median_ratio"]):.2f}}}')
    macros.append(f'\\newcommand{{\\ratioMax{key}}}{{{max(run["median_ratio"]):.2f}}}')
    return macros


def comparison_table(runs: list, names: dict, caption: str, label: str, residual_for) -> str:
    rows = []
    by_label = {run['label']: run for run in runs}
    for run_label in names:
        if run_label not in by_label:
            continue
        run = by_label[run_label]
        name = names[run_label][1]
        if run.get('diverged'):
            rows.append(f'{name} & {run["params"] / 1e3:.0f}k & -- & \\multicolumn{{9}}{{l}}{{diverged (non-finite loss) in epoch {run["diverged_at"]["epoch"]}}} \\\\')
            continue
        residual = residual_for(run)
        pad = lambda xs: xs + ['--'] * (4 - len(xs))  # a coarsest level without smoothers has no ratio
        ratios = ' & '.join(pad([f'{r:.2f}' for r in run['median_ratio']])) if residual else ' & '.join(['--'] * 4)
        contract = ' & '.join(pad([f'{100 * c:.0f}' for c in run['contracting']])) if residual else ' & '.join(['--'] * 4)
        rows.append(f'{name} & {run["params"] / 1e3:.0f}k & {run["s_per_epoch"]:.0f} & {run["acc"]:.2f} & {ratios} & {contract} \\\\')
    return (
        '\\begin{table*}[t]\n\\centering\\small\n'
        f'\\caption{{{caption}}}\n\\label{{{label}}}\n'
        '\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{l r r r cccc cccc}\n\\toprule\n'
        ' & & & & \\multicolumn{4}{c}{Median $\\rho^\\ell_\\nu$} & \\multicolumn{4}{c}{Contracting (\\%)} \\\\\n'
        '\\cmidrule(lr){5-8}\\cmidrule(lr){9-12}\n'
        'Smoother & Params & s/epoch & Acc.\\ (\\%) & $\\ell{=}1$ & 2 & 3 & 4 & $\\ell{=}1$ & 2 & 3 & 4 \\\\\n\\midrule\n'
        + '\n'.join(rows)
        + '\n\\bottomrule\n\\end{tabular}}\n\\end{table*}\n'
    )


def smoother_results() -> None:
    macros = []
    # Comparison 1: learned smoothers (batch 128).
    runs = read_jsonl(SMOOTHERS / 'smoother_compare.jsonl')
    for run in runs:
        if run['label'] in SMOOTHER_RUNS:
            key = SMOOTHER_RUNS[run['label']][0]
            macros += run_macros(key, run)
            if 'w' in run:
                flat = [w for level in run['w'] for w in level]
                macros += [f'\\newcommand{{\\wMin{key}}}{{{min(flat):.2f}}}', f'\\newcommand{{\\wMax{key}}}{{{max(flat):.2f}}}']
                inner = [w for level in run['w'][:3] for w in level]
                macros += [f'\\newcommand{{\\wInnerMin{key}}}{{{min(inner):.2f}}}', f'\\newcommand{{\\wInnerMax{key}}}{{{max(inner):.2f}}}']
                macros += [f'\\newcommand{{\\wMean{key}{"ABCD"[i]}}}{{{sum(level) / len(level):.2f}}}' for i, level in enumerate(run['w'])]
                coarse = run['w'][-1]
                macros += [f'\\newcommand{{\\wCoarseMin{key}}}{{{min(coarse):.2f}}}', f'\\newcommand{{\\wCoarseMax{key}}}{{{max(coarse):.2f}}}']
            if 'rho' in run:
                macros += [f'\\newcommand{{\\rhoMin{key}}}{{{min(run["rho"]):.2f}}}', f'\\newcommand{{\\rhoMax{key}}}{{{max(run["rho"]):.2f}}}']
    if runs:
        (OUT / 'table_smoothers.tex').write_text(comparison_table(
            runs, SMOOTHER_RUNS,
            'Learned smoothers on CIFAR-10 (down cycle, four smoothing steps per level unless stated, 5 epochs, batch 128, '
            'one seed). Median relative residual after a level\\textquotesingle s smoothing and the share of test inputs '
            'whose residual contracts. Red-black Gauss--Seidel costs two convolutions of each kind per step; with two '
            'steps it matches Jacobi\\textquotesingle s four in convolutions.',
            'tab:smoothers', lambda run: True))
    # Comparison 2: methods from the book (batch 512).
    book = read_jsonl(SMOOTHERS / 'book_compare_b512.jsonl')
    for run in book:
        if run['label'] in BOOK_RUNS:
            key = BOOK_RUNS[run['label']][0]
            macros += run_macros(key, run)
            if 'interval' in run:
                lows = [iv[0] for iv in run['interval']]
                highs = [iv[1] for iv in run['interval']]
                macros += [f'\\newcommand{{\\intervalAMin}}{{{min(lows):.2f}}}', f'\\newcommand{{\\intervalAMax}}{{{max(lows):.2f}}}',
                           f'\\newcommand{{\\intervalBMin}}{{{min(highs):.2f}}}', f'\\newcommand{{\\intervalBMax}}{{{max(highs):.2f}}}']
                damping = [2 / (2 - a - b) for a, b in run['interval']]
                macros += [f'\\newcommand{{\\dampingMin}}{{{min(damping):.2f}}}', f'\\newcommand{{\\dampingMax}}{{{max(damping):.2f}}}']
                macros += [f'\\newcommand{{\\damping{"ABCD"[i]}}}{{{d:.2f}}}' for i, d in enumerate(damping)]
            if 's' in run:
                macros += [f'\\newcommand{{\\sMin{key}}}{{{min(run["s"]):.2f}}}', f'\\newcommand{{\\sMax{key}}}{{{max(run["s"]):.2f}}}']
            lfa = [v for v in run.get('lfa_smoothing_per_step', []) if v is not None]
            if lfa:
                macros += [f'\\newcommand{{\\lfaMin{key}}}{{{min(lfa):.2f}}}', f'\\newcommand{{\\lfaMax{key}}}{{{max(lfa):.2f}}}']
    if book:
        (OUT / 'table_book.tex').write_text(comparison_table(
            book, BOOK_RUNS,
            'Methods from Hackbusch~\\cite{hackbusch2016iterative} on CIFAR-10 (5 epochs, batch 512, one seed). Upper '
            'block: down cycle with four smoothing steps per level (none on the coarsest level with an exact coarse '
            'solve). Lower block: two smoothing steps per level. Residual columns are given for the down cycle only.',
            'tab:book', lambda run: not BOOK_RUNS[run['label']][2]).replace(
                'Down only (MgNet) &', '\\midrule\nDown only (MgNet) &'))
    macros.append(f'\\newcommand{{\\nBookRuns}}{{{len(book)}}}')
    bn = SMOOTHERS / 'bn_diagnostic.json'
    if bn.exists():
        for label, key in (('V', 'V'), ('V, symmetric post', 'Sym'), ('FMG', 'FMG')):
            r = json.loads(bn.read_text())['runs'][label]
            macros += [f'\\newcommand{{\\bnTrain{key}}}{{{r["train_acc"]:.1f}}}',
                       f'\\newcommand{{\\bnRunning{key}}}{{{r["test_acc_running_stats"]:.1f}}}',
                       f'\\newcommand{{\\bnBatch{key}}}{{{r["test_acc_batch_stats"]:.1f}}}']
    first = SMOOTHERS / 'fmg_first_attempt.json'
    if first.exists():
        curve = json.loads(first.read_text())['curve']
        dead = next(i for i, a in enumerate(curve) if a <= 10.0) + 1
        macros += [f'\\newcommand{{\\fmgFirstDeadEpoch}}{{{dead}}}']
    # The 200-epoch baseline: residual ratio per epoch, Fourier analysis and evaluation of the final network.
    long_dir = HERE.parent / 'experiments' / 'residual_stopping' / 'results' / 'long'
    long_train = long_dir / 'baseline_long.train.json'
    if long_train.exists():
        history = json.loads(long_train.read_text())['history']
        rows = ['epoch,l1,l2,l3,l4,acc']
        for h in history:
            rows.append(f"{h['epoch']}," + ','.join(f'{r:.4f}' for r in h['median_final_residual_ratio']) + f",{h['test_acc']:.2f}")
        (OUT / 'long_ratio.csv').write_text('\n'.join(rows) + '\n')
        last = history[-1]
        best = max(h['test_acc'] for h in history)
        macros += [
            f'\\newcommand{{\\longEpochs}}{{{len(history)}}}',
            f'\\newcommand{{\\longAcc}}{{{last["test_acc"]:.2f}}}',
            f'\\newcommand{{\\longBestAcc}}{{{best:.2f}}}',
            f'\\newcommand{{\\longRatioMin}}{{{min(last["median_final_residual_ratio"]):.2f}}}',
            f'\\newcommand{{\\longRatioMax}}{{{max(last["median_final_residual_ratio"]):.2f}}}',
            f'\\newcommand{{\\longTime}}{{{sum(h["epoch_s"] for h in history) / len(history):.0f}}}',
        ]
        macros += [f'\\newcommand{{\\longRatio{"ABCD"[i]}}}{{{r:.2f}}}' for i, r in enumerate(last['median_final_residual_ratio'])]
    long_lfa = SMOOTHERS / 'lfa_long.json'
    if long_lfa.exists():
        values = [r['smoothing_per_step'] for r in json.loads(long_lfa.read_text())['levels']['baseline_long']]
        macros += [f'\\newcommand{{\\longLfaMin}}{{{min(values):.2f}}}', f'\\newcommand{{\\longLfaMax}}{{{max(values):.2f}}}']
        macros += [f'\\newcommand{{\\longLfa{"ABCD"[i]}}}{{{v:.2f}}}' for i, v in enumerate(values)]
        norms = [r['smoothing_norm_per_step'] for r in json.loads(long_lfa.read_text())['levels']['baseline_long']]
        macros += [f'\\newcommand{{\\longLfaNormMin}}{{{min(norms):.2f}}}', f'\\newcommand{{\\longLfaNormMax}}{{{max(norms):.2f}}}']
    long_eval = long_dir / 'baseline_long.eval.json'
    if long_eval.exists():
        ev = json.loads(long_eval.read_text())
        macros += [f'\\newcommand{{\\longContract{"ABCD"[i]}}}{{{100 * c:.0f}}}' for i, c in enumerate(ev['frac_contracting'])]
        uniform = sorted(ev['uniform'], key=lambda u: u['k'])
        macros += [f'\\newcommand{{\\longUniform{"ABCD"[u["k"] - 1]}}}{{{u["acc"]:.2f}}}' for u in uniform]
        points = [a for a in ev['adaptive'] if a['cost'] < MAX_COST and 'shuffled' in a]
        gains = [a['acc'] - a['shuffled']['acc'] for a in points]
        macros += [f'\\newcommand{{\\longShufMean}}{{{fmt(mean(gains), 2, True)}}}', f'\\newcommand{{\\longShufPoints}}{{{len(points)}}}']
    # Largest fixed factor of the smoothing-optimal polynomial for four steps (Theorem 11.63).
    import math
    c = math.cos(math.pi / 10)
    omega_max = (1 + c) / (c - math.cos(3 * math.pi / 10))
    macros.append(f'\\newcommand{{\\omegaSmoothMax}}{{{omega_max:.1f}}}')
    repeat = SMOOTHERS / 'repeat_jacobi.json'
    if repeat.exists():
        r = json.loads(repeat.read_text())
        macros += [
            f'\\newcommand{{\\repeatFirstA}}{{{r["run_1"][0]:.1f}}}', f'\\newcommand{{\\repeatFirstB}}{{{r["run_2"][0]:.1f}}}',
            f'\\newcommand{{\\repeatLastA}}{{{r["run_1"][-1]:.2f}}}', f'\\newcommand{{\\repeatLastB}}{{{r["run_2"][-1]:.2f}}}',
        ]
    # Local Fourier analysis of the trained checkpoints.
    lfa_path = SMOOTHERS / 'lfa_checkpoints.json'
    if lfa_path.exists():
        lfa = json.loads(lfa_path.read_text())['levels']
        names = ['baseline', 'penalty', 'truncate', 'both']
        # Spectral radius (columns <name>) and largest singular value (columns <name>_norm) per step.
        lines = ['level,' + ','.join(names) + ',' + ','.join(f'{n}_norm' for n in names)]
        for level in range(len(lfa['baseline'])):
            lines.append(
                f'{level + 1},'
                + ','.join(f'{lfa[n][level]["smoothing_per_step"]:.4f}' for n in names)
                + ','
                + ','.join(f'{lfa[n][level]["smoothing_norm_per_step"]:.4f}' for n in names)
            )
        (OUT / 'lfa.csv').write_text('\n'.join(lines) + '\n')
        for n, macro in zip(names, ('Baseline', 'Penalty', 'Truncate', 'Both')):
            values = [r['smoothing_per_step'] for r in lfa[n]]
            asym = [r['asymptotic_per_step'] for r in lfa[n]]
            macros += [
                f'\\newcommand{{\\lfaMin{macro}}}{{{min(values):.2f}}}',
                f'\\newcommand{{\\lfaMax{macro}}}{{{max(values):.2f}}}',
                f'\\newcommand{{\\lfaFirst{macro}}}{{{values[0]:.2f}}}',
                f'\\newcommand{{\\lfaAsymMax{macro}}}{{{max(asym):.2f}}}',
            ]
        allv = [r['smoothing_per_step'] for n in names for r in lfa[n]]
        macros += [f'\\newcommand{{\\lfaAllMin}}{{{min(allv):.2f}}}', f'\\newcommand{{\\lfaAllMax}}{{{max(allv):.2f}}}']
        # The two finest levels (16x16, 8x8), where the infinite-grid assumption of the analysis is least strained.
        fine = [r['smoothing_per_step'] for n in names for r in lfa[n][:2]]
        macros += [f'\\newcommand{{\\lfaFineMin}}{{{min(fine):.2f}}}', f'\\newcommand{{\\lfaFineMax}}{{{max(fine):.2f}}}']
        norm_all = [r['smoothing_norm_per_step'] for n in names for r in lfa[n]]
        norm_fine = [r['smoothing_norm_per_step'] for n in names for r in lfa[n][:2]]
        macros += [
            f'\\newcommand{{\\lfaNormAllMin}}{{{min(norm_all):.2f}}}', f'\\newcommand{{\\lfaNormAllMax}}{{{max(norm_all):.2f}}}',
            f'\\newcommand{{\\lfaNormFineMin}}{{{min(norm_fine):.2f}}}', f'\\newcommand{{\\lfaNormFineMax}}{{{max(norm_fine):.2f}}}',
        ]
        pen = [r['smoothing_norm_per_step'] for r in lfa['penalty']]
        macros += [f'\\newcommand{{\\lfaNormMinPenalty}}{{{min(pen):.2f}}}', f'\\newcommand{{\\lfaNormMaxPenalty}}{{{max(pen):.2f}}}']
    text = '\n'.join(macros).replace('}{-', '}{$-$')  # typeset negative values with a minus sign
    (OUT / 'smoothers.tex').write_text('% Generated by make_results.py; do not edit.\n' + text + '\n')
    print('smoother runs:', len(runs), 'book runs:', len(book))


if __name__ == '__main__':
    sys.exit(main())

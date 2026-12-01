from __future__ import absolute_import, division, print_function
import argparse
import collections
import csv
import os
import re
import numpy as np
import pandas as pd
_HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = ['314', '271', '1618']
ARMS = ['A', 'B', 'D']
ARM_DESC = {'A': 'DAv1 + appearance flow', 'B': 'DAv2 + appearance flow', 'D': 'DAv2 + IAT'}
PAIRS = [('A', 'B'), ('B', 'D'), ('A', 'D')]
DEPTH_METRICS = ['abs_rel', 'sq_rel', 'rmse', 'rmse_log', 'a1']
LOWER_BETTER = {'abs_rel': True, 'sq_rel': True, 'rmse': True, 'rmse_log': True, 'a1': False}
INVIVO_METRICS = ['ate_rmse', 'mean_drift', 'median_drift', 'max_drift']
HEAD = {'abs_rel': 'Abs Rel', 'sq_rel': 'Sq Rel', 'rmse': 'RMSE', 'rmse_log': 'RMSE\\textsubscript{log}', 'a1': '$\\delta < 1.25$', 'ate_rmse': 'ATE RMSE', 'mean_drift': 'mean drift', 'median_drift': 'median drift', 'max_drift': 'max drift'}
PLAIN = {'abs_rel': 'Abs Rel', 'sq_rel': 'Sq Rel', 'rmse': 'RMSE', 'rmse_log': 'RMSE_log', 'a1': 'd<1.25', 'ate_rmse': 'ATE RMSE', 'mean_drift': 'mean drift', 'median_drift': 'median drift', 'max_drift': 'max drift'}
DEPTH = [('scared', 'SCARED', os.path.join(_HERE, 'per_frame_metrics_scared.csv')), ('hamlyn', 'Hamlyn', os.path.join(_HERE, 'per_frame_metrics_hamlyn.csv'))]
TRAJ = os.path.join(_HERE, 'predicted_trajectories')
RUN_TAG = {'A': 'dav1_appearance_flow', 'B': 'dav2_appearance_flow', 'D': 'dav2_iat'}
SUFFIX = '_dvlora_wu10000_smooth1e-2_b16_e20_sched10'
SEG_RE = re.compile('^segment_\\d+\\.csv$')

def load(path):
    acc = collections.defaultdict(dict)
    for r in csv.DictReader(open(path)):
        acc[r['arm'], r['seed']][int(r['frame_id'])] = [float(r[m]) for m in DEPTH_METRICS]
    return {k: np.array([d[i] for i in sorted(d)]) for k, d in acc.items()}

def signed(delta):
    d = np.array(delta, dtype=float).copy()
    for j, m in enumerate(DEPTH_METRICS):
        if not LOWER_BETTER[m]:
            d[..., j] *= -1
    return d

def analyse_depth(path):
    data = load(path)
    n = len(next(iter(data.values())))
    per_seed = {(a, s): np.round(data[a, s].mean(0), 5) for a in ARMS for s in SEEDS}
    stack = {a: np.array([per_seed[a, s] for s in SEEDS]) for a in ARMS}
    out = {}
    for lo, hi in PAIRS:
        d = signed(stack[lo] - stack[hi])
        mu, sd = (d.mean(0), d.std(0, ddof=1))
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = np.where(sd != 0, mu / (2 * sd), np.inf)
        out[lo, hi] = dict(delta=d, mean=mu, sd=sd, paired=2 * sd, ratio=ratio)
    return (n, out)

def read_pooled_drift(run_dir):
    parts = []
    for f in sorted(os.listdir(run_dir)):
        if SEG_RE.match(f):
            df = pd.read_csv(os.path.join(run_dir, f))
            parts.append(df.loc[df['scored'] == 1, 'drift_mm'].dropna().values)
    if not parts:
        raise SystemExit('no scored segment_NN.csv in {}'.format(run_dir))
    return np.concatenate(parts)

def invivo_metrics(drift):
    return np.array([np.sqrt((drift ** 2).mean()), drift.mean(), np.median(drift), drift.max()])

def analyse_invivo():
    per_seed, n = ({}, None)
    for a in ARMS:
        for s in SEEDS:
            d = os.path.join(TRAJ, 'seed_study_{}_seed{}{}'.format(RUN_TAG[a], s, SUFFIX))
            if not os.path.isdir(d):
                raise SystemExit('missing run folder: {}'.format(d))
            drift = read_pooled_drift(d)
            if n is None:
                n = len(drift)
            elif len(drift) != n:
                raise SystemExit('{} seed {} scores {} rows, expected {}'.format(a, s, len(drift), n))
            per_seed[a, s] = np.round(invivo_metrics(drift), 5)
    stack = {a: np.array([per_seed[a, s] for s in SEEDS]) for a in ARMS}
    out = {}
    for lo, hi in PAIRS:
        d = stack[lo] - stack[hi]
        mu, sd = (d.mean(0), d.std(0, ddof=1))
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = np.where(sd != 0, mu / (2 * sd), np.inf)
        out[lo, hi] = dict(delta=d, mean=mu, sd=sd, paired=2 * sd, ratio=ratio)
    return (n, out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dp', type=int, default=4, help='printed decimals for mean/sd')
    ap.add_argument('--rdp', type=int, default=2, help='printed decimals for the ratio')
    ap.add_argument('--out', default=os.path.join(_HERE, 'table_04_paired'))
    args = ap.parse_args()
    dp, rdp = (args.dp, args.rdp)
    res, ns = ({}, {})
    for key, name, path in DEPTH:
        ns[key], res[key] = analyse_depth(path)
    ns['invivo'], res['invivo'] = analyse_invivo()
    BLOCKS = [('scared', 'SCARED', DEPTH_METRICS), ('hamlyn', 'Hamlyn', DEPTH_METRICS), ('invivo', 'in-vivo', INVIVO_METRICS)]
    rows = []
    for key, name, metrics in BLOCKS:
        for lo, hi in PAIRS:
            r = res[key][lo, hi]
            for j, m in enumerate(metrics):
                rows.append(dict(dataset=key, pair='{}->{}'.format(lo, hi), metric=m, n=ns[key], first=lo, second=hi, **{'delta_seed' + s: '{:.5f}'.format(r['delta'][i, j]) for i, s in enumerate(SEEDS)}, mean_delta='{:.5f}'.format(r['mean'][j]), sd_delta='{:.5f}'.format(r['sd'][j]), ratio='{:.{rdp}f}'.format(r['ratio'][j], rdp=rdp), threshold_paired='{:.5f}'.format(r['paired'][j]), detectable='yes' if abs(r['ratio'][j]) >= 1 else 'no', second_better='yes' if r['mean'][j] > 0 else 'no'))
    fields = ['dataset', 'pair', 'metric', 'n', 'first', 'second'] + ['delta_seed' + s for s in SEEDS] + ['mean_delta', 'sd_delta', 'ratio', 'threshold_paired', 'detectable', 'second_better']
    with open(args.out + '.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow(row)
    f = lambda v: '{:.{dp}f}'.format(v, dp=dp)
    t = ['Table IV -- paired differences across the ladder (paired.csv = table_04_paired.csv)', 'n = {} frames (SCARED), {} frames (Hamlyn, zero-shot), {} scored tracker readings (in-vivo, pooled over 8 segments); 3 seeds {}'.format(ns['scared'], ns['hamlyn'], ns['invivo'], ', '.join(SEEDS)), 'arms: ' + ';  '.join(('{} = {}'.format(a, ARM_DESC[a]) for a in ARMS)), '', 'delta = error_first - error_second per seed; POSITIVE = the SECOND arm is better (a1 sign-flipped; in-vivo metrics are all errors, no flip)', 'ratio = mean(delta) / (2 * sd(delta)); |ratio| >= 1 = detectable at n = 3; the sign is kept', 'per-seed values rounded to 5 dp before differencing; mean/sd printed at {} dp, ratio at {} dp'.format(dp, rdp), '']
    for key, name, metrics in BLOCKS:
        t.append('{}   (n = {})'.format(name, ns[key]))
        t.append('{:<7}{:<14}{:>12}{:>12}{:>12}{:>22}{:>9}'.format('pair', 'metric', 'd(314)', 'd(271)', 'd(1618)', 'mean+/-sd', 'ratio'))
        for lo, hi in PAIRS:
            r = res[key][lo, hi]
            for j, m in enumerate(metrics):
                t.append('{:<7}{:<14}{:>12}{:>12}{:>12}{:>22}{:>+9.{rdp}f}'.format('{}->{}'.format(lo, hi) if j == 0 else '', PLAIN[m], *[f(r['delta'][i, j]) for i in range(len(SEEDS))], '{}+/-{}'.format(f(r['mean'][j]), f(r['sd'][j])), r['ratio'][j], rdp=rdp))
            t.append('')

    def panel_rows(keys, metrics):
        L = []
        for pi, (lo, hi) in enumerate(PAIRS):
            for j, m in enumerate(metrics):
                first = '\\multirow{%d}{*}{$%s \\rightarrow %s$}' % (len(metrics), lo, hi) if j == 0 else ''
                cells = []
                for key in keys:
                    r = res[key][lo, hi]
                    cells.append('${} \\pm {}$ & ${:+.{rdp}f}$'.format(f(r['mean'][j]), f(r['sd'][j]), r['ratio'][j], rdp=rdp))
                L.append('{} & {} & {} \\\\'.format(first, HEAD[m], ' & '.join(cells)))
            if pi < len(PAIRS) - 1:
                L.append('\\midrule')
        return L
    big = lambda n: '{:,}'.format(n).replace(',', '{,}')
    tex = ['% Table IV -- generated by: python table_04_paired.py', '% needs \\usepackage{multirow}', '\\begin{table*}[t]', '\\centering', '\\caption{Paired per-seed differences between arms across the evaluation ladder: SCARED ($n=%s$ frames), zero-shot Hamlyn ($n=%s$ frames) and the in-vivo trajectories ($n=%s$ tracker readings pooled over 8 segments). $\\Delta = \\mathrm{error}_{\\mathrm{first}} - \\mathrm{error}_{\\mathrm{second}}$ per seed, so positive means the second arm is better; $\\delta<1.25$ is sign-flipped so the convention holds. The detectability ratio is $\\mathrm{mean}(\\Delta)/2\\,\\mathrm{sd}(\\Delta)$; $|\\mathrm{ratio}|\\geq 1$ marks a difference that exceeds the three-seed noise floor, and a negative ratio means the second arm is worse by more than it. In-vivo values in mm.}' % (big(ns['scared']), big(ns['hamlyn']), big(ns['invivo'])), '\\label{tab:paired}', '\\textbf{(a) Depth}\\\\[3pt]', '\\begin{tabular}{llcccc}', '\\toprule', '& & \\multicolumn{2}{c}{\\textbf{SCARED}} & \\multicolumn{2}{c}{\\textbf{Hamlyn}} \\\\', '\\cmidrule(lr){3-4} \\cmidrule(lr){5-6}', '\\textbf{Pair} & \\textbf{Metric} & $\\mathrm{mean}(\\Delta) \\pm \\mathrm{sd}$ & ratio & $\\mathrm{mean}(\\Delta) \\pm \\mathrm{sd}$ & ratio \\\\', '\\midrule']
    tex += panel_rows(['scared', 'hamlyn'], DEPTH_METRICS)
    tex += ['\\bottomrule', '\\end{tabular}', '\\\\[8pt]', '\\textbf{(b) In-vivo trajectories}\\\\[3pt]', '\\begin{tabular}{llcc}', '\\toprule', '\\textbf{Pair} & \\textbf{Metric} & $\\mathrm{mean}(\\Delta) \\pm \\mathrm{sd}$ & ratio \\\\', '\\midrule']
    tex += panel_rows(['invivo'], INVIVO_METRICS)
    tex += ['\\bottomrule', '\\end{tabular}', '\\end{table*}']
    open(args.out + '.txt', 'w').write('\n'.join(t) + '\n')
    open(args.out + '.tex', 'w').write('\n'.join(tex) + '\n')
    print('\n'.join(t))
    print('\n-> {0}.csv  (paired.csv)\n-> {0}.txt\n-> {0}.tex'.format(os.path.basename(args.out)))
if __name__ == '__main__':
    main()

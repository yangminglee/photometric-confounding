from __future__ import absolute_import, division, print_function
import argparse
import collections
import csv
import os
import numpy as np
_HERE = os.path.dirname(os.path.abspath(__file__))
_SCARED = os.path.join(_HERE, 'per_frame_metrics_scared.csv')
METRICS = ['abs_rel', 'sq_rel', 'rmse', 'rmse_log', 'a1']
LOWER_BETTER = {'abs_rel': True, 'sq_rel': True, 'rmse': True, 'rmse_log': True, 'a1': False}
HEAD = {'abs_rel': '\\textbf{Abs Rel} $\\downarrow$', 'sq_rel': '\\textbf{Sq Rel} $\\downarrow$', 'rmse': '\\textbf{RMSE} $\\downarrow$', 'rmse_log': '\\textbf{RMSE\\textsubscript{log}} $\\downarrow$', 'a1': '$\\boldsymbol{\\delta < 1.25}$ $\\uparrow$'}
PLAIN = {'abs_rel': 'Abs Rel v', 'sq_rel': 'Sq Rel v', 'rmse': 'RMSE v', 'rmse_log': 'RMSE_log v', 'a1': 'd<1.25 ^'}
SEEDS = ['314', '271', '1618']
ARMS = ['A', 'B', 'D']
ARM_DESC = {'A': 'DAv1 + appearance flow', 'B': 'DAv2 + appearance flow', 'D': 'DAv2 + IAT'}
REF = 'A'

def load(path):
    acc = collections.defaultdict(dict)
    for r in csv.DictReader(open(path)):
        acc[r['arm'], r['seed']][int(r['frame_id'])] = [float(r[m]) for m in METRICS]
    return {k: np.array([d[i] for i in sorted(d)]) for k, d in acc.items()}

def signed(delta):
    d = np.array(delta, dtype=float).copy()
    for j, m in enumerate(METRICS):
        if not LOWER_BETTER[m]:
            d[..., j] *= -1
    return d

def read_literature(path):
    if not os.path.exists(path):
        return []
    rows = []
    for r in csv.DictReader(open(path)):
        name = (r.get('method') or '').strip()
        if not name or name.startswith('#'):
            continue
        rows.append((name, (r.get('year') or '').strip(), [(r.get(m) or '--').strip() for m in METRICS]))
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default=_SCARED)
    ap.add_argument('--literature', default=os.path.join(_HERE, 'table_01_literature.csv'))
    ap.add_argument('--threshold', default='paired', choices=['paired', 'marginal'])
    ap.add_argument('--dp', type=int, default=4, help='printed decimals for OUR rows; the arithmetic is always 5 dp')
    ap.add_argument('--out', default=os.path.join(_HERE, 'table_01_scared'), help='basename; .txt, .tex and .csv are written beside it')
    args = ap.parse_args()
    data = load(args.csv)
    n = len(next(iter(data.values())))
    per_seed = {(a, s): np.round(data[a, s].mean(0), 5) for a in ARMS for s in SEEDS}
    stack = {a: np.array([per_seed[a, s] for s in SEEDS]) for a in ARMS}
    mean = {a: stack[a].mean(0) for a in ARMS}
    sd = {a: stack[a].std(0, ddof=1) for a in ARMS}
    diff, thr = ({}, {})
    for a in ARMS:
        if a == REF:
            continue
        d = signed(stack[REF] - stack[a])
        diff[a] = d.mean(0)
        thr[a] = {'paired': 2 * d.std(0, ddof=1), 'marginal': 2 * np.sqrt((sd[REF] ** 2 + sd[a] ** 2) / 2)}

    def marks(a, rule):
        if a == REF:
            return [False] * len(METRICS)
        return [bool(diff[a][j] > thr[a][rule][j]) for j in range(len(METRICS))]
    lit = read_literature(args.literature)
    rule = args.threshold
    dp = args.dp
    w = 24
    t = ['Table I -- SCARED, five metrics', 'n = {} frames per checkpoint; depth in mm, delta unitless'.format(n), 'source: {} -- per-seed means rounded to 5 dp before anything is derived from them'.format(os.path.basename(args.csv)), 'our rows: 3-seed mean +/- sd (ddof=1) at {} dp.  literature rows: as published, single runs, their own precision'.format(dp), 'arms: ' + ';  '.join(('{} = {}'.format(a, ARM_DESC[a]) for a in ARMS)), '+ = difference from arm {} exceeds the {} threshold ({}); not bolded by rank'.format(REF, rule, '2 * std(delta) over seeds' if rule == 'paired' else '2 * sqrt((s_A^2 + s_X^2) / 2)'), '', '{:<30}{:<7}'.format('method', 'year') + ''.join(('{:>{w}}'.format(PLAIN[m], w=w) for m in METRICS))]
    for name, year, vals in lit:
        t.append('{:<30}{:<7}'.format(name.split(' \\cite')[0], year) + ''.join(('{:>{w}}'.format(v, w=w) for v in vals)))
    t.append('-' * (37 + w * len(METRICS)))
    for a in ARMS:
        mk = marks(a, rule)
        t.append('{:<30}{:<7}'.format('{} ({})'.format(a, ARM_DESC[a]), 'ours') + ''.join(('{:>{w}}'.format('{:.{dp}f}+/-{:.{dp}f}{}'.format(mean[a][j], sd[a][j], ' +' if mk[j] else '', dp=dp), w=w) for j in range(len(METRICS)))))
    t += ['', 'DIFFERENCE FROM ARM {}, BOTH THRESHOLDS  (positive = that arm beats {})'.format(REF, REF), '{:<5}{:<10}{:>11}{:>13}{:>9}{:>13}{:>9}'.format('arm', 'metric', 'observed', '2x paired', 'clears', '2x marginal', 'clears')]
    for a in ARMS:
        if a == REF:
            continue
        for j, m in enumerate(METRICS):
            t.append('{:<5}{:<10}{:>11.5f}{:>13.5f}{:>9}{:>13.5f}{:>9}'.format(a, m, diff[a][j], thr[a]['paired'][j], 'yes' if diff[a][j] > thr[a]['paired'][j] else 'no', thr[a]['marginal'][j], 'yes' if diff[a][j] > thr[a]['marginal'][j] else 'no'))
        t.append('')
    t += ['AGAINST ROUND 2 -- endovis/to_do_round_2/round2_evaluate_depth.txt, AGGREGATE block', '   round 2 summarised full-precision per-frame metrics during inference and wrote the CSV at 5 dp,', '   so its .txt is not bit-reproducible from the CSV it shipped. These rows are the CSV-derived', '   values and govern; expect agreement to 5 dp on the aggregate and a last-place difference on', '   the A->D rmse_log paired threshold (0.00323 here, 0.00322 from the CSV at full precision).']
    if dp != 5:
        t += ['', '{:<5}'.format('arm') + ''.join(('{:>20}'.format(m) for m in METRICS))]
        for a in ARMS:
            t.append('{:<5}'.format(a) + ''.join(('{:>11.5f} +/-{:.5f}'.format(mean[a][j], sd[a][j]) for j in range(len(METRICS)))))
    tex = ['% Table I -- generated by: python table_01_scared.py --threshold ' + rule, '% literature rows: table_01_literature.csv (as published, single runs)', '\\begin{table*}[t]', '\\centering', '\\caption{Depth accuracy on SCARED ($n=%d$ frames). Literature values are single published runs reproduced at their original precision; our arms are 3-seed means $\\pm$ standard deviation over seeds $\\{314, 271, 1618\\}$. $\\dagger$ marks a result whose difference from arm A exceeds $2\\,\\mathrm{sd}$ of the paired per-seed difference. Results are not bolded by rank.}' % n, '\\label{tab:scared}', '\\begin{tabular}{ll' + 'c' * len(METRICS) + '}', '\\toprule', '\\textbf{Method} & \\textbf{Year} & ' + ' & '.join((HEAD[m] for m in METRICS)) + ' \\\\', '\\midrule']
    for name, year, vals in lit:
        tex.append('{} & {} & '.format(name, year) + ' & '.join(vals) + ' \\\\')
    tex.append('\\midrule')
    for a in ARMS:
        mk = marks(a, rule)
        cells = ['${:.{dp}f} \\pm {:.{dp}f}{}$'.format(mean[a][j], sd[a][j], '^{\\dagger}' if mk[j] else '', dp=dp) for j in range(len(METRICS))]
        tex.append('\\textbf{%s} (%s) & ours & ' % (a, ARM_DESC[a]) + ' & '.join(cells) + ' \\\\')
    tex += ['\\bottomrule', '\\end{tabular}', '\\end{table*}']
    with open(args.out + '.csv', 'w') as fh:
        cw = csv.writer(fh)
        cw.writerow(['block', 'row', 'year_or_stat'] + METRICS)
        for name, year, vals in lit:
            cw.writerow(['literature', name, year] + vals)
        for a in ARMS:
            cw.writerow(['ours', a, 'mean'] + ['{:.{dp}f}'.format(v, dp=dp) for v in mean[a]])
            cw.writerow(['ours', a, 'sd'] + ['{:.{dp}f}'.format(v, dp=dp) for v in sd[a]])
        for a in ARMS:
            if a == REF:
                continue
            cw.writerow(['diff_vs_' + REF, a, 'observed'] + ['{:.5f}'.format(v) for v in diff[a]])
            for rl in ('paired', 'marginal'):
                cw.writerow(['threshold_' + rl, a, '2x'] + ['{:.5f}'.format(v) for v in thr[a][rl]])
                cw.writerow(['clears_' + rl, a, 'verdict'] + ['yes' if diff[a][j] > thr[a][rl][j] else 'no' for j in range(len(METRICS))])
    open(args.out + '.txt', 'w').write('\n'.join(t) + '\n')
    open(args.out + '.tex', 'w').write('\n'.join(tex) + '\n')
    print('\n'.join(t))
    if not lit:
        print('\nNOTE: no literature rows -- fill {}'.format(os.path.basename(args.literature)))
    print('\n-> {0}.txt\n-> {0}.tex\n-> {0}.csv'.format(os.path.basename(args.out)))
if __name__ == '__main__':
    main()

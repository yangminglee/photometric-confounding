from __future__ import absolute_import, division, print_function
import argparse
import collections
import csv
import os
import numpy as np
_HERE = os.path.dirname(os.path.abspath(__file__))
DATASETS = [('scared', 'SCARED', os.path.join(_HERE, 'per_frame_metrics_scared.csv')), ('hamlyn', 'Hamlyn', os.path.join(_HERE, 'per_frame_metrics_hamlyn.csv'))]
SEEDS = ['314', '271', '1618']
ARMS = ['A', 'B', 'D']
ARM_DESC = {'A': 'DAv1 + appearance flow', 'B': 'DAv2 + appearance flow', 'D': 'DAv2 + IAT'}
PAIRS = [('A', 'B'), ('B', 'D'), ('A', 'D')]
TAILS = ['p90', 'p95', 'max', 'frac>0.10', 'frac>0.20', '1-a1']
TAIL_HEAD = {'p90': '$p_{90}$', 'p95': '$p_{95}$', 'max': 'max', 'frac>0.10': 'frac $>0.10$', 'frac>0.20': 'frac $>0.20$', '1-a1': '$1-\\delta_{<1.25}$'}
N_EXPECTED = {'scared': 551, 'hamlyn': 92602}

def load(path):
    acc = collections.defaultdict(dict)
    where = {}
    for r in csv.DictReader(open(path)):
        fid = int(r['frame_id'])
        acc[r['arm'], r['seed']][fid] = (float(r['abs_rel']), float(r['a1']))
        where[fid] = (r['folder'], int(r['frame']))
    ids = None
    out = {}
    for k, d in acc.items():
        if ids is None:
            ids = sorted(d)
        elif sorted(d) != ids:
            raise SystemExit('{}: arm {} seed {} scores a different frame set'.format(path, *k))
        out[k] = (np.array([d[i][0] for i in ids]), np.array([d[i][1] for i in ids]))
    for a in ARMS:
        for s in SEEDS:
            if (a, s) not in out:
                raise SystemExit('{}: no rows for arm {} seed {}'.format(path, a, s))
    return (ids, out, where)

def describe(delta):
    d = np.asarray(delta, dtype=float)
    p5, p95 = np.percentile(d, [5, 95])
    return dict(n=len(d), mean=d.mean(), median=np.median(d), sd=d.std(ddof=1), p5=p5, p95=p95, improved=(d > 0).mean())

def diff_stats(data):
    out = collections.OrderedDict()
    for lo, hi in PAIRS:
        per_seed = [data[lo, s][0] - data[hi, s][0] for s in SEEDS]
        out[(lo, hi), '3-seed'] = describe(np.mean(per_seed, 0))
        for s, d in zip(SEEDS, per_seed):
            out[(lo, hi), s] = describe(d)
    return out

def tail_stats(abs_rel, a1):
    p90, p95 = np.percentile(abs_rel, [90, 95])
    return np.array([p90, p95, abs_rel.max(), (abs_rel > 0.1).mean(), (abs_rel > 0.2).mean(), 1.0 - a1.mean()])

def tails(data):
    per_seed = {(a, s): np.round(tail_stats(*data[a, s]), 5) for a in ARMS for s in SEEDS}
    stack = {a: np.array([per_seed[a, s] for s in SEEDS]) for a in ARMS}
    arm = {a: dict(mean=stack[a].mean(0), sd=stack[a].std(0, ddof=1)) for a in ARMS}
    pair = {}
    for lo, hi in PAIRS:
        d = stack[lo] - stack[hi]
        pair[lo, hi] = dict(mean=d.mean(0), sd=d.std(0, ddof=1), delta=d)
    return (per_seed, arm, pair)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dp', type=int, default=4, help='printed decimals; arithmetic at 5 dp')
    ap.add_argument('--out', default=os.path.join(_HERE, 'table_05_tails'))
    ap.add_argument('--supplementary', action='store_true', help='also write the per-frame delta table into the .tex (Table V is the tails table alone)')
    args = ap.parse_args()
    dp = args.dp

    def f(v):
        s = '{:.{dp}f}'.format(v, dp=dp)
        return s[1:] if s == '-' + '{:.{dp}f}'.format(0.0, dp=dp) else s
    big = lambda n: '{:,}'.format(n).replace(',', '{,}')
    ns, D, T, IDS, DATA, WHERE = ({}, {}, {}, {}, {}, {})
    for key, name, path in DATASETS:
        IDS[key], DATA[key], WHERE[key] = load(path)
        ns[key] = len(IDS[key])
        if ns[key] != N_EXPECTED[key]:
            raise SystemExit('{} holds {} frames per run, expected {}'.format(path, ns[key], N_EXPECTED[key]))
        D[key] = diff_stats(DATA[key])
        T[key] = tails(DATA[key])
    argmax = {(a, s): IDS['hamlyn'][int(np.argmax(DATA['hamlyn'][a, s][0]))] for a in ARMS for s in SEEDS}
    with open(args.out + '.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['dataset', 'n', 'block', 'row', 'stat'] + TAILS)
        for key, _, _ in DATASETS:
            per_seed, arm, pair = T[key]
            for a in ARMS:
                for s in SEEDS:
                    w.writerow([key, ns[key], 'per_seed', a, s] + ['{:.5f}'.format(v) for v in per_seed[a, s]])
            for a in ARMS:
                w.writerow([key, ns[key], 'arm', a, 'mean'] + ['{:.5f}'.format(v) for v in arm[a]['mean']])
                w.writerow([key, ns[key], 'arm', a, 'sd'] + ['{:.5f}'.format(v) for v in arm[a]['sd']])
            for lo, hi in PAIRS:
                p = '{}->{}'.format(lo, hi)
                for i, s in enumerate(SEEDS):
                    w.writerow([key, ns[key], 'pair_delta', p, s] + ['{:.5f}'.format(v) for v in pair[lo, hi]['delta'][i]])
                w.writerow([key, ns[key], 'pair', p, 'mean_delta'] + ['{:.5f}'.format(v) for v in pair[lo, hi]['mean']])
                w.writerow([key, ns[key], 'pair', p, 'sd_delta'] + ['{:.5f}'.format(v) for v in pair[lo, hi]['sd']])
    with open(args.out + '_diff_stats.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['dataset', 'pair', 'seeds', 'n', 'mean', 'median', 'sd', 'p5', 'p95', 'frac_improved'])
        for key, _, _ in DATASETS:
            for ((lo, hi), lab), s in D[key].items():
                w.writerow([key, '{}->{}'.format(lo, hi), lab, s['n']] + ['{:.5f}'.format(s[c]) for c in ('mean', 'median', 'sd', 'p5', 'p95', 'improved')])
    t = ['Table V -- tails and per-frame difference statistics on the FULL sets, SCARED and Hamlyn', 'n = {} frames (SCARED), {} frames (Hamlyn zero-shot, every scored frame); 3 seeds {}'.format(ns['scared'], ns['hamlyn'], ', '.join(SEEDS)), 'arms: ' + ';  '.join(('{} = {}'.format(a, ARM_DESC[a]) for a in ARMS)), 'per-frame CSVs hold {} (SCARED) and {} (Hamlyn) rows per (arm, seed) -- asserted'.format(ns['scared'], ns['hamlyn']), '']
    t += ['TAIL STATISTICS  per-seed values rounded to 5 dp; mean +/- sd over seeds at {} dp'.format(dp), 'p90/p95/max of per-frame abs_rel; frac>0.10, frac>0.20 = fraction of FRAMES; 1-a1 = mean fraction of PIXELS', '', 'BLOCK 1 -- PER ARM', '{:<8}{:<34}'.format('dataset', 'arm') + ''.join(('{:>20}'.format(c) for c in TAILS))]
    for key, name, _ in DATASETS:
        per_seed, arm, pair = T[key]
        for a in ARMS:
            t.append('{:<8}{:<34}'.format(name, '{} ({})'.format(a, ARM_DESC[a])) + ''.join(('{:>20}'.format('{}+/-{}'.format(f(arm[a]['mean'][j]), f(arm[a]['sd'][j]))) for j in range(len(TAILS)))))
    t += ['', 'BLOCK 2 -- PAIRED DIFFERENCES  (first - second; positive = SECOND arm better)', '{:<8}{:<34}'.format('dataset', 'pair') + ''.join(('{:>20}'.format(c) for c in TAILS))]
    for key, name, _ in DATASETS:
        per_seed, arm, pair = T[key]
        for lo, hi in PAIRS:
            r = pair[lo, hi]
            t.append('{:<8}{:<34}'.format(name, '{} -> {}'.format(lo, hi)) + ''.join(('{:>20}'.format('{}+/-{}'.format(f(r['mean'][j]), f(r['sd'][j]))) for j in range(len(TAILS)))))
    per_seed, arm, _ = T['hamlyn']
    j = TAILS.index('max')
    t += ['', 'THE max COLUMN, HAMLYN', '   per-arm mean of the per-seed max at 5 dp: ' + ', '.join(('{} {:.5f}'.format(a, arm[a]['mean'][j]) for a in ARMS)) + '  -- B and D coincide at 4 dp, differ at 5 dp; not a copy error', '   arg-max frame per run (seed frame_id folder frame):']
    for a in ARMS:
        t.append('      {}  '.format(a) + '   '.join(('{} {} {} {}'.format(s, argmax[a, s], WHERE['hamlyn'][argmax[a, s]][0], WHERE['hamlyn'][argmax[a, s]][1]) for s in SEEDS)))
    t += ['', 'PER-FRAME abs_rel DIFFERENCE  delta = first - second per frame; positive = SECOND arm better', 'headline = the 3-seed mean per frame; seed rows = that seed alone; 5 dp']
    for key, name, _ in DATASETS:
        t += ['', '{}   n = {}'.format(name, ns[key]), '{:<7}{:<8}{:>8}{:>10}{:>10}{:>10}{:>10}{:>10}{:>10}'.format('pair', 'seeds', 'n', 'mean', 'median', 'sd', 'p5', 'p95', 'improved')]
        for ((lo, hi), lab), s in D[key].items():
            t.append('{:<7}{:<8}{:>8}{:>10.5f}{:>10.5f}{:>10.5f}{:>10.5f}{:>10.5f}{:>9.2f}%'.format('{}->{}'.format(lo, hi) if lab == '3-seed' else '', lab, s['n'], s['mean'], s['median'], s['sd'], s['p5'], s['p95'], 100 * s['improved']))
    tex = ['% Table V -- generated by: python table_05_tails.py', '% needs \\usepackage{multirow}', '\\begin{table*}[t]', '\\centering', '\\caption{Tail statistics of the per-frame Abs Rel distribution on SCARED ($n=%s$) and zero-shot Hamlyn ($n=%s$, every scored frame). $p_{90}$, $p_{95}$ and max are over frames; frac $>0.10$ and frac $>0.20$ are fractions of frames; $1-\\delta_{<1.25}$ is the mean fraction of pixels outside the $\\delta<1.25$ threshold. Mean $\\pm$ sd over three seeds; paired differences are first $-$ second, so positive means the second arm is better. On Hamlyn the same frame is the maximum of all nine runs; B and D coincide in max at four decimals ($%.5f$ and $%.5f$ at five).}' % (big(ns['scared']), big(ns['hamlyn']), arm['B']['mean'][j], arm['D']['mean'][j]), '\\label{tab:tail}', '\\begin{tabular}{ll' + 'c' * len(TAILS) + '}', '\\toprule', '\\textbf{Dataset} & \\textbf{Arm} & ' + ' & '.join((TAIL_HEAD[c] for c in TAILS)) + ' \\\\', '\\midrule']
    for key, name, _ in DATASETS:
        per_seed, arm, pair = T[key]
        for i, a in enumerate(ARMS):
            tex.append('{} & {} & '.format('\\multirow{%d}{*}{%s}' % (len(ARMS), name) if i == 0 else '', a) + ' & '.join(('$%s \\pm %s$' % (f(arm[a]['mean'][k]), f(arm[a]['sd'][k])) for k in range(len(TAILS)))) + ' \\\\')
        tex.append('\\midrule')
    tex += ['\\multicolumn{%d}{l}{\\textit{Paired differences}} \\\\' % (2 + len(TAILS)), '\\midrule']
    for key, name, _ in DATASETS:
        per_seed, arm, pair = T[key]
        for i, (lo, hi) in enumerate(PAIRS):
            r = pair[lo, hi]
            tex.append('{} & ${} \\rightarrow {}$ & '.format('\\multirow{%d}{*}{%s}' % (len(PAIRS), name) if i == 0 else '', lo, hi) + ' & '.join(('$%s \\pm %s$' % (f(r['mean'][k]), f(r['sd'][k])) for k in range(len(TAILS)))) + ' \\\\')
        if key != DATASETS[-1][0]:
            tex.append('\\midrule')
    tex += ['\\bottomrule', '\\end{tabular}', '\\end{table*}']
    sup = ['', '% Per-frame Abs Rel difference distribution -- same script, --supplementary', '\\begin{table*}[t]', '\\centering', '\\caption{Distribution of the per-frame Abs Rel difference $\\Delta_f = \\mathrm{AbsRel}_{\\mathrm{first}}(f) - \\mathrm{AbsRel}_{\\mathrm{second}}(f)$ on SCARED ($n=%s$) and zero-shot Hamlyn ($n=%s$, every scored frame); positive means the second arm is better. $\\Delta_f$ is averaged over the three seeds per frame before summarising; $p_5$ and $p_{95}$ are percentiles over frames; improved is the percentage of frames with $\\Delta_f > 0$.}' % (big(ns['scared']), big(ns['hamlyn'])), '\\label{tab:diff}', '\\begin{tabular}{llcccccc}', '\\toprule', '\\textbf{Dataset} & \\textbf{Pair} & mean & median & sd & $p_5$ & $p_{95}$ & \\% improved \\\\', '\\midrule']
    for key, name, _ in DATASETS:
        for i, (lo, hi) in enumerate(PAIRS):
            s = D[key][(lo, hi), '3-seed']
            sup.append('{} & ${} \\rightarrow {}$ & {} & {} & {} & {} & {} & {:.1f} \\\\'.format('\\multirow{%d}{*}{%s}' % (len(PAIRS), name) if i == 0 else '', lo, hi, f(s['mean']), f(s['median']), f(s['sd']), f(s['p5']), f(s['p95']), 100 * s['improved']))
        if key != DATASETS[-1][0]:
            sup.append('\\midrule')
    sup += ['\\bottomrule', '\\end{tabular}', '\\end{table*}']
    if args.supplementary:
        tex += sup
    open(args.out + '.txt', 'w').write('\n'.join(t) + '\n')
    open(args.out + '.tex', 'w').write('\n'.join(tex) + '\n')
    print('\n'.join(t))
    print('\n-> {0}.csv  (tails.csv)\n-> {0}_diff_stats.csv\n-> {0}.txt\n-> {0}.tex'.format(os.path.basename(args.out)))
if __name__ == '__main__':
    main()

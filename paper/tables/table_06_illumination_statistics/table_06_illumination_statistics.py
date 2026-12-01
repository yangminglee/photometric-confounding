from __future__ import absolute_import, division, print_function
import argparse
import collections
import csv
import os
_HERE = os.path.dirname(os.path.abspath(__file__))
ILLUM = [('scared', 'SCARED', os.path.join(_HERE, 'illumination_statistics_scared.csv')), ('hamlyn', 'Hamlyn', os.path.join(_HERE, 'illumination_statistics_hamlyn.csv')), ('invivo', 'in-vivo', os.path.join(_HERE, 'illumination_statistics_invivo.csv'))]
INVSQ = os.path.join(_HERE, 'inverse_square.csv')
ILLUM_STATS = [('abs_log_r', 'frame', '|log r|', '$|\\log r|$'), ('S1', '', 'S1 specular', '$S_1$ specular'), ('sat_frac', '', 'saturated', 'saturated'), ('valid_frac', '', 'valid', 'valid')]
QUARTILES = ['Q1', 'Q2', 'Q3', 'Q4']
INVSQ_STATS = [('real', 'pr2', 'real partial R^2', 'real partial $R^2$'), ('real', 'slope', 'real slope', 'real slope'), ('neg', 'pr2', 'negative partial R^2', 'negative partial $R^2$'), ('real_minus_neg', 'pr2', 'real - neg partial R^2', 'real $-$ neg.\\ partial $R^2$'), ('synth', 'pr2', 'positive partial R^2', 'positive partial $R^2$')]
INVSQ_SETS = [('scared', 'SCARED'), ('hamlyn', 'Hamlyn')]

def read_illum(path, key):
    out = {}
    for r in csv.DictReader(open(path)):
        if r['dataset'] != key:
            raise SystemExit("{}: row for dataset '{}', expected '{}'".format(path, r['dataset'], key))
        out[r['statistic'], r['offset'], r['group']] = r
    for stat, off, _, _ in ILLUM_STATS:
        if (stat, off, 'all') not in out:
            raise SystemExit("{}: no 'all' row for {} offset '{}'".format(path, stat, off))
    return out

def read_invsq(path):
    out = {}
    for r in csv.DictReader(open(path)):
        out[r['dataset'], r['kind'], r['statistic']] = r
    for key, _ in INVSQ_SETS:
        for kind, stat, _, _ in INVSQ_STATS:
            if (key, kind, stat) not in out:
                raise SystemExit('{}: no row for {} {} {}'.format(path, key, kind, stat))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dp', type=int, default=4, help='printed decimals, illumination panel')
    ap.add_argument('--idp', type=int, default=4, help='printed decimals, inverse-square panel (the source CSV holds 4 dp; fewer would re-round an already rounded value)')
    ap.add_argument('--out', default=os.path.join(_HERE, 'table_06_illumination_statistics'))
    args = ap.parse_args()
    f = lambda v, dp: '{:.{dp}f}'.format(float(v), dp=dp)
    illum = collections.OrderedDict(((key, read_illum(path, key)) for key, _, path in ILLUM))
    invsq = read_invsq(INVSQ)
    n_illum = {key: int(illum[key]['abs_log_r', 'frame', 'all']['n']) for key, _, _ in ILLUM}
    for key, _, _ in ILLUM:
        for stat, off, _, _ in ILLUM_STATS:
            n = int(illum[key][stat, off, 'all']['n'])
            if n != n_illum[key]:
                raise SystemExit('{}: {} has n = {}, |log r| has n = {}'.format(key, stat, n, n_illum[key]))
    n_inv = {key: (int(invsq[key, 'real', 'pr2']['n_frames']), int(invsq[key, 'real', 'pr2']['n_sequences'])) for key, _ in INVSQ_SETS}
    rows = []
    for key, name, _ in ILLUM:
        for stat, off, plain, _ in ILLUM_STATS:
            r = illum[key][stat, off, 'all']
            rows.append(['illumination', key, plain, r['n'], r['median'], r['q1'], r['q3'], 'q1,q3'])
    for key, name in INVSQ_SETS:
        for kind, stat, plain, _ in INVSQ_STATS:
            r = invsq[key, kind, stat]
            rows.append(['inverse_square', key, plain, r['n_frames'], r['median'], r['ci_sequences_lo'], r['ci_sequences_hi'], '95% bootstrap CI over units'])
    with open(args.out + '.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['block', 'dataset', 'statistic', 'n', 'value', 'lo', 'hi', 'interval'])
        w.writerows(rows)
    dp, idp = (args.dp, args.idp)
    cell = lambda r, dp: '{} [{}, {}]'.format(f(r['median'], dp), f(r['q1'], dp), f(r['q3'], dp))
    t = ['Table VI -- illumination statistics, all three datasets, and the inverse-square test', 'nothing computed here: cells copied from the Task 5 and Task 4 summary CSVs beside this script', '', 'PANEL (a) ILLUMINATION   median [q1, q3] over frames, {} dp'.format(dp), '{:<9}{:>8}'.format('dataset', 'n') + ''.join(('{:>30}'.format(p) for _, _, p, _ in ILLUM_STATS))]
    for key, name, _ in ILLUM:
        t.append('{:<9}{:>8}'.format(name, n_illum[key]) + ''.join(('{:>30}'.format(cell(illum[key][stat, off, 'all'], dp)) for stat, off, _, _ in ILLUM_STATS)))
    t += ['', "   quartile breakdown (frames binned by the statistic's own quartiles; mean within each bin), 5 dp"]
    for key, name, _ in ILLUM:
        t.append('   ' + name)
        for stat, off, plain, _ in ILLUM_STATS:
            t.append('      {:<14}'.format(plain) + ''.join(('{:>6} {:>9} (n {:>5})'.format(q, illum[key][stat, off, q]['mean'], illum[key][stat, off, q]['n']) for q in QUARTILES)))
    t += ['', 'PANEL (b) INVERSE-SQUARE   SCARED and Hamlyn; median [95% bootstrap CI over units], {} dp'.format(idp), '{:<9}{:>8}{:>7}'.format('dataset', 'frames', 'units') + ''.join(('{:>28}'.format(p) for _, _, p, _ in INVSQ_STATS))]
    for key, name in INVSQ_SETS:
        t.append('{:<9}{:>8}{:>7}'.format(name, *n_inv[key]) + ''.join(('{:>28}'.format('{} [{}, {}]'.format(f(r['median'], idp), f(r['ci_sequences_lo'], idp), f(r['ci_sequences_hi'], idp))) for r in (invsq[key, kind, stat] for kind, stat, _, _ in INVSQ_STATS))))
    t += ['in-vivo has no ground-truth depth, so no inverse-square row']
    big = lambda n: '{:,}'.format(n).replace(',', '{,}')
    ci = lambda m, lo, hi, dp: '${}$ {{\\scriptsize[{}, {}]}}'.format(f(m, dp), f(lo, dp), f(hi, dp))
    tex = ['% Table VI -- generated by: python table_06_illumination_statistics.py', '% needs \\usepackage{booktabs}', '\\begin{table*}[t]', '\\centering', "\\caption{Illumination statistics of the three evaluation sets and the inverse-square test. (a) Per-frame statistics, median [q$_1$, q$_3$] over frames, one pixel-mask definition for all three sets (Hamlyn after the authors' dataloader crop): $|\\log r|$ is the absolute log ratio of mean valid-pixel intensity between a frame and its $\\pm1$ neighbours (mean of the two, one at a sequence end); $S_1$ is the specular fraction of valid pixels (max channel $>217$, chroma $<0.30$); saturated is the fraction of pixels with any channel $\\geq 250$; valid excludes structural border and saturated pixels. (b) Per-frame fit $\\log I \\sim 1 + r^2 + r^4 + \\log(\\mathbf{n}\\cdot\\mathbf{l}) + a\\,(-2\\log d)$ with $d=\\|\\mathbf{X}\\|$ from ground-truth depth and $I$ the Rec.\\,709 luminance of linearised sRGB; partial $R^2$ is the variance the depth term explains beyond lens and tilt, slope is $a$ (1 under the law). Real: own geometry; negative: a random other unit's geometry; positive: a synthetic render under the law. $n=880$ frames per set (22 units $\\times$ 40, training-split keyframes disjoint from the 551 test frames on SCARED); medians with 95\\% bootstrap CIs over units (2{,}000 draws); real $-$ negative is the difference of medians from independent draws. No ground-truth depth in vivo.}", '\\label{tab:illumination}', '\\textbf{(a) Illumination}\\\\[3pt]', '\\begin{tabular}{lr' + 'c' * len(ILLUM_STATS) + '}', '\\toprule', '\\textbf{Dataset} & $n$ & ' + ' & '.join((h for _, _, _, h in ILLUM_STATS)) + ' \\\\', '\\midrule']
    for key, name, _ in ILLUM:
        tex.append('{} & {} & '.format(name, big(n_illum[key])) + ' & '.join((ci(r['median'], r['q1'], r['q3'], dp) for r in (illum[key][stat, off, 'all'] for stat, off, _, _ in ILLUM_STATS))) + ' \\\\')
    tex += ['\\bottomrule', '\\end{tabular}', '\\\\[8pt]', '\\textbf{(b) Inverse-square test} (SCARED and Hamlyn; $n=880$ frames, 22 units each)\\\\[3pt]', '\\begin{tabular}{l' + 'c' * len(INVSQ_STATS) + '}', '\\toprule', '\\textbf{Dataset} & ' + ' & '.join((h for _, _, _, h in INVSQ_STATS)) + ' \\\\', '\\midrule']
    for key, name in INVSQ_SETS:
        tex.append('{} & '.format(name) + ' & '.join((ci(r['median'], r['ci_sequences_lo'], r['ci_sequences_hi'], idp) for r in (invsq[key, kind, stat] for kind, stat, _, _ in INVSQ_STATS))) + ' \\\\')
    tex += ['\\bottomrule', '\\end{tabular}', '\\end{table*}']
    open(args.out + '.txt', 'w').write('\n'.join(t) + '\n')
    open(args.out + '.tex', 'w').write('\n'.join(tex) + '\n')
    print('\n'.join(t))
    print('\n-> {0}.csv\n-> {0}.txt\n-> {0}.tex'.format(os.path.basename(args.out)))
if __name__ == '__main__':
    main()

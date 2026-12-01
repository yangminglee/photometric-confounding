from __future__ import absolute_import, division, print_function
import argparse
import csv
import os
import re
import numpy as np
import pandas as pd
_HERE = os.path.dirname(os.path.abspath(__file__))
_TRAJ = os.path.join(_HERE, 'predicted_trajectories')
ARMS = [('A', 'dav1_appearance_flow', 'DAv1 + appearance flow'), ('B', 'dav2_appearance_flow', 'DAv2 + appearance flow'), ('D', 'dav2_iat', 'DAv2 + IAT')]
SEEDS = ['314', '271', '1618']
SUFFIX = '_dvlora_wu10000_smooth1e-2_b16_e20_sched10'
METRICS = [('ate_rmse', 'ATE RMSE', 'ATE RMSE'), ('mean_drift', 'mean drift', 'mean drift'), ('median_drift', 'median drift', 'median drift'), ('max_drift', 'max drift', 'max drift')]
SEG_RE = re.compile('^segment_\\d+\\.csv$')
POOLED = 'all'

def metrics(drift):
    return {'ate_rmse': round(float(np.sqrt((drift ** 2).mean())), 5), 'mean_drift': round(float(drift.mean()), 5), 'median_drift': round(float(np.median(drift)), 5), 'max_drift': round(float(drift.max()), 5), 'n': int(len(drift))}

def read_run(run_dir):
    drift, frames, total = ({}, {}, {})
    for f in sorted(os.listdir(run_dir)):
        if not SEG_RE.match(f):
            continue
        df = pd.read_csv(os.path.join(run_dir, f))
        for c in ('frame', 'scored', 'drift_mm'):
            if c not in df.columns:
                raise SystemExit("{}/{} has no '{}' column -- re-run the predict script".format(os.path.basename(run_dir), f, c))
        s = df[(df['scored'] == 1) & df['drift_mm'].notna()]
        if len(s):
            seg = f[:-4]
            drift[seg] = s['drift_mm'].values
            frames[seg] = s['frame'].values.astype(int)
            total[seg] = int(len(df))
    if not drift:
        raise SystemExit('no scored segment_NN.csv in {}'.format(run_dir))
    return (drift, frames, total)

def locate_max(drift, frames):
    seg = max(drift, key=lambda k: drift[k].max())
    i = int(np.argmax(drift[seg]))
    return {'segment': seg, 'frame': int(frames[seg][i]), 'max_drift': float(drift[seg][i]), 'index': i, 'n_seg': int(len(drift[seg])), 'seg_ate_rmse': float(np.sqrt((drift[seg] ** 2).mean()))}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--traj_dir', default=_TRAJ)
    ap.add_argument('--dp', type=int, default=4, help='printed decimals, as Tables I-IV')
    ap.add_argument('--out', default=os.path.join(_HERE, 'table_03_in_vivo'))
    ap.add_argument('--supplementary', action='store_true', help='also write the per-segment and max-drift-location tables into the .tex (Table III is the pooled table alone)')
    args = ap.parse_args()
    runs, frames, totals, missing = ({}, {}, {}, [])
    for code, tag, _ in ARMS:
        for s in SEEDS:
            d = os.path.join(args.traj_dir, 'seed_study_{}_seed{}{}'.format(tag, s, SUFFIX))
            if not os.path.isdir(d):
                missing.append('{} seed {}  ({})'.format(code, s, os.path.basename(d)))
                continue
            runs[code, s], frames[code, s], totals[code, s] = read_run(d)
    if missing:
        raise SystemExit('no run folder for:\n  ' + '\n  '.join(missing))
    segments = sorted(set((seg for r in runs.values() for seg in r)))
    for key, r in runs.items():
        if set(r) != set(segments):
            raise SystemExit('run {} seed {} scores {} segments, others {}'.format(key[0], key[1], sorted(r), segments))
    levels = [POOLED] + segments
    total_of = {seg: totals['A', SEEDS[0]][seg] for seg in segments}
    for key, t in totals.items():
        for seg in segments:
            if t[seg] != total_of[seg]:
                raise SystemExit('run {} seed {} has {} frames in {}, arm A seed {} has {}'.format(key[0], key[1], t[seg], seg, SEEDS[0], total_of[seg]))
    for key, fr in frames.items():
        for seg in segments:
            if not np.array_equal(fr[seg], frames['A', SEEDS[0]][seg]):
                raise SystemExit('run {} seed {} scores different frames in {} than arm A seed {}'.format(key[0], key[1], seg, SEEDS[0]))
    res = {}
    for (code, s), r in runs.items():
        for seg in segments:
            res[code, s, seg] = metrics(r[seg])
        res[code, s, POOLED] = metrics(np.concatenate([r[seg] for seg in segments]))
    where = {(code, s): locate_max(runs[code, s], frames[code, s]) for code, s in runs}
    agg = {}
    for code, _, _ in ARMS:
        for lvl in levels:
            for key, _, _ in METRICS:
                v = np.array([res[code, s, lvl][key] for s in SEEDS])
                agg[code, lvl, key] = (float(v.mean()), float(v.std(ddof=1)))
    n_of = {lvl: res['A', SEEDS[0], lvl]['n'] for lvl in levels}
    for (code, s, lvl), m in res.items():
        if m['n'] != n_of[lvl]:
            raise SystemExit('{} seed {} scores {} rows of {}, arm A seed {} scores {}'.format(code, s, m['n'], lvl, SEEDS[0], n_of[lvl]))
    dp = args.dp
    f = lambda v: '{:.{dp}f}'.format(v, dp=dp)
    label = lambda lvl: 'ALL SEGMENTS (pooled)' if lvl == POOLED else lvl

    def block(lvl):
        W = 2 * (dp + 6) + 2
        L = ['{}   n = {} scored rows'.format(label(lvl), n_of[lvl]), '{:<5}{:<10}'.format('arm', 'seed') + ''.join(('{:>{w}}'.format(lab, w=W) for _, lab, _ in METRICS))]
        for code, _, _ in ARMS:
            for s in SEEDS:
                r = res[code, s, lvl]
                L.append('{:<5}{:<10}'.format(code, s) + ''.join(('{:>{w}}'.format(f(r[k]), w=W) for k, _, _ in METRICS)))
        for code, _, _ in ARMS:
            L.append('{:<5}{:<10}'.format(code, 'mean+/-sd') + ''.join(('{:>{w}}'.format('{} +/-{}'.format(f(agg[code, lvl, k][0]), f(agg[code, lvl, k][1])), w=W) for k, _, _ in METRICS)))
        return L
    t = ['Table III -- in-vivo trajectories, per segment and over all segments', '', '   predictions      {}  (nine runs)'.format(os.path.basename(args.traj_dir)), "   ground truth     trajectories_despiked_nan_dropped (via the runs' drift_mm)", '   pairing          by frame number; every arm and seed scores the same rows', '   alignment        Kabsch + one global scale at the centroid, PER SEGMENT', '   pooled           per-row residuals of all segments concatenated', '   units            mm, at {} dp'.format(dp), '   arms             ' + ';  '.join(('{} = {}'.format(c, d) for c, _, d in ARMS)), '   seeds            ' + ', '.join(SEEDS) + '   (sd with ddof = 1)', '']
    t += block(POOLED)
    t += ['', 'SEED SPREAD vs THE B-D DIFFERENCE  (all segments)']
    for key, lab, _ in METRICS:
        bd = abs(agg['B', POOLED, key][0] - agg['D', POOLED, key][0])
        sd = max(agg['B', POOLED, key][1], agg['D', POOLED, key][1])
        t.append('   {:<14} |B - D| = {:>8}    larger seed sd = {:>8}    {}'.format(lab, f(bd), f(sd), 'seed spread exceeds the difference' if sd > bd else 'DIFFERENCE EXCEEDS SEED SPREAD'))
    t += ['', 'PER SEGMENT', '=' * 70]
    for seg in segments:
        t += [''] + block(seg)
    frames_of = dict(total_of)
    frames_of[POOLED] = sum(total_of.values())
    first_last = {seg: (int(frames['A', SEEDS[0]][seg][0]), int(frames['A', SEEDS[0]][seg][-1])) for seg in segments}
    t += ['', 'SUMMARY  frames per segment and ATE RMSE, 3-seed mean +/- sd, per arm', '   frames = every frame of the segment (all were predicted); scored = rows with a', '   tracker reading after despiking, on which every metric is computed', '{:<12}{:>8}{:>8}{:>14}'.format('segment', 'frames', 'scored', 'first-last') + ''.join(('{:>24}'.format(c) for c, _, _ in ARMS))]
    for lvl in levels:
        fl = '{}-{}'.format(*first_last[lvl]) if lvl != POOLED else ''
        t.append('{:<12}{:>8}{:>8}{:>14}'.format(label(lvl) if lvl != POOLED else 'all', frames_of[lvl], n_of[lvl], fl) + ''.join(('{:>24}'.format('{} +/-{}'.format(f(agg[c, lvl, 'ate_rmse'][0]), f(agg[c, lvl, 'ate_rmse'][1]))) for c, _, _ in ARMS)))
    t += ['', 'MAX DRIFT LOCATION  per run: the segment and ORIGINAL video frame of the largest', "   residual, its position among the segment's scored rows (1 = first scored frame of", "   that chain), and that segment's ATE RMSE for the same run", '{:<5}{:<8}{:<12}{:>8}{:>14}{:>12}{:>14}'.format('arm', 'seed', 'segment', 'frame', 'row/scored', 'max drift', 'seg ATE RMSE')]
    for code, _, _ in ARMS:
        for s in SEEDS:
            w_ = where[code, s]
            t.append('{:<5}{:<8}{:<12}{:>8}{:>14}{:>12}{:>14}'.format(code, s, w_['segment'], w_['frame'], '{}/{}'.format(w_['index'] + 1, w_['n_seg']), f(w_['max_drift']), f(w_['seg_ate_rmse'])))
    tex = ['% Table III -- generated by: python table_03_in_vivo.py', '\\begin{table*}[t]', '\\centering', '\\caption{In-vivo trajectory accuracy against electromagnetic tracking. Predicted trajectories are rigidly aligned to the tracker by Kabsch with a single global scale, anchored at the centroid; drift is the per-reading residual. All values in mm.}', '\\label{tab:invivo}', '\\begin{tabular}{ll' + 'c' * len(METRICS) + '}', '\\toprule', '\\textbf{Arm} & \\textbf{Seed} & ' + ' & '.join(('\\textbf{%s}' % lx for _, _, lx in METRICS)) + ' \\\\', '\\midrule']
    for i, (code, _, desc) in enumerate(ARMS):
        for j, s in enumerate(SEEDS):
            r = res[code, s, POOLED]
            first = '\\multirow{%d}{*}{%s}' % (len(SEEDS) + 1, code) if j == 0 else ''
            tex.append('{} & {} & '.format(first, s) + ' & '.join(('$%s$' % f(r[k]) for k, _, _ in METRICS)) + ' \\\\')
        tex.append(' & \\textit{mean $\\pm$ sd} & ' + ' & '.join(('$%s \\pm %s$' % (f(agg[code, POOLED, k][0]), f(agg[code, POOLED, k][1])) for k, _, _ in METRICS)) + ' \\\\')
        if i < len(ARMS) - 1:
            tex.append('\\midrule')
    tex += ['\\bottomrule', '\\end{tabular}', '\\end{table*}', '']
    sup = []
    sup += ['% per-segment table -- same script', '\\begin{table*}[t]', '\\centering', '\\caption{In-vivo ATE RMSE per segment (mm, 3-seed mean $\\pm$ sd). Frames: every frame of the segment, all predicted; scored: frames with a tracker reading after despiking, on which the metrics are computed. Each segment is aligned on its own.}', '\\label{tab:invivo_segments}', '\\begin{tabular}{lrrr' + 'c' * len(ARMS) + '}', '\\toprule', '\\textbf{Segment} & \\textbf{Frames} & \\textbf{Scored} & \\textbf{First--last} & ' + ' & '.join(('\\textbf{%s}' % c for c, _, _ in ARMS)) + ' \\\\', '\\midrule']
    for lvl in segments + [POOLED]:
        if lvl == POOLED:
            sup.append('\\midrule')
        name = lvl.replace('segment_', '') if lvl != POOLED else 'all'
        fl = '{}--{}'.format(*first_last[lvl]) if lvl != POOLED else '--'
        sup.append('{} & {} & {} & {} & '.format(name, frames_of[lvl], n_of[lvl], fl) + ' & '.join(('$%s \\pm %s$' % (f(agg[c, lvl, 'ate_rmse'][0]), f(agg[c, lvl, 'ate_rmse'][1])) for c, _, _ in ARMS)) + ' \\\\')
    sup += ['\\bottomrule', '\\end{tabular}', '\\end{table*}', '']
    sup += ['% max-drift location -- same script', '\\begin{table*}[t]', '\\centering', "\\caption{Location of the largest residual of each run: segment, original video frame, position among the segment's scored rows (1 = first scored frame of that chain), the residual and that segment's ATE RMSE (mm).}", '\\label{tab:invivo_maxdrift}', '\\begin{tabular}{llrrrrr}', '\\toprule', '\\textbf{Arm} & \\textbf{Seed} & \\textbf{Seg.} & \\textbf{Frame} & \\textbf{Row/scored} & \\textbf{Max drift} & \\textbf{Seg. ATE RMSE} \\\\', '\\midrule']
    for i, (code, _, _) in enumerate(ARMS):
        for j, s in enumerate(SEEDS):
            w_ = where[code, s]
            first = '\\multirow{%d}{*}{%s}' % (len(SEEDS), code) if j == 0 else ''
            sup.append('{} & {} & {} & {} & {}/{} & ${}$ & ${}$ \\\\'.format(first, s, w_['segment'].replace('segment_', ''), w_['frame'], w_['index'] + 1, w_['n_seg'], f(w_['max_drift']), f(w_['seg_ate_rmse'])))
        if i < len(ARMS) - 1:
            sup.append('\\midrule')
    sup += ['\\bottomrule', '\\end{tabular}', '\\end{table*}']
    if args.supplementary:
        tex += sup
    f5 = lambda v: '{:.5f}'.format(v)
    with open(args.out + '.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['level', 'arm', 'arm_desc', 'seed', 'n_frames', 'n_scored'] + [k for k, _, _ in METRICS])
        for lvl in levels:
            for code, _, desc in ARMS:
                for s in SEEDS:
                    r = res[code, s, lvl]
                    w.writerow([lvl, code, desc, s, frames_of[lvl], r['n']] + [f5(r[k]) for k, _, _ in METRICS])
                for lbl, i in (('mean', 0), ('sd', 1)):
                    w.writerow([lvl, code, desc, '3-seed ' + lbl, frames_of[lvl], n_of[lvl]] + [f5(agg[code, lvl, k][i]) for k, _, _ in METRICS])
    with open(args.out + '_maxdrift.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['arm', 'seed', 'segment', 'frame', 'row_in_segment', 'n_scored_segment', 'max_drift', 'segment_ate_rmse'])
        for code, _, _ in ARMS:
            for s in SEEDS:
                w_ = where[code, s]
                w.writerow([code, s, w_['segment'], w_['frame'], w_['index'] + 1, w_['n_seg'], f5(w_['max_drift']), f5(w_['seg_ate_rmse'])])
    open(args.out + '.txt', 'w').write('\n'.join(t) + '\n')
    open(args.out + '.tex', 'w').write('\n'.join(tex) + '\n')
    print('\n'.join(t))
    print('\n-> {0}.tex\n-> {0}.csv\n-> {0}_maxdrift.csv\n-> {0}.txt'.format(os.path.basename(args.out)))
if __name__ == '__main__':
    main()

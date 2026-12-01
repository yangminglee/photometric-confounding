from __future__ import absolute_import, division, print_function
import argparse
import csv
import os
import re
import time
import numpy as np
import pandas as pd
_HERE = os.path.dirname(os.path.abspath(__file__))
IN_DIR = os.path.join(_HERE, 'trajectories_from_protocol')
OUT_DIR = os.path.join(_HERE, 'trajectories_despiked_nan_dropped')
NRRD = os.path.join(_HERE, 'image.nrrd')
SEG_RE = re.compile('^segment_\\d+\\.csv$')
TIP = ['tip_x', 'tip_y', 'tip_z']
BASE = ['base_x', 'base_y', 'base_z']
WINDOW = 60
PALETTE = ['#3987e5', '#d95926', '#199e70', '#c98500', '#d55181', '#008300', '#9085e9', '#e66767']
EXTRA = ['#c3c2b7', '#8d8c84', '#5f5e58']
SURFACE = '#1a1a19'
INK = '#f0efec'
DROPPED = '#d03b3b'

def spike_distance(tip):
    rm = tip.rolling(window=WINDOW, center=True, min_periods=1).median()
    return np.sqrt(((tip - rm) ** 2).sum(axis=1)).values

def clean(in_dir, out_dir, threshold):
    files = sorted((f for f in os.listdir(in_dir) if SEG_RE.match(f)))
    if not files:
        raise SystemExit('no segment_NN.csv in {}'.format(in_dir))
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    L = ['Tracker segments despiked and NaN rows dropped', '=' * 86, '', '   in            {}'.format(os.path.relpath(in_dir, _HERE)), '   out           {}'.format(os.path.relpath(out_dir, _HERE)), '   spike rule    tip further than {:.0f} mm from a centred {}-row rolling median, per segment'.format(threshold, WINDOW), '   NaN rule      covered = 0 (no tracker reading to interpolate from)', '   rows are dropped, not interpolated; frame numbers stay original', '', '   {:<12}{:>8}{:>8}{:>8}{:>9}{:>12}{:>12}'.format('segment', 'in', 'nan', 'spike', 'out', 'first', 'last'), '   ' + '-' * 69]
    dropped_rows = []
    kept, dropped = ({}, {})
    kept_max, drop_min = (0.0, np.inf)
    tot_in = tot_nan = tot_spike = tot_out = 0
    tb_all = []
    for f in files:
        seg = f[:-4]
        df = pd.read_csv(os.path.join(in_dir, f))
        for c in ['frame', 'covered'] + TIP + BASE:
            if c not in df.columns:
                raise SystemExit("{} has no '{}' column -- is it step 6's output?".format(f, c))
        n_in = len(df)
        nan = df['covered'].astype(int) != 1
        cov = df[~nan].reset_index(drop=True)
        d = spike_distance(cov[TIP]) if len(cov) else np.zeros(0)
        tb = np.linalg.norm(cov[TIP].values - cov[BASE].values, axis=1) if len(cov) else np.zeros(0)
        spike = d > threshold
        if len(d):
            if (~spike).any():
                kept_max = max(kept_max, float(d[~spike].max()))
            if spike.any():
                drop_min = min(drop_min, float(d[spike].min()))
            tb_all.append(tb[~spike])
        for fr in df.loc[nan, 'frame']:
            dropped_rows.append((seg, int(fr), 'covered=0', '', ''))
        for i in np.where(spike)[0]:
            dropped_rows.append((seg, int(cov.loc[i, 'frame']), 'spike', '{:.1f}'.format(d[i]), '{:.1f}'.format(tb[i])))
        out = cov[~spike]
        out.to_csv(os.path.join(out_dir, f), index=False)
        kept[seg] = out[['frame', 'tracker_time_s'] + TIP + BASE].reset_index(drop=True)
        dropped[seg] = cov.loc[spike, TIP].values
        n_nan, n_spike, n_out = (int(nan.sum()), int(spike.sum()), len(out))
        tot_in += n_in
        tot_nan += n_nan
        tot_spike += n_spike
        tot_out += n_out
        L.append('   {:<12}{:>8}{:>8}{:>8}{:>9}{:>12}{:>12}'.format(seg, n_in, n_nan, n_spike, n_out, int(out['frame'].iloc[0]) if n_out else '-', int(out['frame'].iloc[-1]) if n_out else '-'))
    L += ['   ' + '-' * 69, '   {:<12}{:>8}{:>8}{:>8}{:>9}'.format('TOTAL', tot_in, tot_nan, tot_spike, tot_out), '']
    tb_all = np.concatenate(tb_all) if tb_all else np.zeros(0)
    tb_med = float(np.median(tb_all)) if len(tb_all) else float('nan')
    L += ['   margin        largest distance KEPT     {:6.1f} mm'.format(kept_max), '                 smallest distance DROPPED {:6.1f} mm'.format(drop_min if np.isfinite(drop_min) else float('nan')), '                 threshold {:.0f} mm lies {}'.format(threshold, 'between them -- no row near the line' if kept_max < threshold < drop_min else 'NOT cleanly between them -- look at the rows below'), '   |tip - base|  median {:.2f} mm, MAD {:.2f} mm over the {} rows kept (reported, not used)'.format(tb_med, float(np.median(np.abs(tb_all - tb_med))) if len(tb_all) else float('nan'), len(tb_all)), '']
    L += ['   DROPPED ROWS', '   {:<12}{:>8}  {:<10}{:>10}{:>14}'.format('segment', 'frame', 'why', 'd_rm mm', '|tip-base| mm'), '   ' + '-' * 58]
    for seg, fr, why, dd, tb in dropped_rows:
        L.append('   {:<12}{:>8}  {:<10}{:>10}{:>14}'.format(seg, fr, why, dd, tb))
    L += ['', '   Every remaining row still pairs with frames_from_protocol/segment_NN/<frame>.png by its', '   `frame` column. Nothing was renumbered and nothing was interpolated.']
    meta = (('in_dir', os.path.relpath(in_dir, _HERE)), ('threshold_mm', threshold), ('window_rows', WINDOW), ('rows_in', tot_in), ('rows_nan_dropped', tot_nan), ('rows_spike_dropped', tot_spike), ('rows_out', tot_out), ('kept_max_d_rm_mm', '{:.3f}'.format(kept_max)), ('dropped_min_d_rm_mm', '{:.3f}'.format(drop_min)))
    return ('\n'.join(L), meta, dropped_rows, kept, dropped)

def colour_for(i):
    if i < len(PALETTE):
        return PALETTE[i]
    return EXTRA[(i - len(PALETTE)) % len(EXTRA)]

def load_ct(nrrd_path):
    import SimpleITK as sitk
    import pyvista as pv
    if not os.path.exists(nrrd_path):
        raise FileNotFoundError('File not found: {}'.format(nrrd_path))
    print('Loading image from: {}'.format(nrrd_path))
    sitk_image = sitk.ReadImage(nrrd_path)
    numpy_volume = sitk.GetArrayFromImage(sitk_image)
    spacing = sitk_image.GetSpacing()
    grid = pv.wrap(numpy_volume)
    grid.spacing = (spacing[2], spacing[1], spacing[0])
    return grid

def show(kept, dropped, title, show_dropped, screenshot, nrrd_path, volume_render, bone_threshold, fps=24.0):
    import pyvista as pv
    off = screenshot is not None
    plotter = pv.Plotter(off_screen=off, window_size=(1600, 1000), title='Motion & CT -- cleaned tracker segments')
    grid = load_ct(nrrd_path)
    if not volume_render:
        print('Extracting bone surface using threshold value: {} HU'.format(bone_threshold))
        bone_surface = grid.contour([bone_threshold], scalars=grid.active_scalars_name)
        plotter.add_mesh(bone_surface, color='white', opacity=0.6, smooth_shading=True, label='Bone')
    else:
        print('Rendering volume with GPU acceleration...')
        plotter.add_volume(grid, cmap='bone', opacity=[0, 0, 0.1, 0.5], opacity_unit_distance=1, shade=True, mapper='gpu')
    legend = []
    segs, colours = ([], [])
    for i, (seg, df) in enumerate(kept.items()):
        if len(df) == 0:
            continue
        c = colour_for(i)
        tip = df[TIP].values
        if len(tip) > 1:
            plotter.add_mesh(pv.lines_from_points(tip), color=c, line_width=5, render_lines_as_tubes=True)
        legend.append(['{}  ({} rows)'.format(seg, len(df)), c])
        segs.append(seg)
        colours.append(c)
    rows = pd.concat([kept[s].assign(_seg=k) for k, s in enumerate(segs)], ignore_index=True)
    tip_all, base_all = (rows[TIP].values, rows[BASE].values)
    tool_mesh = pv.Line(base_all[0], tip_all[0])
    tool_actor = plotter.add_mesh(tool_mesh, color=colours[0], line_width=6)
    if show_dropped:
        pts = [v for v in dropped.values() if len(v)]
        if pts:
            pts = np.concatenate(pts)
            plotter.add_mesh(pv.PolyData(pts), color=DROPPED, point_size=12, render_points_as_spheres=True)
            legend.append(['dropped (spike)  ({} rows)'.format(len(pts)), DROPPED])
    if len(kept) > len(PALETTE):
        legend.append(['segments past {} share grey steps'.format(len(PALETTE)), EXTRA[0]])
    plotter.add_legend(legend, bcolor=None, face='circle', size=(0.22, 0.03 * len(legend)), loc='upper right')
    plotter.add_text(title, position='lower_left', font_size=9, color='black')
    lo, hi = (tip_all.min(0), tip_all.max(0))
    ctr = ((lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0)
    reach = 4.0 * max(hi - lo)
    plotter.camera_position = [(ctr[0], ctr[1] - reach, ctr[2]), ctr, (1, 0, 0)]
    clock = plotter.add_text('', position='upper_left', font_size=9, color='black')

    def set_row(i):
        tool_mesh.points = np.vstack((base_all[i], tip_all[i]))
        k = int(rows['_seg'].iloc[i])
        tool_actor.prop.color = colours[k]
        clock.set_text('upper_left', '{}   frame {}   tracker t {:6.2f}s\nrow {}/{} of the cleaned recording'.format(segs[k], int(rows['frame'].iloc[i]), float(rows['tracker_time_s'].iloc[i]), i, len(rows) - 1))
    set_row(0)
    if off:
        plotter.screenshot(screenshot)
        plotter.close()
        print('-> {}'.format(screenshot))
        return
    state = {'row': 0, 't0': None}

    def tick(step):
        if state['t0'] is None:
            state['t0'] = time.time()
        want = int((time.time() - state['t0']) * fps)
        if want >= len(rows) or want <= state['row']:
            return
        state['row'] = want
        set_row(want)
    plotter.add_timer_event(max_steps=len(rows) * 4, duration=max(1, int(1000.0 / fps)), callback=tick)
    plotter.show()

def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--in_dir', default=IN_DIR)
    ap.add_argument('--out_dir', default=OUT_DIR)
    ap.add_argument('--threshold_mm', type=float, default=25.0)
    ap.add_argument('--show_dropped', action='store_true', help='overlay the removed spike rows in red')
    ap.add_argument('--no_show', action='store_true', help='write the files, open no window')
    ap.add_argument('--screenshot', default=None, help='render the view off-screen to this PNG instead of opening a window')
    ap.add_argument('--nrrd', default=NRRD, help='the CT volume shown under the segments')
    ap.add_argument('--bone_threshold', type=int, default=300, help='HU, as visualize_data.py')
    ap.add_argument('--volume_render', action='store_true', help='GPU volume render instead of the bone surface')
    a = ap.parse_args()
    txt, meta, dropped_rows, kept, dropped = clean(a.in_dir, a.out_dir, a.threshold_mm)
    out_base = os.path.join(a.out_dir, os.path.basename(os.path.normpath(a.out_dir)))
    with open(out_base + '.txt', 'w') as fh:
        fh.write(txt + '\n')
    with open(out_base + '.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['key', 'value'])
        for k, v in meta:
            w.writerow([k, v])
        w.writerow([])
        w.writerow(['segment', 'frame', 'why', 'd_rm_mm', 'tip_base_mm'])
        for r in dropped_rows:
            w.writerow(r)
    print(txt)
    print('\n-> {}/'.format(os.path.relpath(a.out_dir, _HERE)))
    print('   -> segment_NN.csv x {}'.format(len(kept)))
    print('   -> {}.txt / .csv'.format(os.path.basename(out_base)))
    if a.no_show:
        return
    n_rows = sum((len(df) for df in kept.values()))
    title = '{}   {} segments, {} rows after cleaning   (spike > {:.0f} mm and covered = 0 removed)\nthick line = tool (base -> tip), played through every row in order, coloured by segment   |   units mm   |   q / close window to exit'.format(os.path.relpath(a.out_dir, _HERE), len(kept), n_rows, a.threshold_mm)
    show(kept, dropped, title, a.show_dropped, a.screenshot, a.nrrd, a.volume_render, a.bone_threshold)
if __name__ == '__main__':
    main()

from __future__ import absolute_import, division, print_function
import argparse
import collections
import csv
import os
import re
import numpy as np
import pandas as pd
SCRIPT = 'figure_05_in_vivo_trajectory.py'
_HERE = os.path.dirname(os.path.abspath(__file__))
_TRAJ = os.path.join(_HERE, 'predicted_trajectories')
_NRRD = os.path.join(_HERE, 'image.nrrd')
PANELS = 'panels'
ARMS = ['A', 'B', 'D']
SEEDS = ['314', '271', '1618']
ARM_DESC = {'A': 'DAv1 + appearance flow', 'B': 'DAv2 + appearance flow', 'D': 'DAv2 + IAT'}
RUN_TAG = {'A': 'dav1_appearance_flow', 'B': 'dav2_appearance_flow', 'D': 'dav2_iat'}
SUFFIX = '_dvlora_wu10000_smooth1e-2_b16_e20_sched10'
SEG_RE = re.compile('^segment_\\d+\\.csv$')
COLOUR = {'A': '#0072B2', 'B': '#D55E00', 'D': '#009E73'}
TRACKER = '#6E6E6E'
BONE = '#F2EDE4'
VIEWS = [('a', 'left temple', (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)), ('b', 'front', (0.0, -1.0, 0.0), (1.0, 0.0, 0.0)), ('c', 'right temple', (0.0, 0.0, -1.0), (1.0, 0.0, 0.0))]
TILT_KEYS = ('elev', 'azim', 'roll', 'zoom')
VIEW_ANGLE = 30.0

def run_dir(traj_dir, arm, seed):
    d = os.path.join(traj_dir, 'seed_study_{}_seed{}{}'.format(RUN_TAG[arm], seed, SUFFIX))
    if not os.path.isdir(d):
        raise SystemExit('missing run folder: {}'.format(d))
    return d

def read_run(d):
    scored, frames = (collections.OrderedDict(), {})
    for f in sorted(os.listdir(d)):
        if not SEG_RE.match(f):
            continue
        df = pd.read_csv(os.path.join(d, f))
        for c in ('frame', 'scored', 'gt_x', 'gt_y', 'gt_z', 'aligned_x', 'aligned_y', 'aligned_z', 'drift_mm'):
            if c not in df.columns:
                raise SystemExit("{}/{} has no '{}' column".format(os.path.basename(d), f, c))
        s = df[(df['scored'] == 1) & df['drift_mm'].notna()].sort_values('frame')
        if len(s):
            scored[f[:-4]] = s.reset_index(drop=True)
            frames[f[:-4]] = int(len(df))
    if not scored:
        raise SystemExit('no scored segment_NN.csv in {}'.format(d))
    return (scored, frames)

def median_seed(values):
    order = sorted(SEEDS, key=lambda s: (values[s], int(s)))
    return order[len(order) // 2]

def ct_grid(path):
    import SimpleITK as sitk
    import pyvista as pv
    if not os.path.exists(path):
        raise SystemExit('missing CT: {}'.format(path))
    img = sitk.ReadImage(path)
    vol = sitk.GetArrayFromImage(img)
    sp = img.GetSpacing()
    grid = pv.wrap(vol)
    grid.spacing = (sp[2], sp[1], sp[0])
    return grid

def default_tilt(zoom):
    return {'elev': 0.0, 'azim': 0.0, 'roll': 0.0, 'zoom': float(zoom)}

def read_tilts(path, zoom):
    tilts = {letter: default_tilt(zoom) for letter, _, _, _ in VIEWS}
    if os.path.exists(path):
        for r in csv.DictReader(open(path)):
            if r['panel'] in tilts:
                tilts[r['panel']] = {k: float(r[k]) for k in TILT_KEYS}
    return tilts

def write_tilts(path, tilts):
    with open(path, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['panel', 'title'] + list(TILT_KEYS))
        for letter, title, _, _ in VIEWS:
            w.writerow([letter, title] + ['{:g}'.format(round(tilts[letter][k], 3)) for k in TILT_KEYS])

class Scene(object):

    def __init__(self, grid, bone_hu, gt, chosen, bone_opacity, tube_mm):
        self.bone = grid.contour([bone_hu], scalars=grid.active_scalars_name)
        b = grid.bounds
        self.ctr = np.array([(b[0] + b[1]) / 2.0, (b[2] + b[3]) / 2.0, (b[4] + b[5]) / 2.0])
        self.reach = 2.0 * max(b[1] - b[0], b[3] - b[2], b[5] - b[4])
        self.gt, self.chosen = (gt, chosen)
        self.bone_opacity, self.tube_mm = (bone_opacity, tube_mm)

    def add_to(self, pl, peel=False):
        import pyvista as pv
        pl.set_background('white')
        if peel:
            pl.enable_depth_peeling(number_of_peels=8, occlusion_ratio=0.0)
        pl.add_mesh(self.bone, color=BONE, opacity=self.bone_opacity, smooth_shading=True, specular=0.1)
        pl.add_mesh(pv.lines_from_points(self.gt).tube(radius=self.tube_mm), color=TRACKER)
        for a, s in self.chosen.items():
            path = pv.lines_from_points(s[['aligned_x', 'aligned_y', 'aligned_z']].values)
            pl.add_mesh(path.tube(radius=self.tube_mm), color=COLOUR[a])
        pl.add_mesh(pv.Sphere(radius=2.5 * self.tube_mm, center=self.gt[0]), color='black')

    def set_camera(self, pl, view, tilt):
        _, _, direction, up = view
        pl.camera_position = [tuple(self.ctr + self.reach * np.array(direction)), tuple(self.ctr), up]
        cam = pl.camera
        cam.view_angle = VIEW_ANGLE
        cam.Azimuth(tilt['azim'])
        cam.Elevation(tilt['elev'])
        cam.OrthogonalizeViewUp()
        cam.Roll(tilt['roll'])
        cam.Zoom(tilt['zoom'])
        pl.renderer.reset_camera_clipping_range()

def render_panels(scene, tilts, panel_dir, base, px, peel=False):
    import pyvista as pv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    panels, pngs = ([], [])
    for view in VIEWS:
        letter = view[0]
        pl = pv.Plotter(off_screen=True, window_size=(px, px))
        scene.add_to(pl, peel=peel)
        scene.set_camera(pl, view, tilts[letter])
        stem = os.path.join(panel_dir, '{}_{}'.format(base, letter))
        pl.screenshot(stem + '.png')
        pl.close()
        im = Image.open(stem + '.png')
        fig = plt.figure(figsize=(3, 3 * im.height / im.width))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(im, interpolation='none')
        ax.axis('off')
        fig.savefig(stem + '.eps', dpi=im.width / 3.0)
        plt.close(fig)
        panels.append('{}/{}_{}'.format(PANELS, base, letter))
        pngs.append(stem + '.png')
    ims = [Image.open(p) for p in pngs]
    h = max((im.height for im in ims))
    row = Image.new('RGB', (sum((im.width for im in ims)), h), 'white')
    x = 0
    for im in ims:
        row.paste(im, (x, (h - im.height) // 2))
        x += im.width
    return (panels, row)

def run_gui(scene, tilts, zoom0, single=False, pane_px=600):
    import pyvista as pv
    n = 1 if single else len(VIEWS)
    pv.global_theme.multi_samples = 0
    pl = pv.Plotter(shape=(1, n), window_size=(pane_px * n, pane_px), title='Fig. 5 -- tilt each view, then Done')
    pl.disable_anti_aliasing()
    state = {'active': 0, 'step': 2.0, 'done': False}
    texts = []
    for k in range(n):
        pl.subplot(0, k)
        scene.add_to(pl)
        scene.set_camera(pl, VIEWS[k], tilts[VIEWS[k][0]])
        texts.append(pl.add_text('', position='upper_left', font_size=9, color='black'))
    pl.subplot(0, 0)
    pl.add_text('1/2/3 pick view   Left/Right azimuth   Up/Down elevation   , . roll   + - zoom   [ ] step   r reset   Return = Done', position='lower_left', font_size=8, color='black')

    def pane_of(k):
        return 0 if single else k

    def refresh():
        lines = []
        for k, view in enumerate(VIEWS):
            t = tilts[view[0]]
            lines.append('{}({}) {:<13} elev {:+.1f}   azim {:+.1f}   roll {:+.1f}   zoom {:.2f}'.format('* ' if k == state['active'] else '  ', view[0], view[1], t['elev'], t['azim'], t['roll'], t['zoom']))
        step_line = 'step {:g} deg'.format(state['step'])
        if single:
            texts[0].set_text('upper_left', '\n'.join(lines + [step_line + '   (* = the view shown)']))
        else:
            for k in range(len(VIEWS)):
                texts[k].set_text('upper_left', lines[k] + '\n' + step_line)
        pl.render()

    def show_active():
        k = state['active']
        pl.subplot(0, pane_of(k))
        scene.set_camera(pl, VIEWS[k], tilts[VIEWS[k][0]])
        refresh()

    def zoom(factor):
        view = VIEWS[state['active']]
        tilts[view[0]]['zoom'] = max(0.2, min(20.0, tilts[view[0]]['zoom'] * factor))
        show_active()

    def nudge(key, sign):
        view = VIEWS[state['active']]
        tilts[view[0]][key] += sign * state['step']
        show_active()

    def pick(k):
        state['active'] = k
        show_active()

    def reset():
        view = VIEWS[state['active']]
        tilts[view[0]] = default_tilt(zoom0)
        show_active()

    def step(factor):
        state['step'] = max(0.25, min(45.0, state['step'] * factor))
        refresh()

    def done():
        state['done'] = True
        pl.iren.terminate_app()
    for k in range(len(VIEWS)):
        pl.add_key_event(str(k + 1), lambda k=k: pick(k))
    pl.add_key_event('Left', lambda: nudge('azim', -1))
    pl.add_key_event('Right', lambda: nudge('azim', +1))
    pl.add_key_event('Up', lambda: nudge('elev', +1))
    pl.add_key_event('Down', lambda: nudge('elev', -1))
    pl.add_key_event('comma', lambda: nudge('roll', -1))
    pl.add_key_event('period', lambda: nudge('roll', +1))
    pl.add_key_event('bracketleft', lambda: step(0.5))
    pl.add_key_event('bracketright', lambda: step(2.0))
    for key in ('plus', 'equal', 'KP_Add'):
        pl.add_key_event(key, lambda: zoom(1.1))
    for key in ('minus', 'KP_Subtract'):
        pl.add_key_event(key, lambda: zoom(1 / 1.1))
    pl.add_key_event('r', reset)
    pl.add_key_event('Return', done)
    pl.subplot(0, 0)
    pl.add_checkbox_button_widget(lambda _v: done(), value=False, position=(10.0, 40.0), size=28, color_on='green', color_off='green')
    pl.add_text('Done', position=(45.0, 44.0), font_size=9, color='black')
    refresh()
    pl.show()
    pl.close()
    return state['done']

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--traj_dir', default=_TRAJ)
    ap.add_argument('--nrrd', default=_NRRD)
    ap.add_argument('--out', default=os.path.join(_HERE, 'figure_05_in_vivo_trajectory'))
    ap.add_argument('--bone_hu', type=float, default=900.0, help="iso-surface threshold in HU; 300 is the protocol script's value")
    ap.add_argument('--px', type=int, default=900, help='render size, pixels, square')
    ap.add_argument('--zoom', type=float, default=1.0, help='starting camera zoom for every pane (1 = the whole head); a --gui run stores its own per-pane zoom in the views csv')
    ap.add_argument('--bone_opacity', type=float, default=0.25, help='opacity of the bone surface; the path is behind several layers of it, which multiply, so keep this low')
    ap.add_argument('--tube_mm', type=float, default=0.5, help='radius of the trajectory tubes, mm')
    ap.add_argument('--depth_peeling', action='store_true', help='exact blending of the translucent bone layers in the SAVED renders (off-screen only; the GUI never uses it). Try it if the saved panels look different from the GUI; drop it if they come out magenta')
    ap.add_argument('--single_pane', action='store_true', help='with --gui: one pane showing one view at a time (1/2/3 switch) instead of three side by side; the fallback if three come out magenta')
    ap.add_argument('--gui', action='store_true', help='open the three views, tilt each by key, Done saves everything')
    args = ap.parse_args()
    runs, frames_of = ({}, None)
    for a in ARMS:
        for s in SEEDS:
            scored, frames = read_run(run_dir(args.traj_dir, a, s))
            runs[a, s] = scored
            if frames_of is None:
                frames_of, segments = (frames, list(scored))
            elif frames != frames_of or list(scored) != segments:
                raise SystemExit('arm {} seed {} has different segments or frame counts than arm A seed {}'.format(a, s, SEEDS[0]))
    ate = {(a, s): round(float(np.sqrt((np.concatenate([r['drift_mm'].values for r in runs[a, s].values()]) ** 2).mean())), 5) for a in ARMS for s in SEEDS}
    seed_of = {a: median_seed({s: ate[a, s] for s in SEEDS}) for a in ARMS}
    segment = sorted(segments, key=lambda k: (-frames_of[k], k))[0]
    seg_num = segment.replace('segment_', '')
    chosen = collections.OrderedDict(((a, runs[a, seed_of[a]][segment]) for a in ARMS))
    ref = chosen['A']
    for a, s in chosen.items():
        if len(s) != len(ref) or not np.array_equal(s['frame'].values, ref['frame'].values):
            raise SystemExit('arm {} scores different frames of {} than arm A'.format(a, segment))
        for c in ('gt_x', 'gt_y', 'gt_z'):
            if not np.allclose(s[c].values, ref[c].values):
                raise SystemExit('arm {} has a different tracker path in {} than arm A'.format(a, segment))
    n = len(ref)
    gt = ref[['gt_x', 'gt_y', 'gt_z']].values
    scene = Scene(ct_grid(args.nrrd), args.bone_hu, gt, chosen, args.bone_opacity, args.tube_mm)
    tilt_csv = args.out + '_views.csv'
    tilts = read_tilts(tilt_csv, args.zoom)
    if args.gui:
        if not run_gui(scene, tilts, args.zoom, args.single_pane):
            print('window closed without Done -- nothing saved')
            return
        write_tilts(tilt_csv, tilts)
        import subprocess
        import sys
        argv = [a for a in sys.argv[1:] if a != '--gui']
        print('tilts saved to {} -- rendering in a fresh process'.format(os.path.basename(tilt_csv)))
        sys.stdout.flush()
        raise SystemExit(subprocess.call([sys.executable, os.path.abspath(__file__)] + argv))
    write_tilts(tilt_csv, tilts)
    panel_dir = os.path.join(os.path.dirname(args.out), PANELS)
    os.makedirs(panel_dir, exist_ok=True)
    base = os.path.basename(args.out)
    panels, row = render_panels(scene, tilts, panel_dir, base, args.px, args.depth_peeling)
    row.save(args.out + '.png')
    tex = ['% Fig. 5 -- generated by: python {}. Do not edit by hand.'.format(SCRIPT), '% Every panel is a bare image: no text inside any of them, so the labels below', '% are ordinary LaTeX and psfrag is NOT needed for this figure.', '% Works under pdflatex (the .png panels) or latex/dvips (the .eps panels).', '\\begin{figure*}[t]', '\\centering']
    for i, ((letter, title, _, _), p) in enumerate(zip(VIEWS, panels)):
        tex.append('\\begin{minipage}[t]{0.32\\textwidth}\\centering')
        tex.append('  \\footnotesize (%s) %s\\\\[2pt]' % (letter, title))
        tex.append('  \\includegraphics[width=\\linewidth]{%s}' % p)
        tex.append('\\end{minipage}' + ('\\hfill' if i < len(panels) - 1 else ''))
    tex += ["\\caption{One in-vivo trajectory on the patient's CT, segment %s ($n=%s$ tracker readings), bone surface at %g\\,HU. The electromagnetic tracker (grey, black dot = first reading) with arms A (blue), B (orange) and D (green) overlaid after each arm's own per-segment Sim(3) alignment, as in Table~III, seen from the left temple, the front and the right temple. Each arm is shown at its median seed by in-vivo ATE RMSE (%s). Segment and seeds were fixed by rule before plotting: the longest segment, and the middle of the three seeds.}" % (seg_num, '{:,}'.format(n).replace(',', '{,}'), args.bone_hu, '; '.join(('%s: %s' % (a, seed_of[a]) for a in ARMS))), '\\label{fig:trajectory}', '\\end{figure*}']
    open(args.out + '.tex', 'w').write('\n'.join(tex) + '\n')
    hdr = ['arm', 'arm_desc', 'seed', 'segment', 'n_frames', 'n_scored', 'ate_rmse', 'mean_drift', 'median_drift', 'max_drift', 'first_frame', 'last_frame']
    rows = []
    for a, s in chosen.items():
        d = s['drift_mm'].values
        rows.append([a, ARM_DESC[a], seed_of[a], segment, frames_of[segment], n, '{:.5f}'.format(np.sqrt((d ** 2).mean())), '{:.5f}'.format(d.mean()), '{:.5f}'.format(np.median(d)), '{:.5f}'.format(d.max()), int(s['frame'].iloc[0]), int(s['frame'].iloc[-1])])
    with open(args.out + '.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(hdr)
        w.writerows(rows)
    with open(args.out + '_seeds.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['arm', 'arm_desc'] + ['ate_rmse_all_seed{}'.format(s) for s in SEEDS] + ['median_seed'])
        for a in ARMS:
            w.writerow([a, ARM_DESC[a]] + ['{:.5f}'.format(ate[a, s]) for s in SEEDS] + [seed_of[a]])
        w.writerow([])
        w.writerow(['segment', 'n_frames', 'longest'])
        for k in segments:
            w.writerow([k, frames_of[k], 'yes' if k == segment else 'no'])
    print('Fig. 5 -- one in-vivo trajectory on the CT, after alignment')
    print('\nSEED PER ARM -- median pooled in-vivo ATE RMSE over all segments (5 dp); ties to the lowest seed')
    print('{:<5}'.format('arm') + ''.join(('{:>12}'.format('seed ' + s) for s in SEEDS)) + '{:>14}'.format('median seed'))
    for a in ARMS:
        print('{:<5}'.format(a) + ''.join(('{:>12}'.format('{:.5f}'.format(ate[a, s]) + ('*' if s == seed_of[a] else ' ')) for s in SEEDS)) + '{:>14}'.format(seed_of[a]))
    print('\nSEGMENT -- the longest recording')
    for k in segments:
        print('   {:<12}{:>6} frames{}'.format(k, frames_of[k], '   <- drawn' if k == segment else ''))
    print('\nDRAWN: {} ({} scored rows, frames {}-{}); bone at {:g} HU, {} triangles; tracker extent x {:.1f}, y {:.1f}, z {:.1f} mm'.format(segment, n, rows[0][-2], rows[0][-1], args.bone_hu, scene.bone.n_cells, *gt.max(0) - gt.min(0)))
    fmt = '{:<5}{:<8}{:>12}{:>12}{:>14}{:>12}'
    print(fmt.format('arm', 'seed', 'ATE RMSE', 'mean', 'median', 'max'))
    for r in rows:
        print(fmt.format(r[0], r[2], r[6], r[7], r[8], r[9]))
    print('\nVIEW TILTS (degrees) AND ZOOM')
    for letter, title, _, _ in VIEWS:
        t = tilts[letter]
        print('   ({}) {:<13} elev {:+.1f}   azim {:+.1f}   roll {:+.1f}   zoom {:.2f}'.format(letter, title, t['elev'], t['azim'], t['roll'], t['zoom']))
    print('')
    for p in panels:
        print('-> {}.png / .eps'.format(p))
    for ext in ('.png', '.tex', '_views.csv', '.csv', '_seeds.csv'):
        print('-> {}{}'.format(base, ext))
if __name__ == '__main__':
    main()

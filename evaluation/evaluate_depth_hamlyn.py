from __future__ import absolute_import, division, print_function
import argparse
import csv
import os
import sys
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = _HERE
while not os.path.isfile(os.path.join(_ROOT, 'specular_mask.py')) and os.path.dirname(_ROOT) != _ROOT:
    _ROOT = os.path.dirname(_ROOT)
_REPO = os.path.dirname(_ROOT)
sys.path.insert(0, os.path.join(_REPO, 'src', 'pipeline_core_modules'))
from utils.layers import disp_to_depth
from utils.utils import readlines, compute_errors
from options import MonodepthOptions
from datasets.hamlyn_dataset import HamlynDataset
import models.endodac as endodac
cv2.setNumThreads(0)
METRICS = ['abs_rel', 'sq_rel', 'rmse', 'rmse_log', 'a1', 'a2', 'a3']
SEEDS = ['314', '271', '1618']
ABL = os.environ.get('PC_WEIGHTS', os.path.join(_REPO, 'weights'))
SUFFIX = '_dvlora_wu10000_smooth1e-2_b16_e20_sched10'
ARMS = {'A': ('dav1', 'appearance_flow', 'v1'), 'B': ('dav2', 'appearance_flow', 'v2'), 'D': ('dav2', 'iat', 'v2')}

def weights_folder(arm, seed):
    tag, app, _ = ARMS[arm]
    return os.path.join(ABL, 'seed_study_{}_{}_seed{}{}'.format(tag, app, seed, SUFFIX), 'weights', 'weights_last')

def target_lines(root):
    return [l.split() for l in readlines(os.path.join(root, 'hamlyn', 'zero_shot_target.txt'))]

def verify_index_join(dataset, targets):
    if len(dataset.scans) != len(targets):
        raise SystemExit('dataset has {} scans but zero_shot_target.txt has {} lines'.format(len(dataset.scans), len(targets)))
    bad = [i for i, (scan, (folder, frame, _)) in enumerate(zip(dataset.scans, targets)) if not scan['image01'].endswith(os.path.join(folder, 'image01', '{:010d}.jpg'.format(int(frame))))]
    if bad:
        raise SystemExit('{} frame(s) mismatched, first at index {} -- errors would land in the wrong bin'.format(len(bad), bad[0]))
    return len(targets)

def per_frame_errors(opt, arm, seed, dataset, dataloader):
    MIN_DEPTH, MAX_DEPTH = (0.001, 150)
    folder = weights_folder(arm, seed)
    assert os.path.isdir(folder), 'missing weights: {}'.format(folder)
    depther_dict = torch.load(os.path.join(folder, 'depth_model.pth'))
    depther = endodac.endodac(backbone_size='base', r=opt.lora_rank, lora_type=opt.lora_type, image_shape=(224, 280), pretrained_path=opt.pretrained_path, residual_block_indexes=opt.residual_block_indexes, include_cls_token=opt.include_cls_token, da_version=ARMS[arm][2])
    model_dict = depther.state_dict()
    depther.load_state_dict({k: v for k, v in depther_dict.items() if k in model_dict})
    depther.cuda()
    depther.eval()
    errors, ratios, kept = ([], [], [])
    with torch.no_grad():
        for i, data in tqdm(enumerate(dataloader), total=len(dataset), leave=False, desc='{} seed{}'.format(arm, seed)):
            input_color = data['color', 0, 0].cuda()
            output = depther(input_color)
            output_disp = output['disp', 0]
            pred_disp, _ = disp_to_depth(output_disp, opt.min_depth, opt.max_depth)
            pred_disp = pred_disp.cpu()[:, 0].numpy()
            pred_disp = pred_disp[0]
            gt_depth = data['depth_gt'].squeeze().numpy()
            gt_height, gt_width = gt_depth.shape[:2]
            pred_disp = cv2.resize(pred_disp, (gt_width, gt_height))
            pred_depth = 1 / pred_disp
            mask = np.logical_and(gt_depth > MIN_DEPTH, gt_depth < MAX_DEPTH)
            pred_depth = pred_depth[mask]
            gt_depth = gt_depth[mask]
            pred_depth *= opt.pred_depth_scale_factor
            if not opt.disable_median_scaling:
                ratio = np.median(gt_depth) / np.median(pred_depth)
                if not np.isnan(ratio).all():
                    ratios.append(ratio)
                pred_depth *= ratio
            pred_depth[pred_depth < MIN_DEPTH] = MIN_DEPTH
            pred_depth[pred_depth > MAX_DEPTH] = MAX_DEPTH
            error = compute_errors(gt_depth, pred_depth)
            if not np.isnan(error).all():
                errors.append(error)
                kept.append(i)
    del depther
    torch.cuda.empty_cache()
    ratios = np.array(ratios)
    med = np.median(ratios) if len(ratios) else float('nan')
    return (np.array(errors), np.array(kept), med, float(np.std(ratios / med)) if len(ratios) else float('nan'))

def load_per_frame(path, opt):
    import collections
    if not os.path.isfile(path):
        raise SystemExit('--from_csv needs {}'.format(path))
    acc = collections.defaultdict(list)
    for r in csv.DictReader(open(path)):
        acc[r['arm'], r['seed']].append([float(r[m]) for m in METRICS])
    missing = [(a, s) for a in opt.arms for s in opt.seeds if (a, s) not in acc]
    if missing:
        raise SystemExit('{} is missing {}'.format(path, missing))
    agg = {k: np.array(v) for k, v in acc.items()}
    prov = {k: (len(v), float('nan'), float('nan')) for k, v in agg.items()}
    print('rebuilt from {}: {} checkpoints x {} frames, no inference'.format(os.path.basename(path), len(agg), len(next(iter(agg.values())))))
    return (agg, prov)

def main():
    options = MonodepthOptions()
    options.parser.add_argument('--arms', nargs='*', default=['A', 'B', 'D'], choices=['A', 'B', 'D'])
    options.parser.add_argument('--seeds', nargs='*', default=SEEDS)
    options.parser.add_argument('--out_dir', default=_HERE)
    options.parser.add_argument('--from_csv', action='store_true', help='skip inference and rebuild the report from an existing per_frame_metrics.csv')
    opt = options.parse()
    targets = target_lines(_ROOT)
    dataset = dataloader = None
    n = len(targets)
    if not opt.from_csv:
        dataset = HamlynDataset(opt.data_path, opt.height, opt.width, [0], 4, is_train=False)
        n = verify_index_join(dataset, targets)
        print('Hamlyn: {} frames, index join verified {}/{}'.format(n, n, n))
        dataloader = DataLoader(dataset, 1, shuffle=False, num_workers=opt.num_workers, pin_memory=True, drop_last=False)
    p_csv = os.path.join(opt.out_dir, 'per_frame_metrics.csv')
    rows, agg, prov = ([], {}, {})
    if opt.from_csv:
        agg, prov = load_per_frame(p_csv, opt)
    else:
        for arm in opt.arms:
            for seed in opt.seeds:
                err, kept, med, sd = per_frame_errors(opt, arm, seed, dataset, dataloader)
                agg[arm, seed] = err
                prov[arm, seed] = (len(kept), med, sd)
                for e, i in zip(err, kept):
                    folder, frame, _ = targets[i]
                    rows.append([arm, seed, 'hamlyn', i, folder, frame] + ['{:.5f}'.format(v) for v in e])
                print('  {} seed{:<5} n={:<6} scaling med {:.5f} sd {:.5f}   abs_rel {:.5f}'.format(arm, seed, len(kept), med, sd, err.mean(0)[0]))
        with open(p_csv, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['arm', 'seed', 'dataset', 'frame_id', 'folder', 'frame'] + METRICS)
            w.writerows(rows)
    n_scored = prov[opt.arms[0], opt.seeds[0]][0]
    txt = ['Round 2 depth evaluation -- Hamlyn (zero-shot from the SCARED checkpoints)', 'n = {} frames scored of {} in the dataset; {} dropped by the all-NaN guard (no GT pixel in [1e-3, 150])'.format(n_scored, n, n - n_scored), 'frame_id is the line number of zero_shot_target.txt, 0..{}'.format(n - 1), 'depth in mm; a1/a2/a3 unitless', 'median scaling per frame, as in evaluate_depth.py; sequences >13 cropped to cols 180:590 by HamlynDataset, image and GT alike', 'arms: A = DAv1 + appearance flow, B = DAv2 + appearance flow, D = DAv2 + IAT', 'all other hyperparameters identical across arms (batch 16, smooth 1e-2, wu 10000, dvlora, sched 10, 20 epochs)', '', 'PER SEED (A.2: single-seed numbers, labelled as such)', '{:<4}{:<7}{:>8}'.format('arm', 'seed', 'n') + ''.join(('{:>11}'.format(m) for m in METRICS))]
    for arm in opt.arms:
        for seed in opt.seeds:
            e = agg[arm, seed]
            txt.append('{:<4}{:<7}{:>8}'.format(arm, seed, prov[arm, seed][0]) + ''.join(('{:>11.5f}'.format(v) for v in e.mean(0))))
    txt += ['', 'AGGREGATE (A.2: 3-seed mean +/- std, ddof=1)', '{:<11}'.format('arm') + ''.join(('{:>20}'.format(m) for m in METRICS))]
    means = {}
    for arm in opt.arms:
        per_seed = np.array([agg[arm, s].mean(0) for s in opt.seeds])
        means[arm] = per_seed
        txt.append('{:<11}'.format(arm) + ''.join(('{:>11.5f} +/-{:.5f}'.format(m, s) for m, s in zip(per_seed.mean(0), per_seed.std(0, ddof=1)))))
    if len(opt.seeds) > 1:
        txt += ['', 'PAIRED DIFFERENCES over seeds (A.3)', 'positive = the second arm is better; a1/a2/a3 sign-flipped (higher is better)', '{:<9}'.format('pair') + ''.join(('{:>22}'.format(m) for m in METRICS))]
        for lo, hi in [('A', 'B'), ('B', 'D'), ('A', 'D')]:
            if lo not in means or hi not in means:
                continue
            d = means[lo] - means[hi]
            for j, m in enumerate(METRICS):
                if m in ('a1', 'a2', 'a3'):
                    d[:, j] *= -1
            txt.append('{:<9}'.format('{}->{}'.format(lo, hi)) + ''.join(('{:>12.5f} +/-{:.5f}'.format(a, b) for a, b in zip(d.mean(0), d.std(0, ddof=1)))))
        txt += ['', '   MARGINAL vs PAIRED thresholds (A.3: both must be stated)', '   marginal = 2 * sqrt((s_first^2 + s_second^2) / 2);  paired = 2 * std(delta)', '{:<9}{:<11}{:>13}{:>13}{:>9}{:>13}{:>9}'.format('pair', 'metric', 'observed', '2x marginal', 'verdict', '2x paired', 'verdict')]
        for lo, hi in [('A', 'B'), ('B', 'D'), ('A', 'D')]:
            if lo not in means or hi not in means:
                continue
            d = means[lo] - means[hi]
            a, b = (means[lo].copy(), means[hi].copy())
            for j, m in enumerate(METRICS):
                if m in ('a1', 'a2', 'a3'):
                    d[:, j] *= -1
            mu, sd = (d.mean(0), d.std(0, ddof=1))
            marg = np.sqrt((a.std(0, ddof=1) ** 2 + b.std(0, ddof=1) ** 2) / 2)
            for j, m in enumerate(METRICS):
                txt.append('{:<9}{:<11}{:>13.5f}{:>13.5f}{:>9}{:>13.5f}{:>9}'.format('{}->{}'.format(lo, hi) if j == 0 else '', m, mu[j], 2 * marg[j], 'CLEARS' if mu[j] > 2 * marg[j] else 'no', 2 * sd[j], 'CLEARS' if mu[j] > 2 * sd[j] else 'no'))
            txt.append('')
    body = '\n'.join(txt)
    open(os.path.join(opt.out_dir, 'round2_evaluate_depth.txt'), 'w').write(body + '\n')
    print('\n' + body)
    print('\n-> {}\n-> {}'.format(os.path.basename(p_csv), 'round2_evaluate_depth.txt'))
if __name__ == '__main__':
    main()

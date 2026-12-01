from __future__ import absolute_import, division, print_function
import argparse
import os
import re
import sys
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = _HERE
while not os.path.isdir(os.path.join(_REPO, 'src', 'pipeline_core_modules')) and os.path.dirname(_REPO) != _REPO:
    _REPO = os.path.dirname(_REPO)
sys.path.insert(0, os.path.join(_REPO, 'src', 'pipeline_core_modules'))
import models.encoders as encoders
import models.decoders as decoders
from utils.layers import transformation_from_parameters
FRAMES_ROOT = os.path.join(_HERE, 'frames_from_protocol')
GT_DIR = os.path.join(_HERE, 'trajectories_despiked_nan_dropped')
OUT_ROOT = os.path.join(_HERE, 'predicted_trajectories')
SEG_RE = re.compile('^segment_\\d+$')
GT_COLS = ['tip_x', 'tip_y', 'tip_z']
PRED_COLS = ['pred_x', 'pred_y', 'pred_z']

class CustomVideoDataset(Dataset):

    def __init__(self, image_folder, width, height):
        self.image_folder = image_folder
        self.image_files = sorted((f for f in os.listdir(image_folder) if f.endswith('.png')))
        self.to_tensor = transforms.ToTensor()
        self.resize = transforms.Resize((height, width), interpolation=transforms.InterpolationMode.LANCZOS)

    def __len__(self):
        return max(0, len(self.image_files) - 1)

    def __getitem__(self, idx):
        a = Image.open(os.path.join(self.image_folder, self.image_files[idx])).convert('RGB')
        b = Image.open(os.path.join(self.image_folder, self.image_files[idx + 1])).convert('RGB')
        return {('color', 0, 0): self.to_tensor(self.resize(a)), ('color', 1, 0): self.to_tensor(self.resize(b))}

    def frame_numbers(self):
        return np.array([int(os.path.splitext(f)[0]) for f in self.image_files])

def dump_xyz(transforms_list, chain='post'):
    xyzs, cam_to_world = ([], np.eye(4))
    xyzs.append(cam_to_world[:3, 3].copy())
    for T in transforms_list:
        cam_to_world = np.dot(T, cam_to_world) if chain == 'pre' else np.dot(cam_to_world, T)
        xyzs.append(cam_to_world[:3, 3].copy())
    return np.array(xyzs)

def kabsch(gt, pred, anchor='centroid'):
    o = (gt.mean(0), pred.mean(0)) if anchor == 'centroid' else (gt[0], pred[0])
    g, p = (gt - o[0], pred - o[1])
    U, S, Vt = np.linalg.svd(np.dot(p.T, g))
    R = np.dot(Vt.T, U.T)
    if np.linalg.det(R) < 0:
        Vt[2, :] *= -1
        R = np.dot(Vt.T, U.T)
    pr = np.dot(p, R.T)
    scale = np.linalg.norm(g) / np.linalg.norm(pr)
    return (g, pr * scale, scale)

def load_pose_net(opt):
    enc = encoders.ResnetEncoder(opt.num_layers, False, 2)
    enc.load_state_dict(torch.load(os.path.join(opt.load_weights_folder, 'pose_encoder.pth')))
    dec = decoders.PoseDecoder(enc.num_ch_enc, 1, 2)
    dec.load_state_dict(torch.load(os.path.join(opt.load_weights_folder, 'pose.pth')))
    return (enc.cuda().eval(), dec.cuda().eval())

def predict_segment(enc, dec, folder, opt):
    dataset = CustomVideoDataset(folder, opt.width, opt.height)
    frames = dataset.frame_numbers()
    if len(frames) == 0:
        raise SystemExit('no PNGs in {}'.format(folder))
    if len(frames) > 1 and (not (np.diff(frames) == 1).all()):
        raise SystemExit('{}: frame numbers are not consecutive -- a pair would span a cut'.format(folder))
    loader = DataLoader(dataset, 1, shuffle=False, num_workers=opt.num_workers, pin_memory=True, drop_last=False)
    rel = []
    with torch.no_grad():
        for inputs in tqdm(loader, leave=False, desc=os.path.basename(folder)):
            for k, v in inputs.items():
                inputs[k] = v.cuda()
            pair = torch.cat([inputs['color', 1, 0], inputs['color', 0, 0]], 1)
            axisangle, translation, _ = dec([enc(pair)])
            rel.append(transformation_from_parameters(axisangle[:, 0], translation[:, 0]).cpu().numpy())
    xyz = dump_xyz(np.concatenate(rel) if rel else np.zeros((0, 4, 4)), opt.chain)
    assert len(xyz) == len(frames)
    return (frames, xyz)

def score_segment(pred, gt, anchor):
    g = gt[['frame'] + GT_COLS].rename(columns=dict(zip(GT_COLS, ['gt_x', 'gt_y', 'gt_z'])))
    t = pred.merge(g, on='frame', how='left')
    t['scored'] = t['gt_x'].notna().astype(int)
    for c in ['aligned_x', 'aligned_y', 'aligned_z', 'drift_mm']:
        t[c] = np.nan
    s = t['scored'].values == 1
    if s.sum() < 3:
        return (t, None)
    gt_xyz = t.loc[s, ['gt_x', 'gt_y', 'gt_z']].values
    gc, pa, scale = kabsch(gt_xyz, t.loc[s, PRED_COLS].values, anchor)
    aligned = pa + gt_xyz.mean(0)
    t.loc[s, ['aligned_x', 'aligned_y', 'aligned_z']] = aligned
    t.loc[s, 'drift_mm'] = np.linalg.norm(gc - pa, axis=1)
    return (t, scale)

def metrics(drift):
    return (float(np.sqrt((drift ** 2).mean())), float(drift.mean()), float(np.median(drift)), float(drift.max()))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--load_weights_folder', required=True)
    ap.add_argument('--frames_root', default=FRAMES_ROOT, help='one segment_NN/ folder of PNGs per segment')
    ap.add_argument('--gt_dir', default=GT_DIR, help='cleaned ground truth: one segment_NN.csv per segment')
    ap.add_argument('--out_root', default=OUT_ROOT)
    ap.add_argument('--num_layers', type=int, default=18)
    ap.add_argument('--height', type=int, default=256)
    ap.add_argument('--width', type=int, default=320)
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--chain', default='pre', choices=['pre', 'post'])
    ap.add_argument('--anchor', default='centroid', choices=['first', 'centroid'])
    opt = ap.parse_args()
    run_name = os.path.basename(os.path.dirname(os.path.dirname(os.path.normpath(opt.load_weights_folder))))
    out_dir = os.path.join(opt.out_root, run_name)
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    segs = sorted((d for d in os.listdir(opt.frames_root) if SEG_RE.match(d) and os.path.isdir(os.path.join(opt.frames_root, d))))
    if not segs:
        raise SystemExit('no segment_NN folders under {}'.format(opt.frames_root))
    enc, dec = load_pose_net(opt)
    lines = [run_name, '=' * 78, '  weights     : {}'.format(os.path.normpath(opt.load_weights_folder)), '  frames      : {}'.format(os.path.relpath(opt.frames_root, _HERE)), '  gt          : {}'.format(os.path.relpath(opt.gt_dir, _HERE)), '  pairing     : by frame number; frames with no ground-truth row are predicted but not scored', '  chain       : {}      alignment: Kabsch + one global scale, anchor {}'.format(opt.chain, opt.anchor), '  units       : mm', '', 'PER SEGMENT', '  {:<12}{:>7}{:>8}{:>11}{:>11}{:>13}{:>11}{:>10}'.format('segment', 'frames', 'scored', 'ATE RMSE', 'mean', 'median', 'max', 'scale'), '  ' + '-' * 83]
    all_drift = []
    for seg in segs:
        frames, xyz = predict_segment(enc, dec, os.path.join(opt.frames_root, seg), opt)
        pred = pd.DataFrame({'frame': frames, 'pred_x': xyz[:, 0], 'pred_y': xyz[:, 1], 'pred_z': xyz[:, 2]})
        gt_path = os.path.join(opt.gt_dir, seg + '.csv')
        if not os.path.isfile(gt_path):
            raise SystemExit('no {}.csv in {}'.format(seg, os.path.relpath(opt.gt_dir, _HERE)))
        gt = pd.read_csv(gt_path)
        for c in ['frame'] + GT_COLS:
            if c not in gt.columns:
                raise SystemExit("{} has no '{}' column".format(gt_path, c))
        missing = sorted(set(gt['frame'].astype(int)) - set(frames.tolist()))
        if missing:
            raise SystemExit('{}: {} ground-truth row(s) name a frame with no PNG, e.g. {}'.format(seg, len(missing), missing[:5]))
        table, scale = score_segment(pred, gt, opt.anchor)
        table.to_csv(os.path.join(out_dir, seg + '.csv'), index=False, float_format='%.6f')
        n = int(table['scored'].sum())
        if scale is None:
            lines.append('  {:<12}{:>7}{:>8}   fewer than 3 scored rows -- not aligned'.format(seg, len(frames), n))
            continue
        drift = table.loc[table['scored'] == 1, 'drift_mm'].values
        all_drift.append(drift)
        lines.append('  {:<12}{:>7}{:>8}{:>11.4f}{:>11.4f}{:>13.4f}{:>11.4f}{:>10.2f}'.format(seg, len(frames), n, *metrics(drift), scale))
    lines += ['', 'ALL SEGMENTS']
    if all_drift:
        d = np.concatenate(all_drift)
        lines += ['  {:<12}{:>7}{:>8}{:>11}{:>11}{:>13}{:>11}'.format('', '', 'scored', 'ATE RMSE', 'mean', 'median', 'max'), '  ' + '-' * 73, '  {:<12}{:>7}{:>8}{:>11.4f}{:>11.4f}{:>13.4f}{:>11.4f}'.format('pooled', '', len(d), *metrics(d)), '', '  Each segment is aligned to the tracker on its own, because each chain', '  starts at the identity with its own orientation and scale; the pooled', '  numbers are over the concatenated per-row residuals of all segments.']
    else:
        lines.append('  nothing scored')
    txt = '\n'.join(lines)
    print(txt)
    with open(os.path.join(out_dir, 'results.txt'), 'w') as fh:
        fh.write(txt + '\n')
    print('\n-> {}/'.format(os.path.relpath(out_dir, _HERE)))
    print('   -> segment_NN.csv x {}'.format(len(segs)))
    print('   -> results.txt')
if __name__ == '__main__':
    main()

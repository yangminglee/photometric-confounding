from __future__ import absolute_import, division, print_function
import argparse
import glob
import os
_HERE = os.path.dirname(os.path.abspath(__file__))

def enumerate_scans(data_path):
    rectified_files = [os.path.join(data_path, f) for f in os.listdir(data_path)]
    rectified_files.sort()
    scans = []
    for rectified_file in rectified_files:
        seq_image01_paths = sorted(glob.glob(os.path.join(rectified_file, 'image01', '*.jpg')))
        for seq_image01_path in seq_image01_paths:
            filename = os.path.basename(seq_image01_path)
            seq_image02_path = os.path.join(rectified_file, 'image02', filename)
            seq_depth01_path = os.path.join(rectified_file, 'depth01', filename[:-4] + '.png')
            seq_depth02_path = os.path.join(rectified_file, 'depth02', filename[:-4] + '.png')
            if os.path.exists(seq_image01_path) and os.path.exists(seq_image02_path) and os.path.exists(seq_depth01_path) and os.path.exists(seq_depth02_path):
                scans.append({'folder': os.path.basename(rectified_file), 'sequence': int(rectified_file[-2:]), 'index': int(filename[:-4])})
    return scans

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_path', required=True)
    ap.add_argument('--out_dir', default=_HERE)
    args = ap.parse_args()
    scans = enumerate_scans(args.data_path)
    have = set(((s['sequence'], s['index']) for s in scans))
    print('{} scans over {} sequences'.format(len(scans), len(set((s['sequence'] for s in scans)))))
    target = ['{} {} l'.format(s['folder'], s['index']) for s in scans]
    src_prev = ['{} {} l'.format(s['folder'], s['index'] - 1) for s in scans if (s['sequence'], s['index'] - 1) in have]
    src_next = ['{} {} l'.format(s['folder'], s['index'] + 1) for s in scans if (s['sequence'], s['index'] + 1) in have]
    for name, rows in [('zero_shot_target.txt', target), ('zero_shot_source(-1).txt', src_prev), ('zero_shot_source(+1).txt', src_next)]:
        p = os.path.join(args.out_dir, name)
        with open(p, 'w') as fh:
            fh.write(''.join((r + '\n' for r in rows)))
        print('  {:<26} {} lines'.format(name, len(rows)))
    n_seq = len(set((s['sequence'] for s in scans)))
    print('\ntargets: {} (all scans)'.format(len(target)))
    print('sources: {} short by {} each -- one boundary frame per sequence, {} sequences'.format('both', n_seq, n_seq))
if __name__ == '__main__':
    main()

from __future__ import annotations
import hashlib
import json
import os
import cv2
import numpy as np
_SIDE_MAP = {'l': 'left', 'r': 'right'}

def anchor_key(folder, frame_index, side):
    return '{} {} {}'.format(folder, int(frame_index), side)

def _image_path(data_path, folder, frame_index, side, img_ext='.png'):
    f_str = '{:010d}{}'.format(frame_index, img_ext)
    return os.path.join(data_path, 'train', folder, 'data', _SIDE_MAP[side], f_str)

def _load_gray(path, size):
    if not os.path.exists(path):
        return None
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if im is None:
        return None
    return cv2.resize(im, size)

def _matched_points(orb, bf, feats_a, img_b, min_matches):
    kp_a, des_a = feats_a
    if des_a is None or len(kp_a) < min_matches:
        return (None, None)
    kp_b, des_b = orb.detectAndCompute(img_b, None)
    if des_b is None or len(kp_b) < min_matches:
        return (None, None)
    matches = bf.match(des_a, des_b)
    if len(matches) < min_matches:
        return (None, None)
    pts_a = np.float32([kp_a[m.queryIdx].pt for m in matches])
    pts_b = np.float32([kp_b[m.trainIdx].pt for m in matches])
    return (pts_a, pts_b)

def _motion_value(orb, bf, feats_a, img_b, proxy, min_matches):
    if img_b is None:
        return np.nan
    pts_a, pts_b = _matched_points(orb, bf, feats_a, img_b, min_matches)
    if pts_a is None:
        return np.nan
    if proxy == 'displacement':
        return float(np.median(np.linalg.norm(pts_a - pts_b, axis=1)))
    if proxy == 'axial':
        M, _ = cv2.estimateAffinePartial2D(pts_a, pts_b, method=cv2.RANSAC)
        if M is None:
            return np.nan
        scale = float(np.sqrt(M[0, 0] ** 2 + M[0, 1] ** 2))
        return abs(scale - 1.0)
    raise ValueError("Unknown proxy {!r} (use 'displacement' or 'axial').".format(proxy))

def compute_baseline_map(data_path, filenames, proxy='displacement', threshold=3.0, min_k=1, max_k=8, size=(320, 256), n_features=800, min_matches=12, img_ext='.png', max_samples=None, verbose=True):
    if proxy not in ('displacement', 'axial'):
        raise ValueError("proxy must be 'displacement' or 'axial', got {!r}".format(proxy))
    if max_samples is not None:
        filenames = filenames[:max_samples]
    orb = cv2.ORB_create(n_features)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    result = {}
    n_dropped_boundary = 0
    n_fallback_maxk = 0
    for idx, line in enumerate(filenames):
        parts = line.split()
        if len(parts) != 3:
            continue
        folder, frame, side = (parts[0], int(parts[1]), parts[2])
        valid_ks = [k for k in range(min_k, max_k + 1) if os.path.exists(_image_path(data_path, folder, frame - k, side, img_ext)) and os.path.exists(_image_path(data_path, folder, frame + k, side, img_ext))]
        if not valid_ks:
            n_dropped_boundary += 1
            continue
        anchor = _load_gray(_image_path(data_path, folder, frame, side, img_ext), size)
        if anchor is None:
            n_dropped_boundary += 1
            continue
        feats_a = orb.detectAndCompute(anchor, None)
        k_minus = k_plus = None
        for k in valid_ks:
            if k_minus is None:
                m_minus = _motion_value(orb, bf, feats_a, _load_gray(_image_path(data_path, folder, frame - k, side, img_ext), size), proxy, min_matches)
                if not np.isnan(m_minus) and m_minus >= threshold:
                    k_minus = k
            if k_plus is None:
                m_plus = _motion_value(orb, bf, feats_a, _load_gray(_image_path(data_path, folder, frame + k, side, img_ext), size), proxy, min_matches)
                if not np.isnan(m_plus) and m_plus >= threshold:
                    k_plus = k
            if k_minus is not None and k_plus is not None:
                break
        widest = max(valid_ks)
        if k_minus is None or k_plus is None:
            n_fallback_maxk += 1
        km = k_minus if k_minus is not None else widest
        kp = k_plus if k_plus is not None else widest
        kstar = max(km, kp)
        if kstar not in valid_ks:
            kstar = widest
        result[anchor_key(folder, frame, side)] = kstar
        if verbose and (idx + 1) % 500 == 0:
            print('[adaptive_baseline] scanned {}/{} anchors...'.format(idx + 1, len(filenames)))
    if verbose:
        print('[adaptive_baseline] proxy={} threshold={} window=[{},{}]  ->  {} anchors mapped, {} dropped at boundary, {} fell back to max_k'.format(proxy, threshold, min_k, max_k, len(result), n_dropped_boundary, n_fallback_maxk))
    return result

def _pose_path(data_path, folder, frame_index):
    return os.path.join(data_path, 'train', folder, 'data', 'frame_data', 'frame_data{:06d}.json'.format(frame_index - 1))

def _pose_center(data_path, folder, frame_index, cache):
    key = (folder, frame_index)
    if key in cache:
        return cache[key]
    path = _pose_path(data_path, folder, frame_index)
    center = None
    if os.path.exists(path):
        try:
            with open(path) as fh:
                P = np.array(json.load(fh)['camera-pose'], dtype=np.float64)
            center = P[:3, 3].copy()
        except Exception:
            center = None
    cache[key] = center
    return center

def compute_baseline_map_pose(data_path, filenames, threshold=3.0, min_k=1, max_k=8, img_ext='.png', max_samples=None, verbose=True):
    if max_samples is not None:
        filenames = filenames[:max_samples]
    pose_cache = {}
    result = {}
    n_dropped = 0
    n_fallback = 0
    per_k_disp = {k: [] for k in range(min_k, max_k + 1)}
    chosen = []
    for idx, line in enumerate(filenames):
        parts = line.split()
        if len(parts) != 3:
            continue
        folder, frame, side = (parts[0], int(parts[1]), parts[2])
        c0 = _pose_center(data_path, folder, frame, pose_cache)
        if c0 is None:
            n_dropped += 1
            continue

        def pick(sign):
            valid = []
            for k in range(min_k, max_k + 1):
                nf = frame + sign * k
                if not os.path.exists(_image_path(data_path, folder, nf, side, img_ext)):
                    continue
                ck = _pose_center(data_path, folder, nf, pose_cache)
                if ck is None:
                    continue
                d = float(np.linalg.norm(c0 - ck))
                valid.append((k, d))
                per_k_disp[k].append(d)
            if not valid:
                return (None, False)
            for k, d in valid:
                if d >= threshold:
                    return (k, True)
            return (valid[-1][0], False)
        km, ok_m = pick(-1)
        kp, ok_p = pick(+1)
        if km is None or kp is None:
            n_dropped += 1
            continue
        if not (ok_m and ok_p):
            n_fallback += 1
        result[anchor_key(folder, frame, side)] = [km, kp]
        chosen.append((km, kp))
        if verbose and (idx + 1) % 2000 == 0:
            print('[adaptive_baseline/pose] scanned {}/{} anchors...'.format(idx + 1, len(filenames)))
    if verbose:
        print('[adaptive_baseline/pose] threshold={}mm window=[{},{}]  ->  {} anchors mapped, {} dropped(boundary), {} fell back to furthest frame'.format(threshold, min_k, max_k, len(result), n_dropped, n_fallback))
        print('[adaptive_baseline/pose] median camera-centre displacement (mm) by gap k (use this to pick a reachable threshold):')
        for k in range(min_k, max_k + 1):
            ds = per_k_disp[k]
            if ds:
                a = np.asarray(ds)
                print('      k={:2d}: median={:5.2f}  p25={:5.2f}  p75={:5.2f}  (n={})'.format(k, float(np.median(a)), float(np.percentile(a, 25)), float(np.percentile(a, 75)), len(ds)))
        if chosen:
            ch = np.asarray(chosen)
            print('[adaptive_baseline/pose] chosen  k- median={:.0f} max={:.0f} | k+ median={:.0f} max={:.0f}'.format(float(np.median(ch[:, 0])), float(ch[:, 0].max()), float(np.median(ch[:, 1])), float(ch[:, 1].max())))
    return result

def _cache_path(cache_dir, split_path, proxy, threshold, min_k, max_k, size, max_samples):
    key = '{}|{}|{}|{}|{}|{}x{}|n{}'.format(os.path.abspath(split_path), proxy, threshold, min_k, max_k, size[0], size[1], max_samples)
    digest = hashlib.md5(key.encode()).hexdigest()[:10]
    base = os.path.splitext(os.path.basename(split_path))[0]
    return os.path.join(cache_dir, 'baseline_{}_{}_{}.json'.format(base, proxy, digest))

def load_or_compute_baseline_map(data_path, split_path, cache_dir, proxy='displacement', threshold=3.0, min_k=1, max_k=8, size=(320, 256), max_samples=None, force=False, **kwargs):
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = _cache_path(cache_dir, split_path, proxy, threshold, min_k, max_k, size, max_samples)
    if os.path.exists(cache_file) and (not force):
        with open(cache_file) as f:
            print('[adaptive_baseline] loaded cached baselines: {}'.format(cache_file))
            return json.load(f)
    with open(split_path) as f:
        filenames = [ln.strip() for ln in f if ln.strip()]
    print('[adaptive_baseline] computing baselines (one-time, may be slow) for {}...'.format(split_path))
    if proxy == 'gt_pose':
        mapping = compute_baseline_map_pose(data_path, filenames, threshold=threshold, min_k=min_k, max_k=max_k, img_ext=kwargs.get('img_ext', '.png'), max_samples=max_samples)
    else:
        mapping = compute_baseline_map(data_path, filenames, proxy=proxy, threshold=threshold, min_k=min_k, max_k=max_k, size=size, max_samples=max_samples, **kwargs)
    with open(cache_file, 'w') as f:
        json.dump(mapping, f)
    print('[adaptive_baseline] cached -> {}'.format(cache_file))
    return mapping

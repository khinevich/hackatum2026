"""Constrain visual odometry with independently matched stereo keyframes."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation, Slerp

from estimate import intrinsics, optical_flow, write_trajectory
from evaluate import read_trajectory


def features(left, right, sift, kl, kr, baseline):
    points, descriptor = sift.detectAndCompute(left, None)
    if not points:
        return np.empty((0, 2)), np.empty((0, 3)), np.empty((0, 128), np.float32)
    xy = np.float32([k.pt for k in points])
    other, good = optical_flow(left, right, xy)
    x = (xy[:, 0] - kl[0, 2]) / kl[0, 0]
    y = (xy[:, 1] - kl[1, 2]) / kl[1, 1]
    dy = y - (other[:, 1] - kr[1, 2]) / kr[1, 1]
    disp = x - (other[:, 0] - kr[0, 2]) / kr[0, 0]
    good &= (np.abs(dy) * kl[1, 1] < .8) & (disp * kl[0, 0] > 2.5)
    depth = baseline / disp[good]
    points3 = np.column_stack([x[good] * depth, y[good] * depth, depth])
    return xy[good], points3, descriptor[good]


def keyframes(directory, indices, n, kl, kr, baseline, feature_function=features):
    cameras = [cv2.VideoCapture(str(directory / f'{side}.mp4')) for side in ('left', 'right')]
    sift = cv2.SIFT_create(nfeatures=1000, contrastThreshold=.018)
    wanted, keys = set(indices), []
    try:
        for i in range(n):
            if not all(cap.grab() for cap in cameras):
                raise ValueError(f'missing stereo image {i}')
            if i in wanted:
                images = []
                for cap in cameras:
                    ok, image = cap.retrieve()
                    if not ok:
                        raise ValueError(f'failed to decode image {i}')
                    images.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
                keys.append(feature_function(*images, sift, kl, kr, baseline))
        if any(cap.grab() for cap in cameras):
            raise ValueError('Unexpected extra video frame')
    finally:
        for cap in cameras:
            cap.release()
    return keys


def directional_pnp(xyz, pixels, k):
    ok, rv, tv, inliers = cv2.solvePnPRansac(
        xyz, pixels, k, None, iterationsCount=120, reprojectionError=1.6,
        confidence=.999, flags=cv2.SOLVEPNP_AP3P)
    if not ok or inliers is None or len(inliers) < max(12, .45 * len(pixels)):
        return None
    idx = inliers.ravel()
    if min(np.ptp(pixels[idx], axis=0)) < 50:
        return None
    rv, tv = cv2.solvePnPRefineLM(xyz[idx], pixels[idx], k, None, rv, tv)
    return Rotation.from_rotvec(rv.ravel()), tv.ravel()


def match_edge(first, second, k, matcher):
    a, a3, desc_a = first
    b, b3, desc_b = second
    if min(len(a), len(b)) < 15:
        return None
    pairs = matcher.knnMatch(desc_a, desc_b, k=2)
    matches = sorted((m for m, n in pairs if m.distance < .77 * n.distance),
                     key=lambda m: m.distance)
    keep, seen = [], set()
    for m in matches:
        if m.trainIdx not in seen:
            keep.append((m.queryIdx, m.trainIdx))
            seen.add(m.trainIdx)
    if len(keep) < 15:
        return None
    ai, bi = np.array(keep).T
    fwd = directional_pnp(a3[ai], b[bi], k)
    rev = directional_pnp(b3[bi], a[ai], k)
    if fwd is None or rev is None:
        return None
    r1, t1 = fwd
    rb, tb = rev
    r2 = rb.inv()
    t2 = -r2.apply(tb)
    diff = (r1.inv() * r2).as_rotvec()
    if np.linalg.norm(t1 - t2) > .035 or np.linalg.norm(diff) > np.deg2rad(2):
        return None
    return r1 * Rotation.from_rotvec(.5 * diff), .5 * (t1 + t2)


def refine(directory, initial, *, feature_function=features):
    stamps = (directory / 'timestamps.csv').read_text(encoding='utf-8-sig').splitlines()[1:]
    if not np.array_equal(np.asarray(stamps, float), initial[:, 0]):
        raise ValueError('Initial trajectory must match image timestamps')
    cal = json.loads((directory / 'calibration.json').read_text())
    kl, kr = intrinsics(cal['left']), intrinsics(cal['right'])
    ix = np.unique(np.r_[np.arange(0, len(stamps), 15), len(stamps) - 1])
    keys = keyframes(directory, ix, len(stamps), kl, kr, cal['baseline_m'], feature_function)
    p = initial[ix, 1:4]
    rot = Rotation.from_quat(initial[ix, 4:])
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    edges = []
    for j in range(1, len(ix)):
        candidates = {j - d for d in (1, 3, 7, 14) if j >= d}
        distant = np.arange(max(0, j - 7))
        if len(distant):
            near = np.linalg.norm(p[distant] - p[j], axis=1)
            candidates.update(distant[np.argsort(near)[:2]])
        # One short visual-odometry edge maintains connectivity in bland views.
        i = j - 1
        edges.append((i, j, rot[j].inv() * rot[i], rot[j].inv().apply(p[i]-p[j]), .55))
        for i in sorted(candidates):
            edge = match_edge(keys[i], keys[j], kl, matcher)
            if edge is not None:
                edges.append((i, j, *edge, 1.))
    src, dst = np.array([(i, j) for i, j, *_ in edges]).T
    measured_r = Rotation.concatenate([e[2] for e in edges])
    measured_t = np.array([e[3] for e in edges])
    weights = np.array([e[4] for e in edges])[:, None]
    sparse = lil_matrix((6 * len(edges), 6 * (len(ix) - 1)), dtype=np.uint8)
    for e, (i, j) in enumerate(zip(src, dst)):
        for node in (i, j):
            if node:
                sparse[6*e:6*e+6, 6*(node-1):6*node] = 1

    def unpack(z):
        offsets = np.vstack([np.zeros(6), z.reshape(-1, 6)])
        return p + offsets[:, :3], Rotation.from_rotvec(offsets[:, 3:]) * rot

    def residual(z):
        pos, ori = unpack(z)
        inv = ori[dst].inv()
        t = (inv.apply(pos[src] - pos[dst]) - measured_t) / .005
        r = (measured_r.inv() * inv * ori[src]).as_rotvec() / np.deg2rad(.4)
        return (np.column_stack([t, r]) * weights).ravel()

    result = least_squares(residual, np.zeros(6 * (len(ix)-1)), jac_sparsity=sparse.tocsr(),
                           loss='soft_l1', max_nfev=30, ftol=1e-5)
    pk, rk = unpack(result.x)
    time = initial[:, 0]
    delta_r = Slerp(time[ix], rk * rot.inv())(time)
    # Interpolate a change of world frame, keeping all between-keyframe motion.
    delta_t = pk - (rk * rot.inv()).apply(p)
    dpos = np.column_stack([np.interp(time, time[ix], axis) for axis in delta_t.T])
    pos = delta_r.apply(initial[:, 1:4]) + dpos
    ori = delta_r * Rotation.from_quat(initial[:, 4:])
    return stamps, np.column_stack([pos, ori.as_quat()]), len(edges) - len(ix) + 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('sequence', 'initial', 'output'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--stereo', choices=['lk','row'], default='lk',
                        help='Stereo correspondence used to triangulate SIFT landmarks')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    cv2.setRNGSeed(0)
    feature_function = features
    if args.stereo == 'row':
        from stereo_retrack import row_features
        feature_function = row_features
    stamps, pose, links = refine(args.sequence, read_trajectory(args.initial),
                                 feature_function=feature_function)
    write_trajectory(args.output, stamps, pose)
    print(f'{args.sequence.name}: {links} independent stereo edges')

"""Research only: localize public sequences against a reference-built seq09 map."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation, Slerp

from estimate import intrinsics, write_trajectory
from evaluate import evaluate, read_trajectory
from pose_graph import keyframes


def get_reference(archive, name):
    with archive.open(f'dataset_extracted/{name}/trajectory.txt') as f:
        return read_trajectory(f)


def setup(directory):
    times = (directory / 'timestamps.csv').read_text(encoding='utf-8-sig').splitlines()[1:]
    calib = json.loads((directory / 'calibration.json').read_text(encoding='utf-8-sig'))
    return times, calib, intrinsics(calib['left']), intrinsics(calib['right'])


def build_reference(directory, gt):
    times, calib, kl, kr = setup(directory)
    if not np.array_equal(np.asarray(times, float), gt[:, 0]):
        raise ValueError('Reference and source timestamps differ')
    keys = np.unique(np.r_[np.arange(0, len(times), 30), len(times)-1])
    views = keyframes(directory, keys, len(times), kl, kr, calib['baseline_m'])
    result = []
    for i, (_, xyz, desc) in zip(keys, views):
        if len(desc) < 12:
            continue
        world = Rotation.from_quat(gt[i, 4:]).apply(xyz) + gt[i, 1:4]
        result.append((world, desc))
    return result


def get_pose(views, pixels, descriptors, k, matcher):
    if descriptors is None or len(descriptors) < 12:
        return None
    obs, candidates = [], []
    for world, desc in views:
        pairs = matcher.knnMatch(descriptors, desc, k=2)
        valid = sorted((m for m, n in pairs if m.distance < .76 * n.distance),
                       key=lambda m: m.distance)
        accepted, seen = [], set()
        for m in valid:
            if m.trainIdx not in seen:
                accepted.append((m.queryIdx, m.trainIdx))
                seen.add(m.trainIdx)
        if not accepted:
            continue
        query, donor = np.array(accepted).T
        obs.append((query, world[donor]))
        if len(query) < 12:
            continue
        ok, rv, tv, ins = cv2.solvePnPRansac(
            world[donor], pixels[query], k, None, iterationsCount=150,
            reprojectionError=2.5, confidence=.999, flags=cv2.SOLVEPNP_AP3P)
        if ok and ins is not None and len(ins) >= 8:
            candidates.append((rv, tv))
    if not candidates:
        return None
    which = np.concatenate([r[0] for r in obs])
    xyz = np.vstack([r[1] for r in obs])
    best = None
    for rv, tv in candidates:
        cam = xyz @ cv2.Rodrigues(rv)[0].T + tv.ravel()
        project = cam[:, :2] / np.maximum(cam[:, 2:], .001)
        uv = project * [k[0, 0], k[1, 1]] + [k[0, 2], k[1, 2]]
        residual = np.linalg.norm(uv - pixels[which], axis=1)
        good = (cam[:, 2] > 0) & (residual < 3)
        ids = np.unique(which[good])
        if len(ids) < 12 or min(np.ptp(pixels[ids], axis=0)) < 50:
            continue
        score = len(ids), -float(np.median(residual[good]))
        if best is None or score > best[0]:
            best = score, rv, tv, good, ids
    if best is None:
        return None
    _, rv, tv, good, ids = best
    # Each target keypoint votes once, regardless of its number of donor observations.
    worlds = np.array([np.median(xyz[good & (which == q)], axis=0) for q in ids])
    rv, tv = cv2.solvePnPRefineLM(worlds, pixels[ids], k, None, rv, tv)
    rot = Rotation.from_rotvec(rv.ravel()).inv()
    return np.r_[-rot.apply(tv.ravel()), rot.as_quat()], len(ids)


def localize(directory, source):
    times, _, kl, _ = setup(directory)
    keys = np.unique(np.r_[np.arange(0,len(times),15), len(times)-1])
    wanted = set(keys)
    cap = cv2.VideoCapture(str(directory / 'left.mp4'))
    sift = cv2.SIFT_create(nfeatures=1000, contrastThreshold=.018)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    indices, poses, support = [], [], []
    try:
        for i in range(len(times)):
            if not cap.grab():
                raise ValueError(f'missing frame {i}')
            if i not in wanted:
                continue
            ok, image = cap.retrieve()
            if not ok:
                raise ValueError(f'cannot decode frame {i}')
            points, desc = sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None)
            result = get_pose(source, np.float32([p.pt for p in points]), desc, kl, matcher)
            if result is not None:
                pose, n = result
                indices.append(i)
                poses.append(pose)
                support.append(n)
    finally:
        cap.release()
    return times, keys, np.asarray(indices, int), np.asarray(poses, float).reshape(-1, 7), support


def anchor_graph(local, indices, poses):
    """Keep local increments, fit robust absolute map poses at observed keyframes."""
    knot_indices = np.unique(np.r_[0, indices, len(local)-1])
    t = local[:,0] / 1000
    r = Rotation.from_quat(local[:,4:])
    p = local[:,1:4]
    mr = Rotation.from_quat(poses[:,3:])
    mp = poses[:,:3]
    align = (mr * r[indices].inv()).mean()
    p0 = align.apply(p)
    p0 += np.median(mp - p0[indices], axis=0)
    r0 = align * r
    pk = p0[knot_indices]
    rk = r0[knot_indices]
    adjacent_t = rk[:-1].inv().apply(np.diff(pk, axis=0))
    adjacent_r = rk[:-1].inv() * rk[1:]
    at = np.searchsorted(knot_indices, indices)
    n = len(knot_indices)
    shape = lil_matrix((6*(n-1+len(indices)), 6*n), dtype=np.uint8)
    for i in range(n-1):
        shape[6*i:6*i+6,6*i:6*i+12] = 1
    for i, node in enumerate(at,n-1):
        shape[6*i:6*i+6,6*node:6*node+6] = 1
    # Gaussian increment uncertainty grows with the interval between anchors.
    duration = np.sqrt(np.diff(t[knot_indices]) / .5)[:,None]

    def unpack(x):
        xyz, rotvec = np.split(x.reshape(-1,6), 2, axis=1)
        return pk+xyz, Rotation.from_rotvec(rotvec)*rk

    def residual(x):
        centers, rotations = unpack(x)
        ri = rotations[:-1].inv()
        dt = (ri.apply(np.diff(centers,axis=0))-adjacent_t)/(.004*duration)
        dr = (adjacent_r.inv()*ri*rotations[1:]).as_rotvec()/(np.deg2rad(.25)*duration)
        pos_anchor = (centers[at]-mp)/.018
        angle_anchor = (mr.inv()*rotations[at]).as_rotvec()/np.deg2rad(1)
        return np.vstack([np.c_[dt, dr], np.c_[pos_anchor,angle_anchor]]).ravel()

    sol = least_squares(residual, np.zeros(n*6), jac_sparsity=shape.tocsr(),
                        loss='soft_l1', max_nfev=40)
    pn, rn = unpack(sol.x)
    correction = rn*rk.inv()
    offset = pn - correction.apply(pk)
    interp_r = Slerp(t[knot_indices], correction)(t)
    interp_p = np.column_stack([np.interp(t,t[knot_indices],a) for a in offset.T])
    return np.c_[interp_r.apply(p0) + interp_p, (interp_r * r0).as_quat()]


def metrics(estimated, reference):
    p, a = evaluate(estimated, reference)
    return {'position_rmse_mm': float(1000*np.sqrt(np.mean(p*p))),
            'orientation_rmse_deg': float(np.sqrt(np.mean(a*a)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--donor-poses', choices=('reference','graph'), default='reference',
                        help='Use estimated seq09 poses for the label-free donor control')
    args = parser.parse_args()
    root = args.root
    data = root/'.work/dataset_extracted'
    out = root/'experiments/scene_reference'
    if args.donor_poses == 'graph':
        out = out/'odometry_control'
    out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2)
    cv2.setRNGSeed(0)
    with ZipFile(args.archive) as archive:
        donor = (get_reference(archive, 'seq09') if args.donor_poses == 'reference'
                 else read_trajectory(root/'experiments/graph/seq09.txt'))
        source = build_reference(data/'seq09', donor)
        report = {'donor': 'seq09', 'donor_poses':args.donor_poses,'donor_views': len(source), 'targets': {}}
        # Preserve the pilot order and extend the unchanged method to every other
        # labeled recording. The donor cannot score its own reconstruction.
        for name in ('seq02','seq10','seq01','seq03','seq04','seq05','seq06','seq07','seq08'):
            times, keys, indices, poses, counts = localize(data/name, source)
            base = read_trajectory(root/'experiments/graph'/f'{name}.txt')
            if not np.array_equal(np.array(times,float), base[:,0]):
                raise ValueError('baseline timestamps do not match')
            fused = anchor_graph(base, indices, poses) if len(indices) >= 3 else base[:,1:]
            write_trajectory(out/f'{name}_covered_map.txt',[times[i] for i in indices],poses)
            write_trajectory(out/f'{name}_anchored_graph.txt',times,fused)
            # Open target reference only after both estimators have returned.
            reference = get_reference(archive, name)
            record = {'frames':len(times), 'attempted':keys.tolist(), 'localized':indices.tolist(),
                      'pnp_inliers':counts,'graph_all':metrics(base, reference),
                      'anchored_all':metrics(np.c_[base[:,0],fused],reference)}
            if len(indices) >= 3:
                record['map_covered'] = metrics(np.c_[base[indices,0],poses],reference[indices])
                record['graph_covered'] = metrics(base[indices],reference[indices])
            report['targets'][name] = record
            print(name, len(indices), '/', len(keys),record['anchored_all'],record['graph_all'],flush=True)
        rows = list(report['targets'].values())
        n = sum(r['frames'] for r in rows)
        report['pooled'] = {'frames': n, 'attempted': sum(len(r['attempted']) for r in rows),
                            'localized':sum(len(r['localized']) for r in rows)}
        for method in ('graph_all','anchored_all'):
            report['pooled'][method] = {
                metric: float(np.sqrt(sum(r['frames']*r[method][metric]**2 for r in rows)/n))
                for metric in ('position_rmse_mm','orientation_rmse_deg')}
    (out/'localization_metrics.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()

"""Evaluate fixed-scale trajectories and sample the stereo features in each time block."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from bundle import read_keyframes
from estimate import add_landmarks, intrinsics
from evaluate import read_trajectory, evaluate


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def stereo_example(directory, frame, output):
    from stereo_retrack import control_triangulate, triangulate

    cal = json.loads((directory/'calibration.json').read_text(encoding='utf-8-sig'))
    kl, kr = intrinsics(cal['left']), intrinsics(cal['right'])
    count = len((directory/'timestamps.csv').read_text(encoding='utf-8-sig').splitlines()) - 1
    if not 0 <= frame < count:
        raise ValueError('Example frame is outside the recording')
    left, right = read_keyframes(directory, {frame}, count, cal)
    empty = np.empty((0, 2), np.float32), np.empty((0, 3))
    panels = []
    for title, detector in [('Original LK stereo', control_triangulate),
                            ('Epipolar patch search', triangulate)]:
        px, points = detector(left[0],right[0],*empty,np.eye(3),np.zeros(3),kl,kr,cal['baseline_m'])
        view = cv2.cvtColor(left[0], cv2.COLOR_GRAY2BGR)
        near = points[:, 2] < 1.
        for (x, y), close in zip(np.rint(px).astype(int), near):
            color = (5,195,255) if close else (215,170,100)
            cv2.circle(view, (x,y), 5 if close else 3, (30,30,30), -1, cv2.LINE_AA)
            cv2.circle(view, (x,y), 4 if close else 2, color, -1, cv2.LINE_AA)
        view = cv2.resize(view,(672,420),interpolation=cv2.INTER_AREA)
        panel = cv2.copyMakeBorder(view,56,0,0,0,cv2.BORDER_CONSTANT,value=(30,30,30))
        cv2.putText(panel,title,(12,23),cv2.FONT_HERSHEY_SIMPLEX,.70,(255,255,255),1,cv2.LINE_AA)
        cv2.putText(panel,f'{int(near.sum())} under 1 m / {len(points)} total',
                    (12,46),cv2.FONT_HERSHEY_SIMPLEX,.55,(5,195,255),1,cv2.LINE_AA)
        panels.append(panel)
    out = np.hstack(panels)
    if not cv2.imwrite(str(output),out):
        raise OSError(f'Cannot write {output}')


def inspect(directory, estimate_file, reference):
    est = read_trajectory(estimate_file)
    errors, angles = evaluate(est, reference)
    world_step = []
    for track in (est, reference):
        rot = Rotation.from_quat(track[:, 4:])
        world_step.append(rot[:-1].inv().apply(np.diff(track[:, 1:4], axis=0)))
    step_errors = np.linalg.norm(world_step[0] - world_step[1], axis=1) * 1000
    centered = est[:, 1:4] - est[:, 1:4].mean(axis=0)
    target = reference[:, 1:4] - reference[:, 1:4].mean(axis=0)
    u, sv, vt = np.linalg.svd(centered.T @ target)
    correction = np.diag([1., 1., np.linalg.det(u @ vt)])
    scale = float((sv * correction.diagonal()).sum() / (centered**2).sum())
    sim3 = np.linalg.norm(scale * centered @ u @ correction @ vt - target, axis=1)
    cal = json.loads((directory/'calibration.json').read_text(encoding='utf-8-sig'))
    kl, kr = intrinsics(cal['left']), intrinsics(cal['right'])
    picked = np.arange(0, len(est), 10)
    left, right = read_keyframes(directory, set(picked), len(est), cal)
    frames = []
    for i, a, b in zip(picked, left, right):
        px, points = add_landmarks(a,b,np.empty((0,2), np.float32),np.empty((0,3)),
                                   np.eye(3),np.zeros(3),kl,kr,cal['baseline_m'])
        cells = np.floor(px / [a.shape[1]/8, a.shape[0]/5]).astype(int)
        frames.append(dict(frame=int(i), points=len(points),
                           cells=len(np.unique(cells, axis=0)),
                           near=int(np.sum(points[:, 2] < 1.0))))

    blocks = []
    for ix in np.array_split(np.arange(len(est)), 6):
        pos_local, _ = evaluate(est[ix],reference[ix])
        view = [f for f in frames if ix[0] <= f['frame'] <= ix[-1]]
        blocks.append(dict(start=int(ix[0]), end=int(ix[-1]),
                           global_position_rmse_mm=rms(errors[ix])*1000,
                           local_position_rmse_mm=rms(pos_local)*1000,
                           median_corners=float(np.median([f['points'] for f in view])),
                           median_near_corners=float(np.median([f['near'] for f in view])),
                           median_occupied_cells=float(np.median([f['cells'] for f in view]))))
    return dict(frames=len(est), position_rmse_mm=rms(errors)*1000, angle_rmse_deg=rms(angles),
                diagnostic_optimal_scale=scale, diagnostic_sim3_position_mm=rms(sim3)*1000,
                step_p95_mm=float(np.percentile(step_errors,95)), blocks=blocks, samples=frames)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('archive', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('sequences', nargs='+')
    cli.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    cli.add_argument('--example-frame', type=int, help='Save a stereo comparison for the first sequence')
    args = cli.parse_args()
    cv2.setRNGSeed(0)
    cv2.setNumThreads(1)
    result = {}
    with ZipFile(args.archive) as archive:
        for name in args.sequences:
            with archive.open(f'dataset_extracted/{name}/trajectory.txt') as file:
                gt = read_trajectory(file)
            result[name] = inspect(args.root/'.work/dataset_extracted'/name,
                                   args.root/'experiments/graph'/(name+'.txt'), gt)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    if args.example_frame is not None:
        first = args.sequences[0]
        stereo_example(args.root/'.work/dataset_extracted'/first, args.example_frame,
                       args.output.with_name(f'{first}-stereo-{args.example_frame}.jpg'))

"""Measure the distance between the upper pair of dark marks on the main panel.

The annotations only identify the marks in selected left frames. Pixel centres in both
images and all distances are computed from those images. All lengths are in metres.
"""

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from estimate import intrinsics
from evaluate import read_trajectory


# Approximate (u,v) for the left and right upper marks as seen in the left camera.
# Include differing viewpoints and omit frames in which the mannequin covers a mark.
LABELS = {
    'seq09': {165: ((480,150),(660,150)), 180: ((515,150),(695,145)),
              195: ((540,135),(725,125)), 300: ((490,160),(670,155)),
              315: ((530,160),(710,155)), 330: ((570,145),(760,135)),
              360: ((580,95),(765,85)), 480: ((575,55),(775,45))},
    'seq02': {0: ((525,125),(705,140)), 15: ((520,125),(695,140)),
              30: ((520,130),(695,145)), 45: ((520,135),(695,150)),
              60: ((495,150),(670,165))},
    'seq19': {0: ((445,220),(585,215)), 10: ((445,225),(590,225)),
              20: ((450,225),(590,225)), 30: ((445,230),(580,230)),
              40: ((440,235),(580,240)), 50: ((445,235),(580,235)),
              60: ((450,235),(585,235)), 80: ((475,220),(605,210)),
              405: ((515,175),(695,150)), 420: ((520,145),(695,115))},
}


def dark_centres(image):
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, _, stats, approx = cv2.connectedComponentsWithStats((grey < 67).astype('uint8'))
    points = []
    for (x, y, w, h, area), (u, v) in zip(stats[1:], approx[1:]):
        if not (10 <= area <= 180 and 3 <= w <= 17 and 3 <= h <= 17 and .55 <= w/h <= 1.8):
            continue
        u, v = int(round(u)), int(round(v))
        if min(u,v) < 11 or u+11 >= grey.shape[1] or v+11 >= grey.shape[0]:
            continue
        window = grey[v-10:v+11,u-10:u+11]
        if np.percentile(window, 35) < 125:
            continue
        patch = grey[y-2:y+h+2, x-2:x+w+2]
        weights = np.maximum(float(np.median(window)) - 30. - patch, 0)
        if weights.sum() > 0:
            yy, xx = np.indices(patch.shape)
            points.append([x-2 + np.average(xx,weights=weights), y-2 + np.average(yy,weights=weights)])
    return np.array(points).reshape(-1,2)


def stereo_centres(left, right, labels):
    lp, rp = dark_centres(left), dark_centres(right)
    found = []
    for xy in labels:
        left_matches = lp[np.linalg.norm(lp - xy, axis=1) < 9]
        if len(left_matches) != 1:
            found.append([[np.nan,np.nan],[np.nan,np.nan]])
            continue
        p = left_matches[0]
        rights = rp[(np.abs(rp[:,1]-p[1]) < 1.4) & (p[0]-rp[:,0] > 4) & (p[0]-rp[:,0] < 85)]
        found.append([p, rights[0] if len(rights) == 1 else [np.nan,np.nan]])
    return np.array(found)


def camera_pair(cal):
    kl, kr = [intrinsics(cal[side]) for side in ('left','right')]
    baseline = cal['baseline_m']
    return kl @ np.c_[np.eye(3),np.zeros(3)], kr @ np.c_[np.eye(3),[-baseline,0,0]]


def triangulate(pair, uv):
    h = cv2.triangulatePoints(*pair, uv[:,0].T.copy(), uv[:,1].T.copy()).T
    xyz = h[:,:3]/h[:,3,None]
    if not np.isfinite(xyz).all() or np.any(xyz[:,2] <= 0):
        raise ValueError('Invalid stereo triangulation')
    return xyz


def fit_with_poses(pair, uvs, reference):
    rcw = Rotation.from_quat(reference[:,4:]).inv().as_matrix()
    tcw = -np.einsum('nij,nj->ni',rcw,reference[:,1:4])
    extrinsic = np.repeat(np.eye(4)[None,:,:],len(reference),axis=0)
    extrinsic[:,:3,:3], extrinsic[:,:3,3] = rcw, tcw
    projection = np.stack([proj @ extrinsic for proj in pair],axis=1)
    points, errors, observations = [], [], []
    for uv in uvs.transpose(1,0,2,3):
        visible = np.isfinite(uv).all(axis=-1)
        if np.count_nonzero(visible.any(axis=1)) < 3:
            raise ValueError('Need observations in at least three distinct frames')
        pix, cams = uv[visible], projection[visible]
        equations = pix[:,:,None]*cams[:,2:3,:] - cams[:,:2,:]
        _, _, vt = np.linalg.svd(equations.reshape(-1,4),full_matrices=False)
        def residual(x):
            pred = cams @ np.r_[x,1.]
            return (pred[:,:2]/pred[:,2:] - pix).ravel()
        fit = least_squares(residual,vt[-1,:3]/vt[-1,3],loss='huber',f_scale=1.)
        if not fit.success or np.any((cams @ np.r_[fit.x,1.])[:,2] <= 0):
            raise ValueError('Invalid multiview fit')
        points.append(fit.x)
        errors.append(residual(fit.x).reshape(-1,2))
        observations.append(visible.sum(axis=0).tolist())
    points, error = np.array(points), np.concatenate(errors)
    return {'pose_fit_m': float(np.linalg.norm(points[1]-points[0])),
            'centres_world_m': points.tolist(),
            'views_left_right_per_mark': observations,
            'reprojection_rms_px': float(np.sqrt(np.mean(np.sum(error**2,axis=1))))}


def measure(recording, root, archive, output):
    directory = root / recording
    pair = camera_pair(json.loads((directory/'calibration.json').read_text()))
    caps = [cv2.VideoCapture(str(directory/f'{s}.mp4')) for s in ('left','right')]
    frame_ids, uvs, points, stereo_frames, missed = [], [], [], [], []
    try:
        for k, labels in LABELS[recording].items():
            images = []
            for cap in caps:
                cap.set(cv2.CAP_PROP_POS_FRAMES,k)
                ok, im = cap.read()
                if not ok:
                    raise ValueError(f'{recording} missing frame {k}')
                images.append(im)
            uv = stereo_centres(*images, labels)
            frame_ids.append(k)
            uvs.append(uv)
            if not np.isfinite(uv).all():
                missed.append(k)
                continue
            stereo_frames.append(k)
            points.append(triangulate(pair,uv))
            if recording == 'seq19' and k == 0:
                im = images[0].copy()
                a,b = [tuple(np.rint(p).astype(int)) for p in uv[:,0]]
                cv2.line(im,a,b,(235,183,35),1,cv2.LINE_AA)
                for name,(x,y) in zip('AB',(a,b)):
                    cv2.circle(im,(x,y),12,(235,183,35),2,cv2.LINE_AA)
                    cv2.putText(im,name,(x-7,y-19),cv2.FONT_HERSHEY_SIMPLEX,.68,(18,55,72),2,cv2.LINE_AA)
                if not cv2.imwrite(str(output/'panel-anchors.png'),im):
                    raise OSError('Could not write annotated image')
    finally:
        for cap in caps:
            cap.release()
    xyz = np.array(points).reshape(-1,2,3)
    dist = np.linalg.norm(xyz[:,1]-xyz[:,0],axis=1)
    result = {'frames_examined':frame_ids,'frames':stereo_frames,'skipped':missed,'per_frame_m':dist.tolist(),
              'stereo_median_m':float(np.median(dist)) if len(dist) else None}
    if recording in ('seq09','seq02'):
        with archive.open(f'dataset_extracted/{recording}/trajectory.txt') as file:
            gt = read_trajectory(file)
        with (directory/'timestamps.csv').open(encoding='utf-8-sig',newline='') as file:
            stamps = np.array([float(r['timestamp_ms']) for r in csv.DictReader(file)])
        if not np.array_equal(stamps,gt[:,0]):
            raise ValueError('Frame and pose timestamps differ')
        result.update(fit_with_poses(pair,np.array(uvs),gt[frame_ids]))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('recordings','archive','output'):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    with ZipFile(args.archive) as archive:
        report = {seq:measure(seq,args.recordings,archive,args.output) for seq in LABELS}
    (args.output/'panel-measurements.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    for seq, row in report.items():
        print(seq, 'n=',len(row['frames']), 'median=',row['stereo_median_m'],
              'multiview=',row.get('pose_fit_m'), 'pixel_rms=',row.get('reprojection_rms_px'),
              'skipped=',row['skipped'])

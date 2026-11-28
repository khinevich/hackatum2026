"""Stereo odometry with an explicit rectified disparity search and support diagnostics."""

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from estimate import LK, add_landmarks, intrinsics, localize, optical_flow, stereo_frames, write_trajectory
from evaluate import evaluate, read_trajectory
import pose_graph


def corners(image, tracked):
    """Select independently in cells so quiet surfaces can still contribute."""
    h, w = image.shape
    rows, columns = 5, 8
    per_cell = 20
    mask = np.full_like(image, 255)
    for u, v in np.rint(tracked).astype(int):
        cv2.circle(mask, (u, v), 7, 0, -1)
    chosen = []
    for y in range(rows):
        top, bottom = h*y//rows, h*(y+1)//rows
        for x in range(columns):
            start, stop = w*x//columns, w*(x+1)//columns
            number = np.count_nonzero((tracked[:, 0] >= start) & (tracked[:, 0] < stop) &
                                      (tracked[:, 1] >= top) & (tracked[:, 1] < bottom))
            if number >= per_cell:
                continue
            points = cv2.goodFeaturesToTrack(image[top:bottom,start:stop], per_cell-number,
                                             0.012, 8, mask=mask[top:bottom,start:stop])
            if points is not None:
                chosen.append(points.reshape(-1,2) + np.float32([start, top]))
    if not chosen:
        return np.empty((0,2), np.float32)
    return cv2.cornerSubPix(image, np.concatenate(chosen), (3,3), (-1,-1), LK['criteria'])


def find_row_match(source, target, u, v, lo, hi, radius=5):
    """ZNCC peak on the epipolar row, uniqueness against nonadjacent peaks."""
    h, w = source.shape
    if v < radius or v >= h-radius or u < radius or u >= w-radius:
        return None
    lo, hi = max(lo, radius), min(hi, w-radius-1)
    if hi-lo < 4:
        return None
    y = slice(v-radius, v+radius+1)
    patch = source[y,u-radius:u+radius+1]
    if patch.std() < 1.5:
        return None
    area = target[y,lo-radius:hi+radius+1]
    scores = cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED).ravel()
    i = int(scores.argmax())
    peak = scores[i]
    if i == 0 or i == len(scores)-1 or peak < 0.75:
        return None
    if max(scores[:max(0,i-3)].max(initial=-1), scores[i+4:].max(initial=-1)) > peak-0.045:
        return None
    a, b = scores[i-1], scores[i+1]
    offset = 0.5*(a-b)/min(-1e-7,a+b-2*peak)
    return lo+i+offset


def stereo_points(left, right, points, kl, kr, baseline):
    width = left.shape[1]
    if not np.allclose(kl, kr):
        raise ValueError('Rectified row search requires matching intrinsics')
    selected, depths = [], []
    # Four pixels of disparity is about 4.6 m on this rig; admit matches down to
    # two pixels for distant surfaces. Near limit is 7.2 cm, based on calibration.
    max_disparity = min(width//3, int(np.ceil(kl[0,0]*baseline/0.072)))
    for index, uv in enumerate(points):
        u, v = np.rint(uv).astype(int)
        corresponding = find_row_match(left, right, u, v, u-max_disparity, u)
        if corresponding is None or u-corresponding < 2:
            continue
        other = int(np.rint(corresponding))
        back = find_row_match(right, left, other, v, other, other+max_disparity)
        if back is None or abs((back-other)-(u-corresponding)) > .8:
            continue
        disparity = .5*((u-corresponding)+(back-other))
        selected.append(index)
        depths.append(kl[0,0]*baseline/disparity)
    if not selected:
        return np.empty(0,dtype=int), np.empty((0,3))
    indices = np.asarray(selected)
    uv = points[indices]
    depth = np.asarray(depths)
    local = np.column_stack(((uv[:,0]-kl[0,2])*depth/kl[0,0],
                             (uv[:,1]-kl[1,2])*depth/kl[1,1],depth))
    return indices, local


def triangulate(left, right, pixels, world, rot, pos, kl, kr, baseline):
    points = corners(left, pixels)
    indices, local = stereo_points(left, right, points, kl, kr, baseline)
    return np.vstack((pixels,points[indices])), np.vstack((world,local @ rot.T + pos))


def control_triangulate(left, right, pixels, world, rot, pos, kl, kr, baseline):
    """Use the row estimator's exact candidates with the original LK stereo criteria."""
    points = corners(left, pixels)
    if not len(points):
        return pixels, world
    other, valid = optical_flow(left,right,points)
    directions = (points-kl[:2,2])/np.diag(kl)[:2]
    other_normalized = (other-kr[:2,2])/np.diag(kr)[:2]
    difference = directions-other_normalized
    valid &= (np.abs(difference[:,1])*kl[1,1] < .8) & (difference[:,0]*kl[0,0] > 2)
    depths = baseline/difference[valid,0]
    local = np.column_stack((directions[valid]*depths[:,None],depths))
    return np.vstack((pixels,points[valid])), np.vstack((world,local @ rot.T + pos))


def row_features(left, right, sift, kl, kr, baseline):
    keys, descriptors = sift.detectAndCompute(left, None)
    if not keys:
        return np.empty((0,2),np.float32), np.empty((0,3)), np.empty((0,128),np.float32)
    xy = np.float32([key.pt for key in keys])
    indices, xyz = stereo_points(left, right, xy, kl, kr, baseline)
    return xy[indices], xyz, descriptors[indices]


def refine_edge_observations(image, pixels, world, rotation, position, k):
    """Downweight displacement along ambiguous edges using the local gradient tensor."""
    x,y = np.rint(pixels).astype(int).T
    h,w = image.shape
    x = np.clip(x,5,w-6)
    y = np.clip(y,5,h-6)
    yy = y[:,None,None]+np.arange(-4,5)[None,:,None]
    xx = x[:,None,None]+np.arange(-4,5)[None,None,:]
    dx = image[yy,xx+1].astype(float)-image[yy,xx-1]
    dy = image[yy+1,xx].astype(float)-image[yy-1,xx]
    grads = np.stack((dx,dy),axis=-1).reshape(len(pixels),-1,2)
    tensors = grads.transpose(0,2,1) @ grads
    values, axes = np.linalg.eigh(tensors)
    # Preserve both coordinates at true corners and a small tangent constraint at edges.
    precision = np.sqrt(np.clip(values/np.maximum(values[:,1:],1),.075,1))
    whitening = precision[:,:,None]*axes.transpose(0,2,1)
    rvec = cv2.Rodrigues(rotation.T)[0]
    tvec = (-rotation.T @ position).reshape(3,1)
    for _ in range(4):
        projected,jac = cv2.projectPoints(world,rvec,tvec,k,None)
        err = (whitening @ (projected-pixels[:,None,:]).transpose(0,2,1)).reshape(-1,2)
        jmat = whitening @ jac[:,:6].reshape(-1,2,6)
        robust = (1+np.sum(err*err,axis=1)/2.25)**-.5
        step = np.linalg.lstsq((jmat*robust[:,None,None]).reshape(-1,6),
                               (-err*robust[:,None]).ravel(),rcond=1e-10)[0]
        rvec += step[:3,None]
        tvec += step[3:,None]
        if np.linalg.norm(step)<1e-7:
            break
    rot = cv2.Rodrigues(rvec)[0].T
    return rot,-rot @ tvec.ravel()


def run(directory, output, backend, *, anisotropic=False):
    calib = json.loads((directory/'calibration.json').read_text(encoding='utf-8-sig'))
    kl, kr = (intrinsics(calib[side]) for side in ('left','right'))
    with (directory/'timestamps.csv').open(encoding='utf-8-sig',newline='') as src:
        timestamps = [row['timestamp_ms'] for row in csv.DictReader(src)]
    add = {'row':triangulate,'lk':add_landmarks,'lk_control':control_triangulate}[backend]
    def grow(left, right, pixels, world):
        return add(left, right, pixels, world, rot, pos, kl, kr, calib['baseline_m'])

    empty_uv, empty_xyz = np.empty((0,2),np.float32), np.empty((0,3))
    uv, xyz = empty_uv, empty_xyz
    rot, pos = np.eye(3), np.zeros(3)
    poses, support = [], []
    last_added = -10
    previous_left = previous_right = None
    for frame,(left,right) in enumerate(stereo_frames(directory,calib,len(timestamps))):
        retried = False
        if frame:
            result = localize(previous_left,left,uv,xyz,kl)
            if result is None:
                retried = True
                uv, xyz = grow(previous_left,previous_right,empty_uv,empty_xyz)
                result = localize(previous_left,left,uv,xyz,kl)
            if result is None:
                raise RuntimeError(f'{directory.name} lost at {frame}')
            uv, xyz, rot, pos = result
            if anisotropic:
                rot,pos = refine_edge_observations(left,uv,xyz,rot,pos,kl)
        poses.append(np.r_[pos, Rotation.from_matrix(rot).as_quat()])
        n_inliers = len(uv)
        n_close = int(np.sum(((xyz-pos) @ rot)[:,2] < 1))
        if n_inliers < 120 or (frame-last_added>=8 and n_inliers<640):
            uv, xyz = grow(left,right,uv,xyz)
            last_added = frame
        support.append((frame,n_inliers,n_close,len(uv)-n_inliers,int(retried)))
        previous_left, previous_right = left,right
    write_trajectory(output,timestamps,poses)
    np.savetxt(output.with_suffix('.csv'),support,fmt='%d',delimiter=',',
               header='frame,pnp_inliers,inliers_depth_under_1m,new_landmarks,retried',comments='')


def score_existing(output, sequences, archive):
    """Read references only in a separate, scoring-only invocation."""
    report = {}
    with ZipFile(archive) as recordings:
        references = {
            name: read_trajectory(recordings.open(f'dataset_extracted/{name}/trajectory.txt'))
            for name in sequences
        }
    for folder in sorted(path for path in output.iterdir() if path.is_dir()):
        scores = {}
        all_position, all_angle = [], []
        for sequence, reference in references.items():
            path = folder/f'{sequence}.txt'
            if not path.is_file():
                continue
            position,angle = evaluate(read_trajectory(path),reference)
            all_position.extend(position)
            all_angle.extend(angle)
            scores[sequence] = dict(frames=len(position),
                                    position_rmse_mm=float(np.sqrt(np.mean(position**2))*1000),
                                    angle_rmse_deg=float(np.sqrt(np.mean(angle**2))))
        if scores:
            report[folder.name] = dict(sequences=scores, frames=len(all_position),
                                       position_rmse_mm=float(np.sqrt(np.mean(np.square(all_position)))*1000),
                                       angle_rmse_deg=float(np.sqrt(np.mean(np.square(all_angle)))))
    (output/'metrics.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')


def inspect_frames(directory, output, indices):
    """Visualize both stereo matchers on the same corners in specified left frames."""
    calib = json.loads((directory/'calibration.json').read_text(encoding='utf-8-sig'))
    kl, kr = (intrinsics(calib[side]) for side in ('left','right'))
    with (directory/'timestamps.csv').open(encoding='utf-8-sig',newline='') as src:
        count = sum(1 for _ in csv.DictReader(src))
    if not indices or min(indices)<0 or max(indices)>=count:
        raise ValueError('Inspection indices must fall within the sequence')
    rows, counts = [], {}
    frames = stereo_frames(directory,calib,count)
    try:
        for i,(left,right) in enumerate(frames):
            if i not in indices:
                continue
            panels = []
            counts[i] = {}
            uv = np.empty((0,2),np.float32)
            lk_pixels = set()
            for title,method in [('LK',control_triangulate),('Row ZNCC',triangulate)]:
                points,xyz = method(left,right,uv,np.empty((0,3)),np.eye(3),np.zeros(3),
                                    kl,kr,calib['baseline_m'])
                close = xyz[:,2]<1
                counts[i][title] = dict(stereo_points=len(points),close_points=int(close.sum()))
                labels = [tuple(p) for p in points]
                if title == 'LK':
                    lk_pixels = set(labels)
                else:
                    added = np.array([p not in lk_pixels for p in labels],dtype=bool)
                    counts[i][title]['only_this_matcher'] = int(added.sum())
                    if added.any():
                        disparity = kl[0,0]*calib['baseline_m']/xyz[added,2]
                        counts[i][title]['median_disparity_px_only_this_matcher'] = float(np.median(disparity))
                image = cv2.cvtColor(left,cv2.COLOR_GRAY2BGR)
                for (u,v),near in zip(np.rint(points).astype(int),close):
                    color = (65,236,73) if near else (235,139,58)
                    cv2.circle(image,(u,v),5,(12,12,12),-1,lineType=cv2.LINE_AA)
                    cv2.circle(image,(u,v),3,color,-1,lineType=cv2.LINE_AA)
                image = cv2.resize(image,(672,420),interpolation=cv2.INTER_AREA)
                image = cv2.copyMakeBorder(image,32,0,0,0,cv2.BORDER_CONSTANT,value=(24,24,24))
                label = f'{directory.name} frame {i}   |   {title}   |   {int(close.sum())} near / {len(points)} total'
                cv2.putText(image,label,(12,23),cv2.FONT_HERSHEY_SIMPLEX,.59,(236,236,236),1,cv2.LINE_AA)
                panels.append(image)
            rows.append(np.hstack(panels))
            if i==max(indices):
                break
    finally:
        frames.close()
    joined = cv2.copyMakeBorder(np.vstack(rows),0,30,0,0,cv2.BORDER_CONSTANT,value=(24,24,24))
    cv2.putText(joined,'Green: depth < 1 m     Blue: depth >= 1 m     Same input corners for both matchers',
                (12,joined.shape[0]-9),cv2.FONT_HERSHEY_SIMPLEX,.52,(242,242,242),1,cv2.LINE_AA)
    output.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(output/f'{directory.name}_stereo_support.jpg'),joined):
        raise OSError('Could not write comparison image')
    (output/f'{directory.name}_stereo_support.json').write_text(
        json.dumps(counts,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('sequences',nargs='+')
    parser.add_argument('--backend',choices=['row','lk','lk_control'],default='row')
    parser.add_argument('--graph',choices=['row','lk'],
                        help='Refine previously written odometry with the given stereo backend')
    parser.add_argument('--score-archive',type=Path,
                        help='Only score existing predictions for the listed public sequences')
    parser.add_argument('--inspect-frames',type=int,nargs='+',
                        help='Only compare both stereo matchers on the named frames')
    parser.add_argument('--anisotropic',action='store_true',
                        help='Weight accepted 2D observations by local gradient direction')
    args = parser.parse_args()
    if args.score_archive:
        score_existing(args.output,args.sequences,args.score_archive)
        raise SystemExit(0)
    cv2.setNumThreads(2)
    for sequence in args.sequences:
        cv2.setRNGSeed(0)
        if args.inspect_frames:
            inspect_frames(args.dataset/sequence,args.output,args.inspect_frames)
            continue
        backend_name = args.backend + ('_anisotropic' if args.anisotropic else '')
        output = args.output/backend_name/f'{sequence}.txt'
        if args.graph:
            fn = row_features if args.graph == 'row' else pose_graph.features
            stamps,poses,links = pose_graph.refine(args.dataset/sequence,read_trajectory(output),
                                                   feature_function=fn)
            output = args.output/f'{backend_name}_graph_{args.graph}'/f'{sequence}.txt'
            write_trajectory(output,stamps,poses)
            print(f'{sequence} graph stereo edges: {links}',flush=True)
        else:
            run(args.dataset/sequence,output,args.backend,anisotropic=args.anisotropic)
        print(f'Wrote {output}',flush=True)

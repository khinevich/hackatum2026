"""Refine stereo odometry by jointly minimizing multi-view reprojection errors."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation, Slerp

from estimate import LK, add_landmarks, intrinsics, write_trajectory
from evaluate import read_trajectory


def read_keyframes(directory, indices, count, calibration):
    frames = []
    for name in ('left', 'right'):
        video = cv2.VideoCapture(str(directory / (name + '.mp4')))
        images = []
        spec = calibration[name]
        try:
            for i in range(count):
                if not video.grab():
                    raise ValueError(f'{name} video ended before frame {i}')
                if i in indices:
                    ok, frame = video.retrieve()
                    if not ok or frame.shape[:2] != (spec['height'], spec['width']):
                        raise ValueError(f'Cannot decode calibrated {name} frame {i}')
                    images.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            if video.grab():
                raise ValueError(f'{name} has more frames than timestamps')
        finally:
            video.release()
        frames.append(images)
    return frames


def projected_match(source, target, uv, initial):
    """Subpixel patch correspondence seeded by a metric geometric prediction."""
    p = np.ascontiguousarray(uv.reshape(-1, 1, 2), dtype=np.float32)
    q = np.ascontiguousarray(initial.reshape(-1, 1, 2), dtype=np.float32).copy()
    args = {**LK, 'flags': cv2.OPTFLOW_USE_INITIAL_FLOW}
    q, good_q, _ = cv2.calcOpticalFlowPyrLK(source, target, p, q, **args)
    back, good_p, _ = cv2.calcOpticalFlowPyrLK(target, source, q, p.copy(), **args)
    good = (good_p.ravel() > 0) & (good_q.ravel() > 0)
    good &= np.linalg.norm((back-p).reshape(-1,2), axis=1) < 0.65
    q = q.reshape(-1,2)
    h, w = target.shape
    good &= (q[:,0] >= 7) & (q[:,0] < w-7) & (q[:,1] >= 7) & (q[:,1] < h-7)
    return q, good


def observe(left, right, rotations, centers, kl, kr, baseline):
    anchor_ids = sorted(set(range(0, len(left), 4)) | {len(left)-1})
    anchors, landmarks, observations = {}, [], []
    def record(frame, ids, uv, right_u, valid_right):
        observations.append((np.full(len(ids), frame), ids, np.c_[uv,right_u], valid_right))

    for anchor in anchor_ids:
        uv, xyz = add_landmarks(left[anchor], right[anchor], np.empty((0,2),np.float32),
                                np.empty((0,3)), rotations[anchor], centers[anchor], kl, kr, baseline)
        if not len(uv):
            continue
        first_id = sum(len(points) for points in landmarks)
        ids = np.arange(first_id, first_id + len(xyz))
        landmarks.append(xyz)
        anchors[anchor] = uv, xyz, ids
        cam = (xyz - centers[anchor]) @ rotations[anchor]
        right_u = kr[0,0] * (cam[:,0] - baseline) / cam[:,2] + kr[0,2]
        record(anchor, ids, uv, right_u, np.ones(len(ids), bool))

    for k in range(len(left)):
        # Temporal neighbours give continuous tracks. Revisited viewpoints add long-range constraints.
        near = [a for a in anchors if 0 < abs(a-k) <= 4]
        def view_distance(a):
            return np.linalg.norm(centers[k]-centers[a]) + 0.4*np.linalg.norm(rotations[k]-rotations[a])
        all_other = sorted((a for a in anchors if abs(a-k)>4), key=view_distance)
        selected = near + all_other[:3]
        for a in selected:
            uv, xyz, ids = anchors[a]
            cam = (xyz-centers[k]) @ rotations[k]
            depth = np.maximum(cam[:,2], 0.01)
            xy = cam[:,:2]/depth[:,None]
            pred = xy * [kl[0,0], kl[1,1]] + [kl[0,2], kl[1,2]]
            h,w = left[k].shape
            idx = np.flatnonzero((cam[:,2] > 0.05) & (pred[:,0]>4) & (pred[:,0]<w-4)
                                 & (pred[:,1]>4) & (pred[:,1]<h-4))
            if not len(idx):
                continue
            matched, valid = projected_match(left[a],left[k],uv[idx],pred[idx])
            valid &= np.linalg.norm(matched-pred[idx],axis=1) < 16.0
            idx, matched = idx[valid], matched[valid]
            if not len(idx):
                continue
            # Estimate right-image correspondence independently at this observation.
            normalized = (matched - [kl[0,2],kl[1,2]])/[kl[0,0],kl[1,1]]
            right_pred = normalized * [kr[0,0],kr[1,1]] + [kr[0,2],kr[1,2]]
            right_pred[:,0] -= kr[0,0]*baseline/depth[idx]
            q, stereo = projected_match(left[k],right[k],matched,right_pred)
            stereo &= (np.abs(q[:,1]-right_pred[:,1]) < 0.8) & (np.abs(q[:,0]-right_pred[:,0]) < 8)
            record(k, ids[idx], matched, np.where(stereo,q[:,0],0), stereo)

    if not observations:
        return (np.empty((0, 3)), np.array([], dtype=int), np.array([], dtype=int),
                np.empty((0, 3)), np.array([], dtype=bool))
    cams, pts, obs, stereo = (np.concatenate(x) for x in zip(*observations))
    visible = np.bincount(pts, minlength=sum(map(len,landmarks))) >= 2
    keep = visible[pts]
    remap = np.cumsum(visible) - 1
    return np.vstack(landmarks)[visible], cams[keep], remap[pts[keep]], obs[keep], stereo[keep]


def skew(v):
    mat = np.zeros((len(v),3,3))
    mat[:,0,1], mat[:,0,2] = -v[:,2], v[:,1]
    mat[:,1,0], mat[:,1,2] = v[:,2], -v[:,0]
    mat[:,2,0], mat[:,2,1] = -v[:,1], v[:,0]
    return mat


def supported_views(nviews, npoints, cams, pts, stereo):
    """Retain a connected map with measured stereo scale and supported camera poses."""
    keep = np.ones(len(cams), dtype=bool)
    while keep.any():
        per_view = np.bincount(cams[keep], minlength=nviews)
        per_point = np.bincount(pts[keep], minlength=npoints)
        has_stereo = np.bincount(pts[keep & stereo], minlength=npoints) > 0
        next_keep = keep & (per_view[cams] >= 12) & (per_point[pts] >= 2) & has_stereo[pts]
        if np.array_equal(next_keep, keep):
            break
        keep = next_keep
    views = np.unique(cams[keep])
    if len(views) < 2:
        return np.array([], dtype=int), np.zeros_like(keep)
    visibility = coo_matrix((np.ones(keep.sum()), (cams[keep], pts[keep])),
                            shape=(nviews, npoints)).tocsr()[views]
    _, component = connected_components(visibility @ visibility.T, directed=False)
    views = views[component == np.argmax(np.bincount(component))]
    return views, keep & np.isin(cams, views)


def schur_step(lhs, rhs, npose):
    # The landmark-landmark block is diagonal in 3x3 blocks. Eliminate it
    # before solving so that global re-observations do not cause large fill-in.
    c = lhs[npose:,npose:].tobsr(blocksize=(3,3))
    c.data = np.linalg.inv(c.data)
    cross = lhs[:npose,npose:]
    product = cross @ c
    pose_step = spsolve((lhs[:npose,:npose] - product @ cross.T).tocsc(),
                        rhs[:npose] - product @ rhs[npose:])
    point_step = c @ (rhs[npose:] - cross.T @ pose_step)
    return np.r_[pose_step,point_step]


def optimize(rot, trans, xyz, cams, pts, obs, stereo, kl, kr, baseline):
    """Damped robust Gauss–Newton with analytic pose and landmark Jacobians."""
    ncam, nobs = len(rot), len(obs)
    nvar = ncam*6 + len(xyz)*3
    rows = np.arange(nobs*3).reshape(nobs,3,1)
    rc = np.broadcast_to(rows,(nobs,3,6)).flatten()
    rp = np.broadcast_to(rows,(nobs,3,3)).flatten()
    jrows = np.r_[rc,rp]
    cc = np.broadcast_to(cams[:,None,None]*6 + np.arange(6),(nobs,3,6)).flatten()
    cp = np.broadcast_to(ncam*6 + pts[:,None,None]*3 + np.arange(3),(nobs,3,3)).flatten()
    jcols = np.r_[cc,cp]
    def errors(rot, trans, xyz):
        cam = np.einsum('nij,nj->ni',rot[cams],xyz[pts]) + trans[cams]
        z = np.maximum(cam[:,2], 0.02)
        pred = np.column_stack((kl[0,0]*cam[:,0]/z+kl[0,2], kl[1,1]*cam[:,1]/z+kl[1,2],
                                kr[0,0]*(cam[:,0]-baseline)/z+kr[0,2]))
        diff = pred-obs
        diff[~stereo,2] = 0
        return cam, z, diff
    damping = 1e-5
    stats = {}
    for step in range(8):
        cam,z,diff = errors(rot,trans,xyz)
        sq = np.sum(diff**2,axis=1)
        cost = np.log1p(sq/4).sum()
        if not step:
            stats['initial_robust_cost'] = float(cost)
        factor = (1 + sq/4)**-0.5
        proj = np.zeros((nobs,3,3))
        proj[:,0,0], proj[:,1,1], proj[:,2,0] = kl[0,0]/z, kl[1,1]/z, kr[0,0]/z
        proj[:,0,2] = -kl[0,0]*cam[:,0]/z**2
        proj[:,1,2] = -kl[1,1]*cam[:,1]/z**2
        proj[:,2,2] = -kr[0,0]*(cam[:,0]-baseline)/z**2
        proj[~stereo,2,:] = 0
        proj *= factor[:,None,None]
        jcam = np.concatenate((-proj@skew(cam),proj),axis=2)
        jxyz = proj@rot[cams]
        jac = coo_matrix((np.r_[jcam.ravel(),jxyz.ravel()],(jrows,jcols)),
                         shape=(nobs*3,nvar)).tocsr()[:,6:]
        jac.eliminate_zeros()
        lhs = (jac.T@jac).tocsc()
        rhs = -jac.T@(factor[:,None]*diff).ravel()
        delta = schur_step(lhs + diags(damping*np.maximum(lhs.diagonal(),1.)), rhs, 6*(ncam-1))
        dcam = np.r_[np.zeros(6),delta[:6*(ncam-1)]].reshape(ncam,6)
        change = Rotation.from_rotvec(dcam[:,:3]).as_matrix()
        next_r = change@rot
        next_t = np.einsum('nij,nj->ni',change,trans) + dcam[:,3:]
        next_xyz = xyz + delta[6*(ncam-1):].reshape(-1,3)
        _,_,next_diff = errors(next_r,next_t,next_xyz)
        next_cost = np.log1p(np.sum(next_diff**2,axis=1)/4).sum()
        if np.isfinite(next_cost) and next_cost < cost:
            rot,trans,xyz = next_r,next_t,next_xyz
            damping = max(1e-9, damping/4)
            if (cost-next_cost) < 1e-5*cost:
                break
        else:
            damping *= 10
    _,_,diff = errors(rot,trans,xyz)
    stats['final_robust_cost'] = float(np.log1p(np.sum(diff**2,axis=1)/4).sum())
    stats['iterations'] = step+1
    return rot,trans,stats


def refine(directory, initial, output):
    data = read_trajectory(initial)
    with (directory/'timestamps.csv').open(encoding='utf-8-sig',newline='') as f:
        timestamps = [r['timestamp_ms'] for r in csv.DictReader(f)]
    times = np.asarray(timestamps,float)
    if not np.array_equal(times,data[:,0]):
        raise ValueError('Initial and recording timestamps differ')
    calib = json.loads((directory/'calibration.json').read_text(encoding='utf-8-sig'))
    kl,kr = intrinsics(calib['left']),intrinsics(calib['right'])
    baseline = calib['baseline_m']
    keys = np.unique(np.r_[np.arange(0,len(data),8),len(data)-1])
    left,right = read_keyframes(directory,set(keys),len(data),calib)
    rotations = Rotation.from_quat(data[:,4:])
    r_wc = rotations[keys].as_matrix()
    centers = data[keys,1:4]
    xyz,cams,pts,obs,stereo = observe(left,right,r_wc,centers,kl,kr,baseline)
    all_key_count = len(keys)
    supported, keep = supported_views(all_key_count, len(xyz), cams, pts, stereo)
    if len(supported) < 2:
        write_trajectory(output, timestamps, data[:, 1:])
        print(directory.name, json.dumps({'fallback': 'baseline', 'supported_keyframes': 0}), flush=True)
        return
    active_pts, pts = np.unique(pts[keep], return_inverse=True)
    xyz = xyz[active_pts]
    cams = np.searchsorted(supported, cams[keep])
    obs, stereo = obs[keep], stereo[keep]
    keys, r_wc, centers = keys[supported], r_wc[supported], centers[supported]
    per_key = np.bincount(cams, minlength=len(keys))
    r_cw = r_wc.transpose(0,2,1)
    t_cw = -np.einsum('nij,nj->ni',r_cw,centers)
    r_cw,t_cw,stats = optimize(r_cw,t_cw,xyz,cams,pts,obs,stereo,kl,kr,baseline)
    r_wc_opt = r_cw.transpose(0,2,1)
    dst_centers = -np.einsum('nij,nj->ni',r_wc_opt,t_cw)
    offset = dst_centers-centers
    pos = data[:,1:4]+np.column_stack([np.interp(times,times[keys],d) for d in offset.T])
    correction = Rotation.from_matrix(r_wc_opt) * rotations[keys].inv()
    bounded_times = np.clip(times, times[keys[0]], times[keys[-1]])
    orient = Slerp(times[keys],correction)(bounded_times) * rotations
    write_trajectory(output,timestamps,np.column_stack((pos,orient.as_quat())))
    stats.update(keyframes=len(keys), skipped_keyframes=all_key_count-len(keys),
                 landmarks=len(xyz),observations=len(obs),
                 min_observations=int(per_key.min()))
    print(directory.name, json.dumps(stats), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('initial',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    cv2.setRNGSeed(0)
    refine(args.directory,args.initial,args.output)

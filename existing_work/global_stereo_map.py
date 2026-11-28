"""Build stereo tracks across revisited views and jointly refine poses and landmarks."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from scipy.sparse import coo_matrix, diags, vstack

from bundle import optimize, read_keyframes, schur_step, skew, supported_views
from estimate import intrinsics, write_trajectory
from evaluate import read_trajectory
from multiview_refine import replenish
from stereo_retrack import stereo_points


def flow(source, target, source_xy, estimate):
    p = np.ascontiguousarray(source_xy, dtype=np.float32).reshape(-1, 1, 2)
    pred = np.ascontiguousarray(estimate, dtype=np.float32).reshape(-1, 1, 2)
    args = dict(winSize=(15, 15), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 18, .015))
    q, valid_q, error = cv2.calcOpticalFlowPyrLK(source, target, p, pred.copy(), **args)
    back, valid_back, _ = cv2.calcOpticalFlowPyrLK(target, source, q, p.copy(), **args)
    valid = (valid_q.ravel() > 0) & (valid_back.ravel() > 0)
    valid &= np.linalg.norm((back - p).reshape(-1, 2),axis=1) < .45
    q = q.reshape(-1, 2)
    valid &= np.linalg.norm(q - estimate,axis=1) < 15
    return q, valid, error.ravel()


def neighbors(anchor, centers, rotations):
    # The seed selects candidate views; only observed pixels constrain the fit.
    n = len(centers)
    nearby = set(range(max(0, anchor - 5), min(n, anchor + 6))) - {anchor}
    distance = np.linalg.norm(centers-centers[anchor],axis=1) + .23*np.linalg.norm(
        rotations-rotations[anchor],axis=(1,2))
    remote = []
    for k in np.argsort(distance):
        if abs(k-anchor) > 5 and all(abs(k-v) >= 3 for v in remote):
            remote.append(int(k))
            if len(remote) == 14:
                break
    return sorted(nearby.union(remote))


def measure_tracks(left, right, centers, rotations, kl, kr, baseline):
    xy_0 = np.empty((0,2), np.float32)
    xyz_all, cams, ids, measurements = [], [], [], []
    count, remote_observations = 0, 0
    foc = np.diag(kl)[:2]
    for anchor in sorted(set(range(0, len(left), 3)) | {len(left)-1}):
        corners = replenish(left[anchor], xy_0)
        idx, camera = stereo_points(left[anchor],right[anchor],corners,kl,kr,baseline)
        if len(idx) < 6:
            continue
        uv = corners[idx]
        ur = uv.copy()
        ur[:,0] -= foc[0]*baseline/camera[:,2]
        world = camera @ rotations[anchor].T + centers[anchor]
        landmarks = np.arange(count, count+len(idx))
        xyz_all.append(world)
        count += len(idx)
        obs = np.c_[uv, ur[:,0]]
        cams.append(np.full(len(uv), anchor))
        ids.append(landmarks)
        measurements.append(obs)
        for k in neighbors(anchor,centers,rotations):
            local = (world - centers[k]) @ rotations[k]
            depth = np.maximum(local[:,2],.03)
            pred = foc*local[:,:2]/depth[:,None] + kl[:2,2]
            right_pred = pred.copy()
            right_pred[:,0] -= foc[0]*baseline/depth
            h,w = left[k].shape
            keep = np.flatnonzero((local[:,2]>.07) & (right_pred[:,0]>8) &
                                  (pred[:,0]<w-8) & (pred[:,1]>8) & (pred[:,1]<h-8))
            if len(keep)<4:
                continue
            ql, good_l, err_l = flow(left[anchor],left[k],uv[keep],pred[keep])
            qr, good_r, err_r = flow(right[anchor],right[k],ur[keep],right_pred[keep])
            good = good_l & good_r & (np.abs(ql[:,1]-qr[:,1])<.6)
            good &= (ql[:,0]-qr[:,0] > 1.5) & (err_l<18.) & (err_r<18.)
            good &= np.abs((ql[:,0]-qr[:,0])-(pred[keep,0]-right_pred[keep,0])) < 4.
            if not good.any():
                continue
            kept = keep[good]
            measured = np.c_[ql[good,0], (ql[good,1]+qr[good,1]) * .5, qr[good,0]]
            cams.append(np.full(len(kept), k))
            ids.append(landmarks[kept])
            measurements.append(measured)
            if abs(k-anchor)>5:
                remote_observations += len(kept)
    if not xyz_all:
        raise ValueError('No measurable stereo landmarks')
    return (np.vstack(xyz_all), np.concatenate(cams), np.concatenate(ids),
            np.vstack(measurements), remote_observations)


def regularized_fit(r, t, xyz, cams, pts, obs, kl, baseline, keys):
    """Metric BA with uncertain relative pose measurements from the starting odometry."""
    n, m = len(r), len(obs)
    nvar = n*6 + len(xyz)*3
    start_r, start_t = r.copy(), t.copy()
    edges = [(i,j) for lag in (1,5,16) for i,j in zip(range(n-lag),range(lag,n))]
    a,b = np.array(edges).T
    mr = start_r[b] @ start_r[a].transpose(0,2,1)
    mt = start_t[b] - np.einsum('nij,nj->ni',mr,start_t[a])
    # These factors share a seed with the tracks. Treat them as a weak regularizer;
    # weighting by duration avoids treating every long edge like a new exact measurement.
    span = np.sqrt((keys[b]-keys[a])/5.)
    sigma = np.array([.0035]*3 + [.0025]*3)[None,:]*span[:,None]
    ident = np.broadcast_to(np.eye(6),(len(a),6,6)).copy()
    adj = np.zeros_like(ident)
    adj[:,:3,:3] = mr
    adj[:,3:,3:] = mr
    adj[:,3:,:3] = skew(mt) @ mr
    erows = np.broadcast_to(np.arange(6*len(a)).reshape(-1,6,1),(len(a),6,6)).ravel()
    ecols = np.broadcast_to(6*a[:,None,None]+np.arange(6),(len(a),6,6)).ravel()
    fcols = np.broadcast_to(6*b[:,None,None]+np.arange(6),(len(b),6,6)).ravel()
    edge_jac = coo_matrix((np.r_[(-adj/sigma[:,:,None]).ravel(),(ident/sigma[:,:,None]).ravel()],
                           (np.tile(erows,2),np.r_[ecols,fcols])),shape=(6*len(a),nvar)).tocsr()[:,6:]
    rbase = np.arange(3*m).reshape(m,3,1)
    vrows = np.r_[np.broadcast_to(rbase,(m,3,6)).ravel(),np.broadcast_to(rbase,(m,3,3)).ravel()]
    vcols = np.r_[np.broadcast_to(6*cams[:,None,None]+np.arange(6),(m,3,6)).ravel(),
                  np.broadcast_to(6*n+3*pts[:,None,None]+np.arange(3),(m,3,3)).ravel()]
    f = np.diag(kl)[:2]

    def residuals(rot,trans,points):
        cam = np.einsum('nij,nj->ni', rot[cams], points[pts]) + trans[cams]
        depth = np.maximum(cam[:,2], .03)
        proj = np.column_stack((f[0]*cam[:,0]/depth+kl[0,2],f[1]*cam[:,1]/depth+kl[1,2],
                                f[0]*(cam[:,0]-baseline)/depth+kl[0,2]))
        err = proj - obs
        rel = rot[b]@rot[a].transpose(0,2,1)
        delta = rel@mr.transpose(0,2,1)
        dt = trans[b]-np.einsum('nij,nj->ni',rel,trans[a])-np.einsum('nij,nj->ni',delta,mt)
        prior = (np.c_[Rotation.from_matrix(delta).as_rotvec(),dt]/sigma).ravel()
        loss = np.log1p((err**2).sum(axis=1)).sum() + np.sum(prior**2)
        return cam,depth,err,prior,loss

    damping = 1e-5
    first = None
    for step in range(8):
        cam, z, err, prior, cost = residuals(r,t,xyz)
        if first is None:
            first = float(cost)
        weights = 1/np.sqrt(1+(err**2).sum(axis=1))
        dp = np.zeros((m,3,3))
        dp[:,0,0], dp[:,1,1], dp[:,2,0] = f[0]/z,f[1]/z,f[0]/z
        dp[:,:,2] = -np.c_[f[0]*cam[:,0],f[1]*cam[:,1],f[0]*(cam[:,0]-baseline)]/z[:,None]**2
        dp *= weights[:,None,None]
        jp = np.concatenate((-dp@skew(cam),dp),axis=2)
        jx = dp@r[cams]
        visual = coo_matrix((np.r_[jp.ravel(),jx.ravel()],(vrows,vcols)),shape=(3*m,nvar)).tocsr()[:,6:]
        jac = vstack([visual,edge_jac],format='csr')
        jac.eliminate_zeros()
        lhs = (jac.T@jac).tocsc()
        rhs = -jac.T@np.r_[(err*weights[:,None]).ravel(),prior]
        delta = schur_step(lhs+diags(damping*np.maximum(lhs.diagonal(),1)),rhs,6*(n-1))
        dc = np.r_[np.zeros(6),delta[:6*(n-1)]].reshape(n,6)
        change = Rotation.from_rotvec(dc[:,:3]).as_matrix()
        next_r = change@r
        next_t = np.einsum('nij,nj->ni',change,t)+dc[:,3:]
        next_xyz = xyz+delta[6*(n-1):].reshape(-1,3)
        new_cost = residuals(next_r,next_t,next_xyz)[-1]
        if new_cost < cost:
            r,t,xyz = next_r,next_t,next_xyz
            if cost-new_cost < 1e-5*cost:
                break
            damping = max(1e-9,damping/4)
        else:
            damping *= 10
    return r,t,dict(initial_robust_cost=first,final_robust_cost=float(residuals(r,t,xyz)[-1]),
                    iterations=step+1,seed_edges=len(a))


def refine(directory, initial_file, out_file, stride, use_prior):
    trajectory = read_trajectory(initial_file)
    stamps = (directory/'timestamps.csv').read_text(encoding='utf-8-sig').splitlines()[1:]
    if not np.array_equal(trajectory[:,0], np.asarray(stamps,float)):
        raise ValueError('Pose and image timestamps differ')
    cfg = json.loads((directory/'calibration.json').read_text(encoding='utf-8-sig'))
    kl,kr = intrinsics(cfg['left']),intrinsics(cfg['right'])
    baseline = cfg['baseline_m']
    if stride < 1:
        raise ValueError('Invalid keyframe stride')
    keys = np.unique(np.r_[np.arange(0,len(trajectory),stride),len(trajectory)-1])
    left,right = read_keyframes(directory,set(keys),len(trajectory),cfg)
    original = Rotation.from_quat(trajectory[:,4:])
    rotations = original[keys].as_matrix()
    centers = trajectory[keys,1:4]
    xyz,cams,pts,obs,remote = measure_tracks(left,right,centers,rotations,kl,kr,baseline)
    del left, right
    track_count = np.bincount(pts,minlength=len(xyz))
    good = track_count[pts] >= 3
    cams,pts,obs = cams[good],pts[good],obs[good]
    stereo = np.ones(len(obs), bool)
    active, mask = supported_views(len(keys),len(xyz),cams,pts,stereo)
    if len(active)<2:
        write_trajectory(out_file,stamps,trajectory[:,1:])
        return dict(fallback='insufficient connected views')
    used, pts = np.unique(pts[mask],return_inverse=True)
    cams = np.searchsorted(active,cams[mask])
    obs, stereo = obs[mask], stereo[mask]
    keys, centers = keys[active], centers[active]
    r = rotations[active].transpose(0,2,1)
    t = -np.einsum('nij,nj->ni', r, centers)
    if use_prior:
        r,t,stats = regularized_fit(r,t,xyz[used],cams,pts,obs,kl,baseline,keys)
    else:
        r,t,stats = optimize(r,t,xyz[used],cams,pts,obs,stereo,kl,kr,baseline)
    new_rotation = Rotation.from_matrix(r.transpose(0,2,1))
    delta = new_rotation * original[keys].inv()
    new_position = -new_rotation.apply(t)
    # Interpolate world-frame corrections, retaining the seed's per-frame timing.
    change_t = new_position - delta.apply(centers)
    times = trajectory[:,0]
    change = Slerp(times[keys],delta)(np.clip(times,times[keys[0]],times[keys[-1]]))
    offset = np.column_stack([np.interp(times,times[keys],v) for v in change_t.T])
    pose = np.c_[change.apply(trajectory[:,1:4]) + offset, (change*original).as_quat()]
    write_trajectory(out_file,stamps,pose)
    stats.update(keyframes=len(active), points=len(used), observations=len(obs),
                 remote_observations_before_filter=remote,
                 median_track_length=float(np.median(np.bincount(pts))))
    return stats


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for arg in ('directory','initial','output'):
        cli.add_argument(arg,type=Path)
    cli.add_argument('--stride',type=int,default=5)
    cli.add_argument('--seed-edges',action='store_true')
    args=cli.parse_args()
    cv2.setNumThreads(2)
    cv2.setRNGSeed(0)
    stats=refine(args.directory,args.initial,args.output,args.stride,args.seed_edges)
    args.output.with_suffix('.json').write_text(json.dumps(stats,indent=2)+'\n',encoding='utf-8')
    print(args.directory.name,stats,flush=True)

"""Refine an initial camera trajectory from stereo landmarks and symmetric image windows.

Each anchor point is triangulated in its own camera. The current camera poses
predict its pixel in previous and future frames, where forward/backward patch
tracking measures a fresh correspondence. Each pass fits all poses in one
system and saves them before rematching. Optional disparity updates refine
anchor depths from all views in the current window under a stereo prior.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from bundle import read_keyframes, skew
from estimate import intrinsics, write_trajectory
from evaluate import read_trajectory
from stereo_retrack import stereo_points


def sample_corners(image):
    height, width = image.shape
    result = []
    for y0, y1 in zip(np.linspace(0,height,6,dtype=int)[:-1],np.linspace(0,height,6,dtype=int)[1:]):
        for x0, x1 in zip(np.linspace(0,width,9,dtype=int)[:-1],np.linspace(0,width,9,dtype=int)[1:]):
            found = cv2.goodFeaturesToTrack(image[y0:y1,x0:x1],4,.012,8,blockSize=5)
            if found is not None:
                result.append(found.reshape(-1,2) + np.float32([x0,y0]))
    if not result:
        return np.empty((0,2),np.float32)
    return cv2.cornerSubPix(image,np.vstack(result),(3,3),(-1,-1),
                            (cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,20,.01))


def measure_edge(source, target, uv, local, rotation, translation, k, pyramid_level):
    """Return anchor indices and independently tracked target pixels."""
    camera = local @ rotation.T + translation
    uv_pred = camera[:,:2]/np.maximum(camera[:,2:],.02)*np.diag(k)[:2]+k[:2,2]
    h,w = target.shape
    good = ((camera[:,2]>.06)&(uv_pred[:,0]>8)&(uv_pred[:,0]<w-8)
            &(uv_pred[:,1]>8)&(uv_pred[:,1]<h-8))
    if np.count_nonzero(good)<8:
        return None
    p, predicted = uv[good], uv_pred[good].astype(np.float32)
    settings = dict(winSize=(13,13),maxLevel=pyramid_level, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                    criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS,12,.015))
    observed, status, brightness = cv2.calcOpticalFlowPyrLK(source,target,p,predicted.copy(),**settings)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(target,source,observed,p.copy(),**settings)
    keep = ((status.ravel()>0)&(reverse.ravel()>0)&(brightness.ravel()<12.)
            &(np.linalg.norm(back-p,axis=1)<.5)&(np.linalg.norm(observed-predicted,axis=1)<7.))
    if keep.sum() < 8:
        return None
    return np.flatnonzero(good)[keep], observed[keep]


def projection_terms(anchor, rotation, translation, observation, k):
    cam = anchor @ rotation.T + translation
    residual = cam[:,:2]/cam[:,2:] * np.diag(k)[:2] + k[:2,2] - observation
    # Derivative of the two rectified pixel coordinates with respect to camera XYZ.
    d = k[[0,1],[0,1]]/cam[:,2:]
    proj = np.zeros((len(cam),2,3))
    proj[:,0,0],proj[:,1,1] = d.T
    proj[:,:,2] = -d*cam[:,:2]/cam[:,2:]
    return cam,residual,proj


def edge_normal(anchor, rotation, translation, observation, k):
    """Pairwise normal blocks for camera-local translations and right rotation increments."""
    cam,residual,proj = projection_terms(anchor,rotation,translation,observation,k)
    ja = np.concatenate((proj@rotation,-proj@rotation@skew(anchor)),axis=2)
    jb = np.concatenate((-proj,proj@skew(cam)),axis=2)
    # Independent directional transfer, with a bounded influence per observation.
    weight = (1+np.sum(residual**2,axis=1)/.65**2)**-.5
    a = (ja*weight[:,None,None]).reshape(-1,6)
    b = (jb*weight[:,None,None]).reshape(-1,6)
    e = (residual*weight[:,None]).ravel()
    return a.T@a, a.T@b, b.T@b, -a.T@e, -b.T@e, len(cam)


def revisit_frames(i,centers,rotations):
    # Prefer overlapping views with similar orientation. Exclude adjacent times already seen.
    index = np.arange(len(centers))
    distance = np.linalg.norm(centers-centers[i],axis=1)
    angle = Rotation.from_matrix(rotations[i].T@rotations).magnitude()
    eligible = (distance<.45)&(angle<.65)&(abs(index-i)>24)
    selected = []
    for before in (True,False):
        choices = np.flatnonzero(eligible & ((index<i)==before))
        for j in choices[np.argsort((distance+.30*angle)[choices])]:
            if all(abs(j-other)>20 for other in selected):
                selected.append(int(j))
                if sum((other<i)==before for other in selected)==2:
                    break
    return selected


def improve_depth(local, measurements, k, focal_baseline):
    # For a point on a known anchor ray, disparity alone parameterizes depth.
    # The source stereo observation stays as a prior during the across-view update.
    disparity = focal_baseline / local[:,2]
    information = np.full(len(local),(.5/.4)**2)
    rhs = np.zeros(len(local))
    for _,r,t,ids,observed in measurements:
        _,err,jac = projection_terms(local[ids],r,t,observed,k)
        derivative = (jac@t[:,None]).squeeze(-1)/disparity[ids,None]
        weight = 1/(1+np.sum(err**2,axis=1)/.65**2)
        information[ids] += weight*np.sum(derivative**2,axis=1)
        rhs[ids] -= weight*np.sum(derivative*err,axis=1)
    limit = np.minimum(1.,.15*disparity)
    step = np.clip(rhs/information,-limit,limit)
    return local * (disparity / (disparity+step))[:,None]


def refine_level(images, features, centers, rotations, seed_pos, seed_rot, offsets, k,
                 focal_baseline, revisit=False, refine_depth=False):
    count = len(centers)
    diagonal = np.zeros((count,6,6))
    rhs = np.zeros((count,6))
    cross = {}
    support = np.zeros(count,int)
    for i,(uv,local) in enumerate(features):
        neighbors = [j for step in offsets for j in (i-step,i+step) if 0<=j<count]
        if revisit:
            neighbors.extend(j for j in revisit_frames(i,centers,rotations) if j not in neighbors)
        found = []
        for j in neighbors:
            rel_r = rotations[j].T @ rotations[i]
            rel_t = rotations[j].T @ (centers[i]-centers[j])
            result = measure_edge(images[i],images[j],uv,local,rel_r,rel_t,k,int(abs(j-i)>3))
            if result is None:
                continue
            ids,observed = result
            if abs(j-i)>24 and (len(ids)<15 or min(np.ptp(observed,axis=0))<90):
                continue
            found.append((j,rel_r,rel_t,ids,observed))
        xyz = improve_depth(local,found,k,focal_baseline) if refine_depth else local
        for j,r,t,ids,observed in found:
            aa,ab,bb,va,vb,n = edge_normal(xyz[ids],r,t,observed,k)
            diagonal[i] += aa
            diagonal[j] += bb
            rhs[i] += va
            rhs[j] += vb
            key = (i,j) if i<j else (j,i)
            block = ab if i<j else ab.T
            if key in cross:
                cross[key] += block
            else:
                cross[key] = block.copy()
            support[i] += n
            support[j] += n

    # A weak per-pose seed prior keeps low-frequency information from the original
    # stereo graph where a short temporal window alone cannot observe long-term drift.
    reg = 1/np.array([.004]*3 + [np.deg2rad(.45)]*3)**2
    correction = np.empty_like(rhs)
    correction[:,:3] = np.einsum('nji,nj->ni',rotations,seed_pos-centers)
    correction[:,3:] = Rotation.from_matrix(rotations.transpose(0,2,1)@seed_rot).as_rotvec()
    diagonal += np.diag(reg)
    rhs += reg*correction
    rows,cols,values = [],[],[]
    def add_blocks(first, second, blocks):
        rows.append(np.broadcast_to(6*first[:,None,None]+np.arange(6)[None,:,None],blocks.shape).ravel())
        cols.append(np.broadcast_to(6*second[:,None,None]+np.arange(6)[None,None,:],blocks.shape).ravel())
        values.append(blocks.ravel())
    all_frames = np.arange(count)
    add_blocks(all_frames,all_frames,diagonal)
    if cross:
        a,b = np.array(list(cross)).T
        blocks = np.asarray(list(cross.values()))
        add_blocks(a,b,blocks)
        add_blocks(b,a,blocks.transpose(0,2,1))
    mat = coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),
                     shape=(count*6,count*6)).tocsc()
    delta = spsolve(mat,rhs.ravel()).reshape(-1,6)
    if not np.isfinite(delta).all():
        raise ValueError('Non-finite window update')
    new_pos = centers + np.einsum('nij,nj->ni',rotations,delta[:,:3])
    new_rot = rotations @ Rotation.from_rotvec(delta[:,3:]).as_matrix()
    return new_pos,new_rot,dict(directed_matches=int(support.sum()//2),
                               min_frame_support=int(support.min()), median_frame_support=float(np.median(support)),
                               median_delta_mm=float(np.median(np.linalg.norm(delta[:,:3],axis=1))*1000))


def run(directory, seed, output, levels, revisit, refine_depth):
    times = (directory/'timestamps.csv').read_text(encoding='utf-8-sig').splitlines()[1:]
    initial = read_trajectory(seed)
    if not np.array_equal(initial[:,0],np.asarray(times,float)):
        raise ValueError('Seed timestamps do not match the recording')
    cfg = json.loads((directory/'calibration.json').read_text(encoding='utf-8-sig'))
    kl,kr = intrinsics(cfg['left']),intrinsics(cfg['right'])
    left,right = read_keyframes(directory,set(range(len(times))),len(times),cfg)
    features = []
    for a,b in zip(left,right):
        uv = sample_corners(a)
        ids,xyz = stereo_points(a,b,uv,kl,kr,cfg['baseline_m'])
        features.append((uv[ids],xyz))
    del right
    seed_pos = initial[:,1:4]
    seed_rot = Rotation.from_quat(initial[:,4:]).as_matrix()
    pos,rot = seed_pos,seed_rot
    report = []
    for level,offsets in enumerate(levels,1):
        pos,rot,stats = refine_level(left,features,pos,rot,seed_pos,seed_rot,offsets,kl,
                                     kl[0,0]*cfg['baseline_m'],revisit,refine_depth)
        report.append(dict(level=level, offsets=offsets, revisits=revisit,refine_depth=refine_depth,**stats))
        write_trajectory(output/f'level{level}'/(directory.name+'.txt'),times,
                         np.c_[pos,Rotation.from_matrix(rot).as_quat()])
    (output/(directory.name+'.json')).write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(directory.name,[(r['level'],r['directed_matches']) for r in report],flush=True)


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('dataset',type=Path)
    cli.add_argument('seeds',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('sequences',nargs='+')
    cli.add_argument('--levels',default='1,2,3;1,2,3;2,6,12',
                     help='Past and future frame offsets per refinement iteration')
    cli.add_argument('--revisits',action='store_true',help='Reobserve landmarks at up to four past/future overlapping viewpoints')
    cli.add_argument('--refine-depth',action='store_true',help='Update landmark disparities from all supporting views within each window')
    args=cli.parse_args()
    cv2.setNumThreads(1)
    levels=[tuple(int(x) for x in group.split(',')) for group in args.levels.split(';')]
    if any(not offsets or any(x<1 for x in offsets) or len(set(offsets))!=len(offsets) for offsets in levels):
        cli.error('Expected distinct positive frame offsets in each level')
    for name in args.sequences:
        run(args.dataset/name,args.seeds/(name+'.txt'),args.output,levels,args.revisits,args.refine_depth)

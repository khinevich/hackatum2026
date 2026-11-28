"""Refine calibrated stereo VO using multi-keyframe flow and epipolar patch stereo."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from bundle import optimize, projected_match, read_keyframes, supported_views
from estimate import LK, intrinsics, write_trajectory
from evaluate import read_trajectory


def epipolar_stereo(left, right, uv, kl, kr):
    """Search the epipolar row directly, including disparities missed by zero-seeded flow."""
    h, w = left.shape
    focal_ratio = kr[0, 0] / kl[0, 0]
    if not np.isclose(focal_ratio, 1, atol=1e-5) or not np.isclose(kl[1, 1], kr[1, 1], atol=1e-5):
        raise ValueError('Patch stereo requires equal rectified focal lengths')
    principal_delta = kr[:2, 2] - kl[:2, 2]
    right_x = np.full(len(uv), np.nan)
    radius = 5
    for i, (x, y) in enumerate(uv):
        center_x, center_y = np.array([x, y]) + principal_delta
        if min(x, y, center_y, w-1-x, h-1-y, h-1-center_y) <= radius+1:
            continue
        max_disp = min(192, int(center_x)-radius-1)
        if max_disp < 5 or center_x >= w-radius:
            continue
        patch = cv2.getRectSubPix(left, (11, 11), (float(x), float(y)))
        if patch.std() < 2.:
            continue
        band = cv2.getRectSubPix(right, (11+max_disp, 11),
                                  (float(center_x-max_disp/2), float(center_y)))
        score = cv2.matchTemplate(band, patch, cv2.TM_CCOEFF_NORMED)[0]
        j = int(np.argmax(score))
        if j == 0 or j >= len(score)-1 or score[j] < .87:
            continue
        alternatives = np.r_[score[:max(j-3, 0)], score[j+4:]]
        if len(alternatives) and score[j] - alternatives.max() < .045:
            continue
        before, peak, after = score[j-1:j+2]
        curvature = 2*peak - before - after
        if curvature < .002:
            continue
        subpixel = .5 * (after-before) / curvature
        disparity = max_disp-j-subpixel
        if disparity > 1.25:
            right_x[i] = center_x - disparity
    return right_x


def replenish(image, tracked):
    mask = np.full(image.shape, 255, dtype=np.uint8)
    for (x, y) in np.rint(tracked).astype(int):
        cv2.circle(mask, (x, y), 7, 0, -1)
    h, w = image.shape
    candidates = []
    for y0, y1 in zip(np.linspace(0,h,6,dtype=int)[:-1],np.linspace(0,h,6,dtype=int)[1:]):
        for x0, x1 in zip(np.linspace(0,w,9,dtype=int)[:-1],np.linspace(0,w,9,dtype=int)[1:]):
            present = ((tracked[:,0] >= x0) & (tracked[:,0] < x1) &
                       (tracked[:,1] >= y0) & (tracked[:,1] < y1)).sum()
            room = 10 - present
            if room > 0:
                pts = cv2.goodFeaturesToTrack(image[y0:y1,x0:x1], int(room), .007, 8,
                                              mask=mask[y0:y1,x0:x1], blockSize=5)
                if pts is not None:
                    candidates.append(pts.reshape(-1, 2) + np.float32([x0, y0]))
    if not candidates:
        return np.empty((0, 2), np.float32)
    pts = np.vstack(candidates)
    return cv2.cornerSubPix(image, pts, (3,3), (-1,-1), LK['criteria'])


def project(xyz, rot, center, k):
    camera = (xyz-center) @ rot
    return camera[:, :2] / np.maximum(camera[:, 2:], .03) * [k[0,0],k[1,1]] + k[:2,2]


def sift_tracks(left, right, rotations, centers, kl, kr, baseline):
    """Merge independently detected features across nearby times and repeated viewpoints."""
    detector = cv2.SIFT_create(nfeatures=900,contrastThreshold=.015)
    equalize = cv2.createCLAHE(2., (8,8))
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    starts = [0]
    descriptors, pixels, ur, depths = [], [], [], []
    for frame, stereo in zip(left,right):
        features, desc = detector.detectAndCompute(equalize.apply(frame),None)
        p = np.asarray([f.pt for f in features],np.float32).reshape(-1,2)
        other = epipolar_stereo(frame,stereo,p,kl,kr)
        depth = baseline/((p[:,0]-kl[0,2])/kl[0,0] - (other-kr[0,2])/kr[0,0])
        xyz = np.c_[(p-kl[:2,2])/[kl[0,0],kl[1,1]]*depth[:,None], depth]
        descriptors.append(desc)
        pixels.append(p)
        depths.append(xyz)
        ur.append(other)
        starts.append(starts[-1]+len(p))
    parents = np.arange(starts[-1])
    members = {}
    def representative(x):
        while parents[x] != x:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    for i in range(1,len(left)):
        if len(pixels[i]) < 2:
            continue
        candidates = {i-d for d in (1,2,4,8,16) if i>=d}
        distant = np.arange(0,i-12,2)
        if len(distant):
            dist = np.linalg.norm(centers[distant]-centers[i],axis=1) + .25*np.linalg.norm(
                rotations[distant]-rotations[i],axis=(1,2))
            candidates.update(distant[np.argsort(dist)[:3]])
        for j in sorted(candidates,reverse=True):
            if len(pixels[j]) < 12:
                continue
            pairs = matcher.knnMatch(descriptors[j], descriptors[i], k=2)
            ranked = sorted((m for m,n in pairs if m.distance < .75*n.distance),key=lambda m:m.distance)
            if len(ranked)<12:
                continue
            unique = {}
            for m in ranked:
                unique.setdefault(m.trainIdx,m.queryIdx)
            dst = np.fromiter(unique.keys(),int)
            src = np.fromiter(unique.values(),int)
            available = np.isfinite(ur[j][src])
            if available.sum()<10:
                continue
            xyz = depths[j][src[available]]
            image = pixels[i][dst[available]]
            ok,rv,tv,idx = cv2.solvePnPRansac(xyz,image,kl,None,iterationsCount=140,
                reprojectionError=2.,confidence=.999,flags=cv2.SOLVEPNP_AP3P)
            if not ok or idx is None or len(idx) < max(8,.4*len(xyz)):
                continue
            # Stereo-supported link verification keeps projectively plausible
            # but metrically inconsistent loop closures out of the track graph.
            for a,b in zip(src[available][idx.ravel()],dst[available][idx.ravel()]):
                x, y = representative(starts[j]+a),representative(starts[i]+b)
                if x == y:
                    continue
                first, second = members.get(x,{j}),members.get(y,{i})
                if first & second:
                    continue
                if len(first) < len(second):
                    x,y,first,second = y,x,second,first
                parents[y] = x
                members[x] = first | second
                members.pop(y,None)
    groups = {}
    for frame,coords in enumerate(pixels):
        for local in range(len(coords)):
            idx = starts[frame]+local
            root = representative(idx)
            if root in members and len(members[root])>=3:
                groups.setdefault(root,[]).append((frame,local))
    world, imgs, ids, obs, stereo_flags = [],[],[],[],[]
    for track in groups.values():
        valid = [depths[f][k] @ rotations[f].T + centers[f] for f,k in track if np.isfinite(ur[f][k])]
        if not valid:
            continue
        ix = len(world)
        world.append(np.median(valid,axis=0))
        for f,k in track:
            u = ur[f][k]
            imgs.append(f)
            ids.append(ix)
            obs.append([*pixels[f][k],u if np.isfinite(u) else 0])
            stereo_flags.append(np.isfinite(u))
    return (np.asarray(world).reshape(-1,3),np.array(imgs,int),np.array(ids,int),
            np.asarray(obs).reshape(-1,3),np.array(stereo_flags,bool))


def observe(left, right, rotations, centers, kl, kr, baseline, multi_flow):
    points = np.empty((0, 3))
    histories, observations = [], []
    ids = np.empty(0, int)
    uv = np.empty((0, 2), np.float32)
    redetected = 0
    for i, image in enumerate(left):
        if i and len(ids):
            pred = project(points[ids], rotations[i], centers[i], kl)
            uv, ok = projected_match(left[i-1], image, uv, pred)
            ids, uv = ids[ok], uv[ok]
            # Match from earlier observations as well, with the short-term flow as
            # the initial estimate. This bounds accumulation of small patch shifts.
            if multi_flow:
                for lag in (3, 9):
                    if i < lag or not len(ids):
                        break
                    old_ids, old_uv = histories[i-lag]
                    _, active, old = np.intersect1d(ids, old_ids, return_indices=True)
                    if not len(active):
                        continue
                    refined, good = projected_match(left[i-lag], image, old_uv[old], uv[active])
                    good &= np.linalg.norm(refined-uv[active], axis=1) < 2.
                    uv[active[good]] = refined[good]

        if multi_flow and i >= 15:
            # Reobserve lost landmarks on revisiting a view. A local consensus
            # guards against patch aliases at similar-looking positions.
            prior = np.arange(0, i-12, 3)
            distance = np.linalg.norm(centers[prior]-centers[i],axis=1) + .3*np.linalg.norm(
                rotations[prior]-rotations[i],axis=(1,2))
            for a in prior[np.argsort(distance)[:2]]:
                old_ids, old_uv = histories[a]
                missing = ~np.isin(old_ids, ids)
                old_ids, old_uv = old_ids[missing], old_uv[missing]
                if len(old_ids) < 12:
                    continue
                pred = project(points[old_ids], rotations[i], centers[i], kl)
                h,w = image.shape
                inside = (pred[:,0]>7) & (pred[:,0]<w-7) & (pred[:,1]>7) & (pred[:,1]<h-7)
                old_ids, old_uv, pred = old_ids[inside], old_uv[inside], pred[inside]
                if len(old_ids) < 12:
                    continue
                q, good = projected_match(left[a], image, old_uv, pred)
                good &= np.linalg.norm(q-pred, axis=1) < 24
                old_ids, q = old_ids[good], q[good]
                if len(q) < 12:
                    continue
                ok, _, _, inliers = cv2.solvePnPRansac(
                    points[old_ids], q, kl, None, reprojectionError=2.5, iterationsCount=100,
                    confidence=.995, flags=cv2.SOLVEPNP_AP3P)
                if not ok or inliers is None or len(inliers) < max(10, .45*len(q)):
                    continue
                keep = inliers.ravel()
                if min(np.ptp(q[keep],axis=0)) < 45:
                    continue
                occupied = np.zeros(image.shape, np.uint8)
                for x,y in np.rint(uv).astype(int):
                    cv2.circle(occupied, (x,y), 6, 1, -1)
                additions = []
                for j in keep:
                    x,y = np.rint(q[j]).astype(int)
                    if not occupied[y,x]:
                        additions.append(j)
                        cv2.circle(occupied, (x,y), 6, 1, -1)
                ids = np.r_[ids,old_ids[additions]]
                uv = np.vstack([uv,q[additions]])
                redetected += len(additions)

        new = replenish(image, uv)
        xy = np.vstack([uv, new])
        ur = epipolar_stereo(image, right[i], xy, kl, kr)
        new_good = np.isfinite(ur[len(uv):])
        new_ur = ur[len(uv):][new_good]
        new = new[new_good]
        if len(new):
            depth = baseline / ((new[:,0]-kl[0,2])/kl[0,0]-(new_ur-kr[0,2])/kr[0,0])
            cam = np.c_[(new-kl[:2,2])/[kl[0,0],kl[1,1]] * depth[:,None], depth]
            ids = np.r_[ids,np.arange(len(points),len(points)+len(new))]
            points = np.vstack([points, cam @ rotations[i].T + centers[i]])
        ur = np.r_[ur[:len(uv)], new_ur]
        uv = np.vstack([uv,new])
        histories.append((ids.copy(), uv.copy()))
        valid = np.isfinite(ur)
        observations.append((np.full(len(ids),i),ids.copy(),np.c_[uv,np.where(valid,ur,0.)],valid))
    cams, ids, measurements, stereo = (np.concatenate(blocks) for blocks in zip(*observations))
    return points, cams, ids, measurements, stereo, redetected


def refine(directory, initial_path, output, stride, multi_flow, use_sift):
    stamps = (directory/'timestamps.csv').read_text(encoding='utf-8-sig').splitlines()[1:]
    initial = read_trajectory(initial_path)
    times = initial[:,0]
    if not np.array_equal(times, np.asarray(stamps,float)):
        raise ValueError('Initial timestamps differ from the video timestamps')
    if stride < 1:
        raise ValueError('Keyframe stride must be positive')
    cfg = json.loads((directory/'calibration.json').read_text(encoding='utf-8-sig'))
    kl,kr = intrinsics(cfg['left']),intrinsics(cfg['right'])
    keys = np.unique(np.r_[np.arange(0,len(stamps),stride),len(stamps)-1])
    positions = initial[:,1:4]
    orientations = Rotation.from_quat(initial[:,4:])
    rotations = orientations[keys].as_matrix()
    left,right = read_keyframes(directory,set(keys),len(stamps),cfg)
    points,cams,ids,obs,stereo,recovered = observe(
        left,right,rotations,positions[keys],kl,kr,cfg['baseline_m'],multi_flow)
    sift_count = 0
    if use_sift:
        xyz,cam,idx,meas,meas_stereo = sift_tracks(left,right,rotations,positions[keys],kl,kr,cfg['baseline_m'])
        sift_count = len(xyz)
        ids = np.r_[ids,idx+len(points)]
        points = np.vstack([points,xyz])
        cams = np.r_[cams,cam]
        obs = np.vstack([obs,meas])
        stereo = np.r_[stereo,meas_stereo]
    del left, right
    good, keep = supported_views(len(keys),len(points),cams,ids,stereo)
    report = {'stride':stride,'multi_flow': multi_flow,'accepted_keyframes':keys[good].tolist(),
              'redetected_observations':recovered,'sift_landmarks':sift_count}
    if len(good) < 2:
        write_trajectory(output,stamps,initial[:,1:])
        return {**report,'fallback':'initial'}
    points_used, ids = np.unique(ids[keep],return_inverse=True)
    cams = np.searchsorted(good,cams[keep])
    obs,stereo = obs[keep],stereo[keep]
    source_rot = rotations[good]
    r = source_rot.transpose(0,2,1)
    keys = keys[good]
    t = -np.einsum('nij,nj->ni',r,positions[keys])
    rot_cw,t,stats = optimize(r,t,points[points_used],cams,ids,obs,stereo,kl,kr,cfg['baseline_m'])
    new_rot = Rotation.from_matrix(rot_cw.transpose(0,2,1))
    centers = -new_rot.apply(t)
    delta = new_rot * orientations[keys].inv()
    key_offsets = centers - delta.apply(positions[keys])
    offset = np.column_stack([np.interp(times,times[keys],x) for x in key_offsets.T])
    interpolated = Slerp(times[keys],delta)(np.clip(times,times[keys[0]],times[keys[-1]]))
    trajectory = np.c_[interpolated.apply(positions)+offset,(interpolated*orientations).as_quat()]
    write_trajectory(output,stamps,trajectory)
    return {**report, **stats, 'landmarks':len(points_used),'observations':len(obs),
            'stereo_observations':int(stereo.sum()),
            'keyframe_observations':np.bincount(cams,minlength=len(keys)).tolist()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('initial', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--stride', type=int, default=5)
    parser.add_argument('--short-flow', action='store_true', help='Disable multi-keyframe flow and revisits')
    parser.add_argument('--sift', action='store_true',help='Add stereo-verified descriptor tracks across keyframes')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    cv2.setRNGSeed(0)
    result = refine(args.directory,args.initial,args.output,args.stride,not args.short_flow,args.sift)
    args.output.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(args.directory.name, {k:v for k,v in result.items() if not isinstance(v,list)}, flush=True)

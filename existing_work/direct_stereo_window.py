"""Offline symmetric photometric pose refinement with fixed measured stereo depths."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.sparse import bsr_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation, Slerp

from bundle import read_keyframes
from estimate import intrinsics, write_trajectory
from evaluate import read_trajectory


@dataclass
class View:
    xyz: np.ndarray
    values: np.ndarray
    image: np.ndarray
    gx: np.ndarray
    gy: np.ndarray
    coarse_disparity: np.ndarray


def sample(image, x, y):
    if not x.size:
        return np.empty(0,dtype=image.dtype)
    shape = (-1,1) if x.ndim == 1 else x.shape
    return cv2.remap(image, x.astype(np.float32).reshape(shape),
                     y.astype(np.float32).reshape(shape), cv2.INTER_LINEAR).ravel()


def measure_view(left, right, k, baseline, stereo, surface_only=False):
    a, b = [cv2.resize(im, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
            for im in (left, right)]
    coarse = stereo.compute(a,b).astype(np.float32) / 8.
    reverse = stereo.compute(np.fliplr(b).copy(), np.fliplr(a).copy())[:,::-1].copy().astype(np.float32) / 8.
    # High-pass intensity tolerates slow illumination changes across the field.
    smooth = cv2.GaussianBlur(left.astype(np.float32), (0,0), .8)
    image = smooth - cv2.GaussianBlur(smooth, (0,0), 5.)
    gx = cv2.Sobel(image, cv2.CV_32F, 1,0, ksize=3, scale=1/8)
    gy = cv2.Sobel(image, cv2.CV_32F, 0,1, ksize=3, scale=1/8)
    strength = gx*gx + gy*gy
    h,w = left.shape
    tile = 14
    yy,xx = np.mgrid[8:h-tile-8:tile, 8:w-tile-8:tile]
    tiles = np.lib.stride_tricks.sliding_window_view(strength,(tile,tile))[yy,xx]
    best = np.argmax(tiles.reshape(-1,tile*tile), axis=1)
    y, x = yy.ravel()+best//tile, xx.ravel()+best%tile
    # Half-size pixel centers correspond to (2u+0.5, 2v+0.5) in the full image.
    cx,cy = (x-.5)*.5,(y-.5)*.5
    disp = sample(coarse,cx,cy)
    reciprocal = sample(reverse,cx-disp*.5,cy)
    ok = (disp>2) & (np.abs(reciprocal-disp)<1.8) & (strength[y,x]>2.2) & (x-disp>7)
    if surface_only:
        # A patch at a depth jump may mix pixels from two different scene surfaces.
        for vx,vy in ((-2,0),(2,0),(0,-2),(0,2)):
            neighbor = sample(coarse,cx+vx,cy+vy)
            ok &= np.abs(neighbor-disp) < np.maximum(1.4,.045*disp)
    y,x,disp = y[ok],x[ok],disp[ok]
    # Refine the disparity at full resolution against the same small patch.
    oy,ox = np.mgrid[-3:4:2,-3:4:2]
    px,py = x[:,None]+ox.ravel(),y[:,None]+oy.ravel()
    patch = left[py,px].astype(float)
    patch -= patch.mean(axis=1,keepdims=True)
    tested = np.arange(-3,4)
    corr = np.empty((len(x),len(tested)))
    for j, shift in enumerate(tested):
        other = sample(right,px-disp[:,None]-shift,py).reshape(px.shape).astype(float)
        other -= other.mean(axis=1,keepdims=True)
        corr[:,j] = np.sum(patch*other,axis=1) / np.maximum(1.,np.sqrt(
            np.sum(patch*patch,axis=1)*np.sum(other*other,axis=1)))
    peak = np.argmax(corr,axis=1)
    rows = np.arange(len(peak))
    valid = (peak>0) & (peak<len(tested)-1) & (corr[rows,peak]>.87)
    col = np.clip(peak,1,len(tested)-2)
    before,middle,after = corr[rows,col-1],corr[rows,col],corr[rows,col+1]
    bend = 2*middle-before-after
    disp = disp + tested[col] + np.clip(.5*(after-before)/np.maximum(1e-6,bend),-.5,.5)
    valid &= (bend>.002) & (disp>2.)
    y,x,disp = y[valid],x[valid],disp[valid]
    depth = k[0,0]*baseline/disp
    xyz = np.column_stack(((x-k[0,2])*depth/k[0,0], (y-k[1,2])*depth/k[1,1], depth))
    return View(xyz, image[y,x], image, gx, gy, coarse)


def linearize(source, target, relative, translation, k, baseline):
    point = source.xyz @ relative.T + translation
    z = np.maximum(point[:,2],.01)
    x = point[:,0]*k[0,0]/z+k[0,2]
    y = point[:,1]*k[1,1]/z+k[1,2]
    h,w = target.image.shape
    disp = sample(target.coarse_disparity,(x-.5)*.5,(y-.5)*.5)
    expected = k[0,0]*baseline/z
    keep = (x>4)&(x<w-5)&(y>4)&(y<h-5)&(point[:,2]>.06)
    keep &= (disp>1)&(np.abs(disp-expected)<np.maximum(2.1,.09*expected))
    if keep.sum()<30:
        return None
    x,y,z,point = x[keep],y[keep],z[keep],point[keep]
    residual = (sample(target.image,x,y)-source.values[keep]).astype(float)
    dx = sample(target.gx,x,y)*k[0,0]/z
    dy = sample(target.gy,x,y)*k[1,1]/z
    grad = np.column_stack((dx,dy,-(dx*point[:,0]+dy*point[:,1])/z))
    source_grad = grad @ relative
    jac = np.column_stack((source_grad,np.cross(source.xyz[keep],source_grad),
                           -grad,np.cross(grad,point)))
    scale = max(2.,1.4826*float(np.median(np.abs(residual-np.median(residual)))))
    robust = 1 / (scale*np.sqrt(1+(residual/(2*scale))**2))
    jac *= robust[:,None]
    return jac.T @ jac, -jac.T @ (residual*robust)


def neighbors(pos, rot):
    edges = set()
    for j in range(1,len(pos)):
        for gap in (1,2,3,6):
            if j>=gap:
                edges.add((j-gap,j))
        other = np.arange(j-9)
        if len(other):
            dist = np.linalg.norm(pos[other]-pos[j],axis=1) + .35*np.linalg.norm(
                rot[other]-rot[j],axis=(1,2))
            for i in other[np.argsort(dist)[:2]]:
                if dist[i]<.26:
                    edges.add((int(i),j))
    return sorted(edges)


def iteration(views, poses, rot, starting_centers, starting_rot, edges, k, baseline, damping):
    n = len(poses)
    # A weak seed prior bounds unsupported directions and prevents free global drift.
    precision = np.diag([1/.012**2]*3+[1/np.deg2rad(1.5)**2]*3)
    blocks = {(i,i):precision.copy() for i in range(n)}
    right = np.empty((n,6))
    for i in range(n):
        right[i] = precision @ np.r_[rot[i].T @ (starting_centers[i]-poses[i]),
                                     Rotation.from_matrix(rot[i].T @ starting_rot[i]).as_rotvec()]
    factors = 0
    for first,second in edges:
        for a,b in ((first,second),(second,first)):
            relative = rot[b].T @ rot[a]
            term = linearize(views[a],views[b],relative,rot[b].T@(poses[a]-poses[b]),k,baseline)
            if term is None:
                continue
            normal,rhs = term
            factors += 1
            blocks[a,a] += normal[:6,:6]
            blocks[b,b] += normal[6:,6:]
            for i,j,off in ((a,b,normal[:6,6:]),(b,a,normal[6:,:6])):
                if (i,j) in blocks:
                    blocks[i,j] += off
                else:
                    blocks[i,j] = off.copy()
            right[a] += rhs[:6]
            right[b] += rhs[6:]
    order = sorted(blocks)
    ir,ic = np.transpose(order)
    pointers = np.r_[0,np.cumsum(np.bincount(ir,minlength=n))]
    lhs = bsr_matrix((np.asarray([blocks[o] for o in order]),ic,pointers),shape=(6*n,6*n)).tocsc()
    update = spsolve(lhs + diags(damping*np.maximum(lhs.diagonal(),1.)),right.ravel()).reshape(n,6)
    if not np.isfinite(update).all():
        raise ValueError('Non-finite photometric step')
    ratio = np.maximum(np.linalg.norm(update[:,:3],axis=1)/.012,
                       np.linalg.norm(update[:,3:],axis=1)/np.deg2rad(1.))
    update /= np.maximum(1,ratio)[:,None]
    return poses+np.einsum('nij,nj->ni',rot,update[:,:3]),rot@Rotation.from_rotvec(update[:,3:]).as_matrix(),factors


def run(directory, seed, out, stride=6, iterations=3, surface_only=False, damping=.003):
    data = read_trajectory(seed)
    stamps = (directory/'timestamps.csv').read_text(encoding='utf-8-sig').splitlines()[1:]
    if not np.array_equal(data[:,0],np.array(stamps,float)):
        raise ValueError('Input poses must cover the recording timestamps exactly')
    cal = json.loads((directory/'calibration.json').read_text(encoding='utf-8-sig'))
    k = intrinsics(cal['left'])
    if not np.allclose(k,intrinsics(cal['right'])) or stride<1 or iterations<1 or damping<=0:
        raise ValueError('Requires equal rectified intrinsics and positive stride, iterations and damping')
    keys = np.unique(np.r_[np.arange(0,len(data),stride),len(data)-1])
    left,right = read_keyframes(directory,set(keys),len(data),cal)
    stereo = cv2.StereoSGBM_create(minDisparity=0,numDisparities=96,blockSize=5,P1=200,P2=800,
                                    uniquenessRatio=5,speckleWindowSize=40,speckleRange=2)
    views = [measure_view(l,r,k,cal['baseline_m'],stereo,surface_only) for l,r in zip(left,right)]
    del left, right
    original = Rotation.from_quat(data[:,4:])
    c0,r0 = data[keys,1:4],original[keys].as_matrix()
    c,r = c0.copy(),r0.copy()
    edges = neighbors(c,r)
    t = data[:,0]
    for level in range(1,iterations+1):
        c,r,factors = iteration(views,c,r,c0,r0,edges,k,cal['baseline_m'],damping)
        delta = Rotation.from_matrix(r) * original[keys].inv()
        change = Slerp(t[keys],delta)(t)
        offsets = c-delta.apply(c0)
        pos = change.apply(data[:,1:4])+np.column_stack([np.interp(t,t[keys],axis) for axis in offsets.T])
        write_trajectory(out/f'level{level}'/(directory.name+'.txt'),stamps,np.c_[pos,(change*original).as_quat()])
        print(f'{directory.name} level {level}: {factors} directed factors',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('directory','seed','output'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--stride',type=int,default=6)
    parser.add_argument('--iterations',type=int,default=3)
    parser.add_argument('--surface-only',action='store_true',help='Exclude patches crossing depth boundaries')
    parser.add_argument('--damping',type=float,default=.003)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    run(args.directory,args.seed,args.output,args.stride,args.iterations,args.surface_only,args.damping)

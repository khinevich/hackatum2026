"""Measure two identifiable mannequin marks using metric stereo and public camera poses."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from estimate import intrinsics
from evaluate import read_trajectory


# Identical marks manually annotated at frame 150 independently in both sequences:
# the center of the white chin scratch and the lower-left corner of the shoulder tab.
SEEDS = {'seq01': [[463.5,120.4],[228.2,304.0]], 'seq02': [[355.,240.5],[93.3,400.6]]}
FRAMES = np.arange(90,211,5)
SEED_FRAME = 150


def stereo_seed(left, right, centers):
    def along_row(a, b, x, y, lo, hi):
        template = a[y-7:y+8,x-7:x+8]
        low = max(0,lo-7)
        strip = b[y-7:y+8, low:hi+8]
        corr = cv2.matchTemplate(strip,template,cv2.TM_CCOEFF_NORMED).ravel()
        j = np.argmax(corr)
        offset = 0.
        if 0 < j < len(corr)-1:
            offset = .5*(corr[j-1]-corr[j+1]) / (corr[j-1]+corr[j+1]-2*corr[j])
        return low + 7 + j + offset, corr[j]
    guess, valid = [], []
    for point, (x,y) in zip(centers, np.rint(centers).astype(int)):
        xr, score = along_row(left,right,x,y,x-120,x-3)
        ixr = round(xr)
        back, reverse_score = along_row(right,left,ixr,y,ixr+3,ixr+120)
        guess.append([point[0]+xr-x,point[1]])
        valid.append(min(score,reverse_score) >= .7 and abs(back-x-(ixr-xr))<1.25)
    return np.asarray(guess,np.float32), np.array(valid)


def track(src, dst, points, initial):
    p = np.ascontiguousarray(points, dtype=np.float32).reshape(-1,1,2)
    q0 = np.ascontiguousarray(initial, dtype=np.float32).reshape(-1,1,2).copy()
    settings = dict(winSize=(15,15),maxLevel=2,flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                    criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.001))
    q, ok, _ = cv2.calcOpticalFlowPyrLK(src,dst,p,q0,**settings)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(dst,src,q,p.copy(),**settings)
    valid = ok.ravel().astype(bool) & ok2.ravel().astype(bool)
    valid &= np.linalg.norm((back-p).reshape(-1,2),axis=1) < .8
    return q.reshape(-1,2), valid


def project(world, pose, k, dx=0.):
    cam = Rotation.from_quat(pose[4:]).inv().apply(world - pose[1:4])
    cam[:,0] -= dx
    return cam[:,:2] / cam[:,2:] * [k[0,0],k[1,1]] + k[:2,2]


def triangulate(left, right, kl, kr, baseline):
    a = (left - kl[:2,2]) / [kl[0,0],kl[1,1]]
    b = (right - kr[:2,2]) / [kr[0,0],kr[1,1]]
    return np.c_[a,np.ones(len(a))] * (baseline / (a[:,0]-b[:,0]))[:,None]


def measure(seq, directory, gt, out):
    calib = json.loads((directory/'calibration.json').read_text())
    stamps = np.loadtxt(directory/'timestamps.csv', skiprows=1)
    if not np.array_equal(gt[:,0],stamps):
        raise ValueError('Reference and actual frames are not synchronized')
    kl,kr = intrinsics(calib['left']),intrinsics(calib['right'])
    b = calib['baseline_m']
    frames = {}
    cameras = [cv2.VideoCapture(str(directory/f'{s}.mp4')) for s in ('left','right')]
    try:
        for i in range(FRAMES[-1]+1):
            if not all(c.grab() for c in cameras):
                raise ValueError('Video shorter than selected observations')
            if i in FRAMES:
                pair = []
                for camera in cameras:
                    ok, color = camera.retrieve()
                    if not ok:
                        raise ValueError(f'Could not decode frame {i}')
                    pair.append(cv2.cvtColor(color, cv2.COLOR_BGR2GRAY))
                    if i == SEED_FRAME and len(pair) == 1:
                        example = color.copy()
                frames[i] = pair
    finally:
        for c in cameras:
            c.release()
    base_l,base_r = frames[SEED_FRAME]
    p0 = np.array(SEEDS[seq],np.float32)
    q0, ok = stereo_seed(base_l,base_r,p0)
    if not ok.all() or np.max(abs(p0[:,1]-q0[:,1]))>1.:
        raise ValueError('Unreliable initial left/right anchor match')
    init_local = triangulate(p0, q0, kl, kr,b)
    seed_pose = gt[SEED_FRAME]
    world = Rotation.from_quat(seed_pose[4:]).apply(init_local)+seed_pose[1:4]
    observations, raw_lengths = [], []
    for i,(im_l,im_r) in frames.items():
        pose = gt[i]
        uv_l, uv_r = project(world,pose,kl), project(world,pose,kr,b)
        pl, valid_l = track(base_l, im_l, p0, uv_l)
        pr, valid_r = track(base_r, im_r, q0, uv_r)
        valid = valid_l & valid_r & (abs(pl[:,1]-pr[:,1])<.8) & (pl[:,0]-pr[:,0]>3)
        valid &= (np.linalg.norm(pl-uv_l,axis=1)<7) & (np.linalg.norm(pr-uv_r,axis=1)<7)
        if valid.all():
            measurements = triangulate(pl,pr,kl,kr,b)
            raw_lengths.append(float(np.linalg.norm(measurements[0]-measurements[1])))
            observations.append((i,pl,pr))
    if len(observations)<5:
        raise ValueError(f'{seq}: only {len(observations)} usable stereo pairs')
    def errors(x, selected):
        pts=x.reshape(2,3)
        return np.array([[project(pts, gt[i], kl)-pl,project(pts,gt[i],kr,b)-pr]
                         for i,pl,pr in selected]).ravel()
    solution = least_squares(errors,world.ravel(),args=(observations,),loss='soft_l1',f_scale=.7)
    refined=solution.x.reshape(2,3)
    xyz_len = float(np.linalg.norm(refined[0]-refined[1]))
    drawn = np.rint(p0).astype(int)
    cv2.line(example,tuple(drawn[0]),tuple(drawn[1]),(30,220,246),2,cv2.LINE_AA)
    for j,point in enumerate(drawn):
        cv2.circle(example,tuple(point),8,(30,220,246),2,cv2.LINE_AA)
        cv2.putText(example,'AB'[j],tuple(point+[11,-9]),cv2.FONT_HERSHEY_SIMPLEX,.7,(30,220,246),2,cv2.LINE_AA)
    cv2.putText(example,f'{seq}  |  stereo + reference  |  A-B {xyz_len*100:.1f} cm',
                (18,575),cv2.FONT_HERSHEY_SIMPLEX,.7,(30,220,246),2,cv2.LINE_AA)
    cv2.imwrite(str(out/f'mannequin_marks_{seq}.jpg'),example)
    return {'n_attempted':len(FRAMES),'frames_used':[int(i) for i,_,_ in observations],
            'map_length_m':xyz_len, 'stereo_median_m':float(np.median(raw_lengths)),
            'stereo_p10_p90_m':np.percentile(raw_lengths,[10,90]).tolist(),
            'reprojection_coordinate_rms_px':float(np.sqrt(np.mean(errors(solution.x,observations)**2))),
            'stereo_per_frame_m':raw_lengths}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    out=args.root/'experiments/scene_reference'
    out.mkdir(parents=True,exist_ok=True)
    report = {}
    with ZipFile(args.archive) as archive:
        for seq in SEEDS:
            with archive.open(f'dataset_extracted/{seq}/trajectory.txt') as f:
                gt=read_trajectory(f)
            report[seq]=measure(seq,args.root/'.work/dataset_extracted'/seq,gt,out)
            print(seq,report[seq])
    (out/'mannequin_measurement.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')

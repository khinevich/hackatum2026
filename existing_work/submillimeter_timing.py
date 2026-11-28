"""Sensor-only acceleration refinement and separately labelled timing diagnostics."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares, minimize_scalar
from scipy.sparse import diags, eye
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation, Slerp

from estimate import intrinsics, optical_flow, write_trajectory
from evaluate import evaluate, read_trajectory
from gyro_fusion import fit_timing_and_bias, fuse
from score_investigation import metrics
from stereo_retrack import corners, stereo_points


def sample(time, values, points):
    return np.column_stack([np.interp(points, time, column) for column in values.T])


def second_difference(t, width):
    n = len(t)
    h1 = t[width:n-width] - t[:n-2*width]
    h2 = t[2*width:] - t[width:n-width]
    w = 2 / (h1+h2)
    return diags([w/h1, -w*(1/h1+1/h2), w/h2], [0, width, width*2], shape=(len(w),n)).tocsr()


def sensors(folder):
    data = np.genfromtxt(folder/'imu.csv', names=True, delimiter=',')
    cal = json.loads((folder/'calibration.json').read_text(encoding='utf-8-sig'))
    extr = np.array(cal['imu_to_left_camera']['matrix_4x4_rowmajor']).reshape(4, 4)
    if cal['imu_units'] != {'acceleration': 'm/s^2', 'angular_velocity': 'deg/s'}:
        raise ValueError('Unsupported IMU units')
    a = np.column_stack([data[k] for k in ('ax','ay','az')]) @ extr[:3,:3].T
    omega = np.deg2rad(np.column_stack([data[k] for k in ('gx','gy','gz')])) @ extr[:3,:3].T
    return data['timestamp_ms'] / 1000, a, omega, extr[:3,3]


def preintegrated(t, attitude, data, offset):
    imu_time, accel, _, lever = data
    sensor_t = t + offset
    samples = np.union1d(sensor_t, imu_time[(imu_time > sensor_t[0]) & (imu_time < sensor_t[-1])])
    sensor_r = Slerp(sensor_t,attitude)(samples)
    acc_world = sensor_r.apply(sample(imu_time,accel,samples))
    velocity = cumulative_trapezoid(acc_world,samples,initial=0.,axis=0)
    position = cumulative_trapezoid(velocity,samples,initial=0.,axis=0)
    return position[np.searchsorted(samples,sensor_t)], attitude.apply(lever)


def inertial_calibration(t, visual, integrated, lever, attitude):
    # Every 0.4 seconds compare metric accelerations averaged over an 0.8 s window.
    # Downsampling avoids counting densely overlapping integrals as separate evidence.
    width = max(1,round(0.4 / np.median(np.diff(t))))
    op = second_difference(t, width)
    columns = np.arange(0,op.shape[0],width)
    av = (op @ visual)[columns]
    measured = (op @ (integrated-lever))[columns]
    basis = attitude[width:len(t)-width:width].as_matrix()
    gravity0 = np.median(measured-av,axis=0)
    def residual(x):
        gravity, bias, scale = x[:3], x[3:6], x[-1]
        model = scale*av + gravity + np.einsum('nij,j->ni',basis,bias)
        return np.r_[(model-measured).ravel()/.14, bias/.15, (scale-1)/.012]
    result = least_squares(residual,np.r_[gravity0,np.zeros(3),1.],loss='soft_l1')
    return result.x


def predict(folder, initial, output):
    vis = read_trajectory(initial)
    stamps, fused, _ = fuse(folder,initial)
    t = vis[:,0]/1000
    r = Rotation.from_quat(fused[:,3:])
    data = sensors(folder)
    offset, _ = fit_timing_and_bias(t,Rotation.from_quat(vis[:,4:]),data[0],data[2])
    integrated, lever = preintegrated(t,r,data,offset)
    gravity, bias, scale = np.split(inertial_calibration(t,vis[:,1:4],integrated,lever,r),[3,6])
    scale = scale.item()
    op = second_difference(t,1)
    acc = op @ (integrated-lever) - gravity - r[1:-1].apply(bias)
    # The acceleration term and the visual position term constrain different time scales.
    pos_sigma, acc_sigma = .0015, .14
    weight = (pos_sigma/acc_sigma)**2
    system = eye(len(t),format='csc') + weight*(op.T@op).tocsc()
    for mode, s in [('acceleration',1.),('acceleration_scale',scale)]:
        pos = spsolve(system,s*(vis[:,1:4]-vis[0,1:4])+weight*(op.T@acc))
        write_trajectory(output/mode/(folder.name+'.txt'),stamps,np.c_[pos,r.as_quat()])
    return dict(gyro_offset_ms=1000*offset, inertial_fitted_scale=scale, gravity=gravity.tolist(),
                accelerometer_bias=bias.tolist())


def image_diagnostic(folder, tracks):
    cal = json.loads((folder/'calibration.json').read_text(encoding='utf-8-sig'))
    kl,kr = intrinsics(cal['left']),intrinsics(cal['right'])
    caps = [cv2.VideoCapture(str(folder/f'{name}.mp4')) for name in ('left','right')]
    if not all(c.isOpened() for c in caps):
        raise ValueError('Missing stereo videos')
    target = next(iter(tracks.values()))
    # Compare the two poses against exactly the same independently tracked image coordinates.
    residual = {k:[] for k in tracks}
    first = range(0,len(target)-3,20)
    wanted = set(first)|{i+3 for i in first}
    previous = {}
    try:
        for i in range(len(target)):
            for c in caps:
                if not c.grab():
                    raise ValueError('Missing video frame')
            if i not in wanted:
                continue
            ok, pic = caps[0].retrieve()
            if not ok:
                raise ValueError('Cannot decode left frame')
            left = cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY)
            if i in first:
                ok, pic = caps[1].retrieve()
                if not ok:
                    raise ValueError('Cannot decode right frame')
                right = cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY)
                uv = corners(left,np.empty((0,2),np.float32))
                indices, xyz = stereo_points(left,right,uv,kl,kr,cal['baseline_m'])
                previous = left, uv[indices], xyz
                continue
            src, uv, xyz = previous
            if len(uv) < 3:
                continue
            flow, good = optical_flow(src,left,uv)
            for name,track in tracks.items():
                a,b = track[[i-3,i]]
                world = Rotation.from_quat(a[4:]).apply(xyz)+a[1:4]
                point = Rotation.from_quat(b[4:]).inv().apply(world-b[1:4])
                positive = good & (point[:,2] > .02)
                projected = (point[positive,:2]/point[positive,2,None]) * np.diag(kl)[:2]+kl[:2,2]
                residual[name].extend(np.linalg.norm(projected-flow[positive],axis=1))
    finally:
        for c in caps:
            c.release()
    return {k: dict(count=len(v),median_px=float(np.median(v)),p90_px=float(np.percentile(v,90)))
            for k,v in residual.items()}


def diagnose(folder,vis,gt):
    seq = folder.name
    t = gt[:,0]/1000
    p = vis[:,1:4]
    y = gt[:,1:4]-gt[:,1:4].mean(axis=0)
    r = Rotation.from_quat(vis[:,4:])
    def shift_error(shift):
        prediction = vis.copy()
        prediction[:,1:4] = sample(t,p,t+shift)
        return metrics(*evaluate(prediction,gt))['position_rmse_mm']
    lag = minimize_scalar(shift_error,method='bounded',bounds=(-.04,.04))
    def oracle_residual(x):
        corrected = p*x[3] + r.apply(x[:3])
        centered = corrected-corrected.mean(axis=0)
        rot = Rotation.align_vectors(y,centered)[0]
        return (rot.apply(centered)-y).ravel()
    handeye = least_squares(oracle_residual,[0,0,0,1])
    err_world = oracle_residual([0,0,0,1]).reshape(-1,3)
    smooth = gaussian_filter1d(err_world,sigma=4.,axis=0,mode='nearest')
    diagnostics = dict(duplicate_pose_step=np.flatnonzero(np.all(np.diff(gt[:,1:],axis=0)==0,axis=1)).tolist(),
                       oracle_lag_ms=float(lag.x*1000), oracle_lag_position_mm=float(lag.fun),
                       oracle_lever_m=handeye.x[:3].tolist(), oracle_scale=float(handeye.x[3]),
                       oracle_lever_scale_position_mm=float(np.sqrt((handeye.fun**2).sum()/len(t))*1000),
                       high_pass_residual_mm=float(np.sqrt(np.mean(((err_world-smooth)**2).sum(axis=1)))*1000))
    data = sensors(folder)
    for key,track in [('prediction',vis),('reference',gt)]:
        rot = Rotation.from_quat(track[:,4:])
        offset, _ = fit_timing_and_bias(t,rot,data[0],data[2])
        integrated,lever = preintegrated(t,rot,data,offset)
        op = second_difference(t,1)
        filt = lambda p: gaussian_filter1d(op@p,sigma=1.5,axis=0)[6:-6]
        inertial = filt(integrated)
        observed = filt(track[:,1:4]+lever)
        inertial -= inertial.mean(axis=0)
        observed -= observed.mean(axis=0)
        diagnostics[key+'_gyro_fit_offset_ms'] = float(offset*1000)
        diagnostics[key+'_acceleration_component_rmse_m_s2'] = float(np.sqrt(np.mean((inertial-observed)**2)))
    if seq in ('seq03','seq10'):
        diagnostics['image_reprojection']=image_diagnostic(folder,{'prediction':vis,'reference':gt})
    return diagnostics


def cross_calibrate(archive, initial, dataset, output, name, names):
    """Learn one lever/scale from the other recordings, independently align each donor."""
    donors = []
    for donor in names:
        if donor == name:
            continue
        track = read_trajectory(initial/(donor+'.txt'))
        with archive.open(f'dataset_extracted/{donor}/trajectory.txt') as f:
            reference = read_trajectory(f)
        if not np.array_equal(track[:,0],reference[:,0]):
            raise ValueError(f'Wrong timestamps for donor {donor}')
        donors.append((track[:,1:4], Rotation.from_quat(track[:,4:]),
                       reference[:,1:4]-reference[:,1:4].mean(axis=0)))
    if len(donors)<2:
        raise ValueError('At least two labelled donor recordings are required')
    def residual(x):
        differences = []
        for pos,rot,target in donors:
            adjusted = x[3]*pos + rot.apply(x[:3])
            adjusted -= adjusted.mean(axis=0)
            alignment = Rotation.align_vectors(target,adjusted)[0]
            differences.append((alignment.apply(adjusted)-target).ravel())
        return np.concatenate(differences)
    fit = least_squares(residual,[0.,0.,0.,1.],
                        bounds=([-.05,-.05,-.05,.95],[.05,.05,.05,1.05]))
    track = read_trajectory(initial/(name+'.txt'))
    stamps = (dataset/name/'timestamps.csv').read_text(encoding='utf-8-sig').splitlines()[1:]
    if not np.array_equal(track[:,0],np.asarray(stamps,float)):
        raise ValueError(f'Target timestamps disagree for {name}')
    pos = fit.x[3]*track[:,1:4] + Rotation.from_quat(track[:,4:]).apply(fit.x[:3])
    write_trajectory(output/'cross_calibration'/(name+'.txt'),stamps,np.c_[pos-pos[0],track[:,4:]])
    return dict(donors=[d for d in names if d!=name],lever_m=fit.x[:3].tolist(),scale=float(fit.x[3]))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--dataset',type=Path,default=Path('.work/dataset_extracted'))
    cli.add_argument('--initial',type=Path,default=Path('experiments/seq10_investigation/reverse_graph'))
    cli.add_argument('--output',type=Path,default=Path('experiments/submillimeter/timing'))
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--score-archive',type=Path,help='Only score existing predictions and diagnose errors')
    mode.add_argument('--cross-calibrate',type=Path,help='Research only: use other recordings as labelled donors')
    cli.add_argument('--sequences',nargs='+',default=[f'seq{i:02d}' for i in range(1,11)])
    args = cli.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    report = {}
    if args.cross_calibrate:
        with ZipFile(args.cross_calibrate) as archive:
            for seq in args.sequences:
                report[seq] = cross_calibrate(archive,args.initial,args.dataset,args.output,seq,args.sequences)
        path=args.output/'cross_calibration_parameters.json'
    elif args.score_archive:
        totals = {k:[[],[]] for k in ('initial','acceleration','acceleration_scale')}
        with ZipFile(args.score_archive) as archive:
            for seq in args.sequences:
                vis = read_trajectory(args.initial/(seq+'.txt'))
                with archive.open(f'dataset_extracted/{seq}/trajectory.txt') as f:
                    gt = read_trajectory(f)
                row = diagnose(args.dataset/seq,vis,gt)
                for k in totals:
                    traj = vis if k=='initial' else read_trajectory(args.output/k/(seq+'.txt'))
                    pos,ang = evaluate(traj,gt)
                    row[k] = metrics(pos,ang)
                    totals[k][0].extend(pos)
                    totals[k][1].extend(ang)
                report[seq] = row
                print(seq, row['acceleration_scale'], flush=True)
        report['pooled'] = {k:metrics(np.array(a),np.array(b)) for k,(a,b) in totals.items()}
        path=args.output/'diagnostics.json'
    else:
        for seq in args.sequences:
            report[seq] = predict(args.dataset/seq,args.initial/(seq+'.txt'),args.output)
        path=args.output/'parameters.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')

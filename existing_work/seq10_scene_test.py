"""Test the two measured scene lengths in seq10, with seq02 as a control."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from estimate import intrinsics, write_trajectory
from evaluate import read_trajectory
from mannequin_measurement import SEEDS, stereo_seed, triangulate
from measure_scene_anchors import dark_centres
from scene_reference_map import anchor_graph, get_reference, metrics


# The two physical marks were identified in the left image before scoring.
TARGET_SEEDS = {'seq10': (0, [[481.5, 191.5], [331., 263.]]),
                'seq02': (150, SEEDS['seq02'])}


def read_seed(directory, frame):
    images = []
    for side in ('left', 'right'):
        cap = cv2.VideoCapture(str(directory / f'{side}.mp4'))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, image = cap.read()
            if not ok:
                raise ValueError(f'Missing {side} seed image {frame}')
            images.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        finally:
            cap.release()
    return images


def projections(geometry, poses, k, baseline=0.):
    inv = Rotation.from_quat(poses[:, 4:]).inv()
    points = np.stack([inv.apply(point - poses[:, 1:4]) for point in geometry], axis=1)
    points[:, :, 0] -= baseline
    pix = points @ k.T
    return pix[:, :, :2] / pix[:, :, 2:], points[:, :, 2]


def near_panel_mark(image, expected, gate=9):
    x, y = np.rint(expected).astype(int)
    height, width = image.shape[:2]
    if not (0 <= x < width and 0 <= y < height):
        return False
    radius = gate + 18
    x0, y0 = max(x-radius, 0), max(y-radius, 0)
    candidates = dark_centres(image[y0:y+radius+1, x0:x+radius+1])
    return np.sum(np.linalg.norm(candidates + [x0, y0] - expected, axis=1) < gate) == 1


def gray_patch(image, center, radius):
    return cv2.getRectSubPix(image, (2*radius+1, 2*radius+1), tuple(map(float, center)))


def match_near(image, expected, seed_patch, enlargement):
    # Reuse the appearance from the annotated frame. Disallow weak or ambiguous peaks.
    if not .6 <= enlargement <= 1.8:
        return None
    radius = max(5, round((seed_patch.shape[0]//2)*enlargement))
    template = cv2.resize(seed_patch, (2*radius+1,)*2)
    x, y = np.rint(expected).astype(int)
    pad = radius + 14
    if x-pad < 0 or y-pad < 0 or x+pad >= image.shape[1] or y+pad >= image.shape[0]:
        return None
    scores = cv2.matchTemplate(image[y-pad:y+pad+1, x-pad:x+pad+1],
                               template, cv2.TM_CCOEFF_NORMED)
    py, px = np.unravel_index(scores.argmax(), scores.shape)
    if not (0 < px < scores.shape[1]-1 and 0 < py < scores.shape[0]-1):
        return None
    score = scores[py, px]
    runner = scores.copy()
    runner[max(py-4,0):py+5,max(px-4,0):px+5] = -1
    if score < .83 or score - runner.max() < .035:
        return None
    def subpixel(a, b, c):
        return .5*(a-c)/(a+c-2*b) if a+c-2*b < -1e-6 else 0.
    dx = subpixel(scores[py, px-1],score,scores[py, px+1])
    dy = subpixel(scores[py-1, px],score,scores[py+1, px])
    return np.array([x-14+px+dx, y-14+py+dy])


def fit_scale(poses, known_length, stereo_lengths):
    # A direct ablation of using one known length to correct the stereo metric scale.
    scale = float(known_length / np.median(stereo_lengths))
    corrected = poses.copy()
    corrected[:, 1:4] = poses[0, 1:4] + scale*(poses[:, 1:4]-poses[0, 1:4])
    return scale, corrected


def inspect(root, sources, name, panel_world, known_length, output):
    directory = root/'.work/dataset_extracted'/name
    kcfg = json.loads((directory/'calibration.json').read_text())
    kl, kr = [intrinsics(kcfg[c]) for c in ('left', 'right')]
    baseline = kcfg['baseline_m']
    stamps = (directory/'timestamps.csv').read_text(encoding='utf-8-sig').splitlines()[1:]
    graph = read_trajectory(root/'experiments/graph'/f'{name}.txt')
    map_poses = read_trajectory(sources/f'{name}_anchored_graph.txt')
    if not all(np.array_equal(np.array(stamps,float), x[:,0]) for x in [graph, map_poses]):
        raise ValueError('Different timestamps')
    seed_frame, marks = TARGET_SEEDS[name]
    marks = np.float32(marks)
    seed_images = read_seed(directory, seed_frame)
    right, ok = stereo_seed(*seed_images, marks)
    if not ok.all():
        raise ValueError('Stereo initialization failed at seed')
    seed_xyz = triangulate(marks, right, kl, kr, baseline)
    seed_pose = graph[seed_frame]
    geom = Rotation.from_quat(seed_pose[4:]).apply(seed_xyz) + seed_pose[1:4]
    uv_l, depth = projections(geom, graph, kl)
    uv_r, _ = projections(geom, graph, kr, baseline)
    panel_uv, panel_z = projections(panel_world, map_poses, kl)
    templates = [[gray_patch(im, xy, 10) for xy in pts]
                 for im, pts in zip(seed_images, [marks,right])]
    cap_l, cap_r = [cv2.VideoCapture(str(directory/f'{side}.mp4')) for side in ('left','right')]
    panel_hits, pair_frames, lengths, drawings, in_image = [], [], [], [], []
    try:
        for i in range(len(stamps)):
            ok_l, left = cap_l.read()
            if not ok_l or not cap_r.grab():
                raise ValueError(f'Incomplete stereo at {i}')
            panel_inside = ((panel_z[i] > 0) & (panel_uv[i,:,0] >= 0) & (panel_uv[i,:,0] < left.shape[1]) &
                            (panel_uv[i,:,1] >= 0) & (panel_uv[i,:,1] < left.shape[0]))
            in_image.append(panel_inside.tolist())
            hits = [bool(inside and near_panel_mark(left, pix)) for inside, pix in zip(panel_inside, panel_uv[i])]
            panel_hits.append(hits)
            matched = None
            if i%5 == 0 and (depth[i] > 0).all():
                ok_r, right_image = cap_r.retrieve()
                if not ok_r:
                    raise ValueError(f'Missing right image at {i}')
                images = [cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in [left,right_image]]
                side_uv = []
                for im, uvs, tmpls in zip(images, [uv_l,uv_r], templates):
                    side_uv.append([match_near(im, uvs[i,j], tmpls[j], depth[seed_frame,j]/depth[i,j])
                                    for j in range(2)])
                if all(pt is not None for side in side_uv for pt in side):
                    pts_l, pts_r = np.array(side_uv)
                    if (abs(pts_l[:,1]-pts_r[:,1]) < .8).all() and (pts_l[:,0]-pts_r[:,0] > 3).all():
                        xyz = triangulate(pts_l, pts_r, kl, kr, baseline)
                        pair_frames.append(i)
                        lengths.append(float(np.linalg.norm(xyz[1]-xyz[0])))
                        matched = pts_l
            if i%30 == 0:
                for pix, hit, inside in zip(panel_uv[i], hits, panel_inside):
                    if inside:
                        cv2.circle(left,tuple(np.rint(pix).astype(int)),12,(40,210,40) if hit else (160,160,160),2)
                if matched is not None:
                    a, b = np.rint(matched).astype(int)
                    cv2.line(left,tuple(a),tuple(b),(0,205,250),2)
                tile=cv2.resize(left,(240,150))
                cv2.putText(tile,str(i),(4,18),0,.55,(0,255,255),2)
                drawings.append(tile)
    finally:
        cap_l.release()
        cap_r.release()
    while len(drawings)%4:
        drawings.append(np.zeros_like(drawings[0]))
    cv2.imwrite(str(output/f'{name}-scene.jpg'), np.vstack([np.hstack(drawings[j:j+4]) for j in range(0,len(drawings),4)]))
    panel_hits, in_image = np.array(panel_hits), np.array(in_image)
    if not lengths:
        raise ValueError(f'{name}: no matched mannequin pair')
    scale, corrected = fit_scale(graph, known_length, lengths)
    write_trajectory(output/f'{name}-size-correction.txt',stamps,corrected[:,1:])
    return graph, corrected, {'frames':len(stamps), 'panel_both_inside':int(in_image.all(axis=1).sum()),
                              'panel_any_detected':int(panel_hits.any(axis=1).sum()),
                              'panel_both_detected':int(panel_hits.all(axis=1).sum()),
                              'panel_both_frames':np.flatnonzero(panel_hits.all(axis=1)).tolist(),
                              'mannequin_tested':len(range(0,len(stamps),5)), 'mannequin_pair_frames':pair_frames,
                              'mannequin_lengths_m':lengths,'target_median_length_m':float(np.median(lengths)),
                              'first_frame_m':float(np.linalg.norm(seed_xyz[1]-seed_xyz[0])), 'estimated_scale':scale}


def fuse_row_matches(root, output, archive_path, method, targets):
    source=root/'experiments/scene_reference/odometry_control'
    retracked=root/'experiments/seq10_investigation/retrack'/method
    result={}
    predictions={}
    for name in targets:
        if name == 'seq09':
            raise ValueError('Cannot use donor as a target')
        graph=read_trajectory(retracked/f'{name}.txt')
        positions=read_trajectory(source/f'{name}_covered_map.txt')
        indices=np.searchsorted(graph[:,0],positions[:,0])
        if np.any(indices>=len(graph)) or not np.array_equal(graph[indices,0],positions[:,0]):
            raise ValueError('Map keyframe times differ from target times')
        fused=anchor_graph(graph,indices,positions[:,1:])
        times=(root/'.work/dataset_extracted'/name/'timestamps.csv').read_text(encoding='utf-8-sig').splitlines()[1:]
        if not np.array_equal(np.array(times,float),graph[:,0]):
            raise ValueError('Timestamps do not match video')
        write_trajectory(output/f'{name}-{method}-map.txt',times,fused)
        # Retain original relative attitude while putting both estimates in the same gauge.
        src = graph[:,1:4]-graph[:,1:4].mean(axis=0)
        dst = fused[:,:3]-fused[:,:3].mean(axis=0)
        world_rotation = Rotation.align_vectors(dst,src)[0]
        position_only = np.c_[fused[:,:3],(world_rotation*Rotation.from_quat(graph[:,4:])).as_quat()]
        write_trajectory(output/f'{name}-{method}-map-position.txt',times,position_only)
        predictions[name]=(graph,np.c_[graph[:,0],fused],np.c_[graph[:,0],position_only],len(indices))
    with ZipFile(archive_path) as archive:
        for name,(graph,fused,position_only,support) in predictions.items():
            label=get_reference(archive,name)
            result[name]={'frames':len(graph),'map_poses':support,'row_match':metrics(graph,label),
                          'row_match_with_map':metrics(fused,label),'position_only':metrics(position_only,label)}
    total=sum(item['frames'] for item in result.values())
    pooled={key:{metric:float(np.sqrt(sum(item['frames']*item[key][metric]**2 for item in result.values())/total))
                 for metric in ('position_rmse_mm','orientation_rmse_deg')}
            for key in ('row_match','row_match_with_map','position_only')}
    report={'donor':'seq09','source':'odometry_control','base_method':method,'targets':result,'pooled':pooled}
    (output/f'{method}-map.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'targets':list(result),'seq10':result.get('seq10'),'pooled':pooled}),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--row-map', choices=['row','row_graph_row'], help='Test the label-free donor map on the corrected row matcher')
    parser.add_argument('--targets', nargs='+', default=[f'seq{i:02d}' for i in (1,2,3,4,5,6,7,8,10)])
    args=parser.parse_args()
    cv2.setNumThreads(2)
    sources=args.root/'experiments/scene_reference'
    output=args.root/'experiments/seq10_investigation/scene'
    output.mkdir(parents=True,exist_ok=True)
    if args.row_map:
        fuse_row_matches(args.root,output,args.archive,args.row_map,args.targets)
        return
    # Donors differ from both evaluated targets. Only the scalar mannequin length feeds the test estimator.
    panel=json.loads((sources/'panel-measurements.json').read_text())['seq09']['centres_world_m']
    length=json.loads((sources/'mannequin_measurement.json').read_text())['seq01']['map_length_m']
    predictions = {name:inspect(args.root, sources, name, np.asarray(panel), length, output) for name in TARGET_SEEDS}
    result={'donor_mannequin_seq01_m':length, 'targets':{}}
    with ZipFile(args.archive) as archive:
        for name,(graph,corrected,info) in predictions.items():
            label = get_reference(archive,name)
            info['graph'] = metrics(graph,label)
            info['corrected'] = metrics(corrected,label)
            # Exact retrospective lower bound for any positive uniform rescaling plus rigid alignment.
            xyz = graph[:,1:4] - graph[:,1:4].mean(axis=0)
            gt = label[:,1:4] - label[:,1:4].mean(axis=0)
            u, values, vt = np.linalg.svd(xyz.T @ gt)
            values[-1] *= np.sign(np.linalg.det(u @ vt))
            scale = values.sum() / np.square(xyz).sum()
            oracle = graph.copy()
            oracle[:,1:4] *= scale
            info['oracle_scale_diagnostic'] = float(scale)
            info['oracle_metrics_diagnostic'] = metrics(oracle,label)
            result['targets'][name] = info
            print(name,info['panel_both_detected'],len(info['mannequin_pair_frames']),info['estimated_scale'],info['corrected'],flush=True)
    (output/'measurements.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()

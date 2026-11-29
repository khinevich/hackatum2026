"""COLMAP adapters (offline structure-from-motion over a whole recording).

Two kinds:
  colmap_sfm  reconstruct from scratch: SIFT, sequential matching, mapper (or global_mapper) with the
              stereo rig fixed to the calibrated baseline, so the result is metric.
  colmap_ba   refine a seed trajectory: match frame pairs chosen from the seed (temporal neighbours +
              revisits of the same view), triangulate with the seed poses, then rig bundle adjustment.

Both use every `stride`-th frame and spread the result over all frames with the seed's motion
(or plain interpolation when no seed is given).

Option names follow the COLMAP source checkout in ./colmap (4.x). An older build may name a few
options differently; put fixes in the approach's "extra_args": {"feature_extractor": [...], ...}.
COLMAP text model: images.txt holds cam_from_world (QW QX QY QZ TX TY TZ); rig quaternions are wxyz.
"""

import json
import os
import shutil
import sqlite3

import numpy as np
from scipy.spatial.transform import Rotation

from bench.common.geometry import interpolate_with_seed, make_trajectory, resample, split
from bench.common.paths import find_tool
from bench.base import kind, placeholder

HINT = "Install with `brew install colmap`, or set COLMAP_BIN to the colmap executable."


# ---------- shared preparation ----------

def _colmap(ctx):
    return ctx.require(find_tool("colmap", "COLMAP_BIN", ["/opt/homebrew/bin", "/usr/local/bin"]), "colmap", HINT)


def _key_frames(rec, stride):
    n = len(rec.times_ms)
    return np.unique(np.r_[np.arange(0, n, stride), n - 1])


def _prepare_images(rec, work, keys):
    """images/left/000123.png, images/right/000123.png -> symlinks into the shared frame export."""
    frames = rec.export_frames()
    images = work / "images"
    if images.exists():
        shutil.rmtree(images)
    for side in ("left", "right"):
        (images / side).mkdir(parents=True)
        for i in keys:
            os.symlink(frames / side / f"{i:06d}.png", images / side / f"{i:06d}.png")
    return images


def _rig_config(rec, path):
    t = np.asarray(rec.calibration["stereo_transform"]["translation_m"], float)   # right pose in left frame
    R = np.array(rec.calibration["stereo_transform"]["rotation_matrix_3x3_rowmajor"]).reshape(3, 3)
    # cam_from_rig for the right camera = inverse of its pose in the left (rig) frame
    R_cr = R.T
    t_cr = -R.T @ t
    x, y, z, w = Rotation.from_matrix(R_cr).as_quat()
    path.write_text(json.dumps([{"cameras": [
        {"image_prefix": "left/", "ref_sensor": True},
        {"image_prefix": "right/", "cam_from_rig_rotation": [w, x, y, z],
         "cam_from_rig_translation": t_cr.tolist()}]}], indent=2))
    return R_cr, t_cr


def _features(rec, work, ctx, exe, cfg):
    k = rec.calibration["left"]
    db = work / "database.db"
    if db.exists() and not ctx.dry_run:
        db.unlink()
    extra = cfg.get("extra_args", {})
    ctx.run_cmd([exe, "feature_extractor", "--database_path", db, "--image_path", work / "images",
                 "--ImageReader.single_camera_per_folder", 1, "--ImageReader.camera_model", "PINHOLE",
                 "--ImageReader.camera_params", f"{k['fx']},{k['fy']},{k['cx']},{k['cy']}",
                 "--FeatureExtraction.use_gpu", 0,
                 "--SiftExtraction.max_num_features", cfg.get("max_features", 8192),
                 *extra.get("feature_extractor", [])], log_file=work / "colmap.log")
    _rig_config(rec, work / "rig.json")
    ctx.run_cmd([exe, "rig_configurator", "--database_path", db, "--rig_config_path", work / "rig.json",
                 *extra.get("rig_configurator", [])], log_file=work / "colmap.log")
    return db


# Keep calibrated intrinsics and the stereo baseline fixed (this is what makes the result metric).
FIXED = {
    "bundle_adjuster": ["--BundleAdjustment.refine_focal_length", 0, "--BundleAdjustment.refine_principal_point", 0,
                        "--BundleAdjustment.refine_extra_params", 0, "--BundleAdjustment.refine_sensor_from_rig", 0],
    "mapper": ["--Mapper.ba_refine_focal_length", 0, "--Mapper.ba_refine_principal_point", 0,
               "--Mapper.ba_refine_extra_params", 0, "--Mapper.ba_refine_sensor_from_rig", 0],
    # point_triangulator runs its own bundle adjustment with Mapper options; its default refines the rig
    "point_triangulator": ["--refine_intrinsics", 0, "--Mapper.ba_refine_focal_length", 0,
                           "--Mapper.ba_refine_principal_point", 0, "--Mapper.ba_refine_extra_params", 0,
                           "--Mapper.ba_refine_sensor_from_rig", 0],
    "global_mapper": ["--GlobalMapper.ba_refine_focal_length", 0, "--GlobalMapper.ba_refine_principal_point", 0,
                      "--GlobalMapper.ba_refine_extra_params", 0, "--GlobalMapper.refine_sensor_from_rig", 0],
}


def _read_left_poses(model_txt, rec):
    """Parse images.txt -> {frame_index: cam-to-world (R, center)} for left images."""
    poses = {}
    for line in (model_txt / "images.txt").read_text().splitlines():
        p = line.split()
        # pose lines: IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME (points lines may be empty)
        if line.startswith("#") or len(p) < 10 or not p[9].endswith(".png"):
            continue
        name = p[9]
        if not name.startswith("left/"):
            continue
        qw, qx, qy, qz, tx, ty, tz = map(float, p[1:8])
        R_cw = Rotation.from_quat([qx, qy, qz, qw])               # cam_from_world
        center = -R_cw.inv().apply([tx, ty, tz])
        poses[int(os.path.splitext(os.path.basename(name))[0])] = (R_cw.inv(), center)
    return poses


def _to_trajectory(poses, rec, seed):
    keys = np.array(sorted(poses))
    t = rec.times_ms[keys]
    key_track = make_trajectory(t, np.array([poses[k][1] for k in keys]),
                                Rotation.concatenate([poses[k][0] for k in keys]))
    if seed is not None:
        return interpolate_with_seed(t, key_track, resample(seed, rec.times_ms))
    return resample(key_track, rec.times_ms)


def _biggest_model(sparse):
    """mapper may split a recording into several models; keep the one with most data."""
    models = [d for d in sparse.iterdir() if d.is_dir() and ((d / "images.bin").exists() or (d / "images.txt").exists())]
    if not models:
        raise RuntimeError(f"COLMAP produced no model in {sparse}")
    size = lambda d: sum(f.stat().st_size for f in d.glob("images.*"))
    return max(models, key=size)


# ---------- from scratch ----------

def _loop_pairs(rec, keys, track, overlap, revisit_m, revisit_deg, max_revisits):
    """Image pairs for loop closure: each stereo pair, temporal neighbours, and for every frame up to
    `max_revisits` later frames (spread out in time) that see the scene from a similar pose."""
    _, p, R = split(resample(track, rec.times_ms[keys]))
    n = len(keys)
    frame_pairs = {(a, b) for a in range(n) for b in range(a + 1, min(n, a + overlap + 1))}
    revisits = 0
    for a in range(n):
        far = np.arange(a + overlap + 1, n)
        if not len(far):
            continue
        d = np.linalg.norm(p[far] - p[a], axis=1) / revisit_m
        ang = np.degrees((R[far].inv() * R[a]).magnitude()) / revisit_deg
        ok = (d < 1) & (ang < 1)
        chosen = []
        for b in far[ok][np.argsort((d + ang)[ok])]:
            if all(abs(int(b) - c) > overlap for c in chosen):
                chosen.append(int(b))
            if len(chosen) == max_revisits:
                break
        frame_pairs.update((a, b) for b in chosen)
        revisits += len(chosen)
    names = [f"left/{keys[a]:06d}.png right/{keys[a]:06d}.png" for a in range(n)]
    for a, b in sorted(frame_pairs):
        names += [f"{sa}/{keys[a]:06d}.png {sb}/{keys[b]:06d}.png" for sa in ("left", "right") for sb in ("left", "right")]
    return names, revisits


@kind("colmap_sfm")
def colmap_sfm(cfg, rec, ctx):
    """cfg: {"stride": 3, "overlap": 10, "mapper": "mapper" | "global_mapper",
             "seed": optional approach used only to fill frames between keyframes,
             "pairs_from": optional approach whose poses pick revisit pairs for loop closure
                           (only which images to match; COLMAP still solves every pose itself),
             "revisit_m": 0.15, "revisit_deg": 20, "max_revisits": 5}"""
    exe = _colmap(ctx)
    work = ctx.workdir(cfg["_name"], rec.name)
    keys = _key_frames(rec, int(cfg.get("stride", 3)))
    seed = ctx.get(cfg["seed"], rec) if cfg.get("seed") else None
    if not ctx.dry_run:
        _prepare_images(rec, work, keys)
    else:
        ctx.log(f"  would link {len(keys)} stereo frames into {work / 'images'}")
    db = _features(rec, work, ctx, exe, cfg)
    extra = cfg.get("extra_args", {})
    if cfg.get("pairs_from"):
        source = ctx.get(cfg["pairs_from"], rec)
        pairs = work / "pairs.txt"
        if not ctx.dry_run:
            names, revisits = _loop_pairs(rec, keys, source, int(cfg.get("overlap", 10)), float(cfg.get("revisit_m", 0.15)),
                                          float(cfg.get("revisit_deg", 20)), int(cfg.get("max_revisits", 5)))
            pairs.write_text("\n".join(names) + "\n")
            ctx.log(f"  {len(names)} image pairs, {revisits} revisit frame pairs")
        ctx.run_cmd([exe, "matches_importer", "--database_path", db, "--match_list_path", pairs,
                     "--match_type", "pairs", "--FeatureMatching.use_gpu", 0, *extra.get("matches_importer", [])],
                    log_file=work / "colmap.log")
    else:
        ctx.run_cmd([exe, "sequential_matcher", "--database_path", db,
                     "--SequentialMatching.overlap", cfg.get("overlap", 10),
                     "--FeatureMatching.use_gpu", 0, *extra.get("sequential_matcher", [])], log_file=work / "colmap.log")
    sparse = work / "sparse"
    if sparse.exists() and not ctx.dry_run:
        shutil.rmtree(sparse)
    sparse.mkdir(exist_ok=True)
    mapper = cfg.get("mapper", "mapper")
    if mapper not in ("mapper", "global_mapper"):
        raise ValueError("mapper must be 'mapper' or 'global_mapper'")
    ctx.run_cmd([exe, mapper, "--database_path", db, "--image_path", work / "images", "--output_path", sparse,
                 *FIXED[mapper], *extra.get(mapper, [])], log_file=work / "colmap.log")
    if ctx.dry_run:
        return placeholder(rec)
    best = _biggest_model(sparse)
    txt = work / "model_txt"
    txt.mkdir(exist_ok=True)
    ctx.run_cmd([exe, "model_converter", "--input_path", best, "--output_path", txt, "--output_type", "TXT"],
                log_file=work / "colmap.log")
    poses = _read_left_poses(txt, rec)
    ctx.log(f"  registered {len(poses)}/{len(keys)} keyframes")
    return _to_trajectory(poses, rec, seed)


# ---------- refine a seed ----------

def _seed_pairs(rec, keys, seed, overlap, revisit_m, revisit_deg):
    """Image pairs: temporal neighbours plus far-apart frames that see the scene from a similar pose."""
    _, p, R = split(resample(seed, rec.times_ms[keys]))
    pairs = set()
    for a in range(len(keys)):
        for b in range(a + 1, min(len(keys), a + overlap + 1)):
            pairs.add((a, b))
        far = np.arange(a + overlap + 1, len(keys))
        if len(far):
            close = (np.linalg.norm(p[far] - p[a], axis=1) < revisit_m) & \
                    (np.degrees((R[far].inv() * R[a]).magnitude()) < revisit_deg)
            pairs.update((a, int(b)) for b in far[close])
    names = []
    for a, b in sorted(pairs):
        for sa in ("left", "right"):
            for sb in ("left", "right"):
                names.append(f"{sa}/{keys[a]:06d}.png {sb}/{keys[b]:06d}.png")
    return names


def _write_seed_model(db, folder, rec, keys, seed, R_cr, t_cr):
    """Text model with seed poses whose IDs match the database (cameras, rig, frames, images)."""
    con = sqlite3.connect(db)
    images = {name: (iid, cid) for iid, name, cid in con.execute("SELECT image_id, name, camera_id FROM images")}
    frame_of = {data_id: fid for fid, data_id in con.execute("SELECT frame_id, data_id FROM frame_data")}
    rig_of = dict(con.execute("SELECT frame_id, rig_id FROM frames"))
    con.close()
    k = rec.calibration["left"]
    w, h = rec.size
    folder.mkdir(parents=True, exist_ok=True)
    left_cam = images[f"left/{keys[0]:06d}.png"][1]
    right_cam = images[f"right/{keys[0]:06d}.png"][1]
    (folder / "cameras.txt").write_text(
        "".join(f"{c} PINHOLE {w} {h} {k['fx']} {k['fy']} {k['cx']} {k['cy']}\n" for c in (left_cam, right_cam)))
    rig_id = rig_of[frame_of[images[f"left/{keys[0]:06d}.png"][0]]]
    x, y, z, qw = Rotation.from_matrix(R_cr).as_quat()
    (folder / "rigs.txt").write_text(
        f"{rig_id} 2 CAMERA {left_cam} CAMERA {right_cam} 1 {qw} {x} {y} {z} {t_cr[0]} {t_cr[1]} {t_cr[2]}\n")
    _, p, R = split(resample(seed, rec.times_ms[keys]))
    frames, imgs = [], []
    Rcr = Rotation.from_matrix(R_cr)
    for j, i in enumerate(keys):
        R_cw = R[j].inv()                                       # rig (= left cam) from world
        t_cw = -R_cw.apply(p[j])
        li, ri = images[f"left/{i:06d}.png"][0], images[f"right/{i:06d}.png"][0]
        fid = frame_of[li]
        x, y, z, qw = R_cw.as_quat()
        frames.append(f"{fid} {rig_id} {qw} {x} {y} {z} {t_cw[0]} {t_cw[1]} {t_cw[2]} 2 CAMERA {left_cam} {li} CAMERA {right_cam} {ri}\n")
        imgs.append(f"{li} {qw} {x} {y} {z} {t_cw[0]} {t_cw[1]} {t_cw[2]} {left_cam} left/{i:06d}.png\n\n")
        R_r = Rcr * R_cw
        t_r = Rcr.apply(t_cw) + t_cr
        x, y, z, qw = R_r.as_quat()
        imgs.append(f"{ri} {qw} {x} {y} {z} {t_r[0]} {t_r[1]} {t_r[2]} {right_cam} right/{i:06d}.png\n\n")
    (folder / "frames.txt").write_text("".join(frames))
    (folder / "images.txt").write_text("".join(imgs))
    (folder / "points3D.txt").write_text("")


@kind("colmap_ba")
def colmap_ba(cfg, rec, ctx):
    """cfg: {"seed": approach, "stride": 2, "overlap": 8, "revisit_m": 0.15, "revisit_deg": 20}"""
    exe = _colmap(ctx)
    seed = ctx.get(cfg["seed"], rec)
    work = ctx.workdir(cfg["_name"], rec.name)
    keys = _key_frames(rec, int(cfg.get("stride", 2)))
    log = work / "colmap.log"
    extra = cfg.get("extra_args", {})
    if not ctx.dry_run:
        _prepare_images(rec, work, keys)
    db = _features(rec, work, ctx, exe, cfg)
    pairs = work / "pairs.txt"
    if not ctx.dry_run:
        pairs.write_text("\n".join(_seed_pairs(rec, keys, seed, int(cfg.get("overlap", 8)),
                                               float(cfg.get("revisit_m", 0.15)), float(cfg.get("revisit_deg", 20)))) + "\n")
    ctx.run_cmd([exe, "matches_importer", "--database_path", db, "--match_list_path", pairs,
                 "--match_type", "pairs", "--FeatureMatching.use_gpu", 0, *extra.get("matches_importer", [])], log_file=log)
    seed_model, tri, ba, txt = (work / d for d in ("seed_model", "triangulated", "refined", "model_txt"))
    for d in (tri, ba, txt):
        d.mkdir(exist_ok=True)
    if not ctx.dry_run:
        R_cr, t_cr = _rig_config(rec, work / "rig.json")
        _write_seed_model(db, seed_model, rec, keys, seed, R_cr, t_cr)
    ctx.run_cmd([exe, "point_triangulator", "--database_path", db, "--image_path", work / "images",
                 "--input_path", seed_model, "--output_path", tri, *FIXED["point_triangulator"],
                 *extra.get("point_triangulator", [])], log_file=log)
    ctx.run_cmd([exe, "bundle_adjuster", "--input_path", tri, "--output_path", ba,
                 *FIXED["bundle_adjuster"],
                 "--BundleAdjustmentCeres.max_num_iterations", cfg.get("ba_iterations", 100),
                 *extra.get("bundle_adjuster", [])], log_file=log)
    ctx.run_cmd([exe, "model_converter", "--input_path", ba, "--output_path", txt, "--output_type", "TXT"], log_file=log)
    if ctx.dry_run:
        return placeholder(rec)
    poses = _read_left_poses(txt, rec)
    ctx.log(f"  refined {len(poses)}/{len(keys)} keyframes")
    return _to_trajectory(poses, rec, seed)

"""Basalt adapter: our recording -> EuRoC folder + Basalt calibration/config -> basalt_vio -> left-camera poses.

Basalt facts this relies on (checked in basalt/src/vio.cpp and include/basalt/io/dataset_io_euroc.h):
  * EuRoC input: mav0/cam0|cam1/data.csv ("t_ns,filename") + data/ images, mav0/imu0/data.csv
    ("t_ns,wx,wy,wz,ax,ay,az", rad/s and m/s^2, gyro FIRST)
  * --save-trajectory tum writes ./trajectory.txt: "t_s tx ty tz qx qy qz qw" = IMU pose T_w_i
  * calibration "cam_time_offset_ns" is ignored by the VIO (commented out), so we shift image
    timestamps ourselves: image time on the IMU clock = frame time + offset (same sign as bench/common/imu.py)
  * images are 8-bit grayscale PNGs; pinhole camera model for rectified images (as in its KITTI converter)
"""

import json
import os

import numpy as np

from ..common.geometry import compose_body_offset, matrix_to_pose, read_trajectory
from ..common.imu import estimate_time_offset
from ..common.paths import ROOT, WORK, find_tool
from .base import kind, placeholder

BASALT_DATA = ROOT / "basalt" / "data"            # configs shipped with the source checkout
HINT = ("Install the macOS arm64 release (puts basalt_vio in ~/.local/bin):\n"
        "  curl -LsSf https://gitlab.com/VladyslavUsenko/basalt/-/raw/master/scripts/install.sh | sh\n"
        "or build basalt/ with CMake presets, or set BASALT_BIN to the folder with basalt_vio.")


def _pose_json(R, t):
    x, y, z, w = R.as_quat()
    return {"px": float(t[0]), "py": float(t[1]), "pz": float(t[2]),
            "qx": float(x), "qy": float(y), "qz": float(z), "qw": float(w)}


def write_calibration(rec, path, noise):
    """Basalt calibration from calibration.json (pinhole, rectified, known baseline + IMU extrinsics)."""
    T_i_c0 = rec.T_imu_cam
    T_c0_c1 = np.eye(4)
    T_c0_c1[:3, :3] = np.array(rec.calibration["stereo_transform"]["rotation_matrix_3x3_rowmajor"]).reshape(3, 3)
    T_c0_c1[:3, 3] = rec.calibration["stereo_transform"]["translation_m"]
    T_i_c1 = T_i_c0 @ T_c0_c1
    cams = []
    for side in ("left", "right"):
        c = rec.calibration[side]
        cams.append({"camera_type": "pinhole",
                     "intrinsics": {"fx": c["fx"], "fy": c["fy"], "cx": c["cx"], "cy": c["cy"]}})
    w, h = rec.size
    rate = 1000.0 / np.median(np.diff(rec.imu["t_ms"]))
    calib = {"value0": {
        "T_imu_cam": [_pose_json(*matrix_to_pose(T_i_c0)), _pose_json(*matrix_to_pose(T_i_c1))],
        "intrinsics": cams,
        "resolution": [[w, h], [w, h]],
        "vignette": [],
        "calib_accel_bias": [0.0] * 9,
        "calib_gyro_bias": [0.0] * 12,
        "imu_update_rate": float(rate),
        "accel_noise_std": [noise["accel_noise_std"]] * 3,
        "gyro_noise_std": [noise["gyro_noise_std"]] * 3,
        "accel_bias_std": [noise["accel_bias_std"]] * 3,
        "gyro_bias_std": [noise["gyro_bias_std"]] * 3,
        "cam_time_offset_ns": 0,
    }}
    path.write_text(json.dumps(calib, indent=2))


# Basalt's shipped configs drop stereo points from cameras closer than 5 cm
# (vio_min_triangulation_dist 0.05). Our baseline is 4.996 cm, so without this every point is lost.
ADAPTER_DEFAULTS = {"vio_min_triangulation_dist": 0.02}


def write_config(path, base_name, overrides):
    base = json.loads((BASALT_DATA / base_name).read_text())
    for k, v in {**ADAPTER_DEFAULTS, **overrides}.items():
        base["value0"][k if k.startswith("config.") else "config." + k] = v
    path.write_text(json.dumps(base, indent=2))


def write_euroc(rec, folder, offset_ms):
    """EuRoC layout with symlinked image folders and shifted image timestamps."""
    frames = rec.frames_dir()
    for cam, side in (("cam0", "left"), ("cam1", "right")):
        d = folder / "mav0" / cam
        d.mkdir(parents=True, exist_ok=True)
        link = d / "data"
        if not link.exists():
            os.symlink(frames / side, link)
        with (d / "data.csv").open("w") as f:
            f.write("#timestamp [ns],filename\n")
            for i, t in enumerate(rec.times_ms):
                f.write(f"{int(round((t + offset_ms) * 1e6))},{i:06d}.png\n")
    imu = rec.imu
    d = folder / "mav0" / "imu0"
    d.mkdir(parents=True, exist_ok=True)
    with (d / "data.csv").open("w") as f:
        f.write("#timestamp [ns],w_x,w_y,w_z,a_x,a_y,a_z\n")
        for t, g, a in zip(imu["t_ms"], imu["gyro"], imu["acc"]):
            f.write(f"{int(round(t * 1e6))},{g[0]:.9f},{g[1]:.9f},{g[2]:.9f},{a[0]:.9f},{a[1]:.9f},{a[2]:.9f}\n")


def resolve_offset(cfg, rec, ctx):
    """Image-to-IMU clock offset (ms): a number, or fitted to another approach's rotations."""
    src = cfg.get("offset_from", 0.0)
    if isinstance(src, (int, float)):
        return float(src)
    if src in ("none", "zero"):
        return 0.0
    track = ctx.get(src, rec)
    if ctx.dry_run:
        ctx.log(f"  would fit the image/IMU offset to '{src}'")
        return 0.0
    fit = estimate_time_offset(track, rec)
    ctx.log(f"  image/IMU offset from {src}: {fit['offset_ms']:+.1f} ms")
    return fit["offset_ms"]


@kind("basalt")
def basalt(cfg, rec, ctx):
    """cfg: {"use_imu": true, "config_base": "euroc_config.json", "config": {...overrides},
             "noise": {...}, "offset_from": 0 | ms | approach name, "threads": 0}"""
    use_imu = bool(cfg.get("use_imu", True))
    exe = ctx.require(find_tool("basalt_vio", "BASALT_BIN", ["~/.local/bin", ROOT / "basalt/build/relwithdebinfo",
                                                             ROOT / "basalt/build/release"]), "basalt_vio", HINT)
    offset = resolve_offset(cfg, rec, ctx) if use_imu else 0.0
    work = ctx.workdir(cfg["_name"], rec.name)
    noise = {"accel_noise_std": 0.02, "gyro_noise_std": 0.001, "accel_bias_std": 0.001, "gyro_bias_std": 0.0001}
    noise.update(cfg.get("noise", {}))
    if not ctx.dry_run:
        rec.export_frames(log=ctx.log)
        write_euroc(rec, work / "euroc", offset)
        write_calibration(rec, work / "calib.json", noise)
        write_config(work / "config.json", cfg.get("config_base", "euroc_config.json" if use_imu else "euroc_config_vo.json"),
                     cfg.get("config", {}))
        (work / "trajectory.txt").unlink(missing_ok=True)
    else:
        ctx.log(f"  would export frames to {rec.frames_dir()} and an EuRoC folder to {work / 'euroc'}")
    ctx.run_cmd([exe, "--dataset-path", work / "euroc", "--dataset-type", "euroc",
                 "--cam-calib", work / "calib.json", "--config-path", work / "config.json",
                 "--show-gui", 0, "--use-imu", int(use_imu), "--save-trajectory", "tum",
                 "--num-threads", cfg.get("threads", 0)],
                cwd=work, log_file=work / "basalt.log")
    if ctx.dry_run:
        return placeholder(rec)
    imu_poses = read_trajectory(work / "trajectory.txt")      # t in seconds, IMU poses
    imu_poses[:, 0] = imu_poses[:, 0] * 1000.0 - offset       # back to frame clock, ms
    R_i_c, t_i_c = matrix_to_pose(rec.T_imu_cam)
    return compose_body_offset(imu_poses, R_i_c, t_i_c)

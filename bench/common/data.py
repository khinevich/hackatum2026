"""Read one recording's allowed inputs. The reference trajectory is deliberately NOT exposed here:
only bench/eval reads trajectory.txt."""

import json
import os
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .paths import DATA, WORK

INPUT_FILES = ("left.mp4", "right.mp4", "imu.csv", "timestamps.csv", "calibration.json")


@dataclass
class Recording:
    name: str
    source: Path = field(default=None)

    def __post_init__(self):
        self.source = Path(self.source or DATA / self.name)
        missing = [f for f in INPUT_FILES if not (self.source / f).exists()]
        if missing:
            raise FileNotFoundError(f"{self.source}: missing {missing}")

    # ---- raw inputs ----
    @cached_property
    def times_ms(self):
        return np.loadtxt(self.source / "timestamps.csv", skiprows=1, ndmin=1)

    @cached_property
    def calibration(self):
        return json.loads((self.source / "calibration.json").read_text(encoding="utf-8-sig"))

    @cached_property
    def imu(self):
        """dict: t_ms (N,), acc (N,3) m/s^2, gyro (N,3) rad/s -- in the IMU frame."""
        raw = np.loadtxt(self.source / "imu.csv", delimiter=",", skiprows=1, ndmin=2)
        return {"t_ms": raw[:, 0], "acc": raw[:, 1:4], "gyro": np.deg2rad(raw[:, 4:7])}

    # ---- calibration helpers ----
    @property
    def K(self):
        c = self.calibration["left"]
        return np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1.0]])

    @property
    def size(self):
        c = self.calibration["left"]
        return int(c["width"]), int(c["height"])

    @property
    def baseline(self):
        return float(self.calibration["baseline_m"])

    @property
    def T_cam_imu(self):
        """4x4 mapping IMU-frame coordinates into left-camera coordinates (as given)."""
        return np.array(self.calibration["imu_to_left_camera"]["matrix_4x4_rowmajor"]).reshape(4, 4)

    @property
    def T_imu_cam(self):
        return np.linalg.inv(self.T_cam_imu)

    @property
    def R_cam_imu(self):
        return Rotation.from_matrix(self.T_cam_imu[:3, :3])

    # ---- sandboxed copy for external programs ----
    def input_dir(self):
        """Folder with symlinks to the five allowed input files only (no trajectory.txt)."""
        folder = WORK / "inputs" / self.name
        folder.mkdir(parents=True, exist_ok=True)
        for f in INPUT_FILES:
            link = folder / f
            if not link.exists():
                os.symlink((self.source / f).resolve(), link)
        return folder

    # ---- frames ----
    def frames_dir(self):
        return WORK / "frames" / self.name

    def export_frames(self, every=1, log=print):
        """Decode both videos to 8-bit grayscale PNGs: frames/<seq>/{left,right}/000123.png.
        Shared by Basalt and COLMAP. Re-uses an existing complete export."""
        import cv2
        out = self.frames_dir()
        n = len(self.times_ms)
        done = out / f".complete_every{every}"
        if done.exists():
            return out
        for side in ("left", "right"):
            (out / side).mkdir(parents=True, exist_ok=True)
            cap = cv2.VideoCapture(str(self.source / f"{side}.mp4"))
            i = 0
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if i % every == 0:
                        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        cv2.imwrite(str(out / side / f"{i:06d}.png"), gray, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                    i += 1
            finally:
                cap.release()
            if i != n:
                raise ValueError(f"{self.name}/{side}.mp4 has {i} frames, timestamps.csv has {n}")
            log(f"{self.name}: exported {side} frames")
        done.touch()
        return out

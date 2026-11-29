# Basalt

[Basalt](https://gitlab.com/VladyslavUsenko/basalt) is a visual-inertial odometry system: it follows
the camera through the video frame by frame using both cameras and the IMU.

## How it works

1. **Track points:** finds corners and follows each one into the next frame by matching small patches of
   brightness (optical flow), in both cameras.
2. **Depth from the stereo pair:** the two cameras are 5 cm apart, so a point seen in both gives its 3D
   position in metres.
3. **IMU between frames:** the gyro measures rotation and the accelerometer acceleration. That predicts
   the next pose, carries tracking through fast motion and gives the direction of gravity.
4. **Sliding-window optimization:** adjusts the last few keyframes and points so images and IMU agree.
   Older frames are summarized and dropped.

It is fast (about 7 s per recording) but has no loop closure: errors add up into drift and are never
corrected later.

## What the adapter does

- Writes the recording as a EuRoC folder (images + IMU in rad/s, gyro first) and a pinhole calibration
  (the IMU→camera transform inverted, right camera at the 5 cm baseline).
- Basalt ignores its own camera time-offset setting, so the adapter shifts the image timestamps by the
  measured camera/IMU offset (`offset_from`: a number in ms, or an approach whose rotations are matched
  against the gyro).
- Converts Basalt's IMU poses to left-camera poses.
- Configs in `configs/` are copied from Basalt (BSD-3). The adapter lowers
  `vio_min_triangulation_dist` to 2 cm: the shipped 5 cm is larger than our baseline, and Basalt then
  finds no 3D points at all.

## Approaches

| Approach | What it is | Position (mm) | Orientation (°) |
|---|---|---|---|
| `basalt_vio_dense` (10) | Cameras + IMU, denser feature grid, more keyframes | 4.207 | 0.3932 |
| `basalt_vo` (9) | Cameras only. Used to measure the camera/IMU time offset; loses track on `seq10` | 190.7 | 2.198 |

Archived (`archived.json`): default settings 4.892 mm, without time-offset correction 5.097 mm, IMU
trusted less 5.429 mm, IMU trusted more 4.543 mm. Basalt is 2–3× worse than the existing work, and
its orientation made every combination worse.

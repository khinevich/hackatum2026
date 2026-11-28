# Gyro orientation filter

Our own filter. It keeps a seed approach's positions and improves its orientation with the gyroscope.

## How it works

1. Finds the time offset between camera and IMU by matching the seed's rotation speed with the gyro's,
   searching ±60 ms. The existing work searched only ±15 ms, which is too narrow for `seq03` (−30.5 ms).
2. Integrates the gyro to get a smooth, high-rate orientation.
3. The gyro drifts slowly, the camera does not drift but is noisy: the filter takes the slow part of the
   difference from the seed and the fast part from the gyro (low-pass with `sigma_s`).

## Result

No gain on our best approaches: orientation stayed within 0.003° (`gyro_ew_full` 0.1764° vs 0.1745°).
The existing work's orientation is already as good as the gyro can make it. All entries are archived in
`archived.json`; the code stays for new seeds.

# Pitch script, v1 (the submitted pipeline)

For: `hackfleischTUM_task1_pitch_v1.pptx`, 7 slides, about 4 min 20 s at a calm pace.
Use this deck if we upload `submission/submission_task1_hackfleischTUM.zip` (the original submission).
A shorter version of each part is in that slide's speaker notes.

---

## 1 · Millimetre poses from a hand-held stereo camera (0:00–0:25)

Hi, we're hackfleischTUM, and we took the technical track.

A hand-held radar sees one small patch at a time. A patch is only useful if you know exactly where the
device was when it measured it. To combine radar measurements you need about a quarter of the wavelength.
At 80 gigahertz, that's under one millimetre.

So our job was millimetre poses from a hand-held stereo camera. On the ten reference recordings we're at
**1.80 millimetres and 0.17 degrees**, out of 59 approaches we built and measured.

## 2 · A new SLAM? Not by hand. (0:25–1:00)

We did not hand-write a new SLAM in a weekend.

From the first hour we had proven engines running: COLMAP, and Basalt, which comes from TUM's own
Computer Vision group, Professor Cremers' lab.

Next to them, we grew our own stereo pipeline with AI coding agents, one hypothesis at a time. Every
hypothesis had to prove itself in numbers.

Our edge isn't one more tracker. It's knowing which one to trust, and when, and combining engines whose
errors cancel.

## 3 · One bench, three engines (1:00–1:40)

Everything goes through one test bench. One command runs any method on any recording and scores it with
the jury's published rules: timestamps matched, position and orientation aligned separately, no scale
correction. Only the evaluator ever sees the reference.

59 approaches went through it, all on laptop CPUs, and every failure is archived with its numbers.

Three engines carried the work: our stereo pipeline at 1.84 millimetres, COLMAP at 1.96, and Basalt, fast
but drifting, at 4.2.

## 4 · Three silent defaults, three fixes (1:40–2:20)

Our biggest wins weren't clever algorithms. They were silent defaults.

Basalt only triangulates points more than 5 centimetres apart. Our baseline is 4.996. So it found no 3D
points and reported a camera that never moved. One setting, and seq01 went from 155 millimetres to 2.4.

COLMAP quietly re-estimated our stereo baseline, anything from 48.9 to 50.3 millimetres, and that breaks
the metric scale. We lock it now.

And our own pipeline searched the camera–IMU time offset only within 15 milliseconds. Two recordings need
more than 30. We widened it to 60.

## 5 · Best position + best orientation (2:20–3:00)

Here's the final pipeline. The trick is in the metric: the jury aligns position and orientation
separately, so we take each from its best source.

Position is a frame-by-frame average of our stereo pipeline and COLMAP smoothed with the IMU. Their errors
differ, so the average beats both: **1.80 millimetres**.

Basalt is only a referee. It never enters the average, but it can veto a method on a frame where that
method is far off. That caught a 10-millimetre COLMAP glitch in the scored set.

Orientation comes from our stereo pipeline just before its own IMU step, which turned out slightly more
accurate: **0.17 degrees**.

## 6 · 1.80 mm, and one recording is a third of it (3:00–3:35)

Nine of the ten reference recordings sit between 0.9 and 1.8 millimetres. Without seq10 we're at 1.31.

Seq10 alone is a third of our error. The camera swings at up to 70 degrees per second, and every method
drifts between those swings.

The scored set has no reference, so we compared our methods against each other. They agree within a
millimetre everywhere except seq19, which is seq10's twin. That's where we expect our biggest error.

## 7 · What worked, what didn't (3:35–4:20)

What worked: averaging independent methods, taking orientation before the IMU step, and Basalt as a
referee instead of a voter.

What didn't, and this is our favourite lesson: we were sure hand shake was the problem, so we dropped the
shaky frames. Orientation got worse, from 0.17 to 0.22 degrees. The shake is real motion, and the reference
has it too. Measure before you optimise.

Loop closure in COLMAP gave nothing, and the accelerometer is far too noisy to fix the scale.

Next: a GPU SLAM for the fast swings, and a live pose stream, so the scanner can place each radar patch
the moment it measures it. Thank you!

---

## Q&A cheat sheet

**How does your stereo pipeline work?**
It finds corners in the left image and the same corner in the right image along the same row, which gives
depth in metres from the 5 cm baseline. It tracks those points frame to frame and solves each pose (PnP).
It runs forward and backward in time and averages, then a SIFT pose graph ties distant frames together,
then two rounds of photometric refinement on keyframes (every 12th, then every 4th frame), then a window
that refines every frame against its ±3 neighbours, then an IMU step. All CPU, about 1.5–3 min per
recording on a MacBook.

**How did you use AI agents?**
We let coding agents write and test hypotheses fast: row-search stereo matching, forward-backward
tracking, photometric refinement, and more. Every hypothesis was scored; only what measured better stayed.
The bench keeps the record.

**Where does the metric scale come from?**
The stereo baseline in `calibration.json`, 49.96 mm. That's also why COLMAP changing it was so bad.

**What is Basalt?**
Visual-inertial odometry by Vladyslav Usenko and Nikolaus Demmel in Prof. Cremers' group at TUM. Sliding
window, cameras plus IMU, no loop closure. About 7 s per recording, but 4.2 mm on our data, so it referees.

**Why not DROID-SLAM or another learned method?**
Our laptops have no NVIDIA GPU. It's the first thing we'd add: an independent method for the fast swings.

**What limits you at 1.8 mm?**
Our methods disagree with each other by only 0.4–1.0 mm, but both are 1–1.8 mm from the reference, with
errors pointing the same way (correlation about 0.9). The reference jitters 0.4–1.6 mm from frame to
frame, ours 0.13–0.42 mm. Part of what's left is in the reference itself.

**Why can position and orientation come from different methods?**
The jury fits one alignment for positions and a separate one for orientations, so each half is scored on
its own.

**Is it real-time?**
No, offline: 4–8 min per recording on a laptop CPU. Real time is our next step.

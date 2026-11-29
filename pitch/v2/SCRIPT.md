# Pitch script, v2 (with the recovered consensus orientation)

For: `hackfleischTUM_task1_pitch_v2.pptx`, 8 slides, about 4 min 45 s at a calm pace.
Use this deck if we upload `submission/v2/submission_task1_hackfleischTUM.zip`. The numbers on the slides
must match the zip we upload.
A shorter version of each part is in that slide's speaker notes.

---

## 1 · Millimetre poses from a hand-held stereo camera (0:00–0:25)

Hi, we're hackfleischTUM, and we took the technical track.

A hand-held radar sees one small patch at a time. A patch is only useful if you know exactly where the
device was when it measured it. To combine radar measurements you need about a quarter of the wavelength.
At 80 gigahertz, that's under one millimetre.

So our job was millimetre poses from a hand-held stereo camera. On the ten reference recordings we're at
**1.80 millimetres and 0.168 degrees**, out of 67 approaches we built and measured.

## 2 · A new SLAM? Not by hand. (0:25–0:55)

We did not hand-write a new SLAM in a weekend.

From the first hour we had proven engines running: COLMAP, and Basalt, which comes from TUM's own
Computer Vision group, Professor Cremers' lab.

Next to them, we grew our own stereo pipeline with AI coding agents, one hypothesis at a time.

Our edge isn't one more tracker. It's knowing which one to trust, and when.

## 3 · One bench, three engines (0:55–1:30)

Everything goes through one test bench. One command runs any method on any recording and scores it with
the jury's published rules. Only the evaluator ever sees the reference.

67 approaches went through it, all on laptop CPUs, and every failure is archived with its numbers.

Three engines carried the work: our stereo pipeline at 1.84 millimetres, COLMAP at 1.96, and Basalt, fast
but drifting, at 4.2.

## 4 · Three silent defaults, three fixes (1:30–2:05)

Our biggest wins weren't clever algorithms. They were silent defaults.

Basalt only triangulates points more than 5 centimetres apart, and our baseline is 4.996. So it saw no 3D
points at all. One setting: seq01 from 155 millimetres to 2.4.

COLMAP quietly re-estimated our stereo baseline, which breaks the metric scale. We lock it now.

And our own pipeline searched the camera–IMU time offset only within 15 milliseconds, while two recordings
need more than 30. We widened it to 60.

## 5 · Best position + best orientation (2:05–2:40)

The jury aligns position and orientation separately, so we take each from its best source.

Position is a frame-by-frame average of our stereo pipeline and COLMAP smoothed with the IMU: **1.80
millimetres**. Basalt is only a referee: it can veto a method on a frame where that method is far off,
which caught a 10-millimetre COLMAP glitch in the scored set.

Orientation comes from a consensus of three refinements of our stereo pipeline: **0.168 degrees**. And
that one has a story.

## 6 · A lost result, recovered (2:40–3:20)

One of our hypothesis runs had saved the best orientation of anything we had. But how it was made was not
recorded, so we couldn't run it on the scored recordings.

So we searched: every combination of the saved runs, through the consensus step. Exactly one combination
reproduces it, to zero millimetres on every frame. It's our pipeline's window stage plus two independent
refinements: a multi-view bundle adjustment and a global stereo map.

We rebuilt that as one bench approach and reran everything from the input files. Orientation error went
from **0.1725 to 0.1675 degrees**, better or equal on nine of ten recordings. On fast-swing recordings it
automatically trusts the extra refinements less.

## 7 · 1.80 mm, and one recording is a third of it (3:20–3:55)

Nine of the ten reference recordings sit between 0.9 and 1.8 millimetres. Without seq10 we're at 1.31.

Seq10 alone is a third of our error. The camera swings at up to 70 degrees per second, and every method
drifts between those swings.

The scored set has no reference, so we compared our methods against each other. They agree within a
millimetre everywhere except seq19, which is seq10's twin. That's where we expect our biggest error.

## 8 · What worked, what didn't (3:55–4:40)

What worked: averaging independent methods, recovering the consensus orientation, and Basalt as a referee
instead of a voter.

What didn't, and this is our favourite lesson: we were sure hand shake was the problem, so we dropped the
shaky frames. Orientation got worse, from 0.17 to 0.22 degrees. The shake is real motion, and the reference
has it too. Measure before you optimise.

Loop closure in COLMAP gave nothing, and the accelerometer is far too noisy to fix the scale.

Next: a GPU SLAM for the fast swings, and a live pose stream, so the scanner can place each radar patch
the moment it measures it. Thank you!

---

## Q&A cheat sheet

Everything from the v1 cheat sheet applies ([../v1/SCRIPT.md](../v1/SCRIPT.md)). Extra questions for v2:

**What exactly is the consensus?**
Start from the window stage of our pipeline. Take two other refinements of the same recording: a
multi-view bundle adjustment and a global stereo map. Rotate each onto the main track, then average the
position and rotation differences. Each candidate's weight is `1 / (1 + (disagreement / 3 mm)²)`, so a
candidate that disagrees a lot barely counts.

**How did you find the recipe?**
Brute force: every seed and every combination of up to three saved runs, at four weight settings, compared
with the saved result. One combination matched to 0.0000 mm on every frame.

**Isn't that overfitting to the ten reference recordings?**
We kept the original setting (3 mm, both candidates) instead of picking the best-looking one. 2 mm looked
slightly better on the reference recordings, and we didn't take it. Then we reran everything from the
input files on a different machine and scored it: 9 of 10 recordings better or equal.

**Where is it worse?**
seq10, slightly: 0.373° → 0.380°. On fast swings the candidates disagree with the main track, so their
weights drop by themselves (seq10: 0.04 and 0.31; the scored seq19: about 0.15 each).

**Did the positions change?**
No. They're byte-identical to the first submission; only the orientations changed.

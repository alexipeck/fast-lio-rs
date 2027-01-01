# lio-loop

The redetection step for FAST-LIO's odometry.

FAST-LIO matches every scan to one map and never corrects the past. When the sensor returns to a
place with more drift than the matcher's reach, the new points are laid beside the old ones and the
drift stays in. `lio-loop` finds the place again and moves the whole path.

The odometry already says roughly where the sensor is, and the accelerometer holds roll and pitch.
So a place seen before is looked for only near where it should be, over shift and heading:

| Step | What it does |
| --- | --- |
| Keyframes (`keyframe`) | Every metre of travel, 20° of turning or 10 s, the last second of points (ten frames at 10 Hz, twenty at 20 Hz; one point a 0.15 m cube) as a cloud in the sensor's frame, with the odometry's pose |
| Candidates (`candidates`) | For each keyframe, the older keyframes the odometry puts within reach (3 m plus the drift allowed for: 1 m plus 1 % of the travel since, at most 8 m), at the same height (1 m plus 0.2 % of the travel since), after at least 15 m of travel. The nearest of each old pass, two passes a keyframe |
| Search (`register`) | The old map there is five keyframes placed by the odometry. Every shift (0.4 m steps) and heading (1° steps) in the window is scored by how many of the keyframe's points land in a cell the old map occupies |
| Fit (`register`) | The best three go to a point-to-plane fit. It reports the points that agree (within 8 cm of the old surface), their RMS, and how firmly the weakest direction of shift is held |
| Accept (`accept`) | A fit is kept when enough points agree (800, or 300 if they are a quarter of a small keyframe), 80 % of those with an old surface nearby agree, no direction slides, and a neighbouring keyframe found the same correction by itself (within 0.2 m and 1°) |
| Pose graph (`graph`) | The odometry between neighbouring keyframes, the kept redetections weighted by the fit's own information, and each keyframe's roll and pitch held to the odometry's. Solved by Gauss-Newton on a skyline Cholesky factor; a redetection that disagrees with the rest after the first solve is dropped and the graph solved again |

The fits run as a Pipefitter pipeline (one node on every core). Everything else is a pure function of
the keyframes, and results are sorted before use, so a run gives the same output every time.

## Running it

```sh
# keyframes and the path from a recording (in the UAV repository: companion/glim/jt128-bag)
lio-sch16t --angles A --firetimes F --sch16t-rot R… --imu-offset X,Y,Z --keyframes DUMP IN.pcap

# the redetection step
cargo run --release -p lio-loop -- DUMP OUT
```

`OUT/trajectory.tum` is the path at every frame after the solve, `OUT/keyframes.tum` the keyframes,
`OUT/loops.tsv` every search with its fit and what became of it. `--withhold T0:T1` leaves out the
redetections with a keyframe in that stretch of time, to score a place without its own loops.

### Walks out and back

On a walk that comes back along its own line, a pass in the opposite direction sees little of what the
first pass saw (6 to 12 % of the points on one recording), and its cloud can be tipped against the first by
half a degree. The solve holds the keyframes' tilt, so the tilt such a match asks for comes out as a shift, and the
way back slides along the path. These switches bear on this, all off by default:

| Switch | What it does |
| --- | --- |
| `--least-share 0.2` | Every redetection must agree on that share of the keyframe's points. Leaves the thin matches out and keeps the well-shared ones: the one to try first |
| `--loop-ways no-opposite` | Leaves out every pair of keyframes travelled in opposite directions |
| `--loop-tilt-free` | A redetection speaks of place and heading only, not of tilt |
| `--loop-max-tilt DEG` | Refuses a redetection that tips the keyframe's cloud by more than that. At 0.3 to 0.5 it took out most of the slide on one recording, but unevenly: how much hung on where the recording began |
| `--loop-level-fit` | Fits heading and shift only; the cloud's tilt stays the start path's. Most of the slide came back: the tilt goes into the shift inside the fit |
| `--loop-sight-free M-PER-M` | A redetection that a range error common to both passes would shift by more than this, metre for metre, has no say in that direction. Changed little on recordings: passes in opposite directions mostly share what lies beside the path, seen from one side by both |
| `--same-side DEG` | Matches a point only to old surface seen from its own side. It did not cure the slide |

## The tree-anchor pass

A second pass over a recording with the trees a first pass found (`anchor.rs`). A trunk stands
still, so every sighting of one trunk must put it in one place. Only the keyframes' poses move;
the points are never changed.

1. The first pass's cloud goes through a tree detector (Arbor's `qsm-stats.csv`: the trees with a
   measured stem). The trees only say which returns belong to which trunk.
2. `lio-sch16t --corrected OUT/trajectory.tum --trees QSM-STATS.csv --trunk-points TRUNK.bin` reads
   the recording again and keeps the returns within 0.6 m of each trunk (the file is laid out
   below).
3. `lio-loop DUMP OUT2 --trees QSM-STATS.csv --trunk-points TRUNK.bin` finds each trunk in each
   keyframe's returns, in half-metre slices of height (a circle of the tree's radius: a vote for
   the centre, then a fit), and solves the pose graph again with each slice of each trunk a
   landmark shared by its sightings. The sightings are found once, at the first pass's poses.

How a trunk is told from what stands round it: a trunk is straight over a few metres of height and
a branch is not. In each slice the three best-voted circles are candidates; a keyframe's sightings
of a trunk are those within 3 cm of one straight line (leaning at most 15°) through at least three
slices. They are trusted to their own scatter (flight-1: 3 cm across the line of sight). Where no
such line is found, the best-voted circle of each slice is still used, trusted to its looser
scatter (9 cm): these keep the path tied together where straight trunks are few. The scores are
read from the sightings on a straight trunk.

**The drift check.** The solve runs only where the path shows drift. Before solving, the passes
over each trunk in the solve are compared: how far apart two passes put it across the line of
sight (median over the pairs), against how much one pass's sightings scatter. Above 3 times the
scatter (`--drift-factor`) the path is solved; at or below it, or with fewer than 10 pairs, it is
left exactly as the redetection step gave it. `--anchor always` solves regardless, `--anchor
never` only reports, and `--anchor trial` decides in another way (below). When the path is left, the printout's closing line says which it was: the
trunks show too little drift to act on (with the ratio and the threshold), or, as a `WARNING`,
there were too few pairs of passes to judge by (with the count and the need): a drifted path may
then have been left alone. The reason for the check: on a path with no drift left the solve moves the path by the
sightings' own scatter and the trunks kept out of it end no closer (flight-1: 0.032 m to 0.040 m).
The factor is placed from flight-1 with heading drift put in at six levels: at 3.2 times the solve
breaks even at the median and gains at 90 %, at 5.8 times it halves the median gap. One flight,
35 pairs.

**On a recording with drift of its own the factor of 3 does not carry over** (a handheld walk through forest with a second scanner, 27 Dec 2026). As
walked, with little drift, the check reads 0.9 and rightly leaves the path. With cold starts put in, the path drifts by up to
25 cm, and the check reads only 1.9 and still leaves it. A review on 28 Dec found that the pass needs mending before the
factor is worth changing: forced on that path, it brought two passes at one spot only from 31 to 26 mm of each other and made
moves over 10 to 150 s worse, and the offset along the line of sight that it takes out (below) also takes in real drift.

**The trial.** `--anchor trial` does not ask the drift check. It solves as `always` does, then lets the
trees held out of the solve (`--hold-out`) judge the move, since they had no part in it:

- *What is compared:* two things, on the path as it came and on the moved one, both across the line of
  sight. The gap: how far apart two passes put a held-out trunk (median over the same pairs of passes).
  The scatter: how rough one pass of three or more sightings draws it (the change of each pass, and the
  median of those changes).
- *More than chance:* the held-out trees are drawn again 10,000 times. They are drawn by patches: 10 m
  squares of the map, as many as hold a held-out tree with a pair of passes or a pass of three sightings,
  some more than once, each with all its trees, pairs and passes. Neighbouring trees go wrong together,
  so trees drawn one by one would give too narrow an interval. The draws start from a fixed seed, so the
  same input gives the same answer.
- *Kept:* only if the 95 % interval of the gap's change lies wholly under zero (the passes come
  together), and one pass is not rougher: the interval of the scatter's change does not lie wholly over
  zero, or the change at the median is under 1 mm. A roughening must be both sure and at least 1 mm to
  undo a move.
  The output is then that of `always`, file for file: the path that was judged, solved with three
  quarters of the trees. It is not solved again with all of them, as nothing would have judged that path.
- *Not kept:* the output is that of `never`, file for file. The closing line says which of the two
  conditions the move did not meet; where it met neither, it names the gap.
- *Too few to judge by:* under 10 patches that hold a held-out tree seen on two passes, nothing is
  solved, the path is left and the closing line is a `WARNING`. With so few the interval is too narrow to
  be trusted. Ten patches want a site of some size: a plot of 30 by 30 m cannot have them.

The closing line gives the gap and the scatter before and after, both intervals, and the counts of trees,
patches, pairs and passes. A trial takes as long as `always`. It judges sideways only: what `--ground` or
`--terrain` do to the heights is kept or dropped with the rest.

*Changed on 28 Dec 2026.* The trial of the day before drew single trees, asked for 10 of them, and looked
at the gap alone. It can now refuse a move because single passes got rougher, its intervals are a little
wider, it needs 10 patches where it needed 10 trees (so some recordings it judged before now get the
`WARNING`), and its closing line has more in it. `check`, `always` and `never` are as they were.

*Changed on 29 Dec 2026.* The second condition has a least size of 1 mm. Before, any sure roughening
undid a move: on a made-up recording a move that closed two passes from 100 mm to 0 was put back because
one pass got 0.15 mm rougher. `--anchor trial` is now refused together with `--wide` or `--wide-score`.

*How far it can be trusted.* The trial is an option, not the default. Four things are known against it.

- On a simulated site, where the true path is known, it was tried on 80 solves (28 Dec 2026): it kept 4
  moves that, judged by the true path, drew trunks more blurred, all on a path the pass had already
  mended once, and it could not judge 21 for want of patches. The drift check kept no such move there,
  and took every clear gain. The least size changes none of those 80.
- Held-out trees are seen from the same keyframes as the trees in the solve, so they are not a wholly
  independent witness.
- Its answer can hang on which quarter of the trees is held out. On one real recording a reviewer drew
  the quarter at random 400 times: about half of the draws kept the move and half put it back. Near the
  edge of either condition, one run of the trial is a coin toss. Run it with another `--hold-out` share
  before believing it.
- One millimetre is not the same demand on every scanner. One pass scatters about 3 mm on clean
  simulated trunks, 8 to 10 mm with a handheld scanner in a forest, and about 40 mm with a scanner flown
  over one: fifteen times apart. A roughening of 1 mm is a third of the scatter in the first case and a
  fortieth in the last. The size was chosen on the handheld recordings and has not been shown to carry
  over.

*Known limits of the trial.*

- It judges across each sighting's line of sight as that line lay on the path as it came. A move that
  turns a keyframe turns its line of sight too, and the judge does not follow. For the turns a solve
  makes, fractions of a degree, that is far under the scatter; it would matter for a move that turns
  keyframes by degrees.
- Not with `--wide`. There the pass joins trunks that the tree table holds twice, and the trial would
  judge the trees as the table numbers them, so a trunk split in two by drift would be missing from the
  judgement. The program refuses the pair.
- The undoing of a refused move is tested on made-up recordings with `--scale` and `--window`. With
  `--imu-factors` and with `--photo-calib` it is tested piece by piece (the IMU state, the gravity offset
  and the lens calibration are each shown to be put back), not on a whole run.

What the pass does with the sightings:

- **The sightings' constant offset along the line of sight is measured and taken out.** Passes that see a
  trunk from different sides disagree by a common amount along the line of sight (flight-1:
  −0.08 to −0.10 m, the centre too near the sensor; a handheld walk: +0.01 to +0.02 m). It does not
  grow with the time between the passes, so it is not drift, and a solve that is left to explain it
  bends the path. Its cause is not established: returns from branches in front of the bark, or the
  sensor's spread in depth. Only the constant offset is fitted by default (`--ray-slope` held at 0;
  `--ray-slope fit` restores fitting a slope with range). A range slope scales every sighting's range,
  so leaving it free absorbs scale error on the path into a fake slope and injects an across-ray gap
  whenever two passes see a trunk at unequal ranges.
- **A sighting is trusted across the line of sight** (to the scatter measured inside single
  passes) and little along it (0.12 m more).
- **Each landmark is held loosely (0.3 m) to where the first pass put it.** Without that, nothing
  but keyframe 0 says where the far end of the path lies, and path and trunks swing about the
  start together.
- Every fourth tree is held out of the solve (`--hold-out`) and scored: how far apart the passes
  put its centre before and after.

`--inject-drift DEG-PER-M` tests the pass: the heading is turned by that much per metre travelled,
the redetections are dropped, and the trunks are left to pull it back.

`OUT2` also holds `base.tum` (the path before), `fits.tsv` (the sightings), `pairs.tsv` (pairs of
passes over a trunk: as found, with the offset out, and after) and `sections.tsv` (the held-out
trunks' returns).

What it cannot do: it makes the map agree with itself, each trunk in one place. A slow bend of the
whole path that every trunk shares is not seen by the trunks. A trunk is found only within 0.6 m
of where the first pass mapped it, so drift beyond that needs the redetection step first.

### The trunk-points file

`TRUNK.bin` holds the returns near each trunk, frame by frame (`anchor::TrunkWriter` writes it,
`anchor::read_trunk_points` reads it; a ground file is laid out the same). Each return says which
tree it is near and where it lies, and also which laser made it, how strong it was and when it was
taken, so that what is found on a trunk can be traced to a laser and to a time inside the frame.
Everything is little-endian.

| bytes | type | what |
| --- | --- | --- |
| 8 | | the magic, `LIOTRNK2` |
| 8 | `u32`, `u32` | the guard: 4,294,967,295, then 0 |
| then per frame: 4 | `u32` | the frame's number: its line in `frames.tum`, from 0 |
| 4 | `u32` | the count of its returns |
| 24 × count | | its returns |

One return, 24 bytes:

| at | type | what |
| --- | --- | --- |
| 0 | `u32` | treeID |
| 4 | `f32×3` | the point in the sensor's frame at the frame's pose (m) |
| 16 | `i32` | when it was taken: nanoseconds after the frame's time |
| 20 | `u8` | the laser that made it (JT128: 0 to 127, the angle file's channel less 1) |
| 21 | `u8` | its strength as the scanner reports it (JT128: the reflectivity byte, 0 to 255) |
| 22 | `u8` | which of the last three are recorded: bit 0 the laser, bit 1 the strength, bit 2 the time |
| 23 | `u8` | spare, written as 0 |

- The frame's time is the time on its line of `frames.tum`, which is the frame's end. Most returns
  were taken before it, so the number at byte 16 is mostly negative. A return's own time stamp is
  the frame's time plus that number.
- One of the three that is not recorded is written as 0, and byte 22 says so: a 0 there is not a
  laser 0, a strength 0 or a time 0. A writer that is given only the tree and the point (the old
  call, `TrunkWriter::frame`) records none of the three.
- Frames with no returns are left out.

This is the second layout. The first, `LIOTRNK1`, had no guard and 16-byte returns: the treeID and
the point only. Files in it are still read, and their returns come back with none of the three. A
reader written for the first layout cannot take a file of the second for its own: one that checks
the magic refuses it, and one that skips the magic meets the guard, which to it is a frame numbered
4,294,967,295 with no returns, a frame no path holds.

`lio-loop` itself does not use the three yet. It lays the returns together by keyframe and tree and
fits circles to their places; `fits.tsv` and `sections.tsv` are as before.

## Limits

- It runs after the odometry, on stored keyframes. Nothing is fed back into FAST-LIO's filter or
  map, so FAST-LIO still lays a second copy of a place beside the first when it returns with drift.
- The search uses the odometry's poses alone, so its window must cover the whole drift since the
  place was last seen (8 m at most).
- The factor is stored by rows without reordering: fine for a thousand keyframes, slow for many
  thousands.

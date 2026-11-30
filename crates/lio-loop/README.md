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

The fits run as a Piper pipeline (one node on every core). Everything else is a pure function of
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

## Limits

- It runs after the odometry, on stored keyframes. Nothing is fed back into FAST-LIO's filter or
  map, so FAST-LIO still lays a second copy of a place beside the first when it returns with drift.
- The search uses the odometry's poses alone, so its window must cover the whole drift since the
  place was last seen (8 m at most).
- The factor is stored by rows without reordering: fine for a thousand keyframes, slow for many
  thousands.
- Dependencies: Piper is taken from its Git repository, which `deny.toml` does not list.

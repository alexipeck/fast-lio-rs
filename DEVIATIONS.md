# Deviations from FAST-LIO

By default this implementation behaves exactly like hku-mars/FAST_LIO at commit `7cc4175`. Every exception is listed here with what differs, why, and where in the C++ it departs.

## Always on

These fix memory-safety defects in the C++. They don't change results for inputs the C++ handles correctly.

- **`res_last` and `point_selected_surf` are sized to the scan.** In the C++ they are fixed 100,000-element arrays (`src/laserMapping.cpp:76`, `:94`), and more than 100,000 downsampled points write past their end. Here they are `Vec`s that grow with the scan (`lio-core/src/lio.rs`).

## JT128 input (FAST-LIO has no JT128 handler)

- **Preprocessing** follows FAST-LIO's Velodyne/Ouster handlers (`src/preprocess.cpp`): keep every `point_filter_num`-th point in arrival order, then drop points within `blind`. Each point's time comes from the decoder, so the yaw-based time estimate those handlers fall back on is never used.
- **The decoder departs from Hesai's SDK in eight places**, all in `docs/hesai_jt128_decoder.md`:
  - Spin-up packets, across which the head doesn't advance, are dropped. With two returns a shot, both blocks of a packet are one firing at one angle, so the step is taken from the packet before.
  - The points of the 0.5 s after a spin-up are dropped, while the JT128 reads wrong after waking (`--wake-hold`). Their IMU samples are kept.
  - Zero-range points (no return) are dropped.
  - The time between a packet's firing blocks is derived from the packets' own times, not the SDK's fixed 111 µs (`DecoderConfig::sdk_block_spacing` restores it): 111.46 µs on the unit in hand, so a point's time moves by under a microsecond at 600 RPM.
  - IMU samples that the SDK's value comparison would merge are split back out, for a value held up to 1 s. A longer hold is a step of the sensor's clock or a hole in the stream.
  - With two returns a shot, a shot's two equal returns are one point, and two different ones are two points that know which they are (`Point::echo`).
  - The SDK's optical-centre correction is on (`--optical-centre`; the SDK leaves it off), so each point is measured from the axis origin rather than from the optical centre, which turns with the head. Its two angles are correctly rounded, as the SDK's are on glibc 2.43.
- **With two returns a shot, FAST-LIO gets one of them** (`Estimator::set_path_return`, `lio --path-return`): by default the one the return mode names first. The rays keep both.
- **Frames and results are paired by their start times.** FAST-LIO throws its buffers away when time steps back (`src/laserMapping.cpp`, the point cloud callback). The frames in them never come out, and `Estimator` drops their points too, instead of putting them on the next frames' poses (`Estimator::lost_frames` counts them).
- **IMU timestamps are packet arrival times.** The JT128's IMU counter field is always 0, so samples are stamped with the time of the packet that first carries them. The resulting latency can be offset with `--time-offset` (`time_offset_lidar_to_imu`).

## Outputs FAST-LIO doesn't have

These read the estimator's results and never feed back into it.

- **Per-point rays** (`lio-core/src/rays.rs`): origin, unit direction and range for every raw point, not only the downsampled ones FAST-LIO uses.
  - Each point's pose is interpolated from its frame's IMU timeline and anchored to the corrected end-of-frame state, the way FAST-LIO places points in its map.
  - Points not later than a frame's first timeline pose are extrapolated from it. FAST-LIO leaves them uncompensated in its own map; that affects at most a point or two per frame.
  - Everything but `Exp(ω·dt)` is composed once per IMU segment, and `Exp(ω·dt)` is applied to each point's vectors with Rodrigues' formula. Against composing every point's pose in full, one ray in 20 million differs, in its last float bit.
- **Frames before IMU initialisation get rays too**, from the current state as a constant pose. The sensor must be still during that time anyway.
  - Their reported state carries the configured extrinsic. FAST-LIO's own state only receives it when the initialisation completes, so the C++ would place those frames with an identity mounting. With the JT128's default identity extrinsic the two agree; they differ only when `--extrinsic-r` or `--extrinsic-t` is set.
  - This is the only difference in the per-frame CSV against the C++ harness, and it shows only in its first row or two.
- **The corrected path** in TUM format, the per-frame CSV, and the ASCII PCD map.
  - FAST-LIO publishes its odometry before filling in that frame's covariance.
  - FAST-LIO's covariance has position and rotation blocks swapped relative to ROS's order.
  - No covariance is written here yet.

## Opt-in (off by default)

- **The rerun stage of the refinement loop** (`lio-core/src/prior.rs`, `Lio::set_rerun`; UAV document 22). FAST-LIO run again over the same data with an earlier pass's corrected path and map:
  - At the first frame ending at or after each keyframe's time, four rows join the scan's point-to-plane rows in the same iterated update: the levelled position (x, y, z) and the heading about the filter's gravity, from the corrected path interpolated to the frame's end, each whitened to the scans' `LASER_POINT_COV` by its sigma, with a Huber bound. Roll and pitch are left to gravity.
  - Scan points look for their plane in a second, static ikd-tree of the corrected map first, and in FAST-LIO's own map only where that has too few neighbours within 2.24 m. The own map grows as before.
  - Priors and map come in the levelled world; the filter carries them into its own world with the shortest rotation taking its gravity at initialisation onto −z, and `Lio::levelling` gives that rotation back to the driver.
  - Without `set_rerun` nothing changes (the golden tests and a bit-for-bit rerun of the sim's front end check this).
- **Every point moved by the pose of its own time** (`LioConfig::first_pose_time`, `lio --first-pose-time 1`; `src/IMU_Processing.hpp`, `UndistortPcl`).
  - FAST-LIO's first pose of a frame is the state at the previous frame's end, labelled as if it were the new frame's start. When the previous frame ended early (its last lasers over open sky returned nothing), the label is late by that much. Where no IMU sample falls in the gap, the points before the frame's first IMU sample are moved by that pose, which is too old by the gap: by less than one IMU interval, 5 ms at 200 Hz. Where the gap is longer, an IMU sample falls inside it and the points take that one, so no point is moved by a pose older than one interval. The rays are placed by the same poses, so theirs are late too.
  - Counted on a forest flight of 1,770 frames: the previous frame ended early in 82. The stored pose was up to 14.9 ms older than its label, and over 5 ms older in 29 frames. In those 29 and 9 more an IMU sample lay in the gap, so no point used it. In the other 44 the first points were moved by a pose up to 4.0 ms too old (over 1 ms in 11 frames; 1,131 returns in all). In every other frame, and in every frame of two indoor walks, the pose is 0.08 ms old in the middle case and 0.25 ms at most: the pause between one turn's last shot and the next turn's first.
  - On, the first pose is labelled with its true time (`Timeline::start_offset`), for the map and the rays, and each point is moved once, from the pose before it (`compensate_each`). FAST-LIO's walk moves the frame's first point again for every earlier segment.
  - The switch moves a whole path by centimetres: 6 to 91 mm in the middle case over eight runs of 1 to 3 minutes, 106 mm at most. It does so in the indoor walks too, where no frame ended early. That is FAST-LIO's response to any change of no physical size, not the size of this fault, so runs made with and without the switch must not be mixed.
  - Off, nothing changes (the golden tests).
- **Per-frame residual statistics** in `FrameOutput` (`residual_mean`, `prior_map_features`, `prior`): outputs only.
- **A flatness gate, a spread weight and a random drop for the five neighbours of a match** (`lio-core/src/flat.rs`, `LioConfig::plane`; `src/laserMapping.cpp`, `h_share_model`, and `include/common_lib.h`, `esti_plane`).
  - FAST-LIO accepts the plane through a point's five nearest map points when none of the five lies more than 0.1 m off it, and the point itself within about 0.11 m times the square root of its range. Both are absolute distances. Neither looks at the shape of the five: a set less than 0.1 m thick passes whatever it is, five points along a stem pass with a plane whose tilt about the stem is set by where the world's origin happens to be, and all matches vote with the same weight.
  - The shape is taken from the scatter of the five about their centre: its three principal standard deviations, called length, width and thickness.
  - The gate (`PlaneGate`) leaves a match out when the thickness is more than a given share of the width, or when the width is under a given least size.
  - The spread weight multiplies the match's row by the square root of `((width - thickness) / length)^k`, as the incidence weight does with its own factor.
  - The random drop leaves out a given share of the matches that would be kept, by a hash of the frame's time and the point's index. It is a control: a gain that the gate shares with it comes from thinning, not from flatness.
  - `FrameOutput::plane` counts what was left out. `Lio::match_log` hands out every match of a frame's last iteration with its shape and what became of it; measuring changes no result.
  - Measured on 29 Dec 2026, and none of them is recommended in a forest. On two simulated forest walks with a known true path, FAST-LIO's own two tests refused under 4 % of the matches of any kind (ground, trunk, branch or leaf), though only a third of the matches were on ground. Gates with a thickness limit of 0.5, 0.25 and 0.125 of the width left out 21 to 72 % of the matches: 1 to 13 % of those on ground and 19 to 94 % of those on wood and leaves. On one stand the gates lowered the position error by up to 6 mm of 47 and widened the trunks by 1 to 20 mm; on the other every gate and both weights made position worse (by 8 to 55 mm of 51) and the trunks wider (by 5 to 38 mm). A random drop of the same share did neither, so the harm is in which matches go: the ground alone does not hold the path sideways. On a walk round a cylinder in a room the loosest gate (0.5) cut the width the path adds to the cylinder from 20 to 10 mm, where three random drops of the same share gave 16 to 20 mm; that is one recording.
  - Off, nothing of this runs and nothing changes (the golden tests; `tests/synthetic.rs` checks that the log moves no pose).
- **A hold on the level from the motion sensor** (`lio-core/src/level.rs`, `LioConfig::level`; `src/laserMapping.cpp`, `h_share_model`, and `include/IKFoM_toolkit/esekfom/esekfom.hpp`, `update_iterated_dyn_share_modified`).
  - FAST-LIO takes its attitude from the scans. The gyro only carries it from one scan to the next, and a steady turn the scan match asks for is booked as gyro bias, so a scan match that is a little wrong in a steady way leans the path's level further with every metre.
  - The hold keeps its own up: carried by the gyro (bias taken once, from a stretch at the start in which the sensor is seen to stand still), and drawn to the accelerometer over `tau` seconds, one scan at a time. With `aid`, the change of the filter's own velocity over the scan is taken off the accelerometer's reading first, so a steady push or a banked turn reads as what it is. A guard leaves a scan's reading out when its length is not within `band` of the standing length or the mean turning rate over the scan is above `rate`.
  - Every scan update is given two rows more: "the hold's up, turned into the world by the state's attitude, has no part along either level axis", to `sigma` radians. The rows have no part about the up axis: they say nothing about heading.
  - `Give::Joint` solves the two rows beside the scan's rows. The scan's rows still speak about the level then, and a tilt they ask for and the hold forbids is fitted by heading and place instead. `Give::Apart` first makes the scan rows' sums blind to the two level directions (`level::Freed`, a third branch in the update taken only when `DynShare::freed` is set): a tilt of the scan is solved for as an unknown of its own and dropped, so the scan says about heading and place what it says whatever its tilt.
  - The hold does not begin until the sensor has stood still for `stand` seconds; a run in which it never does is given no hold (`Lio::level_report` says so).
  - Off, nothing of this runs and nothing changes (the golden tests; the driver's paths byte for byte).
- **A weight by incidence for each match, a scope for it, and one weight for every match** (`LioConfig::incidence_weight`, `LioConfig::incidence_scope` and `lio-core/src/scope.rs`, `LioConfig::match_weight`; `src/laserMapping.cpp`, `h_share_model`).
  - FAST-LIO gives every point-to-plane row the same weight. The incidence weight multiplies a row by the square root of `cos^k θ`, θ the angle between the point's ray and its matched plane's normal, the cosine held at or above cos 85°. A return that meets its surface at a low angle then has less say; none is dropped.
  - The scope (`WeightScope`) names the matches the weight acts on; the others keep weight 1. By the plane: within a given angle of level (its normal against the filter's up, which is minus its gravity), or further than a given angle from level. By the return: further than a given range from the scanner, or at most that far. Limits given together must all hold.
  - By the lever instead of the angle (`WeightScope::lever`, a length L in metres): `cos θ` is replaced by `1 / sqrt(1 + (r tan θ / L)^2)`, r the return's range, held at the same floor. `r tan θ` is how far the range changes across the beam for each radian of beam width, so it is what a beam of real width turns into range error on a slanting surface. At range L it is the weight by the angle; nearer than L a slanting return keeps more of its say, further it keeps less.
  - `same_total` scales a frame's weights so that they sum to the number of its matches: the weight then moves say between matches and takes none from the scan as a whole against the motion sensor.
  - `deal` hands a frame's weights to its matches in a random order, by a hash of a seed, the frame's time and the point's index. It is a control: what it shares with the weight comes from the weights being unequal, not from which match has which.
  - `match_weight` multiplies every row by the square root of one number, as if the laser's noise variance were divided by it. A test of the scan's whole say against the motion sensor's.
  - `MatchRecord::normal` adds the matched plane's normal to the match log, so that a reader can work out each match's incidence and weight.
  - Off (weight 0, no scope, match weight 1), nothing of this runs and nothing changes (the golden tests). With the weight on and no scope, the code that runs is the code that ran before the scope existed, in the same order.

- **A weight by distance from the plane for each match** (`lio-core/src/residual.rs`, `LioConfig::residual_weight`; `src/laserMapping.cpp`, `h_share_model`).
  - FAST-LIO takes a match whose point lies within about 0.11 m times the square root of its range of its plane, and gives every match it takes the same weight, so the few that fit worst push hardest. This weight multiplies a row by the square root of a function of that distance `d` that falls smoothly towards nothing: `1 / (1 + (d / c)^2)^2` (`Falloff::GemanMcClure`), or `(1 - (d / c)^2)^2` inside `c` and nothing beyond (`Falloff::Tukey`).
  - The weights are taken again at every pass of the iterated update. Each frame's are scaled to sum to the number of its matches, so the scan as a whole keeps its say against the motion sensor. A frame in which every weight is nothing keeps every match alike. The other weights multiply with this one and do not enter that sum. The match log does not hold it.
  - Off (`None`), nothing of this runs and nothing changes (the golden tests).
  - Measured on 1 Jan 2027, and not recommended in a forest. On a simulated forest walk with a beam of real width and a known true path, a scale of 0.04 m cut the lean the path gathers over 61 m from 1.00 to 0.13 degrees. On a recorded forest walk that ends where it began it took away only a third of the lean (5.05 to 3.29 degrees), none of five starts ended within 0.1 m of the start's height (they ended 1.2 m up), and trunk cross-sections got 0.8 mm thicker. The matches that bring a path back onto an old map are badly fitting ones too, and the weight lets go of them as well. Scales of 0.03 and 0.05 m and Tukey's at 0.06 m failed the same way.

- **A map that prefers the nearer view of a surface** (`lio-core/src/nearer.rs`, `LioConfig::nearer_view`; `src/laserMapping.cpp`, `map_incremental`).
  - FAST-LIO's map keeps one point for each cube of `filter_size_map`, the one nearest the cube's middle, whatever distance it was seen from. A beam of real width draws things differently from far and from near. With the rule every map point carries the range it was seen from, and a view from under `ratio` of the other's range replaces one from beyond `beyond` metres, or is not replaced by it. With `reach` above 0 it also clears farther views away within that distance of its cube.
  - Between views of about the same range FAST-LIO's own choice holds. The frame's points are added one by one in their order, where FAST-LIO adds those it offers to a cube before the rest, so a run in which no view counts as nearer differs from FAST-LIO by a fraction of a millimetre (`tests/synthetic.rs`).
  - Off (`None`), nothing of this runs and nothing changes (the golden tests; a recorded forest walk and an indoor walk byte for byte).
  - Measured on 1 Jan 2027, and not recommended. On a recorded forest walk whose level leans 5.05 degrees by its far end, the rule (6 m, 0.75) left the lean at 4.98, and with a reach of 0.25 m raised it to 5.59 (each the mean of three runs begun at different moments).

## Implementation differences that do not change results

These don't change anything the algorithm can observe: map contents, search results, filter outputs. The golden tests check that.

- **ikd-Tree rebuilds in place.** FAST-LIO hands subtrees of 1500 or more points to a background thread and replays the operations logged meanwhile. Here they are rebuilt synchronously. Only timing and tree shape differ.
- **ikd-Tree k-nearest search doesn't push down lazy deletion labels.** Pending labels only exist inside subtrees already marked fully deleted, which the search never enters. The search can therefore take `&self` and run in parallel.
- **ikd-Tree nodes live in an index-addressed arena,** not behind raw pointers.
- **Linear algebra is hand-written** to Eigen's formulas. The reference fixtures are built with `-ffp-contract=off`, because GCC fuses multiply-adds on aarch64 by default and Rust never does.
- **The correspondence search runs on all cores** (`rayon`). FAST-LIO's CMake enables its OpenMP loop only on x86. Results are gathered in index order, as the C++ does after its loop, so the output doesn't depend on thread count.
- **Motion compensation runs on all cores too.** The C++ walks the points back from the newest (`UndistortPcl`). Here that walk is replayed on times alone to find each point's IMU segment, then every point is compensated on its own with the same arithmetic.
  - The C++ walk stops moving once it reaches the first point. That point is then compensated again for every earlier segment whose head it is later than. This is replicated.
  - A unit test checks the result bit for bit against the serial loop, including that case.
- **`sync_packages` moves the frame's cloud** out of the buffer instead of copying it; the C++ copies a pointer.
- **`ImuProcess::last_lidar_end_time_` starts at 0.** The C++ never initialises it. FAST-LIO's global instance gets fresh, zeroed memory at startup, so it reads 0 in practice.

## Floating-point differences

The port evaluates FAST-LIO's arithmetic in the C++'s order and precision, including the order in which Eigen's SIMD build (NEON or SSE) sums inside the plane fit. Single-precision plane fits, residuals, world points and k-nearest distances are bit-identical. Two things are not, both below the last bit:

- **Points inside a voxel are summed in arrival order.** PCL 1.12 sorts points by voxel with Boost's spreadsort, which is unstable. The order a voxel's points are summed in, and so the last bit of its centroid, is therefore unspecified even in C++. Here the sort is stable.
- **No fused multiply-adds.** Eigen's NEON kernels fuse multiply-adds inside some double-precision products, whatever the compiler flags. The double-precision state therefore agrees to about 1e-16 relative, not to the bit.

On the first real capture these are the only differences. They matter only because the data is chaotically sensitive: a last-bit change eventually moves one point across a threshold, and the paths drift apart from there. FAST-LIO itself shows the same spread when only its voxel order changes:

| Settings | Compared | Point counts identical through | Furthest apart | Ends apart |
|---|---|---|---|---|
| JT128 (voxels 0.25 m) | Port against C++ with a stable voxel sort | frame 148 (15 s) | 6.9 mm | 3.1 mm |
| | Port against C++ as shipped | frame 6 | 12 mm | 4.2 mm |
| | C++ as shipped against C++ with a stable voxel sort | frame 6 | 12 mm | 3.1 mm |
| Mid-360 (voxels 0.5 m) | Port against C++ with a stable voxel sort | frame 480 (48 s) | 109 mm | 102 mm |
| | Port against C++ as shipped | frame 477 | 158 mm | 149 mm |
| | C++ as shipped against C++ with a stable voxel sort | frame 477 | 102 mm | 56 mm |

All runs: `room-2.pcap`, 1,037 frames over 104 s, `blind` 1.0, the same recorded input (`--dump-input`) for both implementations. The input was decoded with Hesai's sample angle file, so it used the 180° extrinsic that file needs; the unit's own file needs none (README). The stable-sort C++ is the fixtures image with one line of PCL's `voxel_grid.hpp` changed to `std::stable_sort`, built with `PCL_NO_PRECOMPILE`.


//! lio-loop: corrects a FAST-LIO path by redetecting places.
//!
//! Reads a run's keyframes (`keyframes.bin`) and its path at every frame (`frames.tum`) from
//! DUMP, looks for each keyframe in the older map near where the odometry puts it, and solves
//! a pose graph. Writes to OUT: `loops.tsv` (every search and what became of it),
//! `keyframes.tum` (the keyframes after the solve) and `trajectory.tum` (the path at every
//! frame after the solve).

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use lio_loop::anchor::{self, AnchorConfig, Fit, Tree};
use lio_loop::constellation::{self, ConstConfig};
use lio_loop::imu::{BiasMode, ImuChain, ImuConfig, Misfit, UpTargets, read_imu, up_targets};
use lio_loop::keyframe::{Keyframe, read_keyframes, read_tum, write_tum};
use lio_loop::math::{Pose, log, mul, sub, transpose};
use lio_loop::overlap::{self, Kind, OverlapConfig};
use lio_loop::session::{self, Merged, Offset, SessionArgs};
use lio_loop::terrain::{self, TerrainConfig};
use lio_loop::wide::{self, WideConfig};
use lio_loop::window::{self, WindowConfig};
use lio_loop::{LoopConfig, Verdict, Ways, candidates, graph, kept_edges, run_jobs, solve, tilt};

const USAGE: &str = "lio-loop DUMP OUT [--start PATH.tum] [--odometry PATH.tum] [--withhold T0:T1]... [--no-loops] [--threads N]
      [--min-inliers 800] [--min-agree 0.8] [--min-hold 0.03] [--max-rms 0.05] [--passes 2] [--min-travel 15]
      [--reach 3] [--drift-max 8] [--target-stride 3] [--min-share 0.25] [--few-inliers 300] [--loop-sigma 0.03]
      [--loop-ways all|no-opposite|only-opposite] [--same-side DEG] [--loop-tilt-free] [--least-share 0]
      [--loop-max-tilt DEG] [--loop-level-fit] [--loop-sight-free M-PER-M] [--loop-turn-axes]
      [--trees QSM-STATS.csv --trunk-points FILE [--ground FILE] [--photos BEARINGS.tsv [--photo-sigma 0.4]
        [--photo-calib [--calib-prior 1,0,0.1,0]]] [--hold-out 4] [--min-dbh 0.07] [--merge 0.7]
       [--min-arc 90] [--trunk-inliers 40] [--sigma-ray 0.12] [--incidence-weight 0] [--hold 0.3] [--pull 0.5]
       [--straight 0.03] [--straight-slices 3] [--anchor check|always|never|trial] [--drift-factor 3]
       [--inject-drift DEG-PER-M]]
      [--terrain [--terrain-cell 6] [--terrain-range 20] [--terrain-rounds 2]] [--gravity DEG]
      [--session DUMP [--session-trees CSV] [--session-offset X,Y,Z,DEG]]... [--session-window 2] [--session-turn 3]
      [--wide [--wide-map FILE] [--wide-window 30] [--wide-min-move 0.4] [--wide-min-found 6] [--wide-coarse-rounds 10] [--wide-coarse-huber 1000] [--wide-global-pull] [--wide-no-fine]
       | --wide-score [--wide-map FILE]]
      [--imu-factors [--imu-bias | --imu-bias-fixed GX,GY,GZ,AX,AY,AZ] [--imu FILE] [--imu-gyro-noise 0.003]
       [--imu-acc-noise 0.03] [--imu-gyro-walk 1e-5] [--imu-acc-walk 1e-4] [--imu-g 9.81] [--imu-sigma-scale 1]
       [--imu-tilt-prior 5] [--imu-bias-prior 0.1,1]]
      [--imu-level] [--graph-iterations 30] [--level 0.2]
      [--gravity-imu SIGMA_DEG [--imu FILE] [--gravity-imu-window 6] [--gravity-imu-offset 0,0] [--gravity-imu-offset-sigma 1]]
      [--window SECONDS [--window-use tilt[,heading][,shift]] [--window-lean-prior DEG] [--window-weight 1] [--window-height M]
       [--window-rounds 1] [--window-min-trees 3] [--window-stems FILE]] [--densify SECONDS]
      [--scale [--scale-sigma 2] [--scale-segment 0] [--scale-walk 0.1]] [--ray-slope 0|B|fit]
      [--overlap [--overlap-cell 2] [--overlap-share 0.3] [--overlap-reach 20] [--overlap-near 0] [--overlap-ratio 3]
       [--overlap-passes 4] [--overlap-max 4000] [--overlap-agree 9] [--overlap-trunks 0]]
DUMP holds keyframes.bin and frames.tum (lio-sch16t --keyframes). --withhold leaves out every
redetection with either keyframe between T0 and T1 (s from the first frame), to score a place
without its own loops. --loop-ways picks the searches by the directions of travel at the two keyframes:
all (the default), no-opposite (the pairs travelled more than 120 deg apart left out) or only-opposite (only those).
--same-side matches a point only to old surface seen from its own side: the outer side of a surface is the one
turned to the sensor that saw it, and the two outer sides must lie within DEG of each other (off by default: a
trunk seen from the south on one pass and from the north on the next is then matched front to back).
--least-share asks every redetection to agree on that share of the keyframe's points, however many points that is
(0, the default: not asked; --min-share only lets a small keyframe in). Passes in opposite directions often share
under 0.1 and can slide the path along itself; 0.2 leaves those out and keeps the well-shared ones.
--loop-tilt-free takes from a redetection its say on roll and pitch (off by default): its place and heading then count
as measured at the tilt it found. Without it, where the two passes lean differently and --level holds the
keyframes' tilt, the tilt the match is refused comes out as a shift.
--loop-max-tilt refuses a redetection that tips the keyframe's cloud by more than DEG against the start path (off by default).
--loop-level-fit fits heading and shift only and leaves the cloud's tilt as the start path has it (off by default).
--loop-turn-axes changes no result (off by default): loops.tsv gets three more columns, turn_x, turn_y and turn_z, each
match's turn as a rotation vector in the world's axes (deg), so that its tilt can be split by direction.
--loop-sight-free is for passes that look at each other (off by default). They see opposite faces of every trunk, and a
range read a little short moves the two faces towards each other: the fit cannot tell that from a slide of the path along the
line of sight. For each redetection the program works out how far it would shift for a metre of range error common to both
passes (2 if they saw nothing but opposite faces); above M-PER-M it then has no say in that direction, and keeps its say
across it, in height and in heading. loops.tsv gets a column with the number. An experiment that changed little: passes in
opposite directions share mostly what lies beside the path, seen from one side by both, and came to 0.2 to 0.3 on recordings.
--no-loops solves with the odometry alone. --start replaces the dump's
path (frames.tum and every keyframe's pose) with another path of the same frames, such as an
earlier pass's trajectory.tum: the keyframes' points stay as gathered, the solve starts there.
--odometry takes the odometry (the steps between keyframes, and the tilt --level or --gravity
holds) from another path over the same time (read at the keyframes' times, between its poses where
it has none there), such as the first pass's (FAST-LIO's frames.tum,
or the drifted start of a test), in place of the keyframes' own poses (the dump's or --start's),
which then only start the solve; the output's frames between keyframes are carried from it too.
On a later pass of the refinement loop each pass then has the same odometry, and does not take
an earlier pass's corrections as measured again (the matches and trunks are still measured on the
start path, so a later pass can still move). Not with --session or --inject-drift.
--trees and --trunk-points (lio-sch16t --trunk-points, placed by this run's trajectory.tum
without them) add the tree-anchor pass: the path is solved again with each trunk a landmark.
--photos (rescan bearings, on the camera job placed on DUMP's path) adds each photo's bearing to
a trunk's axis to that trunk's landmark at breast height, holding it across the camera's line of
sight to --photo-sigma degrees; photos of held-out trees stay out, and the checks stay LiDAR's.
--photo-calib solves each lens's calibration with the path (BEARINGS.tsv from rescan bearings
--traj): the turn of its mount in the body's frame, its clock and the shift of its centre, each
the job's error, held to zero (the job's) by --calib-prior YAW,TILT,CLOCK,SHIFT: sigmas of the
turn about the body's z (deg), about its x and y (deg), the clock (s) and the shift (m); 0 holds
that part at the job's. OUT/calib.tsv then has each lens's solution and its sigma.
Every --hold-out-th tree is fitted and scored but kept out of the solve (0: none). OUT then
also holds base.tum (the path before the pass), fits.tsv, pairs.tsv and sections.tsv.
The solve runs only where the path shows drift: where two passes put a trunk further apart,
across the line of sight, than --drift-factor times the scatter within a pass (--anchor check).
--anchor always solves whatever the trunks say, never only reports. --anchor trial solves as always
does, then asks the trees held out: the path is moved only if two passes put them closer together, across
the line of sight, by more than chance, and one pass over such a trunk is not rougher by more than chance
and by 1 mm or more (the 95 % interval of each change, the trees drawn again 10000 times from a fixed seed
by patches of 10 m: under zero for the first; for the second not over zero, or the change under 1 mm). OUT is then as with always, else as with never,
file for file. It needs 10 patches of 10 m that hold a tree held out and seen on two passes, else the path
is left with a warning. It judges sideways only: what --ground or --terrain do to the heights is kept or
dropped with the rest.
--inject-drift is a test of the pass: the heading of the path before it is turned by that much
(about the vertical) for every metre travelled and the redetections are dropped, then the trunks (sighted as before) are
left to pull it back; the report says how far the drifted and the pulled-back paths lie
from the path before. Nothing of it is written to OUT.
--terrain adds the ground as height landmarks shared between passes, from each keyframe's own
points (no trees or extra file needed): on a world grid of --terrain-cell m, each keyframe's
returns within --terrain-range m of it give a plane on the ground's lower envelope, read at the
cell's centre; a cell seen over more than 20 s is one landmark. The patches are fitted again at
the solved poses and solved again, --terrain-rounds fits in all. With trees it joins the
tree-anchor pass (and --ground, if given); without, it is solved with the odometry (and the
redetections) alone. --gravity holds every keyframe's tilt (where its rotation sends the
world's up, not its heading) to the odometry's, which the IMU's gravity levels, to DEG
(0.05 with --terrain, else off: roll and pitch then held to 0.2 deg as before; 0: off).
--session adds another recording of the site (a dump as DUMP's, with trunks.bin and ground.bin
when --trees and --ground are given), solved with the first; repeatable. Its world is placed on
the first's by a turn about the vertical and a shift, found from the trunks both tree tables
hold (--trees and the session's --session-trees, by default trees.csv in its dump);
--session-offset gives a start instead (refined by the trees where there are tables). Each
session keeps its own odometry, with no link to the others'; the sessions are tied by the trunks
they share (and the ground, terrain) and by redetections between them, searched within
--session-window m and --session-turn deg of the placing. OUT then also holds sessions.tsv,
merged-trees.csv (and merged-trunks.bin, merged-ground.bin), and each session's path in the
first's world as trajectory-sN.tum and keyframes-sN.tum (N from 1; trajectory.tum is the first's).
--wide (with trees): trunks under drift of metres. The passes over one trunk that the drifted
path puts metres apart (two trees in Arbor's table, or one whose far sightings are another
stem) are found to be one trunk, and the solve first holds each pass's sightings together only
among themselves (coarse rounds), then within --pull of the whole trunk as without --wide.
--wide-map FILE gives that association (lines treeID t0 t1 group) instead of finding it.
--wide-score finds (or reads) it and only scores the held-out trunks by it. The coarse rounds
use a Huber of --wide-coarse-huber sigmas (quadratic: passes metres apart pull in proportion);
--wide-global-pull keeps the fine rounds' sightings within --pull of the whole trunk's median
(as without --wide) rather than each pass's; --wide-no-fine stops after the coarse rounds.
The patterns are of --wide-window s windows; a match is used only where it moves its pattern
by --wide-min-move m or more (median), with --wide-min-found trunks found in it and the next best
place scoring at most 0.7 of it. Nothing found: the pass is as without --wide.
--imu-factors adds the IMU between neighbouring keyframes to every solve (lio_loop::imu): the samples of
--imu (DUMP/imu.bin, rescan keyframes) preintegrated from each keyframe to the next, with a velocity for each
keyframe, the direction of gravity, and one bias for the run as unknowns, fitted first to the path the solve
starts from; the odometry's edges stay. --imu-bias gives every keyframe its own bias, walking between them at
--imu-gyro-walk rad/s/sqrt(s) and --imu-acc-walk m/s^2/sqrt(s); --imu-bias-fixed holds it at given values
(rad/s, m/s^2) instead. --imu-gyro-noise and --imu-acc-noise are one sample's white noise (rad/s, m/s^2);
--imu-sigma-scale multiplies every IMU sigma. --imu-tilt-prior holds gravity's direction about the world's
vertical (deg): FAST-LIO's world is levelled on the accelerometer at rest, so a tight hold (0.05) keeps the solve
from tilting the whole path (with --gravity, the keyframes' tilt holds otherwise pull the world to the odometry's
mean tilt). --imu-bias-prior holds the bias about zero (gyro rad/s, accelerometer m/s^2). OUT then also holds imu.tsv (each keyframe's velocity and bias)
and the report gives the bias, gravity's tilt and each step's misfit before and after.
--imu-level (with or without --imu-factors) turns the output (keyframes.tum, trajectory.tum; not base.tum) so
that gravity, as fitted to the IMU (the tilt of the last solve, or of the fit to the start path), is the
vertical: FAST-LIO's levelled world can lean (0.64 deg on the sim, from the accelerometer's bias at the start).
--gravity-imu holds each keyframe's tilt to gravity as the IMU measured it there (lio_loop::imu::UpTargets), to
SIGMA_DEG, in place of --level and --gravity: the mean specific force over --gravity-imu-window s about the keyframe,
each sample carried to the keyframe by the gyro, less the path's own mean acceleration over the window, against the
keyframe's rotation of the world's up (--imu, DUMP/imu.bin by default). The IMU's fixed turn against the poses (a
mount or accelerometer offset) is solved as two shared unknowns about the axes across the mean measured up, held to
--gravity-imu-offset (deg about those axes) by --gravity-imu-offset-sigma (deg; 0 holds it there). Keyframe 0 is then
held only in place and heading. OUT then also holds up.tsv (each keyframe's measured and solved up), and the report
gives the offset, its sigma and the tilt each 60 s block moved.
--graph-iterations caps the Levenberg-Marquardt iterations of every graph solve.
--level holds every keyframe's roll and pitch to the odometry's to DEG (0.2; with --gravity on, --gravity does instead).
--window (with trees) adds the trunks over windows of SECONDS (each starting half a window after the one before) to
the tree-anchor pass (lio_loop::window): in each window the returns on each trunk, laid together at the path, give its
axis (where it stands at breast height and how it leans); each window's correction (a shift, a turn about the vertical,
a tilt) and each tree's own centre and lean are solved from every window's trunks, the correction at the start
held at zero, and each keyframe's pose is then held to where its windows' corrections put it, by the parts --window-use
names (tilt by default; loosen --level, or --gravity with --terrain, to let the tilt move). --window-lean-prior holds each tree's lean about upright to DEG (0: free, only how the windows'
tilts differ is measured). --window-weight multiplies the corrections' information; --window-height holds each
keyframe's height to the path's to M (0: off): where the tilt is corrected, the odometry's steps (in each keyframe's
frame) tilt with it and would bend the path up or down; --window-rounds measures and
solves again at the solved poses; a window is measured with --window-min-trees trunks also seen in another window.
--window-stems reads the windows' trunks from FILE (as OUT/stems.tsv) instead of fitting them. OUT then also holds
windows.tsv (each window's correction, before and after) and stems.tsv.
--densify takes frames of the path as keyframes too, so that no two are more than SECONDS apart (with --no-loops:
they have no points).
--scale solves a scale on the odometry's steps with the poses: every step's shift is the odometry's times
(1 + s), s held to 0 by --scale-sigma (%); one s for the whole path, or with --scale-segment M one for every
M m of odometry travelled, each held to the one before by --scale-walk (% per segment). The odometry then no
longer holds the path's length; what is metric across keyframes does (loops, trunks, the ground, the IMU).
The report gives the scale each solve found and its sigma; OUT/scale.tsv the segments of the last.
With --start the odometry is the start path, so a later pass finds what is left of the scale on it;
with --odometry it is that path, so every pass solves the whole scale again, not what is left of it.
--ray-slope holds the slope of the trunk sightings' offset along the line of sight (per metre of range) at B
(default 0: only the constant offset is measured; `--ray-slope fit` measures the slope too). A slope scales
every sighting's range, which to the trunks is one unknown with the path's scale: leaving it free absorbs path
scale error and leaks into across-ray gaps when passes see a trunk at unequal ranges.
--overlap adds searches between every pair of keyframes whose views overlap, neighbouring lanes
included: each keyframe's points within 30 m, placed at the start poses, counted in cells of
--overlap-cell m; an older keyframe (every --target-stride-th, at least --min-travel m of travel
back, its sensor within --overlap-reach m plus the drift allowed, and outside the revisit
search's gate on another pass: the travel between them at least --overlap-ratio times the distance
between them, not the track just followed) is searched when --overlap-share of the smaller view's cells
is in both; the best of each run of neighbouring old
keyframes, at most --overlap-passes a keyframe, at most --overlap-max searches in all (most
shared kept). --overlap-near M also pairs keyframes M m or more of travel apart when the travel
between them is at least --overlap-ratio times the distance between them (a turn onto the next lane). The
searches are accepted as any other, but a confirming neighbour must have matched an old keyframe
within --overlap-agree of this one's, and with --trees and --overlap-trunks M, the trunks seen
from both sides must agree with the correction to M m (median; none seen: kept; 0, the default:
unchecked). --loop-sigma weighs every geometry match (overlap or not). With
--no-loops, the overlap searches alone run. loops.tsv then has four more columns: source
(loops or the overlap kind), view_share, trunk slices seen from both sides and their median gap
with the correction. --overlap does not go with --session or --densify.";

#[derive(Clone)]
struct Args {
    dump: PathBuf,
    start: Option<PathBuf>,
    odometry: Option<PathBuf>,
    out: PathBuf,
    withhold: Vec<(f64, f64)>,
    no_loops: bool,
    /// `--loop-turn-axes`: loops.tsv also gives each match's turn as a rotation vector.
    turn_axes: bool,
    cfg: LoopConfig,
    trees: Option<PathBuf>,
    trunk_points: Option<PathBuf>,
    ground: Option<PathBuf>,
    photos: Option<PathBuf>,
    photo_sigma: f64,
    photo_calib: bool,
    hold_out: usize,
    min_dbh: f64,
    merge: f64,
    anchor: AnchorConfig,
    inject: f64,
    terrain: Option<TerrainConfig>,
    terrain_rounds: usize,
    sessions: Vec<SessionArgs>,
    session_window: f64,
    session_turn: f64,
    wide: Option<WideConfig>,
    wide_map: Option<PathBuf>,
    wide_window: f64,
    wide_min_move: f64,
    wide_min_found: usize,
    imu: Option<(ImuConfig, Option<PathBuf>)>,
    imu_factors: bool,
    imu_level: bool,
    up: Option<UpArgs>,
    /// --imu, and the IMU's g (for --gravity-imu).
    imu_path: Option<PathBuf>,
    imu_g: f64,
    window: Option<WindowConfig>,
    window_stems: Option<PathBuf>,
    densify: f64,
    overlap: Option<OverlapConfig>,
}

/// `--gravity-imu`: one keyframe's sigma, the window, the offset's prior and its sigma (rad, s).
#[derive(Clone, Copy)]
struct UpArgs {
    sigma: f64,
    window: f64,
    prior: [f64; 2],
    prior_sigma: f64,
}

/// One line on the scale a solve found (`--scale`), percent.
fn scale_line(label: &str, s: &Option<graph::ScaleSolve>) {
    let Some(s) = s else {
        eprintln!("scale, {label}: not solved");
        return;
    };
    if s.s.len() == 1 {
        eprintln!(
            "scale, {label}: {:+.3} % +- {:.3} % (one for the path: the odometry's steps times {:.5})",
            100.0 * s.s[0],
            100.0 * s.sd[0],
            1.0 + s.s[0]
        );
    } else {
        let lo = s.s.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = s.s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mean = s.s.iter().sum::<f64>() / s.s.len() as f64;
        let mut sd = s.sd.clone();
        eprintln!(
            "scale, {label}: {} segments, {:+.3} % to {:+.3} %, {:+.3} % on average; a segment's sigma {:.3} % (median)",
            s.s.len(),
            100.0 * lo,
            100.0 * hi,
            100.0 * mean,
            100.0 * quantile(&mut sd, 0.5)
        );
    }
}

fn write_scale(path: &std::path::Path, s: &graph::ScaleSolve) -> std::io::Result<()> {
    let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(w, "segment\tfrom_m\tscale\tsigma")?;
    for (j, ((v, sd), f)) in s.s.iter().zip(&s.sd).zip(&s.from).enumerate() {
        writeln!(w, "{j}\t{f:.1}\t{v:+.6}\t{sd:.6}")?;
    }
    w.flush()
}

fn parse_args() -> Result<Args, String> {
    let mut cfg = LoopConfig::default();
    let mut withhold = Vec::new();
    let mut no_loops = false;
    let mut turn_axes = false;
    let mut start = None;
    let mut odometry = None;
    let (mut trees, mut trunk_points, mut ground) = (None, None, None);
    let (mut photos, mut photo_sigma, mut photo_calib) = (None, 0.4, false);
    let mut calib_prior = [1.0, 0.0, 0.1, 0.0];
    let (mut hold_out, mut min_dbh, mut merge) = (4usize, 0.07, 0.7);
    let mut anchor = AnchorConfig::default();
    let mut inject = 0.0;
    let (mut terrain_on, mut tcfg, mut terrain_rounds, mut gravity) =
        (false, TerrainConfig::default(), 2usize, None);
    let mut sessions: Vec<SessionArgs> = Vec::new();
    let (mut session_window, mut session_turn) = (2.0, 3.0);
    let (mut wide, mut wide_map): (Option<WideConfig>, Option<PathBuf>) = (None, None);
    let (mut wide_window, mut wide_min_move, mut wide_min_found) = (
        ConstConfig::default().window,
        ConstConfig::default().min_move,
        ConstConfig::default().min_found,
    );
    let (mut imu_on, mut imu_walk, mut imu_fixed, mut imu_file) = (false, false, None, None);
    let mut imu_level = false;
    let mut icfg = ImuConfig::default();
    let mut up_sigma = None;
    let mut up = UpArgs {
        sigma: 0.0,
        window: 6.0,
        prior: [0.0; 2],
        prior_sigma: 1f64.to_radians(),
    };
    let (mut window_on, mut wcfg, mut window_stems) = (false, WindowConfig::default(), None);
    let mut densify = 0.0;
    let (mut scale_on, mut scfg) = (false, graph::ScaleConfig::default());
    let (mut overlap_on, mut ocfg) = (false, OverlapConfig::default());
    let mut positional = Vec::new();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut value = || it.next().ok_or(format!("{arg} needs a value"));
        let number = |v: String| {
            v.parse::<f64>()
                .map_err(|_| format!("{arg}: not a number: {v}"))
        };
        match arg.as_str() {
            "--withhold" => {
                let v = value()?;
                let (a, b) = v
                    .split_once(':')
                    .ok_or("--withhold takes T0:T1".to_string())?;
                withhold.push((number(a.into())?, number(b.into())?));
            }
            "--no-loops" => no_loops = true,
            "--start" => start = Some(PathBuf::from(value()?)),
            "--odometry" => odometry = Some(PathBuf::from(value()?)),
            "--threads" => cfg.threads = number(value()?)? as usize,
            "--min-inliers" => cfg.min_inliers = number(value()?)? as usize,
            "--min-agree" => cfg.min_agree = number(value()?)?,
            "--min-hold" => cfg.min_hold = number(value()?)?,
            "--max-rms" => cfg.max_rms = number(value()?)?,
            "--passes" => cfg.passes = number(value()?)? as usize,
            "--min-travel" => cfg.min_travel = number(value()?)?,
            "--reach" => cfg.reach = number(value()?)?,
            "--drift-max" => cfg.drift_max = number(value()?)?,
            "--loop-ways" => {
                cfg.ways = match value()?.as_str() {
                    "all" => Ways::All,
                    "no-opposite" => Ways::NoOpposite,
                    "only-opposite" => Ways::OnlyOpposite,
                    v => {
                        return Err(format!(
                            "--loop-ways takes all, no-opposite or only-opposite, not {v}"
                        ));
                    }
                }
            }
            "--same-side" => {
                let deg = number(value()?)?;
                if !(deg > 0.0 && deg < 180.0) {
                    return Err("--same-side takes an angle between 0 and 180 deg".into());
                }
                cfg.register.same_side = Some(deg.to_radians());
            }
            "--loop-tilt-free" => cfg.tilt_free = true,
            "--loop-turn-axes" => turn_axes = true,
            "--loop-level-fit" => cfg.register.level_fit = true,
            "--loop-max-tilt" => {
                let deg = number(value()?)?;
                if !(deg > 0.0 && deg < 90.0) {
                    return Err("--loop-max-tilt takes an angle between 0 and 90 deg".into());
                }
                cfg.max_tilt = deg.to_radians();
            }
            "--loop-sight-free" => {
                cfg.slide_free = number(value()?)?;
                if !(cfg.slide_free > 0.0 && cfg.slide_free < 2.0) {
                    return Err("--loop-sight-free takes a number between 0 and 2".into());
                }
                cfg.register.slide = true;
            }
            "--least-share" => {
                cfg.least_share = number(value()?)?;
                if !(0.0..=1.0).contains(&cfg.least_share) {
                    return Err("--least-share takes a share between 0 and 1".into());
                }
            }
            "--target-stride" => cfg.target_stride = number(value()?)? as usize,
            "--min-share" => cfg.min_share = number(value()?)?,
            "--few-inliers" => cfg.few_inliers = number(value()?)? as usize,
            "--loop-sigma" => cfg.loop_sigma = number(value()?)?,
            "--trees" => trees = Some(PathBuf::from(value()?)),
            "--trunk-points" => trunk_points = Some(PathBuf::from(value()?)),
            "--ground" => ground = Some(PathBuf::from(value()?)),
            "--photos" => photos = Some(PathBuf::from(value()?)),
            "--photo-sigma" => photo_sigma = number(value()?)?,
            "--photo-calib" => photo_calib = true,
            "--calib-prior" => {
                let v = value()?;
                let parts: Vec<&str> = v.split(',').collect();
                if parts.len() != 4 {
                    return Err("--calib-prior takes YAW,TILT,CLOCK,SHIFT".into());
                }
                for (i, p) in parts.iter().enumerate() {
                    calib_prior[i] = number((*p).into())?;
                }
            }
            "--hold-out" => hold_out = number(value()?)? as usize,
            "--min-dbh" => min_dbh = number(value()?)?,
            "--merge" => merge = number(value()?)?,
            "--min-arc" => anchor.min_arc = number(value()?)?.to_radians(),
            "--trunk-inliers" => anchor.min_inliers = number(value()?)? as usize,
            "--sigma-ray" => anchor.sigma_ray = number(value()?)?,
            "--incidence-weight" => anchor.incidence_weight = number(value()?)?,
            "--hold" => anchor.hold = number(value()?)?,
            "--pull" => anchor.pull = number(value()?)?,
            "--straight" => anchor.straight = number(value()?)?,
            "--straight-slices" => anchor.straight_slices = number(value()?)? as usize,
            "--anchor" => {
                anchor.gate = match value()?.as_str() {
                    "check" => anchor::Gate::Check,
                    "always" => anchor::Gate::Always,
                    "never" => anchor::Gate::Never,
                    "trial" => anchor::Gate::Trial,
                    v => {
                        return Err(format!(
                            "--anchor takes check, always, never or trial, not {v}"
                        ));
                    }
                }
            }
            "--drift-factor" => anchor.gate_factor = number(value()?)?,
            "--inject-drift" => inject = number(value()?)?,
            "--terrain" => terrain_on = true,
            "--terrain-cell" => tcfg.cell = number(value()?)?,
            "--terrain-range" => tcfg.range = number(value()?)?,
            "--terrain-rounds" => terrain_rounds = (number(value()?)? as usize).max(1),
            "--gravity" => gravity = Some(number(value()?)?),
            "--session" => sessions.push(SessionArgs {
                dump: PathBuf::from(value()?),
                trees: None,
                offset: None,
            }),
            "--session-trees" => {
                let v = value()?;
                sessions
                    .last_mut()
                    .ok_or("--session-trees follows a --session")?
                    .trees = Some(PathBuf::from(v));
            }
            "--session-offset" => {
                let v = Offset::parse(&value()?)?;
                sessions
                    .last_mut()
                    .ok_or("--session-offset follows a --session")?
                    .offset = Some(v);
            }
            "--session-window" => session_window = number(value()?)?,
            "--session-turn" => session_turn = number(value()?)?,
            "--wide" => wide = Some(WideConfig::default()),
            "--wide-score" => {
                wide = Some(WideConfig {
                    solve: false,
                    ..WideConfig::default()
                })
            }
            "--wide-map" => wide_map = Some(PathBuf::from(value()?)),
            "--wide-window" => wide_window = number(value()?)?,
            "--wide-min-move" => wide_min_move = number(value()?)?,
            "--wide-min-found" => wide_min_found = number(value()?)? as usize,
            "--wide-coarse-rounds" => {
                let n = number(value()?)? as usize;
                if let Some(w) = wide.as_mut() {
                    w.coarse_rounds = n;
                }
            }
            "--wide-coarse-huber" => {
                let n = number(value()?)?;
                if let Some(w) = wide.as_mut() {
                    w.coarse_huber = n;
                }
            }
            "--wide-global-pull" => {
                if let Some(w) = wide.as_mut() {
                    w.by_pass = false;
                }
            }
            "--wide-no-fine" => {
                if let Some(w) = wide.as_mut() {
                    w.fine = false;
                }
            }
            "--imu-factors" => imu_on = true,
            "--imu-level" => imu_level = true,
            "--imu-bias" => imu_walk = true,
            "--imu-bias-fixed" => {
                let v: Vec<f64> = value()?
                    .split(',')
                    .map(|x| number(x.to_string()))
                    .collect::<Result<_, _>>()?;
                imu_fixed = Some(
                    <[f64; 6]>::try_from(v)
                        .map_err(|_| "--imu-bias-fixed takes six numbers".to_string())?,
                );
            }
            "--imu" => imu_file = Some(PathBuf::from(value()?)),
            "--imu-gyro-noise" => icfg.gyro_noise = number(value()?)?,
            "--imu-acc-noise" => icfg.acc_noise = number(value()?)?,
            "--imu-gyro-walk" => icfg.gyro_walk = number(value()?)?,
            "--imu-acc-walk" => icfg.acc_walk = number(value()?)?,
            "--imu-g" => icfg.g = number(value()?)?,
            "--imu-sigma-scale" => icfg.sigma_scale = number(value()?)?,
            "--imu-tilt-prior" => icfg.tilt_prior = number(value()?)?.to_radians(),
            "--imu-bias-prior" => {
                let v: Vec<f64> = value()?
                    .split(',')
                    .map(|x| number(x.to_string()))
                    .collect::<Result<_, _>>()?;
                icfg.bias_prior = <[f64; 2]>::try_from(v)
                    .map_err(|_| "--imu-bias-prior takes two numbers".to_string())?;
            }
            "--graph-iterations" => cfg.graph.iterations = number(value()?)? as usize,
            "--level" => cfg.graph.level = number(value()?)?.to_radians(),
            "--gravity-imu" => up_sigma = Some(number(value()?)?.to_radians()),
            "--gravity-imu-window" => up.window = number(value()?)?,
            "--gravity-imu-offset" => {
                let v: Vec<f64> = value()?
                    .split(',')
                    .map(|x| x.parse::<f64>())
                    .collect::<Result<_, _>>()
                    .map_err(|_| "--gravity-imu-offset takes two numbers".to_string())?;
                up.prior = <[f64; 2]>::try_from(v)
                    .map_err(|_| "--gravity-imu-offset takes two numbers".to_string())?
                    .map(f64::to_radians);
            }
            "--gravity-imu-offset-sigma" => up.prior_sigma = number(value()?)?.to_radians(),
            "--window" => {
                window_on = true;
                wcfg.length = number(value()?)?;
            }
            "--window-use" => {
                let v = value()?;
                (wcfg.tilt, wcfg.heading, wcfg.shift) = (false, false, false);
                for part in v.split(',') {
                    match part {
                        "tilt" => wcfg.tilt = true,
                        "heading" => wcfg.heading = true,
                        "shift" => wcfg.shift = true,
                        _ => return Err(format!("--window-use: unknown part {part}")),
                    }
                }
            }
            "--window-lean-prior" => wcfg.lean_prior = number(value()?)?.to_radians(),
            "--window-weight" => wcfg.weight = number(value()?)?,
            "--window-height" => wcfg.height = number(value()?)?,
            "--window-rounds" => wcfg.rounds = (number(value()?)? as usize).max(1),
            "--window-min-trees" => wcfg.min_trees = number(value()?)? as usize,
            "--window-stems" => window_stems = Some(PathBuf::from(value()?)),
            "--densify" => densify = number(value()?)?,
            "--scale" => scale_on = true,
            "--scale-sigma" => scfg.sigma = number(value()?)? / 100.0,
            "--scale-segment" => scfg.segment = number(value()?)?,
            "--scale-walk" => scfg.walk = number(value()?)? / 100.0,
            "--ray-slope" => {
                let s = value()?;
                anchor.ray_slope = if s == "fit" { None } else { Some(number(s)?) };
            }
            "--overlap" => overlap_on = true,
            "--overlap-cell" => ocfg.cell = number(value()?)? as f32,
            "--overlap-share" => ocfg.min_share = number(value()?)?,
            "--overlap-reach" => ocfg.reach = number(value()?)?,
            "--overlap-near" => ocfg.near_travel = number(value()?)?,
            "--overlap-ratio" => ocfg.near_ratio = number(value()?)?,
            "--overlap-passes" => ocfg.passes = number(value()?)? as usize,
            "--overlap-max" => ocfg.max_jobs = number(value()?)? as usize,
            "--overlap-agree" => ocfg.agree_pair = number(value()?)? as usize,
            "--overlap-trunks" => ocfg.trunk_tol = number(value()?)?,
            "-h" | "--help" => return Err(String::new()),
            s if s.starts_with("--") => return Err(format!("unknown option {s}")),
            _ => positional.push(arg),
        }
    }
    let [dump, out] =
        <[String; 2]>::try_from(positional).map_err(|_| "need DUMP and OUT".to_string())?;
    if trees.is_some() != trunk_points.is_some() {
        return Err("--trees and --trunk-points go together".into());
    }
    if anchor.gate == anchor::Gate::Trial && (trees.is_none() || hold_out < 2) {
        return Err(
            "--anchor trial judges by the trees held out of the solve: it needs --trees, and --hold-out 2 or more"
                .into(),
        );
    }
    if anchor.gate == anchor::Gate::Trial && wide.is_some() {
        return Err(
            "--anchor trial does not go with --wide or --wide-score: it would judge the trees as the table numbers them, before --wide joins a trunk the table holds twice"
                .into(),
        );
    }
    if (imu_walk || imu_fixed.is_some()) && !imu_on {
        return Err("--imu-bias and --imu-bias-fixed need --imu-factors".into());
    }
    if imu_file.is_some() && !imu_on && !imu_level && up_sigma.is_none() {
        return Err("--imu needs --imu-factors, --imu-level or --gravity-imu".into());
    }
    if let Some(sg) = up_sigma {
        if imu_on || !sessions.is_empty() {
            return Err("--gravity-imu does not go with --imu-factors or --session".into());
        }
        if !(sg > 0.0 && up.window > 0.0 && up.prior_sigma >= 0.0) {
            return Err(
                "--gravity-imu and its window must be above 0, its offset sigma not below".into(),
            );
        }
        up.sigma = sg;
    }
    if (imu_on || imu_level) && !sessions.is_empty() {
        return Err("--imu-factors and --imu-level do not go with --session".into());
    }
    if imu_walk && imu_fixed.is_some() {
        return Err("--imu-bias and --imu-bias-fixed exclude each other".into());
    }
    icfg.bias = match (imu_walk, imu_fixed) {
        (true, _) => BiasMode::Walk,
        (_, Some(b)) => BiasMode::Fixed(b),
        _ => BiasMode::Constant,
    };
    ocfg.range = cfg.register.max_range;
    if overlap_on {
        cfg.agree_pair = ocfg.agree_pair;
    }
    cfg.graph.gravity = gravity
        .unwrap_or(if terrain_on { 0.05 } else { 0.0 })
        .to_radians();
    if !(scfg.sigma > 0.0 && scfg.walk > 0.0 && scfg.segment >= 0.0) {
        return Err(
            "--scale-sigma and --scale-walk must be above 0, --scale-segment not below".into(),
        );
    }
    cfg.graph.scale = scale_on.then_some(scfg);
    if photo_calib && photos.is_none() {
        return Err("--photo-calib needs --photos".into());
    }
    if window_on && trees.is_none() {
        return Err("--window needs --trees".into());
    }
    if cfg.ways != Ways::All && (!sessions.is_empty() || overlap_on) {
        return Err("--loop-ways does not go with --session or --overlap".into());
    }
    if no_loops && !overlap_on && (cfg.ways != Ways::All || cfg.register.same_side.is_some()) {
        return Err(
            "--loop-ways and --same-side change the searches, which --no-loops leaves out".into(),
        );
    }
    if no_loops && !overlap_on && (cfg.tilt_free || cfg.least_share > 0.0) {
        return Err(
            "--loop-tilt-free and --least-share change the redetections, which --no-loops leaves out".into(),
        );
    }
    if no_loops
        && !overlap_on
        && (cfg.max_tilt > 0.0 || cfg.register.level_fit || cfg.slide_free > 0.0)
    {
        return Err(
            "--loop-max-tilt, --loop-level-fit and --loop-sight-free change the redetections, which --no-loops leaves out".into(),
        );
    }
    if cfg.register.level_fit && cfg.max_tilt > 0.0 {
        return Err("--loop-max-tilt asks nothing of a --loop-level-fit, which never tips".into());
    }
    if odometry.is_some() && (!sessions.is_empty() || inject != 0.0) {
        return Err("--odometry does not go with --session or --inject-drift".into());
    }
    if densify > 0.0 && (!no_loops || !sessions.is_empty() || overlap_on) {
        return Err(
            "--densify needs --no-loops and no --session or --overlap (its keyframes have no points)"
                .into(),
        );
    }
    if overlap_on && !sessions.is_empty() {
        return Err("--overlap does not go with --session".into());
    }
    // A sigma of 0 holds that part at the job's.
    let info = |sigma: f64| {
        if sigma > 0.0 {
            1.0 / (sigma * sigma)
        } else {
            1e12
        }
    };
    let [yaw, tilt, clock, shift] = calib_prior;
    let (yaw, tilt) = (info(yaw.to_radians()), info(tilt.to_radians()));
    let (clock, shift) = (info(clock), info(shift));
    cfg.graph.cal_info = [tilt, tilt, yaw, clock, shift, shift, shift];
    let imu_path = imu_file.clone();
    Ok(Args {
        start,
        odometry,
        trees,
        trunk_points,
        ground,
        photos,
        photo_sigma,
        photo_calib,
        hold_out,
        min_dbh,
        merge,
        anchor,
        inject,
        terrain: terrain_on.then_some(tcfg),
        terrain_rounds,
        sessions,
        session_window,
        session_turn,
        wide,
        wide_map,
        wide_window,
        wide_min_move,
        wide_min_found,
        imu: (imu_on || imu_level).then_some((icfg, imu_file)),
        imu_factors: imu_on,
        imu_level,
        up: up_sigma.map(|_| up),
        imu_path,
        imu_g: icfg.g,
        window: window_on.then_some(wcfg),
        window_stems,
        densify,
        overlap: overlap_on.then_some(ocfg),
        dump: dump.into(),
        out: out.into(),
        withhold,
        no_loops,
        turn_axes,
        cfg,
    })
}

/// (distance across, up, turn in degrees) of `b` against `a`.
fn against(a: &Pose, b: &Pose) -> (f64, f64, f64) {
    let d = sub(b.t, a.t);
    let turn = Pose {
        r: mul(&transpose(&a.r), &b.r),
        t: [0.0; 3],
    }
    .angle();
    ((d[0] * d[0] + d[1] * d[1]).sqrt(), d[2], turn.to_degrees())
}

/// Every frame, carried by the keyframes either side of it.
fn carry_frames(kfs: &[Keyframe], frames: &[(f64, Pose)], poses: &[Pose]) -> Vec<(f64, Pose)> {
    let old: Vec<Pose> = kfs.iter().map(|k| k.pose).collect();
    carry_frames_from(kfs, &old, frames, poses)
}

/// The frames carried as their keyframes moved from `old` to `poses`.
fn carry_frames_from(
    kfs: &[Keyframe],
    old: &[Pose],
    frames: &[(f64, Pose)],
    poses: &[Pose],
) -> Vec<(f64, Pose)> {
    let mut out = Vec::with_capacity(frames.len());
    let mut k = 0;
    for (t, f) in frames {
        while k + 1 < kfs.len() && kfs[k + 1].t <= *t {
            k += 1;
        }
        let n = (k + 1).min(kfs.len() - 1);
        let u = if n == k || *t <= kfs[k].t {
            0.0
        } else {
            ((t - kfs[k].t) / (kfs[n].t - kfs[k].t)).clamp(0.0, 1.0)
        };
        out.push((
            *t,
            graph::carry(f, &old[k], &poses[k], &old[n], &poses[n], u),
        ));
    }
    out
}

fn quantile(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * q).round() as usize]
}

/// One line of the pass's report: how far apart the passes over a trunk put its centre.
fn report(label: &str, fits: &[Fit], kfs: &[Keyframe], poses: &[Pose], cfg: &AnchorConfig) {
    let s = anchor::score(fits, kfs, poses, cfg);
    let mut gaps: Vec<f64> = s.pairs.iter().map(anchor::Pair::gap).collect();
    let mut ray: Vec<f64> = s.pairs.iter().filter_map(|p| p.along_ray).collect();
    let mut side: Vec<f64> = s.pairs.iter().map(anchor::Pair::across).collect();
    let (mut within, mut across) = (s.within.clone(), s.across.clone());
    eprintln!(
        "  {label}: {} sightings; within a pass {:.3} m, {:.3} m across the line of sight (median RMS); between passes {:.3} m median, {:.3} m at 90 % ({} pairs); along the line of sight {:+.3} m median ({} pairs); across it {:.3} m median, {:.3} m at 90 %",
        fits.len(),
        quantile(&mut within, 0.5),
        quantile(&mut across, 0.5),
        quantile(&mut gaps, 0.5),
        quantile(&mut gaps, 0.9),
        gaps.len(),
        quantile(&mut ray, 0.5),
        ray.len(),
        quantile(&mut side, 0.5),
        quantile(&mut side, 0.9),
    );
}

/// Why the tree-anchor pass leaves a path as it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Left {
    /// `--anchor never`.
    Asked,
    /// Too few pairs of passes over a trunk: nothing can be said of the path.
    TooFewPairs,
    /// No trunk sighted three times in one pass, so no scatter to hold the gap against.
    NoScatter,
    /// Judged, and the trunks show too little drift to act on.
    LittleDrift,
}

/// Why a path with this check is left as it is, where the solve did not run ([`anchor::drift`]
/// holds the rule; this only names the part of it that spoke).
fn why_left(d: &anchor::Drift, cfg: &AnchorConfig) -> Left {
    if cfg.gate == anchor::Gate::Never {
        Left::Asked
    } else if d.pairs < cfg.gate_pairs {
        Left::TooFewPairs
    } else if !d.noise.is_finite() {
        Left::NoScatter
    } else {
        Left::LittleDrift
    }
}

/// The last word of a tree-anchor pass that did not move the path: that it did not, and why. A
/// path that could not be judged is a warning, since it may have drifted.
fn left_line(d: &anchor::Drift, cfg: &AnchorConfig) -> String {
    match why_left(d, cfg) {
        Left::Asked => {
            "tree-anchor pass: it did not move the path, as asked (--anchor never)".to_string()
        }
        Left::TooFewPairs => format!(
            "WARNING, tree-anchor pass: it did not move the path, because it could not judge it. {} of passes over the same trunk {} found, and {} are needed. The path may have drifted all the same (--anchor always acts anyway)",
            match d.pairs {
                0 => "No pair".to_string(),
                1 => "Only 1 pair".to_string(),
                n => format!("Only {n} pairs"),
            },
            if d.pairs < 2 { "was" } else { "were" },
            cfg.gate_pairs
        ),
        Left::NoScatter => "WARNING, tree-anchor pass: it did not move the path, because it could not judge it. No trunk was sighted three times in one pass, so there is no scatter to hold the gap between passes against. The path may have drifted all the same (--anchor always acts anyway)".to_string(),
        Left::LittleDrift => format!(
            "tree-anchor pass: it did not move the path, because the trunks show too little drift to act on. Two passes put a trunk {:.3} m apart, {:.2} times the {:.3} m that one pass scatters, and the pass acts only above {} times. This does not prove the path free of drift: the check sees neither a smaller drift nor a trunk that the table holds as two trees (--anchor always acts anyway)",
            d.gap,
            d.gap / d.noise,
            d.noise,
            cfg.gate_factor
        ),
    }
}

/// The last word of a trial (`--anchor trial`): whether the path was moved, and what the trees
/// held out showed that settled it. As in [`left_line`], a path that could not be judged is a
/// warning.
fn trial_line(t: &anchor::Trial, cfg: &AnchorConfig) -> String {
    let Some((lo, hi)) = t.interval else {
        return format!(
            "WARNING, tree-anchor pass: it did not move the path, because it could not judge a move. {} of {:.0} m {} a tree kept out of the solve that was seen on two passes, and {} are needed. The path may have drifted all the same (--anchor always acts anyway)",
            match t.patches {
                0 => "No patch".to_string(),
                1 => "Only 1 patch".to_string(),
                n => format!("Only {n} patches"),
            },
            cfg.trial_patch,
            if t.patches < 2 { "holds" } else { "hold" },
            cfg.trial_patches
        );
    };
    let gap = format!(
        "Two passes put such a trunk {:.4} m apart before and {:.4} m after: a change of {:+.1} mm (95 % interval {:+.1} to {:+.1} mm)",
        t.before,
        t.after,
        1e3 * (t.after - t.before),
        1e3 * lo,
        1e3 * hi
    );
    let scatter = t.rougher_interval.map_or_else(
        || "No pass over such a trunk has three sightings, so none can be rougher".to_string(),
        |(lo, hi)| {
            format!(
                "One pass scatters {:.4} m before and {:.4} m after: pass by pass a change of {:+.2} mm (95 % interval {:+.2} to {:+.2} mm)",
                t.scatter.0,
                t.scatter.1,
                1e3 * t.rougher,
                1e3 * lo,
                1e3 * hi
            )
        },
    );
    let by = format!(
        "Judged by {} trees seen twice in {} patches of {:.0} m ({} pairs of passes) and {} passes",
        t.trees, t.patches, cfg.trial_patch, t.pairs, t.passes
    );
    let least = 1e3 * cfg.trial_rough;
    match t.verdict {
        anchor::Verdict::Kept => format!(
            "tree-anchor pass: it moved the path, because the trees kept out of the solve agree better on the moved path by more than chance, and one pass over such a trunk is not rougher by more than chance and by {least:.1} mm or more. {gap}. {scatter}. {by}"
        ),
        anchor::Verdict::Rougher => format!(
            "tree-anchor pass: it tried a move and put the path back, because one pass over a trunk kept out of the solve is rougher on the moved path by more than chance and by {least:.1} mm or more, though two passes agree better. {scatter}, and to move it the interval must reach 0 or the change be under {least:.1} mm. {gap}. {by} (--anchor always moves it anyway)"
        ),
        _ => format!(
            "tree-anchor pass: it tried a move and put the path back, because the trees kept out of the solve do not agree better on the moved path by more than chance. {gap}, and the whole interval must be under 0. {scatter}. {by} (--anchor always moves it anyway)"
        ),
    }
}

/// What the trunks say of a path's drift, and what the pass does about it. `solved`: the solve
/// ran, which without `d.run` it does for the height alone.
fn drift_line(label: &str, d: &anchor::Drift, cfg: &AnchorConfig, solved: bool) {
    let far = d.far.map_or(String::new(), |(m, n)| {
        format!(
            "; {m:.3} m over the {n} pairs more than {:.0} s apart",
            cfg.gate_far
        )
    });
    let what = if solved {
        "solved all the same, as the passes disagree in height"
    } else {
        "left as it is"
    };
    let verdict = match (cfg.gate, d.run) {
        (anchor::Gate::Always, _) => "solved whatever that says (--anchor always)".to_string(),
        (anchor::Gate::Trial, _) => {
            "not judged by that, but by the trees held out (--anchor trial)".to_string()
        }
        (_, true) => format!("over {} times the scatter: solved", cfg.gate_factor),
        (_, false) => match why_left(d, cfg) {
            Left::Asked => "not solved (--anchor never)".to_string(),
            Left::TooFewPairs => {
                format!("fewer than {} pairs, not judged: {what}", cfg.gate_pairs)
            }
            Left::NoScatter => format!("no scatter to judge by: {what}"),
            Left::LittleDrift => format!(
                "{:.2} times the scatter, not over {}: {what}",
                d.gap / d.noise,
                cfg.gate_factor
            ),
        },
    };
    eprintln!(
        "drift check, {label}: two passes put a trunk {:.3} m apart across the line of sight (median, {} pairs){far}; a pass scatters {:.3} m; {verdict}",
        d.gap, d.pairs, d.noise
    );
}

fn height_line(label: &str, c: &anchor::HeightCheck) {
    eprintln!(
        "height check, {label}: {} ground sightings of {} trees, {} seen on two passes or more; a sighting {:.3} m from its pass (median); two passes {:.3} m apart (median), {:.3} m at 90 % ({} pairs)",
        c.sightings, c.trees, c.trees_passes, c.within, c.gap, c.gap90, c.pairs
    );
}

fn terrain_line(label: &str, c: &anchor::HeightCheck) {
    eprintln!(
        "terrain check, {label}: {} ground sightings of {} patches, {} seen on two passes or more; a sighting {:.3} m from its pass (median); two passes {:.3} m apart (median), {:.3} m at 90 % ({} pairs)",
        c.sightings, c.trees, c.trees_passes, c.within, c.gap, c.gap90, c.pairs
    );
}

/// The terrain patches at `poses` ([`terrain::terrain_fits`]), their check and their height
/// landmarks, a sighting trusted to `sigma` (from the check, robust, if not given).
struct Terrain {
    fits: Vec<anchor::GroundFit>,
    check: anchor::HeightCheck,
    marks: Vec<graph::HeightMark>,
    sigma: f64,
}

fn terrain_at(a: &Args, kfs: &[Keyframe], poses: &[Pose], sigma: Option<f64>) -> Terrain {
    let tc = a.terrain.unwrap_or_default();
    let fits = terrain::terrain_fits(kfs, poses, &tc);
    let check = anchor::height_check(&fits, kfs, poses, &|_| true, &a.anchor);
    let sigma = sigma.unwrap_or((1.4826 * check.within).max(0.01));
    let marks = terrain::terrain_marks(&fits, kfs, poses, sigma, &a.anchor);
    Terrain {
        fits,
        check,
        marks,
        sigma,
    }
}

fn terrain_summary(a: &Args, kfs: &[Keyframe], t: &Terrain) {
    let (shared, passes) = terrain::shared_cells(&t.fits, kfs, &a.anchor);
    let (slope, slope90) = terrain::slopes(&t.fits);
    let tc = a.terrain.unwrap_or_default();
    eprintln!(
        "terrain: {} sightings of {} patches of {} m within {} m; {} patches seen on two passes or more, {} seen over more than {} s; {} height landmarks, a sighting trusted to {:.3} m; slope {:.3} (median), {:.3} at 90 %; gravity {}; {}",
        t.fits.len(),
        t.check.trees,
        tc.cell,
        tc.range,
        passes,
        shared.len(),
        a.anchor.pass_gap,
        t.marks.len(),
        t.sigma,
        slope,
        slope90,
        if a.cfg.graph.gravity > 0.0 {
            format!("{:.3} deg", a.cfg.graph.gravity.to_degrees())
        } else {
            "off".into()
        },
        if t.check.run {
            "the passes disagree in height"
        } else {
            "the passes agree in height"
        }
    );
}

/// The terrain patches without trees: the path solved with the odometry, the kept
/// redetections and the patches, fitted again at the solved poses `--terrain-rounds` times.
fn terrain_pass(a: &Args, kfs: &[Keyframe], start: &[Pose], edges: &[graph::Edge]) -> Vec<Pose> {
    let began = Instant::now();
    let odo: Vec<Pose> = kfs.iter().map(|k| k.pose).collect();
    let first = terrain_at(a, kfs, start, None);
    terrain_line("before", &first.check);
    terrain_summary(a, kfs, &first);
    let solve = match a.anchor.gate {
        anchor::Gate::Always => true,
        // A trial needs trees to judge by, and is refused without them (`parse_args`).
        anchor::Gate::Never | anchor::Gate::Trial => false,
        anchor::Gate::Check => first.check.run,
    };
    if !solve {
        eprintln!("terrain: not solved");
        return start.to_vec();
    }
    let (sigma, mut marks) = (first.sigma, first.marks);
    let mut poses = start.to_vec();
    for round in 0..a.terrain_rounds {
        if round > 0 {
            marks = terrain_at(a, kfs, &poses, Some(sigma)).marks;
        }
        let next = graph::solve_with(&odo, &poses, edges, &[], &marks, &a.cfg.graph);
        let moved = poses
            .iter()
            .zip(&next)
            .map(|(p, q)| graph::apart(p, q))
            .fold(0.0f64, f64::max);
        eprintln!(
            "terrain round {}: {} height landmarks; a keyframe moved {:.4} m at most",
            round + 1,
            marks.len(),
            moved
        );
        poses = next;
    }
    terrain_line("after", &terrain_at(a, kfs, &poses, Some(sigma)).check);
    eprintln!("terrain pass: {:.1} s", began.elapsed().as_secs_f64());
    poses
}

/// Each lens's calibration as solved, with its sigma from the solve's information (the prior
/// included) and the correlation of the yaw with the clock; to stderr and OUT/calib.tsv.
/// What every window round needs besides the poses.
struct Window0<'a> {
    kfs: &'a [Keyframe],
    groups: &'a [anchor::Group],
    trees: &'a [Tree],
    radius: &'a [[f64; anchor::SLICES]],
    cfg: &'a AnchorConfig,
    t0: f64,
}

/// One round of --window at `poses`: the windows' trunks (fitted, or read from --window-stems in
/// the first round), their corrections, a line of what they say, OUT/windows.tsv and
/// OUT/stems.tsv (appended after the first round); returns the keyframes' priors.
fn window_round(
    a: &Args,
    w: &WindowConfig,
    c: &Window0,
    poses: &[Pose],
    round: usize,
    label: &str,
) -> Result<window::Priors, String> {
    let io = |e: std::io::Error| e.to_string();
    let began = Instant::now();
    let (wins, mut stems) = match &a.window_stems {
        Some(p) if round == 0 => window::read_stems(p, c.trees, c.kfs).map_err(io)?,
        _ => {
            let wins = window::windows(c.kfs, w.length);
            let stems = window::measure(c.groups, c.trees, c.radius, poses, &wins, w, c.cfg);
            (wins, stems)
        }
    };
    // The held-out trees stay out, so their checks stay independent of the windows.
    stems.retain(|s| !(a.hold_out > 0 && s.tree % a.hold_out == a.hold_out - 1));
    let (corr, fit) = window::solve(&stems, &wins, poses, w);
    eprintln!(
        "window {} s, {label}: {}; {:.1} s",
        w.length,
        window::summary(&wins, &corr, &fit, c.t0, 60.0),
        began.elapsed().as_secs_f64()
    );
    window::write_windows(
        &a.out.join("windows.tsv"),
        round,
        &wins,
        &corr,
        c.t0,
        round > 0,
    )
    .map_err(io)?;
    window::write_stems(
        &a.out.join("stems.tsv"),
        round,
        &stems,
        &wins,
        c.trees,
        round > 0,
    )
    .map_err(io)?;
    Ok(window::priors(&wins, &corr, c.kfs, poses, w))
}

fn calib_report(
    a: &Args,
    lenses: &[String],
    photos: &[Fit],
    sol: &anchor::Solution,
) -> Result<(), String> {
    let io = |e: std::io::Error| e.to_string();
    const NAMES: [&str; graph::CAL] = [
        "turn_x_deg",
        "turn_y_deg",
        "turn_z_deg",
        "clock_s",
        "shift_x_m",
        "shift_y_m",
        "shift_z_m",
    ];
    let unit = |p: usize, v: f64| if p < 3 { v.to_degrees() } else { v };
    let mut w =
        std::io::BufWriter::new(std::fs::File::create(a.out.join("calib.tsv")).map_err(io)?);
    writeln!(
        w,
        "lens\tphotos\t{}\t{}\tyaw_clock_corr",
        NAMES.join("\t"),
        NAMES.map(|n| format!("sd_{n}")).join("\t")
    )
    .map_err(io)?;
    for (l, name) in lenses.iter().enumerate() {
        let Some(t) = sol.calib.get(l) else { continue };
        let count = photos
            .iter()
            .filter(|f| f.cal.is_some_and(|(k, _)| k == l))
            .count();
        let sd: Vec<f64> = (0..graph::CAL)
            .map(|p| {
                sol.calib_cov.as_ref().map_or(f64::NAN, |c| {
                    let i = graph::CAL * l + p;
                    unit(p, c[i][i].max(0.0).sqrt())
                })
            })
            .collect();
        let corr = sol.calib_cov.as_ref().map_or(f64::NAN, |c| {
            let (y, k) = (graph::CAL * l + 2, graph::CAL * l + 3);
            c[y][k] / (c[y][y] * c[k][k]).sqrt()
        });
        eprintln!(
            "photo calibration {name} ({count} bearings): turn {:+.3} {:+.3} {:+.3} deg (body x y z; sd {:.3} {:.3} {:.3}), clock {:+.4} s (sd {:.4}), shift {:+.3} {:+.3} {:+.3} m (sd {:.3} {:.3} {:.3}); yaw-clock correlation {:+.2}",
            t[0].to_degrees(),
            t[1].to_degrees(),
            t[2].to_degrees(),
            sd[0],
            sd[1],
            sd[2],
            t[3],
            sd[3],
            t[4],
            t[5],
            t[6],
            sd[4],
            sd[5],
            sd[6],
            corr
        );
        let vals: Vec<String> = (0..graph::CAL)
            .map(|p| format!("{:.6}", unit(p, t[p])))
            .collect();
        let sds: Vec<String> = sd.iter().map(|v| format!("{v:.6}")).collect();
        writeln!(
            w,
            "{name}\t{count}\t{}\t{}\t{corr:.4}",
            vals.join("\t"),
            sds.join("\t")
        )
        .map_err(io)?;
    }
    w.flush().map_err(io)
}

/// The tree-anchor pass over the redetection step's result. Returns the keyframes' poses.
fn anchor_pass(
    a: &Args,
    kfs: &[Keyframe],
    frames: &[(f64, Pose)],
    start: &[Pose],
    edges: &[graph::Edge],
    trees: &std::path::Path,
    points: &std::path::Path,
) -> Result<Vec<Pose>, String> {
    let io = |e: std::io::Error| e.to_string();
    let began = Instant::now();
    let cfg = a.anchor;
    let trees: Vec<Tree> = anchor::read_trees(trees, a.min_dbh, a.merge).map_err(io)?;
    let trunk = anchor::read_trunk_points(points).map_err(io)?;
    let returns: usize = trunk.iter().map(|(_, p)| p.len()).sum();
    let groups = anchor::group(kfs, frames, &trunk, &trees);
    drop(trunk);
    let held = |t: usize| a.hold_out > 0 && t % a.hold_out == a.hold_out - 1;
    let used = |t: usize| !held(t);
    let (radius, measured) = anchor::radii(&groups, &trees, kfs, start, &cfg);
    eprintln!(
        "tree anchors: {} trees ({} held out), {} returns near trunks in {} keyframe-tree groups; {} of {} slice radii measured here",
        trees.len(),
        (0..trees.len()).filter(|t| held(*t)).count(),
        returns,
        groups.len(),
        measured,
        trees.len() * anchor::SLICES
    );
    // The ground under the trunks, as height landmarks (--ground): trunks say nothing of height.
    let (gfits, heights, height_drift) = match &a.ground {
        Some(path) => {
            let gpoints = anchor::read_trunk_points(path).map_err(io)?;
            let ggroups = anchor::group(kfs, frames, &gpoints, &trees);
            drop(gpoints);
            let gf = anchor::ground_fits(
                &ggroups,
                &anchor::fits(&groups, &trees, &radius, start, &cfg),
                &trees,
                start,
            );
            let check = anchor::height_check(&gf, kfs, start, &used, &cfg);
            let sigma = (1.4826 * check.within).max(0.01);
            height_line("before, the trees in the solve", &check);
            if (0..trees.len()).any(held) {
                height_line(
                    "before, the trees held out",
                    &anchor::height_check(&gf, kfs, start, &held, &cfg),
                );
            }
            let marks = anchor::height_marks(&gf, start, &used, sigma, &cfg);
            eprintln!(
                "ground: {} sightings from {} keyframe-tree groups; {} height landmarks, a sighting trusted to {:.3} m; {}",
                gf.len(),
                ggroups.len(),
                marks.len(),
                sigma,
                if check.run {
                    "the passes disagree in height"
                } else {
                    "the passes agree in height"
                }
            );
            (gf, marks, check.run)
        }
        None => (Vec::new(), Vec::new(), false),
    };
    // Photo bearings (--photos): more sightings of the trunks' landmarks, across the line of sight.
    let (photos, lenses, theta0) = match &a.photos {
        Some(p) => {
            let (b, lenses) = anchor::read_bearings_lenses(p).map_err(io)?;
            if a.photo_calib && b.iter().any(|b| b.cam.is_none()) {
                return Err(format!(
                    "--photo-calib: {} has photos without their camera and body (rescan bearings --traj)",
                    p.display()
                ));
            }
            let path: Vec<Pose> = kfs.iter().map(|k| k.pose).collect();
            let f = anchor::bearing_fits(
                &b,
                kfs,
                &path,
                start,
                &trees,
                a.photo_sigma.to_radians(),
                a.photo_calib,
            );
            let solve = f.iter().filter(|f| used(f.tree)).count();
            let mut seen: Vec<usize> = f.iter().map(|f| f.tree).collect();
            seen.sort();
            seen.dedup();
            let mut range: Vec<f64> = f.iter().map(|f| f.range).collect();
            range.sort_by(f64::total_cmp);
            eprintln!(
                "photos: {} bearings, {} on {} trees of the table, {} on trees in the solve; {:.1} m to the trunk (median), held to {:.2} deg",
                b.len(),
                f.len(),
                seen.len(),
                solve,
                range.get(range.len() / 2).copied().unwrap_or(f64::NAN),
                a.photo_sigma
            );
            let theta0 = if a.photo_calib {
                let p = &a.cfg.graph.cal_info;
                let sd = |i: usize| 1.0 / p[i].sqrt();
                eprintln!(
                    "photo calibration: lenses {} solved with the path; prior sigma yaw {:.3} deg, tilt {:.3} deg, clock {:.4} s, shift {:.4} m",
                    lenses.join(", "),
                    sd(2).to_degrees(),
                    sd(0).to_degrees(),
                    sd(3),
                    sd(4)
                );
                vec![[0.0; graph::CAL]; lenses.len()]
            } else {
                Vec::new()
            };
            (f, lenses, theta0)
        }
        None => (Vec::new(), Vec::new(), Vec::new()),
    };
    // The ground in large patches, shared between passes (--terrain): no trees needed.
    let ground_marks = heights.clone();
    let (mut heights, mut height_drift) = (heights, height_drift);
    let mut terrain_sigma = None;
    if a.terrain.is_some() {
        let t = terrain_at(a, kfs, start, None);
        terrain_line("before", &t.check);
        terrain_summary(a, kfs, &t);
        heights.extend(t.marks.iter().cloned());
        height_drift |= t.check.run;
        terrain_sigma = Some(t.sigma);
    }
    // --wide: which sightings are of one trunk, from a file or found: each window's trunk
    // pattern looked for in the others' points, the matches solved as edges with the odometry,
    // and the passes over the trunks joined at those poses.
    let map_err = std::cell::RefCell::new(None);
    let ccfg = ConstConfig {
        window: a.wide_window,
        min_move: a.wide_min_move,
        min_found: a.wide_min_found,
        ..ConstConfig::default()
    };
    let make = |fits: &[Fit], c: &AnchorConfig| -> wide::Plan {
        if let Some(p) = &a.wide_map {
            let assoc = wide::read_map(p, fits, kfs, &trees, c.pass_gap).unwrap_or_else(|e| {
                *map_err.borrow_mut() = Some(e.to_string());
                wide::by_tree(fits, kfs, c.pass_gap)
            });
            return wide::Plan {
                assoc,
                edges: Vec::new(),
                from: start.to_vec(),
                plain: false,
            };
        }
        let began = Instant::now();
        let (found, tried) = constellation::find(kfs, start, fits, &trees, &radius, &used, &ccfg);
        for f in &tried {
            let kept = found.iter().any(|g| g.a == f.a && g.b == f.b);
            eprintln!(
                "wide: window {} ({} trunks) in window {}: turn {:+.2} deg, shift ({:+.2}, {:+.2}) m about ({:.2}, {:.2}), trunks moved {:.2} m; {} trunks found, score {:.2}, next best {:.2}{}",
                f.a,
                f.trunks,
                f.b,
                f.theta.to_degrees(),
                f.shift[0],
                f.shift[1],
                f.pivot[0],
                f.pivot[1],
                f.moved,
                f.found,
                f.score,
                f.second,
                if kept { "; kept" } else { "" }
            );
        }
        let cedges = constellation::edges(&found, kfs, start, &ccfg);
        let odo: Vec<Pose> = kfs.iter().map(|k| k.pose).collect();
        let from = if cedges.is_empty() {
            start.to_vec()
        } else {
            graph::solve_with(
                &odo,
                start,
                &[edges, cedges.as_slice()].concat(),
                &[],
                &[],
                &a.cfg.graph,
            )
        };
        let moved = start
            .iter()
            .zip(&from)
            .map(|(p, q)| graph::apart(p, q))
            .fold(0.0f64, f64::max);
        let assoc = constellation::join(fits, kfs, &from, &radius, &used, c, &ccfg);
        eprintln!(
            "wide: {} window pairs searched, {} patterns kept; the coarse solve on them moved a keyframe {:.3} m at most; {:.1} s",
            tried.len(),
            found.len(),
            moved,
            began.elapsed().as_secs_f64()
        );
        wide::Plan {
            assoc,
            plain: cedges.is_empty(),
            edges: cedges,
            from,
        }
    };
    // --window: each window's trunks measured at the start, and each keyframe held to where its
    // windows' corrections put it.
    let t0 = frames.first().map_or(0.0, |f| f.0);
    let mut graph_cfg = a.cfg.graph;
    let window0 = Window0 {
        kfs,
        groups: &groups,
        trees: &trees,
        radius: &radius,
        cfg: &cfg,
        t0,
    };
    if let Some(w) = &a.window {
        let pr = window_round(a, w, &window0, start, 0, "at the start")?;
        graph_cfg.window = Some(Box::leak(Box::new(pr)));
    }
    // The scale of the pass's own solve only, not the loop solve's before it.
    let _ = graph::take_last_scale();
    let mut sol = anchor::solve_wide(
        kfs,
        start,
        edges,
        &groups,
        &trees,
        &radius,
        &used,
        &heights,
        height_drift,
        &photos,
        &theta0,
        &cfg,
        &graph_cfg,
        a.wide
            .map(|w| (&make as &dyn Fn(&[Fit], &AnchorConfig) -> wide::Plan, w)),
    );
    if let Some(e) = map_err.into_inner() {
        return Err(format!("--wide-map: {e}"));
    }
    // The patches fitted again at the solved poses (a keyframe moved sideways no longer sits
    // over a cell's centre), and the trunks' settle run again from there.
    if let Some(sigma) = terrain_sigma {
        if !sol.rounds.is_empty() {
            let odo: Vec<Pose> = kfs.iter().map(|k| k.pose).collect();
            let weighed = AnchorConfig {
                offset: sol.offset,
                sigma_floor: sol.sigma,
                sigma_loose: sol.sigma_loose,
                ..cfg
            };
            for round in 1..a.terrain_rounds {
                let t = terrain_at(a, kfs, &sol.poses, Some(sigma));
                heights = ground_marks
                    .iter()
                    .cloned()
                    .chain(t.marks.iter().cloned())
                    .collect();
                let all = [sol.before.as_slice(), photos.as_slice()].concat();
                let (poses, rounds) = match (&sol.wide, a.wide) {
                    (Some(plan), Some(w)) if w.solve && !plan.plain => {
                        let (p, _, r, _) = wide::settle(
                            &odo,
                            &plan.from,
                            &sol.poses,
                            &[edges, plan.edges.as_slice()].concat(),
                            &all,
                            &plan.assoc,
                            &used,
                            &heights,
                            &weighed,
                            &WideConfig {
                                coarse_rounds: 0,
                                ..w
                            },
                            &graph_cfg,
                        );
                        (p, r)
                    }
                    _ => {
                        let s = anchor::settle_cal(
                            &odo, start, &sol.poses, &sol.calib, edges, &all, &used, &heights,
                            &weighed, &graph_cfg,
                        );
                        sol.calib = s.theta;
                        sol.calib_cov = s.cov;
                        (s.poses, s.rounds)
                    }
                };
                let rounds: Vec<String> = rounds.iter().map(|m| format!("{m:.4}")).collect();
                eprintln!(
                    "terrain round {}: patches fitted again, {} height landmarks; rounds moved a keyframe at most {} m",
                    round + 1,
                    t.marks.len(),
                    rounds.join(", ")
                );
                sol.poses = poses;
            }
        }
        let label = if cfg.gate == anchor::Gate::Trial && !sol.rounds.is_empty() {
            "on the path tried"
        } else {
            "after"
        };
        terrain_line(label, &terrain_at(a, kfs, &sol.poses, Some(sigma)).check);
    }
    // --window-rounds: the windows measured again at the solved poses, and the trunks' settle run
    // again from there; then what the windows say of the path the pass arrived at.
    if let Some(w) = &a.window {
        if w.rounds > 1 && a.wide.is_some() {
            eprintln!("window: --window-rounds does not go with --wide; one round");
        } else if !sol.rounds.is_empty() {
            let odo: Vec<Pose> = kfs.iter().map(|k| k.pose).collect();
            let weighed = AnchorConfig {
                offset: sol.offset,
                sigma_floor: sol.sigma,
                sigma_loose: sol.sigma_loose,
                ..cfg
            };
            let all = [sol.before.as_slice(), photos.as_slice()].concat();
            for round in 1..w.rounds {
                let pr = window_round(
                    a,
                    w,
                    &window0,
                    &sol.poses,
                    round,
                    &format!("round {}", round + 1),
                )?;
                graph_cfg.window = Some(Box::leak(Box::new(pr)));
                let s = anchor::settle_cal(
                    &odo, start, &sol.poses, &sol.calib, edges, &all, &used, &heights, &weighed,
                    &graph_cfg,
                );
                let moved: Vec<String> = s.rounds.iter().map(|m| format!("{m:.4}")).collect();
                eprintln!(
                    "window round {}: solved again; rounds moved a keyframe at most {} m",
                    round + 1,
                    moved.join(", ")
                );
                sol.calib = s.theta;
                sol.calib_cov = s.cov;
                sol.poses = s.poses;
            }
        }
    }
    // --anchor trial: the trees held out judge the path the pass arrived at. If they do not agree
    // better there, the solve is undone, and all that follows is as with --anchor never.
    let trial = (cfg.gate == anchor::Gate::Trial)
        .then(|| anchor::trial(&sol.before, &trees, kfs, start, &sol.poses, &used, &cfg));
    if trial.is_some_and(|t| !t.keep) {
        let undo_windows = !sol.rounds.is_empty();
        sol.put_back(start, &theta0);
        if let (Some(w), true) = (&a.window, undo_windows) {
            // The windows' files hold the rounds of the solve: begun again.
            window_round(a, w, &window0, start, 0, "at the start, again")?;
        }
    }
    if let Some(w) = &a.window {
        window_round(a, w, &window0, &sol.poses, w.rounds, "after")?;
    }
    if a.cfg.graph.scale.is_some() {
        match graph::take_last_scale() {
            None => {
                eprintln!("scale, the tree-anchor pass: not solved (the trunk solve did not run)")
            }
            s => {
                scale_line("the tree-anchor pass", &s);
                if let Some(s) = &s {
                    write_scale(&a.out.join("scale.tsv"), s).map_err(io)?;
                }
            }
        }
        if a.anchor.ray_slope.is_none() {
            eprintln!(
                "scale: the trunk sightings' range slope was measured (no --ray-slope), and to the trunks a slope is a scale on the path: they carry no scale"
            );
        }
    }
    if !gfits.is_empty() {
        height_line(
            "after, the trees in the solve",
            &anchor::height_check(&gfits, kfs, &sol.poses, &used, &cfg),
        );
        if (0..trees.len()).any(held) {
            height_line(
                "after, the trees held out",
                &anchor::height_check(&gfits, kfs, &sol.poses, &held, &cfg),
            );
        }
    }
    if a.photo_calib {
        calib_report(a, &lenses, &photos, &sol)?;
    }
    // The score is read from the sightings on a straight trunk where there are any: the others
    // are in the solve, but too rough to measure with.
    let any_straight = sol.before.iter().any(|f| f.straight);
    let pick = |fits: &[Fit], want_held: bool| -> Vec<Fit> {
        fits.iter()
            .filter(|f| held(f.tree) == want_held && (f.straight || !any_straight))
            .copied()
            .collect()
    };
    eprintln!(
        "the sightings' offset along the line of sight, taken out of every sighting: {:+.3} m {:+.4} m per metre of range",
        sol.offset[0], sol.offset[1]
    );
    // Every solve makes a round, so no rounds: the path is as it came.
    let solved = !sol.rounds.is_empty();
    drift_line("the path", &sol.drift, &cfg, solved);
    eprintln!("the trees in the solve:");
    report("before", &pick(&sol.before, false), kfs, start, &cfg);
    report("after ", &pick(&sol.after, false), kfs, &sol.poses, &cfg);
    if (0..trees.len()).any(held) {
        eprintln!("the trees held out of it:");
        report("before", &pick(&sol.before, true), kfs, start, &cfg);
        report("after ", &pick(&sol.after, true), kfs, &sol.poses, &cfg);
    }
    if let Some(assoc) = sol.wide.as_ref().map(|p| &p.assoc) {
        // The association covers the LiDAR's sightings first, then the photos'.
        let lidar = wide::Assoc {
            group: assoc.group[..sol.before.len()].to_vec(),
            node: assoc.node[..sol.before.len()].to_vec(),
        };
        let joined = wide::remap(&sol.before, &lidar);
        let mut members: std::collections::HashMap<u32, std::collections::BTreeSet<usize>> =
            std::collections::HashMap::new();
        for (f, g) in sol.before.iter().zip(&lidar.group) {
            members.entry(*g).or_default().insert(f.tree);
        }
        let multi = members.values().filter(|m| m.len() > 1).count();
        let dropped = lidar.group.iter().filter(|g| **g == wide::DROP).count();
        eprintln!(
            "wide: {} trunks joined from two trees or more, {} sightings left out; rounds coarse {} of {}",
            multi,
            dropped,
            sol.coarse,
            sol.rounds.len()
        );
        eprintln!("the trees in the solve, passes joined as --wide joins them:");
        report("before", &pick(&joined, false), kfs, start, &cfg);
        report("after ", &pick(&joined, false), kfs, &sol.poses, &cfg);
        if (0..trees.len()).any(held) {
            eprintln!("the trees held out of it, passes joined as --wide joins them:");
            report("before", &pick(&joined, true), kfs, start, &cfg);
            report("after ", &pick(&joined, true), kfs, &sol.poses, &cfg);
        }
    }
    if a.inject != 0.0 {
        // A drifted copy of the path: after each step between keyframes the heading is turned
        // a little more, about the world's vertical.
        let mut drifted = vec![start[0]];
        for k in 1..start.len() {
            let step = start[k - 1].inv().mul(&start[k]);
            let mut next = drifted[k - 1].mul(&step);
            let turn = lio_loop::math::exp([
                0.0,
                0.0,
                (a.inject * lio_loop::math::norm(step.t)).to_radians(),
            ]);
            next.r = lio_loop::math::mul(&turn, &next.r);
            drifted.push(next);
        }
        let chain = graph::odometry_edges(&drifted, &a.cfg.graph);
        let weighed = AnchorConfig {
            offset: sol.offset,
            sigma_floor: sol.sigma,
            sigma_loose: sol.sigma_loose,
            ..cfg
        };
        // The test pulls the drifted path back whatever the check says of it, and reports both.
        drift_line(
            "the drifted path",
            &anchor::drift(&sol.before, kfs, &drifted, &used, &weighed),
            &cfg,
            false,
        );
        let (pulled, marks, rounds) = anchor::settle(
            &drifted,
            &drifted,
            &chain,
            &sol.before,
            &used,
            &heights,
            &weighed,
            &a.cfg.graph,
        );
        let off = |p: &[Pose]| -> Vec<f64> {
            p.iter()
                .zip(start)
                .map(|(p, q)| (q.t[0] - p.t[0]).hypot(q.t[1] - p.t[1]))
                .collect()
        };
        let (mut was, mut now) = (off(&drifted), off(&pulled));
        eprintln!(
            "injected drift of {} deg per metre, no redetections: the drifted path lies {:.3} m from the path before at the median, {:.3} m at 90 %, {:.3} m at most; pulled back by {} landmarks in {} rounds: {:.3} m, {:.3} m, {:.3} m",
            a.inject,
            quantile(&mut was.clone(), 0.5),
            quantile(&mut was.clone(), 0.9),
            quantile(&mut was, 1.0),
            marks,
            rounds.len(),
            quantile(&mut now.clone(), 0.5),
            quantile(&mut now.clone(), 0.9),
            quantile(&mut now, 1.0),
        );
        let heading = |p: &[Pose]| -> f64 {
            p.iter()
                .zip(start)
                .map(|(p, q)| {
                    let d = lio_loop::math::mul(&p.r, &lio_loop::math::transpose(&q.r));
                    d[1][0].atan2(d[0][0]).to_degrees().abs()
                })
                .fold(0.0, f64::max)
        };
        let height = |p: &[Pose]| -> f64 {
            p.iter()
                .zip(start)
                .map(|(p, q)| (p.t[2] - q.t[2]).abs())
                .fold(0.0, f64::max)
        };
        eprintln!(
            "  heading off by at most {:.2} deg drifted, {:.2} deg pulled back; height by {:.3} m, {:.3} m",
            heading(&drifted),
            heading(&pulled),
            height(&drifted),
            height(&pulled)
        );
        eprintln!("  the trees held out of it, on the drifted path and pulled back:");
        report("drifted", &pick(&sol.before, true), kfs, &drifted, &cfg);
        report("pulled ", &pick(&sol.before, true), kfs, &pulled, &cfg);
    }
    let mut across: Vec<f64> = start
        .iter()
        .zip(&sol.poses)
        .map(|(p, q)| (q.t[0] - p.t[0]).hypot(q.t[1] - p.t[1]))
        .collect();
    let mut up: Vec<f64> = start
        .iter()
        .zip(&sol.poses)
        .map(|(p, q)| (q.t[2] - p.t[2]).abs())
        .collect();
    let rounds: Vec<String> = sol.rounds.iter().map(|m| format!("{m:.4}")).collect();
    if solved {
        eprintln!(
            "{} landmarks from {} sightings ({} on a straight trunk), trusted to {:.3} m and {:.3} m at best; rounds moved a keyframe at most {} m; against the start a keyframe moved {:.3} m across at the median, {:.3} m at most, and {:.3} m in height at most; {:.1} s",
            sol.landmarks,
            sol.before.len(),
            sol.before.iter().filter(|f| f.straight).count(),
            sol.sigma,
            sol.sigma_loose,
            rounds.join(", "),
            quantile(&mut across.clone(), 0.5),
            quantile(&mut across, 1.0),
            quantile(&mut up, 1.0),
            began.elapsed().as_secs_f64()
        );
        if let Some(t) = &trial {
            eprintln!("{}", trial_line(t, &cfg));
        }
    } else {
        eprintln!(
            "{}; {} sightings read, {} on a straight trunk; {:.1} s",
            trial
                .as_ref()
                .map_or_else(|| left_line(&sol.drift, &cfg), |t| trial_line(t, &cfg)),
            sol.before.len(),
            sol.before.iter().filter(|f| f.straight).count(),
            began.elapsed().as_secs_f64()
        );
    }

    anchor::write_fits(
        &a.out.join("fits.tsv"),
        &sol.after,
        kfs,
        &trees,
        &radius,
        start,
        &sol.poses,
        &held,
    )
    .map_err(io)?;
    let mut w =
        std::io::BufWriter::new(std::fs::File::create(a.out.join("pairs.tsv")).map_err(io)?);
    writeln!(
        w,
        "when\ttree\tslice\theld\tt_a\tt_b\tdx\tdy\tgap\talong_ray\trange\tacross"
    )
    .map_err(io)?;
    // raw: at the start, before the sightings' offset was taken out (every sighting). before
    // and after: the sightings the report is read from.
    let scored: Vec<Fit> = sol
        .before
        .iter()
        .filter(|f| f.straight || !any_straight)
        .copied()
        .collect();
    for (when, pairs) in [
        ("raw", sol.raw.clone()),
        ("before", anchor::score(&scored, kfs, start, &cfg).pairs),
        ("after", anchor::score(&scored, kfs, &sol.poses, &cfg).pairs),
    ] {
        for p in pairs {
            writeln!(
                w,
                "{when}\t{}\t{}\t{}\t{:.1}\t{:.1}\t{:+.4}\t{:+.4}\t{:.4}\t{}\t{:.2}\t{:.4}",
                trees[p.tree].id,
                p.slice,
                u8::from(held(p.tree)),
                p.t[0] - frames[0].0,
                p.t[1] - frames[0].0,
                p.d[0],
                p.d[1],
                p.gap(),
                p.along_ray.map_or(String::new(), |v| format!("{v:+.4}")),
                p.range,
                p.across()
            )
            .map_err(io)?;
        }
    }
    w.flush().map_err(io)?;
    // The held-out trunks' returns before and after, for drawing their cross-sections.
    let mut w =
        std::io::BufWriter::new(std::fs::File::create(a.out.join("sections.tsv")).map_err(io)?);
    writeln!(
        w,
        "tree\tslice\tkeyframe\tt\tx_before\ty_before\tx_after\ty_after"
    )
    .map_err(io)?;
    for g in groups.iter().filter(|g| held(g.tree)) {
        for p in &g.points {
            let p = [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])];
            let (b, n) = (start[g.k].apply(p), sol.poses[g.k].apply(p));
            if let Some(s @ 2) = anchor::slice_of(&trees[g.tree], b[2]) {
                writeln!(
                    w,
                    "{}\t{s}\t{}\t{:.2}\t{:.3}\t{:.3}\t{:.3}\t{:.3}",
                    trees[g.tree].id,
                    g.k,
                    kfs[g.k].t - frames[0].0,
                    b[0],
                    b[1],
                    n[0],
                    n[1]
                )
                .map_err(io)?;
            }
        }
    }
    w.flush().map_err(io)?;
    Ok(sol.poses)
}

fn misfit_line(label: &str, m: &[Misfit]) {
    let col = |f: fn(&Misfit) -> f64| -> (f64, f64) {
        let mut v: Vec<f64> = m.iter().map(f).collect();
        (quantile(&mut v.clone(), 0.5), quantile(&mut v, 0.9))
    };
    let (r, v, p, c) = (
        col(|m| m.0.to_degrees()),
        col(|m| 1e3 * m.1),
        col(|m| 1e3 * m.2),
        col(|m| m.3 / 9.0),
    );
    eprintln!(
        "imu misfit {label}: a step's rotation {:.4} deg (median), {:.4} at 90 %; velocity {:.1} mm/s, {:.1}; position {:.1} mm, {:.1}; chi2 per term {:.2}, {:.2} ({} steps)",
        r.0,
        r.1,
        v.0,
        v.1,
        p.0,
        p.1,
        c.0,
        c.1,
        m.len()
    );
}

fn state_line(label: &str, c: &ImuChain) {
    let s = c.state();
    let b = |k: usize| {
        format!(
            "gyro {:+.5} {:+.5} {:+.5} rad/s, accelerometer {:+.4} {:+.4} {:+.4} m/s^2",
            s.b[k][0], s.b[k][1], s.b[k][2], s.b[k][3], s.b[k][4], s.b[k][5]
        )
    };
    let tilt = s.tilt[0].hypot(s.tilt[1]).to_degrees();
    if s.b.len() > 1 {
        eprintln!(
            "imu {label}: gravity tilted {tilt:.3} deg from the world's vertical; bias at the first keyframe {}, at the last {}",
            b(0),
            b(s.b.len() - 1)
        );
    } else {
        eprintln!(
            "imu {label}: gravity tilted {tilt:.3} deg from the world's vertical; bias {}",
            b(0)
        );
    }
}

/// The IMU file: --imu, or DUMP/imu.bin.
fn imu_file_of(a: &Args) -> PathBuf {
    a.imu_path.clone().unwrap_or_else(|| a.dump.join("imu.bin"))
}

/// The IMU offset the last solve found (`--gravity-imu`).
fn up_line(label: &str) {
    match graph::last_up() {
        Some(u) => eprintln!(
            "gravity imu, {label}: offset {:+.3} +- {:.3}, {:+.3} +- {:.3} deg about its axes",
            u.o[0].to_degrees(),
            u.sd[0].to_degrees(),
            u.o[1].to_degrees(),
            u.sd[1].to_degrees()
        ),
        None => eprintln!("gravity imu, {label}: not used"),
    }
}

/// The measured gravity after the solves (`--gravity-imu`): each keyframe's angle to it before
/// and after, how far each 60 s block's tilt moved (the world's x and y of the turn from the
/// start), and up.tsv.
fn up_report(
    t: &UpTargets,
    kfs: &[Keyframe],
    poses: &[Pose],
    out: &std::path::Path,
) -> Result<(), String> {
    let io = |e: std::io::Error| e.to_string();
    let o = graph::last_up().map_or(t.prior, |u| u.o);
    let mut w = std::io::BufWriter::new(std::fs::File::create(out.join("up.tsv")).map_err(io)?);
    writeln!(
        w,
        "k\tt\tmeasured\tbefore_deg\tafter_deg\tturn_x_deg\tturn_y_deg"
    )
    .map_err(io)?;
    let (mut before, mut after) = (Vec::new(), Vec::new());
    let mut blocks: std::collections::BTreeMap<i64, (f64, f64, usize)> = Default::default();
    let t0 = kfs[0].t;
    for (k, (kf, p)) in kfs.iter().zip(poses).enumerate() {
        let b = t.angle(k, &kf.pose.r, t.prior).map(f64::to_degrees);
        let f = t.angle(k, &p.r, o).map(f64::to_degrees);
        // The turn from the start's rotation to the solved one, in the world.
        let d = lio_loop::math::log(&lio_loop::math::mul(&p.r, &transpose(&kf.pose.r)));
        let e = blocks
            .entry(((kf.t - t0) / 60.0).floor() as i64)
            .or_default();
        e.0 += d[0];
        e.1 += d[1];
        e.2 += 1;
        if let (Some(b), Some(f)) = (b, f) {
            before.push(b);
            after.push(f);
        }
        writeln!(
            w,
            "{k}\t{:.6}\t{}\t{:.4}\t{:.4}\t{:+.4}\t{:+.4}",
            kf.t,
            u8::from(t.m[k].is_some()),
            b.unwrap_or(f64::NAN),
            f.unwrap_or(f64::NAN),
            d[0].to_degrees(),
            d[1].to_degrees()
        )
        .map_err(io)?;
    }
    let turn = lio_loop::math::add(
        lio_loop::math::scale(t.axes[0], o[0]),
        lio_loop::math::scale(t.axes[1], o[1]),
    );
    eprintln!(
        "gravity imu: keyframes against it {:.3} deg (median), {:.3} at 90 % before; {:.3}, {:.3} after; the offset as a turn in the poses' frame {:+.3}, {:+.3}, {:+.3} deg; tilt moved by 60 s block (deg world x,y): {}",
        quantile(&mut before.clone(), 0.5),
        quantile(&mut before, 0.9),
        quantile(&mut after.clone(), 0.5),
        quantile(&mut after, 0.9),
        turn[0].to_degrees(),
        turn[1].to_degrees(),
        turn[2].to_degrees(),
        blocks
            .iter()
            .map(|(b, (x, y, n))| format!(
                "{}:{:+.2},{:+.2}",
                b * 60,
                (x / *n as f64).to_degrees(),
                (y / *n as f64).to_degrees()
            ))
            .collect::<Vec<_>>()
            .join(" ")
    );
    w.flush().map_err(io)
}

/// The IMU chain over the keyframes (--imu-factors), fitted to the path the solve starts from.
fn imu_chain(
    a: &Args,
    icfg: &ImuConfig,
    file: Option<&PathBuf>,
    kfs: &[Keyframe],
    frames: &[(f64, Pose)],
) -> Result<&'static ImuChain, String> {
    let path = file.cloned().unwrap_or_else(|| a.dump.join("imu.bin"));
    let data = read_imu(&path, icfg.g).map_err(|e| format!("{}: {e}", path.display()))?;
    let (t0, t1) = (kfs[0].t, kfs.last().unwrap().t);
    let (s0, s1) = (
        data.samples.first().map_or(f64::NAN, |s| s.t),
        data.samples.last().map_or(f64::NAN, |s| s.t),
    );
    if !(s0 <= t0 && s1 >= t1) {
        return Err(format!(
            "{}: samples from {s0:.3} to {s1:.3} s do not cover the keyframes ({t0:.3} to {t1:.3} s)",
            path.display()
        ));
    }
    eprintln!(
        "imu: {} samples ({:.1} Hz), accelerometer unit {} m/s^2, lever arm {:?} m; bias {:?}; noise gyro {} rad/s, accelerometer {} m/s^2 a sample, sigmas x{}",
        data.samples.len(),
        (data.samples.len() - 1) as f64 / (s1 - s0),
        data.acc_unit,
        data.lever,
        icfg.bias,
        icfg.gyro_noise,
        icfg.acc_noise,
        icfg.sigma_scale
    );
    let times: Vec<f64> = kfs.iter().map(|k| k.t).collect();
    let chain: &'static ImuChain = Box::leak(Box::new(ImuChain::new(*icfg, data, times, frames)));
    let start: Vec<Pose> = kfs.iter().map(|k| k.pose).collect();
    let began = Instant::now();
    let m = chain.prefit(&start, 50);
    state_line("fitted to the start path", chain);
    misfit_line("on the start path", &m);
    eprintln!("imu fit: {:.1} s", began.elapsed().as_secs_f64());
    Ok(chain)
}

/// The IMU after the solves: bias, tilt, misfits, and imu.tsv.
fn imu_report(
    c: &ImuChain,
    kfs: &[Keyframe],
    poses: &[Pose],
    out: &std::path::Path,
) -> Result<(), String> {
    let io = |e: std::io::Error| e.to_string();
    state_line("after the solve", c);
    misfit_line("after the solve", &c.misfits(poses));
    let s = c.state();
    let mut w = std::io::BufWriter::new(std::fs::File::create(out.join("imu.tsv")).map_err(io)?);
    writeln!(w, "k\tt\tvx\tvy\tvz\tbgx\tbgy\tbgz\tbax\tbay\tbaz").map_err(io)?;
    for (k, kf) in kfs.iter().enumerate() {
        let b = s.b[k.min(s.b.len() - 1)];
        writeln!(
            w,
            "{k}\t{:.6}\t{:.5}\t{:.5}\t{:.5}\t{:.6}\t{:.6}\t{:.6}\t{:.5}\t{:.5}\t{:.5}",
            kf.t, s.v[k][0], s.v[k][1], s.v[k][2], b[0], b[1], b[2], b[3], b[4], b[5]
        )
        .map_err(io)?;
    }
    w.flush().map_err(io)
}

/// Per overlap match: trunk slices seen from both sides, their median gap with and without it.
type TrunkGaps = HashMap<(usize, usize), (usize, f64, f64)>;

/// The trunk sightings at the start poses (the trees held out left out), and what they say of
/// each overlap match: [`overlap::trunk_gap`].
fn overlap_trunks(
    a: &Args,
    kfs: &[Keyframe],
    frames: &[(f64, Pose)],
    matches: &[lio_loop::register::Match],
    extra: &HashMap<(usize, usize), (f64, Kind)>,
    trees: &std::path::Path,
    points: &std::path::Path,
) -> Result<TrunkGaps, String> {
    let io = |e: std::io::Error| e.to_string();
    let began = Instant::now();
    let trees: Vec<Tree> = anchor::read_trees(trees, a.min_dbh, a.merge).map_err(io)?;
    let trunk = anchor::read_trunk_points(points).map_err(io)?;
    let groups = anchor::group(kfs, frames, &trunk, &trees);
    drop(trunk);
    let start: Vec<Pose> = kfs.iter().map(|k| k.pose).collect();
    let (radius, _) = anchor::radii(&groups, &trees, kfs, &start, &a.anchor);
    let held = |t: usize| a.hold_out > 0 && t % a.hold_out == a.hold_out - 1;
    let fits: Vec<Fit> = anchor::fits(&groups, &trees, &radius, &start, &a.anchor)
        .into_iter()
        .filter(|f| !held(f.tree))
        .collect();
    drop(groups);
    let by = overlap::fits_by_keyframe(&fits, kfs.len());
    let gaps: TrunkGaps = matches
        .iter()
        .filter(|m| extra.contains_key(&(m.i, m.j)))
        .map(|m| {
            (
                (m.i, m.j),
                overlap::trunk_gap(kfs, m, &by, a.cfg.register.target_span),
            )
        })
        .collect();
    eprintln!(
        "overlap trunk check: {} sightings of {} trees (held out left out); {:.1} s",
        fits.len(),
        trees.len(),
        began.elapsed().as_secs_f64()
    );
    Ok(gaps)
}

/// The overlap searches' fate, by kind, and what the trunks said of them.
fn overlap_summary(
    matches: &[lio_loop::register::Match],
    verdicts: &[Verdict],
    extra: &HashMap<(usize, usize), (f64, Kind)>,
    trunk_gaps: &TrunkGaps,
    rejected: &HashSet<(usize, usize)>,
) {
    for kind in [Kind::Revisit, Kind::Lane, Kind::Near] {
        let mut c = [0usize; 6];
        let (mut with, mut without) = (Vec::new(), Vec::new());
        for (m, v) in matches.iter().zip(verdicts) {
            if extra.get(&(m.i, m.j)).is_none_or(|e| e.1 != kind) {
                continue;
            }
            if *v == Verdict::Withheld && rejected.contains(&(m.i, m.j)) {
                c[5] += 1;
            } else {
                c[*v as usize] += 1;
            }
            if *v == Verdict::Kept
                && let Some(g) = trunk_gaps.get(&(m.i, m.j))
                && g.0 > 0
            {
                with.push(g.1);
                without.push(g.2);
            }
        }
        if c.iter().sum::<usize>() == 0 {
            continue;
        }
        let n = with.len();
        eprintln!(
            "overlap, {kind:?}: {} searches, {} kept, {} poor fits, {} unconfirmed, {} trunks disagree, {} dropped after the first solve; {n} kept with trunks seen from both sides: {:.3} m apart with the correction, {:.3} m without (median)",
            c.iter().sum::<usize>(),
            c[Verdict::Kept as usize],
            c[Verdict::PoorFit as usize],
            c[Verdict::Alone as usize],
            c[5],
            c[Verdict::Outlier as usize],
            quantile(&mut with, 0.5),
            quantile(&mut without, 0.5),
        );
    }
}

/// Puts the keyframes on another path of the same frames (`--start`): each keyframe takes the
/// pose of the frame it was made at. Returns that path as the frames' path.
fn restart(
    kfs: &mut [Keyframe],
    frames: &[(f64, Pose)],
    start: Vec<(f64, Pose)>,
) -> Result<Vec<(f64, Pose)>, String> {
    if start.len() != frames.len() {
        return Err(format!(
            "--start has {} poses, the dump {} frames",
            start.len(),
            frames.len()
        ));
    }
    if let Some((i, _)) = frames
        .iter()
        .zip(&start)
        .enumerate()
        .find(|(_, (f, s))| (f.0 - s.0).abs() > 1e-6)
    {
        return Err(format!(
            "--start is not of this run: its pose {i} is at {:.6}, the frame at {:.6}",
            start[i].0, frames[i].0
        ));
    }
    for k in kfs.iter_mut() {
        let i = start.partition_point(|(t, _)| *t < k.t - 1e-6);
        match start.get(i) {
            Some((t, p)) if (t - k.t).abs() <= 1e-6 => k.pose = *p,
            _ => {
                return Err(format!(
                    "keyframe {} at {:.6} has no frame in --start",
                    k.id, k.t
                ));
            }
        }
    }
    Ok(start)
}

/// Poses with their times.
type Timed = Vec<(f64, Pose)>;

/// Session `s`'s keyframes and frames after the solve, at their own times.
fn session_frames(
    m: &Merged,
    kfs: &[Keyframe],
    frames: &[(f64, Pose)],
    poses: &[Pose],
    s: usize,
) -> (Timed, Timed) {
    let (k0, k1) = (m.kf_start[s], m.kf_start[s + 1]);
    let (f0, f1) = (m.frame_start[s], m.frame_start[s + 1]);
    let shift = frames[f0].0 - m.times[f0];
    let keys = kfs[k0..k1]
        .iter()
        .zip(&poses[k0..k1])
        .map(|(k, p)| (k.t - shift, *p))
        .collect();
    let out = carry_frames(&kfs[k0..k1], &frames[f0..f1], &poses[k0..k1])
        .into_iter()
        .zip(&m.times[f0..f1])
        .map(|((_, p), t)| (*t, p))
        .collect();
    (keys, out)
}

/// Each later session's path (`trajectory-sN.tum`, `keyframes-sN.tum`) and `sessions.tsv`: how
/// each was placed and where the solve put it.
fn write_sessions(
    a: &Args,
    m: &Merged,
    kfs: &[Keyframe],
    frames: &[(f64, Pose)],
    poses: &[Pose],
) -> Result<(), String> {
    let io = |e: std::io::Error| e.to_string();
    let mut w =
        std::io::BufWriter::new(std::fs::File::create(a.out.join("sessions.tsv")).map_err(io)?);
    writeln!(
        w,
        "session\tkeyframes\tframes\tcoarse_x\tcoarse_y\tcoarse_z\tcoarse_deg\tstart_x\tstart_y\tstart_z\tstart_deg\tfit_x\tfit_y\tfit_z\tfit_deg\tcoarse_to_fit_m\thow"
    )
    .map_err(io)?;
    for s in 0..m.sessions() {
        if s > 0 {
            let (keys, out) = session_frames(m, kfs, frames, poses, s);
            write_tum(&a.out.join(format!("keyframes-s{s}.tum")), &keys).map_err(io)?;
            write_tum(&a.out.join(format!("trajectory-s{s}.tum")), &out).map_err(io)?;
        }
        let c = m.offsets[s];
        let (start, fit) = session::found_offset(m, s, poses);
        let own: Vec<[f64; 3]> = m.own[m.kf_start[s]..m.kf_start[s + 1]]
            .iter()
            .map(|p| p.t)
            .collect();
        let (gap, turn) = session::offset_gap(&c, &fit, &own);
        if s > 0 {
            eprintln!(
                "session {s}: placed at {c}; the solve puts its start at {start}, its keyframes at {fit} (level fit); the placing was off by {gap:.3} m at most, {:.3} deg",
                turn.to_degrees()
            );
        }
        writeln!(
            w,
            "{s}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{gap:.4}\t{}",
            m.kf_start[s + 1] - m.kf_start[s],
            m.frame_start[s + 1] - m.frame_start[s],
            c.t[0],
            c.t[1],
            c.t[2],
            c.yaw.to_degrees(),
            start.t[0],
            start.t[1],
            start.t[2],
            start.yaw.to_degrees(),
            fit.t[0],
            fit.t[1],
            fit.t[2],
            fit.yaw.to_degrees(),
            m.how[s]
        )
        .map_err(io)?;
    }
    w.flush().map_err(io)
}

/// The path of --odometry at the keyframes' and the frames' times: its own pose where it has
/// one at that time, else between the two either side (the shift in a line, the turn about one
/// axis); a time outside it is an error.
#[allow(clippy::type_complexity)]
fn odometry_at(
    path: Vec<(f64, Pose)>,
    kfs: &[Keyframe],
    frames: &[(f64, Pose)],
) -> Result<(Vec<Pose>, Vec<(f64, Pose)>), String> {
    let at = |t: f64, what: &str| -> Result<Pose, String> {
        let i = path.partition_point(|(s, _)| *s < t - 1e-6);
        match path.get(i) {
            Some((s, p)) if (s - t).abs() <= 1e-6 => Ok(*p),
            Some((s1, p1)) if i > 0 => {
                let (s0, p0) = &path[i - 1];
                let u = (t - s0) / (s1 - s0);
                let turn = lio_loop::math::log(&mul(&transpose(&p0.r), &p1.r));
                Ok(Pose {
                    r: mul(&p0.r, &lio_loop::math::exp(turn.map(|w| w * u))),
                    t: [0, 1, 2].map(|c| p0.t[c] + u * (p1.t[c] - p0.t[c])),
                })
            }
            _ => Err(format!("--odometry has no pose at {what} ({t:.6})")),
        }
    };
    let k = kfs
        .iter()
        .map(|k| at(k.t, "a keyframe's time"))
        .collect::<Result<Vec<_>, _>>()?;
    let f = frames
        .iter()
        .map(|(t, _)| at(*t, "a frame's time").map(|p| (*t, p)))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((k, f))
}

fn run(a: &Args) -> Result<(), String> {
    let io = |e: std::io::Error| e.to_string();
    let started = Instant::now();
    let mut kfs = read_keyframes(&a.dump.join("keyframes.bin")).map_err(io)?;
    let mut frames = read_tum(&a.dump.join("frames.tum")).map_err(io)?;
    if let Some(p) = &a.start {
        frames = restart(&mut kfs, &frames, read_tum(p).map_err(io)?)?;
    }
    if a.densify > 0.0 {
        let before = kfs.len();
        kfs = window::densify(&kfs, &frames, a.densify);
        eprintln!(
            "densify: {} keyframes, {} of them frames taken so that none is more than {} s from the next",
            kfs.len(),
            kfs.len() - before,
            a.densify
        );
    }
    // --odometry: the solves hold the steps and tilt of that path, the keyframes' poses only
    // start them; the output's frames are carried from its frames.
    let odo_args;
    let (a, odo_frames) = match &a.odometry {
        None => (a, None),
        Some(p) => {
            let (k, f) = odometry_at(read_tum(p).map_err(io)?, &kfs, &frames)?;
            let mut d: Vec<f64> = kfs
                .iter()
                .zip(&k)
                .map(|(kf, o)| graph::apart(&kf.pose, o))
                .collect();
            d.sort_by(f64::total_cmp);
            eprintln!(
                "odometry from {}: {} keyframes, {} frames; the start lies {:.3} m from it at the median keyframe, {:.3} m at most",
                p.display(),
                k.len(),
                f.len(),
                d[d.len() / 2],
                d[d.len() - 1]
            );
            let mut b = a.clone();
            b.cfg.graph.odometry = Some(Box::leak(k.into_boxed_slice()));
            odo_args = b;
            (&odo_args, Some(f))
        }
    };
    // Other recordings of the site (--session): appended in the first's world, their trees and
    // returns merged with its own; the tree-anchor pass then reads the merged files.
    let merged_args;
    let (a, merged) = if a.sessions.is_empty() {
        (a, None)
    } else {
        if a.inject != 0.0 {
            return Err("--inject-drift does not go with --session".into());
        }
        std::fs::create_dir_all(&a.out).map_err(io)?;
        let own_trees = a.dump.join("trees.csv");
        let first_trees = a
            .trees
            .clone()
            .or_else(|| own_trees.exists().then_some(own_trees));
        let (m, lines) = session::merge(
            &mut kfs,
            &mut frames,
            &session::First {
                trees: first_trees.as_deref(),
                trunk: a.trunk_points.as_deref(),
                ground: a.ground.as_deref(),
                min_dbh: a.min_dbh,
                merge: a.merge,
            },
            &a.sessions,
            &session::MatchConfig::default(),
            &a.out,
        )?;
        for l in &lines {
            eprintln!("{l}");
        }
        eprintln!(
            "merged: {} sessions, {} keyframes, {} frames; {} trees, {} of the first's seen by another session",
            m.sessions(),
            kfs.len(),
            frames.len(),
            m.tree_count,
            m.shared
        );
        merged_args = Args {
            trees: a.trees.as_ref().and(m.trees.clone()),
            trunk_points: m.trunk.clone(),
            ground: m.ground.clone(),
            ..a.clone()
        };
        (&merged_args, Some(m))
    };
    let chain = merged
        .as_ref()
        .map(|m| session::chain(&kfs, &m.kf_start, &a.cfg.graph));
    // The IMU (--imu-factors, --imu-level) over the keyframes; with --imu-factors every solve
    // over them carries its factors.
    let imu = match &a.imu {
        Some((icfg, file)) => Some(imu_chain(a, icfg, file.as_ref(), &kfs, &frames)?),
        None => None,
    };
    let imu_args;
    let a = if a.imu_factors {
        let mut b = a.clone();
        b.cfg.graph.imu = imu;
        imu_args = b;
        &imu_args
    } else {
        a
    };
    // Measured gravity (--gravity-imu) at every keyframe: every solve over them holds their tilt
    // to it.
    let up_args;
    let a = match &a.up {
        Some(ua) => {
            let path = imu_file_of(a);
            let data = read_imu(&path, a.imu_g).map_err(|e| format!("{}: {e}", path.display()))?;
            let times: Vec<f64> = kfs.iter().map(|k| k.t).collect();
            let (m, world, axes) = up_targets(&data, &times, &frames, ua.window, a.imu_g);
            let t: &'static UpTargets = Box::leak(Box::new(UpTargets {
                m,
                world,
                axes,
                sigma: ua.sigma,
                prior: ua.prior,
                prior_sigma: ua.prior_sigma,
            }));
            let start: Vec<Pose> = kfs.iter().map(|k| k.pose).collect();
            let mut ang: Vec<f64> = (0..t.len())
                .filter_map(|k| t.angle(k, &start[k].r, t.prior))
                .map(f64::to_degrees)
                .collect();
            eprintln!(
                "gravity imu: {} of {} keyframes measured ({} samples, {:.1} s window), sigma {:.3} deg; offset axes {:?}, {:?} (the poses' frame), prior {:+.3}, {:+.3} deg, sigma {:.3} deg; the start path against it {:.3} deg (median), {:.3} at 90 %, {:.3} at most",
                ang.len(),
                t.len(),
                data.samples.len(),
                ua.window,
                ua.sigma.to_degrees(),
                axes[0].map(|v| (v * 1e4).round() / 1e4),
                axes[1].map(|v| (v * 1e4).round() / 1e4),
                ua.prior[0].to_degrees(),
                ua.prior[1].to_degrees(),
                ua.prior_sigma.to_degrees(),
                quantile(&mut ang, 0.5),
                quantile(&mut ang, 0.9),
                quantile(&mut ang, 1.0)
            );
            let mut b = a.clone();
            b.cfg.graph.up = Some(t);
            up_args = b;
            &up_args
        }
        None => a,
    };
    let kfs = Arc::new(kfs);
    if kfs.len() < 2 || frames.is_empty() {
        return Err("too few keyframes or frames".into());
    }
    let t0 = frames[0].0;
    let points: usize = kfs.iter().map(|k| k.points.len()).sum();
    eprintln!(
        "{} keyframes over {:.1} s and {:.1} m, {:.0} points each; {} frames",
        kfs.len(),
        kfs.last().unwrap().t - kfs[0].t,
        kfs.last().unwrap().travel,
        points as f64 / kfs.len() as f64,
        frames.len()
    );

    let mut jobs = match &merged {
        _ if a.no_loops => Vec::new(),
        None => candidates(&kfs, &a.cfg),
        Some(m) => session::candidates(
            &kfs,
            &m.kf_start,
            &a.cfg,
            lio_loop::register::Window {
                xy: a.session_window,
                z: a.cfg.height0.min(1.2),
                yaw: a.session_turn.to_radians(),
            },
        ),
    };
    // The searches by view overlap (--overlap) the revisit search did not make: (share, kind).
    let mut extra: HashMap<(usize, usize), (f64, Kind)> = HashMap::new();
    if let Some(oc) = &a.overlap {
        let began = Instant::now();
        let found = overlap::overlap_candidates(&kfs, &a.cfg, oc);
        let mut have: HashSet<(usize, usize)> = jobs.iter().map(|j| (j.i, j.j)).collect();
        let mut by = [0usize; 3];
        for o in &found {
            if have.insert((o.job.i, o.job.j)) {
                jobs.push(o.job);
                extra.insert((o.job.i, o.job.j), (o.share, o.kind));
                by[o.kind as usize] += 1;
            }
        }
        eprintln!(
            "overlap: {} pairs by view overlap, {} of them not searched by the revisit search ({} revisits, {} on other passes, {} near in travel); {:.1} s",
            found.len(),
            extra.len(),
            by[0],
            by[1],
            by[2],
            began.elapsed().as_secs_f64()
        );
    }
    let searched = Instant::now();
    let matches = run_jobs(Arc::clone(&kfs), &jobs, &a.cfg)?;
    let search_s = searched.elapsed().as_secs_f64();
    // What the trunks say of each overlap match (--overlap-trunks, with --trees).
    let trunk_gaps = match (&a.overlap, &a.trees, &a.trunk_points) {
        (Some(oc), Some(trees), Some(points)) if oc.trunk_tol > 0.0 && !extra.is_empty() => {
            overlap_trunks(a, &kfs, &frames, &matches, &extra, trees, points)?
        }
        _ => HashMap::new(),
    };
    let tol = a.overlap.map_or(0.0, |o| o.trunk_tol);
    let rejected: HashSet<(usize, usize)> = trunk_gaps
        .iter()
        .filter(|(_, g)| !overlap::trunks_agree(**g, tol))
        .map(|(k, _)| *k)
        .collect();
    let inside = |t: f64| {
        a.withhold
            .iter()
            .any(|&(lo, hi)| t - t0 >= lo && t - t0 <= hi)
    };
    let solved = Instant::now();
    let withheld = |m: &lio_loop::register::Match| {
        inside(kfs[m.i].t) || inside(kfs[m.j].t) || rejected.contains(&(m.i, m.j))
    };
    let sol = match &chain {
        None => solve(&kfs, &matches, &withheld, &a.cfg),
        Some(c) => session::solve(&kfs, &matches, &withheld, &a.cfg, c),
    };
    let edges_kept = || match &chain {
        None => kept_edges(&kfs, &matches, &sol.verdicts, &a.cfg),
        Some(c) => session::kept_edges(&kfs, &matches, &sol.verdicts, &a.cfg, c),
    };
    let solve_s = solved.elapsed().as_secs_f64();
    let loop_scale = graph::take_last_scale();
    let by_trunks = |m: &lio_loop::register::Match, v: &Verdict| {
        *v == Verdict::Withheld && rejected.contains(&(m.i, m.j))
    };
    if a.cfg.graph.up.is_some() {
        up_line(if a.no_loops {
            "the odometry alone (--no-loops)"
        } else {
            "the loop solve"
        });
    }

    std::fs::create_dir_all(&a.out).map_err(io)?;
    let mut w =
        std::io::BufWriter::new(std::fs::File::create(a.out.join("loops.tsv")).map_err(io)?);
    writeln!(
        w,
        "i\tj\tt_i\tt_j\ttravel_between\twindow_xy\tcoarse\tshare\tmatched\tinliers\trms\thold\tshift_x\tshift_y\tshift_z\tturn_deg\tverdict{}{}{}",
        if a.cfg.register.slide || a.cfg.max_tilt > 0.0 {
            "\ttilt_deg\tslide"
        } else {
            ""
        },
        if a.turn_axes {
            "\tturn_x\tturn_y\tturn_z"
        } else {
            ""
        },
        if a.overlap.is_some() {
            "\tsource\tview_share\ttrunk_slices\ttrunk_gap"
        } else {
            ""
        }
    )
    .map_err(io)?;
    let mut count = [0usize; 5];
    for (m, v) in matches.iter().zip(&sol.verdicts) {
        if !by_trunks(m, v) {
            count[*v as usize] += 1;
        }
        let p = kfs[m.i].pose.t;
        let s = sub(m.fix.apply(p), p);
        let job = jobs.iter().find(|j| j.i == m.i && j.j == m.j).unwrap();
        writeln!(
            w,
            "{}\t{}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.3}\t{:.3}\t{}\t{}\t{:.4}\t{:.3}\t{:+.3}\t{:+.3}\t{:+.3}\t{:.2}\t{}{}{}{}",
            m.i,
            m.j,
            kfs[m.i].t - t0,
            kfs[m.j].t - t0,
            kfs[m.i].travel - kfs[m.j].travel,
            job.window.xy,
            m.coarse,
            m.share,
            m.matched,
            m.inliers,
            m.rms,
            m.hold,
            s[0],
            s[1],
            s[2],
            m.fix.angle().to_degrees(),
            if by_trunks(m, v) {
                "Trunks".to_string()
            } else {
                format!("{v:?}")
            },
            if a.cfg.register.slide || a.cfg.max_tilt > 0.0 {
                let slide = lio_loop::math::norm([m.slide[3], m.slide[4], m.slide[5]]);
                format!("\t{:.3}\t{slide:.3}", tilt(&m.fix.r).to_degrees())
            } else {
                String::new()
            },
            if a.turn_axes {
                let w = log(&m.fix.r).map(f64::to_degrees);
                format!("\t{:+.4}\t{:+.4}\t{:+.4}", w[0], w[1], w[2])
            } else {
                String::new()
            },
            if a.overlap.is_some() {
                let (src, share) = match extra.get(&(m.i, m.j)) {
                    Some((share, kind)) => (format!("{kind:?}"), format!("{share:.3}")),
                    None => ("loops".to_string(), String::new()),
                };
                let (n, gap) = trunk_gaps
                    .get(&(m.i, m.j))
                    .map_or((String::new(), String::new()), |g| {
                        (g.0.to_string(), format!("{:.3}", g.1))
                    });
                format!("\t{src}\t{share}\t{n}\t{gap}")
            } else {
                String::new()
            }
        )
        .map_err(io)?;
    }
    w.flush().map_err(io)?;
    if a.overlap.is_some() {
        overlap_summary(&matches, &sol.verdicts, &extra, &trunk_gaps, &rejected);
    }

    let moved = kfs
        .iter()
        .zip(&sol.poses)
        .map(|(k, p)| graph::apart(&k.pose, p))
        .fold(0.0f64, f64::max);
    if a.cfg.graph.scale.is_some() {
        scale_line(
            if a.no_loops {
                "the odometry alone (--no-loops)"
            } else {
                "the loop solve"
            },
            &loop_scale,
        );
        if let Some(s) = &loop_scale {
            write_scale(&a.out.join("scale.tsv"), s).map_err(io)?;
        }
    }
    let base = match &merged {
        None => match (&odo_frames, a.cfg.graph.odometry) {
            (Some(f), Some(o)) => carry_frames_from(&kfs, o, f, &sol.poses),
            _ => carry_frames(&kfs, &frames, &sol.poses),
        },
        Some(m) => session_frames(m, &kfs, &frames, &sol.poses, 0).1,
    };
    let poses = match (&a.trees, &a.trunk_points) {
        (Some(trees), Some(points)) => {
            write_tum(&a.out.join("base.tum"), &base).map_err(io)?;
            let edges = edges_kept();
            anchor_pass(a, &kfs, &frames, &sol.poses, &edges, trees, points)?
        }
        _ if a.terrain.is_some() => {
            write_tum(&a.out.join("base.tum"), &base).map_err(io)?;
            let edges = edges_kept();
            let _ = graph::take_last_scale();
            let p = terrain_pass(a, &kfs, &sol.poses, &edges);
            if a.cfg.graph.scale.is_some() {
                let s = graph::take_last_scale();
                scale_line("the terrain pass", &s);
                if let Some(s) = &s {
                    write_scale(&a.out.join("scale.tsv"), s).map_err(io)?;
                }
            }
            p
        }
        _ => sol.poses.clone(),
    };
    if let Some(c) = imu.filter(|_| a.imu_factors) {
        imu_report(c, &kfs, &poses, &a.out)?;
    }
    if let Some(t) = a.cfg.graph.up {
        up_line("the last solve");
        up_report(t, &kfs, &poses, &a.out)?;
    }
    let (frames, out) = match &merged {
        None => {
            let mut new_kfs: Vec<(f64, Pose)> =
                kfs.iter().zip(&poses).map(|(k, p)| (k.t, *p)).collect();
            let mut out = match (&odo_frames, a.cfg.graph.odometry) {
                (Some(f), Some(o)) => carry_frames_from(&kfs, o, f, &poses),
                _ => carry_frames(&kfs, &frames, &poses),
            };
            if let (Some(c), true) = (imu, a.imu_level) {
                // The world turned so that gravity, as the IMU puts it, points straight down.
                let tilt = c.state().tilt;
                let turn = Pose {
                    r: transpose(&lio_loop::math::exp([tilt[0], tilt[1], 0.0])),
                    t: [0.0; 3],
                };
                for (_, p) in new_kfs.iter_mut().chain(out.iter_mut()) {
                    *p = turn.mul(p);
                }
                eprintln!(
                    "imu level: the output turned {:.3} deg so that the IMU's gravity is the vertical",
                    tilt[0].hypot(tilt[1]).to_degrees()
                );
            }
            write_tum(&a.out.join("keyframes.tum"), &new_kfs).map_err(io)?;
            write_tum(&a.out.join("trajectory.tum"), &out).map_err(io)?;
            (frames, out)
        }
        Some(m) => {
            write_sessions(a, m, &kfs, &frames, &poses)?;
            let (first_kfs, out) = session_frames(m, &kfs, &frames, &poses, 0);
            write_tum(&a.out.join("keyframes.tum"), &first_kfs).map_err(io)?;
            write_tum(&a.out.join("trajectory.tum"), &out).map_err(io)?;
            (frames[..m.frame_start[1]].to_vec(), out)
        }
    };

    eprintln!(
        "{} searches in {:.1} s: {} kept, {} poor fits, {} unconfirmed, {} withheld,{} {} dropped after the first solve; solve {:.1} s",
        matches.len(),
        search_s,
        count[Verdict::Kept as usize],
        count[Verdict::PoorFit as usize],
        count[Verdict::Alone as usize],
        count[Verdict::Withheld as usize],
        if a.overlap.is_some() {
            let n = matches
                .iter()
                .zip(&sol.verdicts)
                .filter(|(m, v)| by_trunks(m, v))
                .count();
            format!(" {n} trunks disagree,")
        } else {
            String::new()
        },
        count[Verdict::Outlier as usize],
        solve_s
    );
    let (before, after) = (
        against(&frames[0].1, &frames.last().unwrap().1),
        against(&out[0].1, &out.last().unwrap().1),
    );
    eprintln!(
        "last against first: odometry {:.2} m across, {:+.2} m up, turned {:.1} deg; after {:.2} m, {:+.2} m, {:.1} deg; \
         a keyframe moved at most {:.2} m; {:.1} s in all",
        before.0,
        before.1,
        before.2,
        after.0,
        after.1,
        after.2,
        moved,
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

fn main() {
    let a = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            if !e.is_empty() {
                eprintln!("lio-loop: {e}");
            }
            eprintln!("{USAGE}");
            std::process::exit(2);
        }
    };
    if let Err(e) = run(&a) {
        eprintln!("lio-loop: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A straight trunk's sightings from `passes` passes a minute apart, each `gap` m further
    /// along x than the one before, seen along y; within a pass they scatter by `noise` m.
    fn path(trees: usize, passes: usize, gap: f64, noise: f64) -> (Vec<Keyframe>, Vec<Fit>) {
        const SEEN: usize = 4;
        let kfs: Vec<Keyframe> = (0..passes * SEEN)
            .map(|k| Keyframe {
                id: k as u32,
                t: (k / SEEN) as f64 * 60.0 + (k % SEEN) as f64,
                travel: k as f64,
                pose: Pose::IDENTITY,
                points: Vec::new(),
            })
            .collect();
        let fits = (0..trees)
            .flat_map(|tree| {
                (0..passes * SEEN).map(move |k| {
                    let side = if k % 2 == 0 { noise } else { -noise };
                    Fit {
                        tree,
                        slice: 2,
                        k,
                        q: [(k / SEEN) as f64 * gap + side, 5.0, 1.0],
                        view: [0.0, 1.0],
                        range: 5.0,
                        straight: true,
                        w: [[1.0, 0.0], [0.0, 1.0]],
                        inliers: 100,
                        arc: 2.0,
                        rms: 0.01,
                        photo: false,
                        cal: None,
                    }
                })
            })
            .collect();
        (kfs, fits)
    }

    /// What the drift check itself finds on such a path, and the pass's last word on it.
    fn check(trees: usize, passes: usize, gap: f64, cfg: &AnchorConfig) -> (anchor::Drift, String) {
        let (kfs, fits) = path(trees, passes, gap, 0.01);
        let poses: Vec<Pose> = kfs.iter().map(|k| k.pose).collect();
        let d = anchor::drift(&fits, &kfs, &poses, &|_| true, cfg);
        (d, left_line(&d, cfg))
    }

    #[test]
    fn too_little_drift_says_the_ratio_and_the_threshold() {
        let cfg = AnchorConfig::default();
        // Twelve trunks, two passes 0.017 m apart, a scatter of 0.010 m.
        let (d, line) = check(12, 2, 0.017, &cfg);
        assert!(!d.run && d.pairs == 12, "{d:?}");
        assert_eq!(why_left(&d, &cfg), Left::LittleDrift);
        assert!(
            line.starts_with("tree-anchor pass: it did not move the path"),
            "{line}"
        );
        assert!(line.contains("too little drift to act on"), "{line}");
        assert!(
            line.contains("0.017 m apart, 1.70 times the 0.010 m"),
            "{line}"
        );
        assert!(line.contains("only above 3 times"), "{line}");
        assert!(
            line.contains("does not prove the path free of drift"),
            "{line}"
        );
        assert!(
            !line.contains("WARNING") && !line.contains("landmarks"),
            "{line}"
        );
    }

    #[test]
    fn too_few_pairs_warn_with_the_count_and_the_need() {
        let cfg = AnchorConfig::default();
        // Six trunks, two passes half a metre apart: well over the threshold, but not judged.
        let (d, line) = check(6, 2, 0.5, &cfg);
        assert!(!d.run && d.pairs == 6 && d.gap > 3.0 * d.noise, "{d:?}");
        assert_eq!(why_left(&d, &cfg), Left::TooFewPairs);
        assert!(
            line.starts_with("WARNING, tree-anchor pass: it did not move the path"),
            "{line}"
        );
        assert!(line.contains("could not judge it. Only 6 pairs"), "{line}");
        assert!(line.contains("were found, and 10 are needed"), "{line}");
        assert!(line.contains("may have drifted"), "{line}");
        assert!(!line.contains("too little drift"), "{line}");
        // One pass alone: no pair at all.
        let (d, line) = check(6, 1, 0.0, &cfg);
        assert_eq!(d.pairs, 0);
        assert!(
            line.contains("No pair of passes over the same trunk was found"),
            "{line}"
        );
    }

    #[test]
    fn never_says_it_was_asked() {
        let cfg = AnchorConfig {
            gate: anchor::Gate::Never,
            ..AnchorConfig::default()
        };
        for trees in [6, 12] {
            let (d, line) = check(trees, 2, 0.5, &cfg);
            assert!(!d.run);
            assert_eq!(why_left(&d, &cfg), Left::Asked);
            assert!(line.contains("as asked (--anchor never)"), "{line}");
            assert!(!line.contains("WARNING"), "{line}");
        }
    }

    #[test]
    fn no_scatter_is_a_warning_too() {
        let cfg = AnchorConfig::default();
        let d = anchor::Drift {
            gap: 0.4,
            pairs: 12,
            far: None,
            noise: f64::INFINITY,
            run: false,
        };
        let line = left_line(&d, &cfg);
        assert!(line.starts_with("WARNING"), "{line}");
        assert!(line.contains("no scatter"), "{line}");
    }

    /// A trial on such a path: two passes over `trees` trunks, every fourth held out, `per` of
    /// those to a patch of 10 m. The second pass puts held-out trunk `j` `gap(j)` m off, and the
    /// move takes 0.05 m off that. It also shakes every keyframe by `shake` m, one way and the
    /// other in turn, which makes each pass that much rougher. The trunks in the solve lie right
    /// as they are, and the move spoils them.
    fn tried(
        trees: usize,
        per: usize,
        gap: impl Fn(usize) -> f64,
        shake: f64,
    ) -> (anchor::Trial, String) {
        tried_some(trees, per, gap, shake, |_| Seen::Twice)
    }

    /// How a trunk held out is seen in [`tried_some`].
    #[derive(PartialEq)]
    enum Seen {
        Twice,
        /// On both passes, twice each: a pair of passes, but no pass of three sightings.
        Thin,
        /// Its sightings scatter the other way round: the shake that makes the others rougher
        /// makes its passes smoother.
        Turned,
        /// On the first pass only.
        Once,
    }

    /// The same, where held-out trunk `j` is seen as `seen(j)` says.
    fn tried_some(
        trees: usize,
        per: usize,
        gap: impl Fn(usize) -> f64,
        shake: f64,
        seen: impl Fn(usize) -> Seen,
    ) -> (anchor::Trial, String) {
        tried_by(10, trees, per, gap, shake, seen)
    }

    /// The same, judged by `least` patches or more.
    fn tried_by(
        least: usize,
        trees: usize,
        per: usize,
        gap: impl Fn(usize) -> f64,
        shake: f64,
        seen: impl Fn(usize) -> Seen,
    ) -> (anchor::Trial, String) {
        let cfg = AnchorConfig {
            gate: anchor::Gate::Trial,
            trial_patches: least,
            ..AnchorConfig::default()
        };
        let used = |t: usize| t % 4 != 3;
        let table: Vec<anchor::Tree> = (0..trees)
            .map(|t| anchor::Tree {
                id: t as u32,
                x: 10.0 * (t / 4 / per) as f64 + 5.0,
                y: 5.0,
                z: 0.0,
                dbh: 0.3,
            })
            .collect();
        let (kfs, mut fits) = path(trees, 2, 0.0, 0.01);
        fits.retain(|f| used(f.tree) || f.k < 4 || seen(f.tree / 4) != Seen::Once);
        fits.retain(|f| used(f.tree) || f.k % 4 < 2 || seen(f.tree / 4) != Seen::Thin);
        for f in fits.iter_mut().filter(|f| !used(f.tree)) {
            if seen(f.tree / 4) == Seen::Turned {
                f.q[0] = -f.q[0];
            }
            if f.k >= 4 {
                f.q[0] += gap(f.tree / 4);
            }
        }
        let start: Vec<Pose> = kfs.iter().map(|k| k.pose).collect();
        let mut moved = start.clone();
        for (k, p) in moved.iter_mut().enumerate() {
            p.t[0] += if k % 2 == 0 { shake } else { -shake };
            if k >= 4 {
                p.t[0] -= 0.05;
            }
        }
        let t = anchor::trial(&fits, &table, &kfs, &start, &moved, &used, &cfg);
        (t, trial_line(&t, &cfg))
    }

    fn near(a: Option<(f64, f64)>, lo: f64, hi: f64) -> bool {
        a.is_some_and(|a| (a.0 - lo).abs() < 1e-9 && (a.1 - hi).abs() < 1e-9)
    }

    #[test]
    fn a_trial_keeps_what_the_trees_held_out_gain_by() {
        let (t, line) = tried(48, 1, |_| 0.10, 0.0);
        assert!(t.keep && t.verdict == anchor::Verdict::Kept, "{t:?}");
        assert!(
            t.trees == 12 && t.patches == 12 && t.pairs == 12 && t.passes == 24,
            "{t:?}"
        );
        assert!(near(t.interval, -0.05, -0.05), "{t:?}");
        assert!(near(t.rougher_interval, 0.0, 0.0), "{t:?}");
        assert!(
            line.starts_with("tree-anchor pass: it moved the path, because the trees kept out of the solve agree better on the moved path by more than chance, and one pass over such a trunk is not rougher by more than chance and by 1.0 mm or more."),
            "{line}"
        );
        assert!(
            line.contains("0.1000 m apart before and 0.0500 m after: a change of -50.0 mm (95 % interval -50.0 to -50.0 mm). One pass scatters 0.0100 m before and 0.0100 m after: pass by pass a change of +0.00 mm (95 % interval +0.00 to +0.00 mm). Judged by 12 trees seen twice in 12 patches of 10 m (12 pairs of passes) and 24 passes"),
            "{line}"
        );
    }

    #[test]
    fn a_trial_puts_back_what_may_be_chance() {
        // Seven of twelve gain, five lose: the median gains, but other trees might not have.
        let (t, line) = tried(48, 1, |j| if j < 7 { 0.10 } else { 0.02 }, 0.0);
        assert!(!t.keep && t.after < t.before, "{t:?}");
        assert_eq!(t.verdict, anchor::Verdict::NotBetter);
        assert!(near(t.interval, -0.05, 0.01), "{t:?}");
        assert!(
            line.starts_with("tree-anchor pass: it tried a move and put the path back, because the trees kept out of the solve do not agree better"),
            "{line}"
        );
        assert!(
            line.contains("a change of -50.0 mm (95 % interval -50.0 to +10.0 mm), and the whole interval must be under 0. One pass scatters"),
            "{line}"
        );
        assert!(!line.contains("WARNING"), "{line}");
        // Rougher as well: it is still the passes not coming together that is said.
        let (t, line) = tried(48, 1, |j| if j < 7 { 0.10 } else { 0.02 }, 0.004);
        assert_eq!(t.verdict, anchor::Verdict::NotBetter);
        assert!(t.rougher_interval.is_some_and(|i| i.0 > 0.0), "{t:?}");
        assert!(line.contains("do not agree better"), "{line}");
        // A move that changes nothing is no better either.
        let (kfs, fits) = path(48, 2, 0.10, 0.01);
        let start: Vec<Pose> = kfs.iter().map(|k| k.pose).collect();
        let table: Vec<anchor::Tree> = (0..48)
            .map(|t| anchor::Tree {
                id: t as u32,
                x: 10.0 * (t / 4) as f64 + 5.0,
                y: 5.0,
                z: 0.0,
                dbh: 0.3,
            })
            .collect();
        let cfg = AnchorConfig::default();
        let t = anchor::trial(&fits, &table, &kfs, &start, &start, &|t| t % 4 != 3, &cfg);
        assert!(!t.keep && t.interval == Some((0.0, 0.0)), "{t:?}");
        assert_eq!(t.verdict, anchor::Verdict::NotBetter);
    }

    #[test]
    fn a_trial_puts_back_a_move_that_makes_one_pass_rougher() {
        // Every tree gains 50 mm between its passes, and every pass is 4 mm rougher.
        let (t, line) = tried(48, 1, |_| 0.10, 0.004);
        assert!(!t.keep && t.verdict == anchor::Verdict::Rougher, "{t:?}");
        assert!(near(t.interval, -0.05, -0.05), "{t:?}");
        assert!(near(t.rougher_interval, 0.004, 0.004), "{t:?}");
        assert!((t.rougher - 0.004).abs() < 1e-9, "{t:?}");
        assert!(
            line.starts_with("tree-anchor pass: it tried a move and put the path back, because one pass over a trunk kept out of the solve is rougher on the moved path by more than chance and by 1.0 mm or more, though two passes agree better. One pass scatters 0.0100 m before and 0.0140 m after: pass by pass a change of +4.00 mm (95 % interval +4.00 to +4.00 mm), and to move it the interval must reach 0 or the change be under 1.0 mm. Two passes put such a trunk 0.1000 m apart before and 0.0500 m after"),
            "{line}"
        );
        assert!(
            line.ends_with("(--anchor always moves it anyway)"),
            "{line}"
        );
        assert!(!line.contains("WARNING"), "{line}");
        // Rougher in seven patches of twelve and smoother in five: that may be chance, and the
        // move is kept.
        let some = |j| if j < 7 { Seen::Twice } else { Seen::Turned };
        let (t, line) = tried_some(48, 1, |_| 0.10, 0.004, some);
        assert!(t.keep && t.verdict == anchor::Verdict::Kept, "{t:?}");
        assert!((t.rougher - 0.004).abs() < 1e-9, "{t:?}");
        assert!(near(t.rougher_interval, -0.004, 0.004), "{t:?}");
        assert!(
            line.contains("pass by pass a change of +4.00 mm (95 % interval -4.00 to +4.00 mm)"),
            "{line}"
        );
    }

    /// Rougher for sure, but by less than the least size, does not undo a move: every pass is
    /// 0.9 mm rougher and the move is kept; at 1.1 mm it is put back.
    #[test]
    fn a_trial_keeps_a_move_that_makes_one_pass_rougher_by_under_a_millimetre() {
        let (t, line) = tried(48, 1, |_| 0.10, 0.0009);
        assert!(near(t.rougher_interval, 0.0009, 0.0009), "{t:?}");
        assert!(t.keep && t.verdict == anchor::Verdict::Kept, "{t:?}");
        assert!(
            line.contains("is not rougher by more than chance and by 1.0 mm or more")
                && line.contains("a change of +0.90 mm (95 % interval +0.90 to +0.90 mm)"),
            "{line}"
        );
        let (t, _) = tried(48, 1, |_| 0.10, 0.0011);
        assert!(!t.keep && t.verdict == anchor::Verdict::Rougher, "{t:?}");
    }

    /// A pass can be rougher over a trunk that no second pass saw, and it counts: twelve trunks
    /// seen twice get smoother, and sixty seen once get rougher.
    #[test]
    fn a_trial_counts_the_passes_over_trees_seen_once() {
        let some = |j| if j < 12 { Seen::Turned } else { Seen::Once };
        let (t, line) = tried_some(288, 1, |_| 0.10, 0.004, some);
        assert!(
            t.trees == 12 && t.patches == 12 && t.pairs == 12 && t.passes == 84,
            "{t:?}"
        );
        assert!(near(t.interval, -0.05, -0.05), "{t:?}");
        assert!(near(t.rougher_interval, 0.004, 0.004), "{t:?}");
        assert_eq!(t.verdict, anchor::Verdict::Rougher);
        assert!(
            line.contains("Judged by 12 trees seen twice in 12 patches of 10 m (12 pairs of passes) and 84 passes"),
            "{line}"
        );
        // Seen twice, the same trunks would have met: without them there are too few patches.
        let (t, _) = tried_some(288, 1, |_| 0.10, 0.004, |_| Seen::Once);
        assert!(t.patches == 0 && t.passes == 72, "{t:?}");
        assert_eq!(t.verdict, anchor::Verdict::Unjudged);
    }

    /// With a least count of patches set low, a draw can hold no pair of passes at all. Such a
    /// draw speaks against the move: one patch of four has a pair, a third of the draws miss it,
    /// and the move is put back though that one trunk gains.
    #[test]
    fn a_draw_without_a_pair_speaks_against_the_move() {
        let one = |j| if j == 0 { Seen::Twice } else { Seen::Once };
        let (t, _) = tried_by(1, 16, 1, |_| 0.10, 0.0, one);
        assert!(t.trees == 1 && t.patches == 1 && t.passes == 5, "{t:?}");
        assert!(
            t.interval
                .is_some_and(|i| (i.0 + 0.05).abs() < 1e-9 && i.1 == f64::INFINITY),
            "{t:?}"
        );
        assert_eq!(t.verdict, anchor::Verdict::NotBetter);
        // All four seen twice: every draw has a pair, and the move is kept.
        let (t, _) = tried_by(1, 16, 1, |_| 0.10, 0.0, |_| Seen::Twice);
        assert!(near(t.interval, -0.05, -0.05), "{t:?}");
        assert_eq!(t.verdict, anchor::Verdict::Kept);
    }

    /// A draw can also hold pairs and no pass of three sightings. Such a draw shows no change of
    /// the scatter: the one trunk with such passes gets rougher, a third of the draws miss it,
    /// and so the passes are not rougher by more than chance.
    #[test]
    fn a_draw_without_a_pass_shows_no_change() {
        let one = |j| if j == 0 { Seen::Twice } else { Seen::Thin };
        let (t, _) = tried_by(1, 16, 1, |_| 0.10, 0.004, one);
        assert!(t.trees == 4 && t.patches == 4 && t.passes == 2, "{t:?}");
        assert!(near(t.interval, -0.05, -0.05), "{t:?}");
        assert!(near(t.rougher_interval, 0.0, 0.004), "{t:?}");
        assert_eq!(t.verdict, anchor::Verdict::Kept);
    }

    #[test]
    fn a_trial_with_too_few_patches_warns_with_the_count_and_the_need() {
        // Every tree gains, but nine patches are too few to say so.
        let (t, line) = tried(36, 1, |_| 0.10, 0.0);
        assert!(!t.keep && t.interval.is_none() && t.patches == 9, "{t:?}");
        assert_eq!(t.verdict, anchor::Verdict::Unjudged);
        assert!(
            line.starts_with("WARNING, tree-anchor pass: it did not move the path"),
            "{line}"
        );
        assert!(
            line.contains(
                "Only 9 patches of 10 m hold a tree kept out of the solve that was seen on two passes, and 10 are needed"
            ),
            "{line}"
        );
        assert!(line.contains("may have drifted"), "{line}");
        // Twelve trees are enough of them, but they stand in three patches.
        let (t, line) = tried(48, 4, |_| 0.10, 0.0);
        assert!(!t.keep && t.interval.is_none(), "{t:?}");
        assert!(t.trees == 12 && t.patches == 3, "{t:?}");
        assert!(
            line.contains("Only 3 patches of 10 m hold a tree"),
            "{line}"
        );
        let (_, line) = tried(4, 1, |_| 0.10, 0.0);
        assert!(line.contains("Only 1 patch of 10 m holds a tree"), "{line}");
        let (_, line) = tried(3, 1, |_| 0.10, 0.0);
        assert!(line.contains("No patch of 10 m holds a tree"), "{line}");
    }

    /// Trees that stand together are drawn together: three patches of ten lose, which twelve
    /// trees of forty drawn one by one would not show, and ten patches do.
    #[test]
    fn a_trial_draws_patches_and_not_trees() {
        let (t, _) = tried(160, 4, |j| if j / 4 < 7 { 0.10 } else { 0.02 }, 0.0);
        assert!(t.trees == 40 && t.patches == 10, "{t:?}");
        assert!(near(t.interval, -0.05, 0.01), "{t:?}");
        assert_eq!(t.verdict, anchor::Verdict::NotBetter);
        // The same trees, each in a patch of its own: kept.
        let (t, _) = tried(160, 1, |j| if j / 4 < 7 { 0.10 } else { 0.02 }, 0.0);
        assert!(t.patches == 40 && near(t.interval, -0.05, -0.05), "{t:?}");
        assert_eq!(t.verdict, anchor::Verdict::Kept);
    }

    /// The interval is that of a second writing of the rule, in Python, from the same seed.
    #[test]
    fn a_trial_draws_the_same_patches_every_time() {
        let gap = |j: usize| 0.02 + 0.0001 * ((j * j * 391 + j * 57) % 997) as f64;
        let (t, line) = tried(160, 1, gap, 0.0);
        assert_eq!(t.trees, 40);
        assert!(near(t.interval, -0.0471, -0.0251), "{t:?}");
        assert_eq!((t, line), tried(160, 1, gap, 0.0));
    }
}

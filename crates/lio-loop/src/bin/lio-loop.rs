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
use lio_loop::keyframe::{Keyframe, read_keyframes, read_tum, write_tum};
use lio_loop::math::{Pose, mul, sub, transpose};
use lio_loop::overlap::{self, Kind, OverlapConfig};
use lio_loop::terrain::{self, TerrainConfig};
use lio_loop::{LoopConfig, Verdict, candidates, graph, kept_edges, run_jobs, solve};

const USAGE: &str = "lio-loop DUMP OUT [--start PATH.tum] [--withhold T0:T1]... [--no-loops] [--threads N]
      [--min-inliers 800] [--min-agree 0.8] [--min-hold 0.03] [--max-rms 0.05] [--passes 2] [--min-travel 15]
      [--reach 3] [--drift-max 8] [--target-stride 3] [--min-share 0.25] [--few-inliers 300] [--loop-sigma 0.03]
      [--trees QSM-STATS.csv --trunk-points FILE [--ground FILE] [--photos BEARINGS.tsv [--photo-sigma 0.4]] [--hold-out 4] [--min-dbh 0.07] [--merge 0.7]
       [--min-arc 90] [--trunk-inliers 40] [--sigma-ray 0.12] [--hold 0.3] [--pull 0.5]
       [--straight 0.03] [--straight-slices 3] [--anchor check|always|never] [--drift-factor 3]
       [--inject-drift DEG-PER-M]]
      [--terrain [--terrain-cell 6] [--terrain-range 20] [--terrain-rounds 2]] [--gravity DEG]
      [--overlap [--overlap-cell 2] [--overlap-share 0.3] [--overlap-reach 20] [--overlap-near 0] [--overlap-ratio 3]
       [--overlap-passes 4] [--overlap-max 4000] [--overlap-agree 9] [--overlap-trunks 0]]
DUMP holds keyframes.bin and frames.tum (lio-sch16t --keyframes). --withhold leaves out every
redetection with either keyframe between T0 and T1 (s from the first frame), to score a place
without its own loops. --no-loops solves with the odometry alone. --start replaces the dump's
path (frames.tum and every keyframe's pose) with another path of the same frames, such as an
earlier pass's trajectory.tum: the keyframes' points stay as gathered, the solve starts there.
--trees and --trunk-points (lio-sch16t --trunk-points, placed by this run's trajectory.tum
without them) add the tree-anchor pass: the path is solved again with each trunk a landmark.
--photos (rescan bearings, on the camera job placed on DUMP's path) adds each photo's bearing to
a trunk's axis to that trunk's landmark at breast height, holding it across the camera's line of
sight to --photo-sigma degrees; photos of held-out trees stay out, and the checks stay LiDAR's.
Every --hold-out-th tree is fitted and scored but kept out of the solve (0: none). OUT then
also holds base.tum (the path before the pass), fits.tsv, pairs.tsv and sections.tsv.
The solve runs only where the path shows drift: where two passes put a trunk further apart,
across the line of sight, than --drift-factor times the scatter within a pass (--anchor check).
--anchor always solves whatever the trunks say, never only reports.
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
with the correction.";

struct Args {
    dump: PathBuf,
    start: Option<PathBuf>,
    out: PathBuf,
    withhold: Vec<(f64, f64)>,
    no_loops: bool,
    cfg: LoopConfig,
    trees: Option<PathBuf>,
    trunk_points: Option<PathBuf>,
    ground: Option<PathBuf>,
    photos: Option<PathBuf>,
    photo_sigma: f64,
    hold_out: usize,
    min_dbh: f64,
    merge: f64,
    anchor: AnchorConfig,
    inject: f64,
    terrain: Option<TerrainConfig>,
    terrain_rounds: usize,
    overlap: Option<OverlapConfig>,
}

fn parse_args() -> Result<Args, String> {
    let mut cfg = LoopConfig::default();
    let mut withhold = Vec::new();
    let mut no_loops = false;
    let mut start = None;
    let (mut trees, mut trunk_points, mut ground) = (None, None, None);
    let (mut photos, mut photo_sigma) = (None, 0.4);
    let (mut hold_out, mut min_dbh, mut merge) = (4usize, 0.07, 0.7);
    let mut anchor = AnchorConfig::default();
    let mut inject = 0.0;
    let (mut terrain_on, mut tcfg, mut terrain_rounds, mut gravity) =
        (false, TerrainConfig::default(), 2usize, None);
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
            "--threads" => cfg.threads = number(value()?)? as usize,
            "--min-inliers" => cfg.min_inliers = number(value()?)? as usize,
            "--min-agree" => cfg.min_agree = number(value()?)?,
            "--min-hold" => cfg.min_hold = number(value()?)?,
            "--max-rms" => cfg.max_rms = number(value()?)?,
            "--passes" => cfg.passes = number(value()?)? as usize,
            "--min-travel" => cfg.min_travel = number(value()?)?,
            "--reach" => cfg.reach = number(value()?)?,
            "--drift-max" => cfg.drift_max = number(value()?)?,
            "--target-stride" => cfg.target_stride = number(value()?)? as usize,
            "--min-share" => cfg.min_share = number(value()?)?,
            "--few-inliers" => cfg.few_inliers = number(value()?)? as usize,
            "--loop-sigma" => cfg.loop_sigma = number(value()?)?,
            "--trees" => trees = Some(PathBuf::from(value()?)),
            "--trunk-points" => trunk_points = Some(PathBuf::from(value()?)),
            "--ground" => ground = Some(PathBuf::from(value()?)),
            "--photos" => photos = Some(PathBuf::from(value()?)),
            "--photo-sigma" => photo_sigma = number(value()?)?,
            "--hold-out" => hold_out = number(value()?)? as usize,
            "--min-dbh" => min_dbh = number(value()?)?,
            "--merge" => merge = number(value()?)?,
            "--min-arc" => anchor.min_arc = number(value()?)?.to_radians(),
            "--trunk-inliers" => anchor.min_inliers = number(value()?)? as usize,
            "--sigma-ray" => anchor.sigma_ray = number(value()?)?,
            "--hold" => anchor.hold = number(value()?)?,
            "--pull" => anchor.pull = number(value()?)?,
            "--straight" => anchor.straight = number(value()?)?,
            "--straight-slices" => anchor.straight_slices = number(value()?)? as usize,
            "--anchor" => {
                anchor.gate = match value()?.as_str() {
                    "check" => anchor::Gate::Check,
                    "always" => anchor::Gate::Always,
                    "never" => anchor::Gate::Never,
                    v => return Err(format!("--anchor takes check, always or never, not {v}")),
                }
            }
            "--drift-factor" => anchor.gate_factor = number(value()?)?,
            "--inject-drift" => inject = number(value()?)?,
            "--terrain" => terrain_on = true,
            "--terrain-cell" => tcfg.cell = number(value()?)?,
            "--terrain-range" => tcfg.range = number(value()?)?,
            "--terrain-rounds" => terrain_rounds = (number(value()?)? as usize).max(1),
            "--gravity" => gravity = Some(number(value()?)?),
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
    ocfg.range = cfg.register.max_range;
    if overlap_on {
        cfg.agree_pair = ocfg.agree_pair;
    }
    cfg.graph.gravity = gravity
        .unwrap_or(if terrain_on { 0.05 } else { 0.0 })
        .to_radians();
    Ok(Args {
        start,
        trees,
        trunk_points,
        ground,
        photos,
        photo_sigma,
        hold_out,
        min_dbh,
        merge,
        anchor,
        inject,
        terrain: terrain_on.then_some(tcfg),
        terrain_rounds,
        overlap: overlap_on.then_some(ocfg),
        dump: dump.into(),
        out: out.into(),
        withhold,
        no_loops,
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
            graph::carry(f, &kfs[k].pose, &poses[k], &kfs[n].pose, &poses[n], u),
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

/// What the trunks say of a path's drift, and what the pass does about it.
fn drift_line(label: &str, d: &anchor::Drift, cfg: &AnchorConfig) {
    let far = d.far.map_or(String::new(), |(m, n)| {
        format!(
            "; {m:.3} m over the {n} pairs more than {:.0} s apart",
            cfg.gate_far
        )
    });
    let verdict = match (cfg.gate, d.run) {
        (anchor::Gate::Always, _) => "solved whatever that says (--anchor always)".to_string(),
        (anchor::Gate::Never, _) => "not solved (--anchor never)".to_string(),
        (_, true) => format!("over {} times the scatter: solved", cfg.gate_factor),
        (_, false) if d.pairs < cfg.gate_pairs => {
            format!(
                "fewer than {} pairs to judge by: left as it is",
                cfg.gate_pairs
            )
        }
        (_, false) => format!(
            "within {} times the scatter: left as it is",
            cfg.gate_factor
        ),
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
        anchor::Gate::Never => false,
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
    let photos = match &a.photos {
        Some(p) => {
            let b = anchor::read_bearings(p).map_err(io)?;
            let path: Vec<Pose> = kfs.iter().map(|k| k.pose).collect();
            let f = anchor::bearing_fits(&b, kfs, &path, start, &trees, a.photo_sigma.to_radians());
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
            f
        }
        None => Vec::new(),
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
    let mut sol = anchor::solve(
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
        &cfg,
        &a.cfg.graph,
    );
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
                let (poses, _, rounds) = anchor::settle_from(
                    &odo,
                    start,
                    &sol.poses,
                    edges,
                    &[sol.before.as_slice(), photos.as_slice()].concat(),
                    &used,
                    &heights,
                    &weighed,
                    &a.cfg.graph,
                );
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
        terrain_line("after", &terrain_at(a, kfs, &sol.poses, Some(sigma)).check);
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
    drift_line("the path", &sol.drift, &cfg);
    eprintln!("the trees in the solve:");
    report("before", &pick(&sol.before, false), kfs, start, &cfg);
    report("after ", &pick(&sol.after, false), kfs, &sol.poses, &cfg);
    if (0..trees.len()).any(held) {
        eprintln!("the trees held out of it:");
        report("before", &pick(&sol.before, true), kfs, start, &cfg);
        report("after ", &pick(&sol.after, true), kfs, &sol.poses, &cfg);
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

fn run(a: &Args) -> Result<(), String> {
    let io = |e: std::io::Error| e.to_string();
    let started = Instant::now();
    let mut kfs = read_keyframes(&a.dump.join("keyframes.bin")).map_err(io)?;
    let mut frames = read_tum(&a.dump.join("frames.tum")).map_err(io)?;
    if let Some(p) = &a.start {
        frames = restart(&mut kfs, &frames, read_tum(p).map_err(io)?)?;
    }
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

    let mut jobs = if a.no_loops {
        Vec::new()
    } else {
        candidates(&kfs, &a.cfg)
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
    let sol = solve(
        &kfs,
        &matches,
        &|m| inside(kfs[m.i].t) || inside(kfs[m.j].t) || rejected.contains(&(m.i, m.j)),
        &a.cfg,
    );
    let solve_s = solved.elapsed().as_secs_f64();
    let by_trunks = |m: &lio_loop::register::Match, v: &Verdict| {
        *v == Verdict::Withheld && rejected.contains(&(m.i, m.j))
    };

    std::fs::create_dir_all(&a.out).map_err(io)?;
    let mut w =
        std::io::BufWriter::new(std::fs::File::create(a.out.join("loops.tsv")).map_err(io)?);
    writeln!(
        w,
        "i\tj\tt_i\tt_j\ttravel_between\twindow_xy\tcoarse\tshare\tmatched\tinliers\trms\thold\tshift_x\tshift_y\tshift_z\tturn_deg\tverdict{}",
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
            "{}\t{}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.3}\t{:.3}\t{}\t{}\t{:.4}\t{:.3}\t{:+.3}\t{:+.3}\t{:+.3}\t{:.2}\t{}{}",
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
    let base = carry_frames(&kfs, &frames, &sol.poses);
    let poses = match (&a.trees, &a.trunk_points) {
        (Some(trees), Some(points)) => {
            write_tum(&a.out.join("base.tum"), &base).map_err(io)?;
            let edges = kept_edges(&kfs, &matches, &sol.verdicts, &a.cfg);
            anchor_pass(a, &kfs, &frames, &sol.poses, &edges, trees, points)?
        }
        _ if a.terrain.is_some() => {
            write_tum(&a.out.join("base.tum"), &base).map_err(io)?;
            let edges = kept_edges(&kfs, &matches, &sol.verdicts, &a.cfg);
            terrain_pass(a, &kfs, &sol.poses, &edges)
        }
        _ => sol.poses.clone(),
    };
    let new_kfs: Vec<(f64, Pose)> = kfs.iter().zip(&poses).map(|(k, p)| (k.t, *p)).collect();
    write_tum(&a.out.join("keyframes.tum"), &new_kfs).map_err(io)?;
    let out = carry_frames(&kfs, &frames, &poses);
    write_tum(&a.out.join("trajectory.tum"), &out).map_err(io)?;

    eprintln!(
        "{} searches in {:.1} s: {} kept, {} poor fits, {} unconfirmed, {} withheld, {} trunks disagree, {} dropped after the first solve; solve {:.1} s",
        matches.len(),
        search_s,
        count[Verdict::Kept as usize],
        count[Verdict::PoorFit as usize],
        count[Verdict::Alone as usize],
        count[Verdict::Withheld as usize],
        matches
            .iter()
            .zip(&sol.verdicts)
            .filter(|(m, v)| by_trunks(m, v))
            .count(),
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

//! FAST-LIO's mapping loop (`src/laserMapping.cpp`) without ROS: buffering
//! and frame/IMU synchronisation (`sync_packages`), the correspondence model
//! (`h_share_model`), the local map window (`lasermap_fov_segment`) and map
//! growth (`map_incremental`).

use std::collections::VecDeque;

use rayon::prelude::*;

use crate::esekf::{DynShare, Esekf};
use crate::flat::{self, MatchRecord, Outcome, PlaneOptions, PlaneStats, Spread, Verdict};
use crate::ikd_tree::{BoxPoint, IkdTree};
use crate::imu_init::ImuMeasurement;
use crate::imu_process::{
    ImuProcess, Integration, MeasureGroup, Timeline, backward_timeline, compensate, compensate_each,
};
use crate::level::{LevelHold, LevelReport, Reference};
use crate::mat::{Mat3, Vec3};
use crate::nearer::{self, NearerView, Usual};
use crate::plane::{NUM_MATCH_POINTS, esti_plane};
use crate::point::Point;
use crate::prior::{self, PosePrior, PriorConfig, PriorUse, RerunInput};
use crate::residual::ResidualWeight;
use crate::scope::WeightScope;
use crate::so3::Quat;
use crate::state::{DOF, State};
use crate::voxel;

const INIT_TIME: f64 = 0.1;
const LASER_POINT_COV: f64 = 0.001;
/// cos 85°: [`LioConfig::incidence_weight`] holds cos θ at or above this.
const INCIDENCE_FLOOR_COS: f64 = 0.087_155_742_747_658_17;
const MOV_THRESHOLD: f32 = 1.5;

/// FAST-LIO's parameters, named as in its YAML and launch files.
#[derive(Clone, Debug)]
pub struct LioConfig {
    pub max_iteration: usize,
    pub filter_size_surf: f64,
    pub filter_size_map: f64,
    pub cube_side_length: f64,
    pub det_range: f32,
    pub gyr_cov: f64,
    pub acc_cov: f64,
    pub b_gyr_cov: f64,
    pub b_acc_cov: f64,
    pub blind: f64,
    pub point_filter_num: usize,
    pub extrinsic_est_en: bool,
    /// LiDAR position in the IMU frame.
    pub extrinsic_t: [f64; 3],
    /// LiDAR-to-IMU rotation, row-major.
    pub extrinsic_r: [f64; 9],
    /// Subtracted from every IMU timestamp (`time_offset_lidar_to_imu`).
    pub time_offset_lidar_to_imu: f64,
    /// Not FAST-LIO: after the iterated update, de-skew the frame again this many times, each
    /// time with the IMU integrated backward from the corrected end state (its velocity,
    /// attitude, biases and gravity), and redo the update from the propagated state with the
    /// re-de-skewed, re-downsampled points. 0 (the default) is FAST-LIO.
    pub redeskew: usize,
    /// Not FAST-LIO above 1: IMU integration steps per IMU interval, the readings interpolated
    /// linearly in time (see [`crate::imu_process::Integration`]). 0 (the default) and 1 are
    /// FAST-LIO's one step.
    pub imu_substeps: usize,
    /// Not FAST-LIO: midpoint integration steps instead of forward Euler (default false).
    pub imu_midpoint: bool,
    /// Not FAST-LIO: each point-to-plane row weighted by cos^k θ (θ the incidence of the point's
    /// ray on its matched map plane, cos held at or above cos 85°, so no point is dropped for it);
    /// this is k. 0 (the default) is FAST-LIO, every row alike.
    pub incidence_weight: f64,
    /// Not FAST-LIO: which matches [`Self::incidence_weight`] acts on, and two controls for tests
    /// of it (see [`crate::scope`]). The default, every match and no control, is the weight as it
    /// was before the scope existed.
    pub incidence_scope: WeightScope,
    /// Not FAST-LIO: every point-to-plane row weighted by this, whatever its incidence (as if the
    /// laser's noise variance were divided by it). 1 (the default) is FAST-LIO.
    pub match_weight: f64,
    /// Not FAST-LIO: every point-to-plane row weighted by how far its point lies from its plane,
    /// falling towards nothing, each frame's total kept (see [`crate::residual`]). `None` (the
    /// default) is FAST-LIO.
    pub residual_weight: Option<ResidualWeight>,
    /// Not FAST-LIO: every point is moved by the pose of its own time, also in a frame whose
    /// predecessor ended early ([`ImuProcess::set_first_pose_time`]). False (the default) is
    /// FAST-LIO.
    pub first_pose_time: bool,
    /// Not FAST-LIO: a flatness gate, a spread weight and a random drop for the five neighbours
    /// of each match (see [`crate::flat`]). The default, everything off, is FAST-LIO.
    pub plane: PlaneOptions,
    /// Not FAST-LIO: a map that prefers the nearer view of a surface (see [`crate::nearer`]).
    /// `None` (the default) is FAST-LIO.
    pub nearer_view: Option<NearerView>,
    /// Not FAST-LIO: a hold on the level from the motion sensor, given to every scan update
    /// (see [`crate::level`]). `None` (the default) is FAST-LIO.
    pub level: Option<LevelHold>,
}

impl Default for LioConfig {
    /// FAST-LIO's Mid-360 settings (`config/mid360.yaml`, `launch/mapping_mid360.launch`),
    /// the closest shipped configuration to the JT128.
    fn default() -> Self {
        Self {
            max_iteration: 3,
            filter_size_surf: 0.5,
            filter_size_map: 0.5,
            cube_side_length: 1000.0,
            det_range: 100.0,
            gyr_cov: 0.1,
            acc_cov: 0.1,
            b_gyr_cov: 0.0001,
            b_acc_cov: 0.0001,
            blind: 0.5,
            point_filter_num: 3,
            extrinsic_est_en: false,
            extrinsic_t: [0.0; 3],
            extrinsic_r: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            time_offset_lidar_to_imu: 0.0,
            redeskew: 0,
            imu_substeps: 0,
            imu_midpoint: false,
            incidence_weight: 0.0,
            incidence_scope: WeightScope::default(),
            match_weight: 1.0,
            residual_weight: None,
            first_pose_time: false,
            plane: PlaneOptions::default(),
            nearer_view: None,
            level: None,
        }
    }
}

/// What happened to one synchronised frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameKind {
    /// The very first frame only sets the time origin.
    FirstScan,
    /// Frames spent averaging the IMU while the sensor is still.
    ImuInit,
    /// The first usable frame becomes the initial map; no update.
    MapInit,
    /// Matched against the map and corrected.
    Updated,
    /// Too few points survived to do anything.
    Skipped,
}

#[derive(Clone, Debug)]
pub struct FrameOutput {
    pub kind: FrameKind,
    pub lidar_beg_time: f64,
    pub lidar_end_time: f64,
    /// The state at the frame's end: corrected if `kind` is `Updated`. Before
    /// the IMU is initialised it holds the configured extrinsic, which
    /// FAST-LIO's own state only receives at initialisation.
    pub state: State,
    /// The frame's IMU timeline, once the IMU is initialised.
    pub timeline: Option<Timeline>,
    pub downsampled_points: usize,
    pub effective_features: usize,
    pub map_points: usize,
    /// Mean |point-to-plane distance| of the effective features at the last iteration (m).
    pub residual_mean: f64,
    /// Rerun only: effective features whose plane came from the corrected map.
    pub prior_map_features: usize,
    /// Rerun only: the pose prior applied in this frame, if any.
    pub prior: Option<PriorUse>,
    /// With [`Lio::probe`] set, for updated frames: the frame's points before and after de-skew.
    pub probe: Option<FrameProbe>,
    /// What [`crate::flat`] did at the frame's last iteration (all zero with its switches off
    /// and no match log).
    pub plane: PlaneStats,
}

/// A frame's points for measuring the de-skew: index for index, the raw points (sorted by time
/// as the compensation sorts them), as the IMU front end compensated them, and as finally used
/// for the update and the map (different from `first` with a track or `redeskew`).
#[derive(Clone, Debug)]
pub struct FrameProbe {
    pub raw: Vec<Point>,
    pub first: Vec<Point>,
    pub used: Vec<Point>,
}

/// The rerun's working state (see [`crate::prior`]).
struct Rerun {
    /// As given, levelled; moved out once installed.
    input: Option<RerunInput>,
    cfg: PriorConfig,
    /// Levelled from the filter's world, and the filter's up, once the IMU is initialised.
    lv: Quat,
    up: Vec3,
    /// The corrected path in the filter's world, by time; keyframe times, and the next one due.
    path: Vec<PosePrior>,
    keys: Vec<f64>,
    next_key: usize,
    map: Option<IkdTree>,
    /// The dense in-sweep track (see [`RerunInput::track`]); empty: the IMU de-skews.
    track: Vec<PosePrior>,
}

pub struct Lio {
    cfg: LioConfig,
    pub kf: Esekf,
    imu: ImuProcess,
    pub tree: IkdTree,
    lidar_buffer: VecDeque<(f64, Vec<Point>)>,
    imu_buffer: VecDeque<ImuMeasurement>,
    last_timestamp_lidar: f64,
    last_timestamp_imu: f64,
    lidar_pushed: bool,
    meas: MeasureGroup,
    lidar_mean_scantime: f64,
    scan_num: u64,
    flg_first_scan: bool,
    first_lidar_time: f64,
    local_map: Option<BoxPoint>,
    point_selected_surf: Vec<bool>,
    point_from_prior: Vec<bool>,
    nearest_points: Vec<Vec<Point>>,
    limit: [f64; DOF],
    rerun: Option<Rerun>,
    /// Per-frame stats of the last update: (sum of |residual|, features from the corrected map).
    last_stats: (f64, usize),
    last_prior: Option<PriorUse>,
    /// Hand each updated frame's points out in [`FrameOutput::probe`] (costs a copy of the frame).
    pub probe: bool,
    plane_stats: PlaneStats,
    /// For each scan point, what [`crate::flat`] made of its match at the frame's last neighbour
    /// search, so that iterations that do not search again still count it.
    plane_held: Vec<Option<MatchRecord>>,
    /// `Some` to have every scan point with five neighbours in reach written here at each
    /// frame's last iteration, whatever became of it (the list is replaced frame by frame).
    /// Measuring the neighbourhoods changes no result.
    pub match_log: Option<Vec<MatchRecord>>,
    /// The level hold at work, with [`LioConfig::level`] set.
    level: Option<Reference>,
}

impl Lio {
    pub fn new(cfg: LioConfig) -> Self {
        let t = Vec3::from_array(cfg.extrinsic_t);
        let r = Mat3::from_row_slice(&cfg.extrinsic_r);
        let mut imu = ImuProcess::new(t, r, cfg.gyr_cov, cfg.acc_cov, cfg.b_gyr_cov, cfg.b_acc_cov);
        imu.set_integration(Integration {
            substeps: cfg.imu_substeps,
            midpoint: cfg.imu_midpoint,
        });
        imu.set_first_pose_time(cfg.first_pose_time);
        let level = cfg.level.map(Reference::new);
        Self {
            level,
            cfg,
            kf: Esekf::default(),
            imu,
            tree: IkdTree::default(),
            lidar_buffer: VecDeque::new(),
            imu_buffer: VecDeque::new(),
            last_timestamp_lidar: 0.0,
            last_timestamp_imu: -1.0,
            lidar_pushed: false,
            meas: MeasureGroup::default(),
            lidar_mean_scantime: 0.0,
            scan_num: 0,
            flg_first_scan: true,
            first_lidar_time: 0.0,
            local_map: None,
            point_selected_surf: Vec::new(),
            point_from_prior: Vec::new(),
            nearest_points: Vec::new(),
            limit: [0.001; DOF],
            rerun: None,
            last_stats: (0.0, 0),
            last_prior: None,
            probe: false,
            plane_stats: PlaneStats::default(),
            plane_held: Vec::new(),
            match_log: None,
        }
    }

    /// Makes this run a rerun (UAV document 22): pose priors at their times and the corrected map
    /// to match against, both in the levelled world (see [`crate::prior`]). Call before the first
    /// frame. Nothing changes for a run without it.
    pub fn set_rerun(&mut self, input: RerunInput) {
        self.rerun = Some(Rerun {
            cfg: input.cfg,
            input: Some(input),
            lv: Quat::IDENTITY,
            up: Vec3::new(0.0, 0.0, 1.0),
            path: Vec::new(),
            keys: Vec::new(),
            next_key: 0,
            map: None,
            track: Vec::new(),
        });
    }

    /// The rotation from the filter's world to the levelled world the rerun's priors and map
    /// came in, once the IMU is initialised. A driver levels its output with it on a rerun.
    pub fn levelling(&self) -> Option<Quat> {
        self.rerun
            .as_ref()
            .filter(|r| r.input.is_none())
            .map(|r| r.lv)
    }

    /// What the level hold did so far, with [`LioConfig::level`] set.
    pub fn level_report(&self) -> Option<LevelReport> {
        self.level.as_ref().map(Reference::report)
    }

    /// Size of the corrected map, once installed.
    pub fn prior_map_points(&self) -> usize {
        self.rerun
            .as_ref()
            .and_then(|r| r.map.as_ref())
            .map_or(0, IkdTree::valid_num)
    }

    /// Carries the rerun's priors and map into the filter's world, from its gravity.
    fn install_rerun(&mut self) {
        let map_size = self.cfg.filter_size_map as f32;
        let grav = self.kf.x.grav.vec;
        let Some(r) = self.rerun.as_mut() else { return };
        let Some(input) = r.input.take() else { return };
        let lv = prior::levelling_from_gravity(&grav);
        let inv = lv.conjugate();
        r.lv = lv;
        r.up = (grav * -1.0).normalized();
        r.keys = input.keyframe_times.clone();
        r.track = input.track.clone();
        r.track.sort_by(|a, b| a.t.total_cmp(&b.t));
        r.keys.sort_by(f64::total_cmp);
        r.path = input
            .path
            .iter()
            .map(|p| PosePrior {
                t: p.t,
                pos: inv.rotate(&p.pos),
                rot: inv * p.rot,
            })
            .collect();
        r.path.sort_by(|a, b| a.t.total_cmp(&b.t));
        if !input.map.is_empty() {
            let pts: Vec<Point> = prior::thin(&input.map, r.cfg.map_voxel)
                .into_iter()
                .map(|p| {
                    let v = inv.rotate(&Vec3::new(
                        f64::from(p[0]),
                        f64::from(p[1]),
                        f64::from(p[2]),
                    ));
                    Point::new(v[0] as f32, v[1] as f32, v[2] as f32)
                })
                .collect();
            let mut tree = IkdTree::default();
            tree.set_downsample_param(map_size);
            tree.build(pts);
            r.map = Some(tree);
        }
    }

    /// The prior for a frame ending at `t`, in the filter's world: due if a keyframe's time has
    /// passed (by at most `time_tol`) since the last prior; the path interpolated to `t`.
    fn prior_at(&mut self, t: f64) -> Option<PosePrior> {
        let r = self.rerun.as_mut()?;
        if r.cfg.every_frame {
            return prior::interpolate(&r.path, t);
        }
        let mut due = None;
        while let Some(&k) = r.keys.get(r.next_key) {
            if k > t + 1e-6 {
                break;
            }
            if t - k <= r.cfg.time_tol {
                due = Some(k);
            }
            r.next_key += 1;
        }
        due?;
        prior::interpolate(&r.path, t)
    }

    /// `imu_cbk`.
    pub fn push_imu(&mut self, mut m: ImuMeasurement) {
        m.t -= self.cfg.time_offset_lidar_to_imu;
        if m.t < self.last_timestamp_imu {
            self.imu_buffer.clear();
        }
        self.last_timestamp_imu = m.t;
        self.imu_buffer.push_back(m);
    }

    /// The preprocessing of FAST-LIO's spinning-LiDAR handlers: keep every
    /// `point_filter_num`-th point and drop those within `blind`. Points are in
    /// arrival order, with `curvature` = ms since the frame's start.
    pub fn preprocess(&self, points: impl IntoIterator<Item = Point>) -> Vec<Point> {
        let blind_sq = self.cfg.blind * self.cfg.blind;
        let n = self.cfg.point_filter_num.max(1);
        points
            .into_iter()
            .enumerate()
            .filter(|(i, p)| {
                let d = f64::from(p.x * p.x + p.y * p.y + p.z * p.z);
                i % n == 0 && d > blind_sq
            })
            .map(|(_, p)| p)
            .collect()
    }

    /// `standard_pcl_cbk` with [`Lio::preprocess`] applied.
    pub fn push_frame(&mut self, beg_time: f64, points: impl IntoIterator<Item = Point>) {
        let kept = self.preprocess(points);
        self.push_preprocessed_frame(beg_time, kept);
    }

    /// `standard_pcl_cbk` for an already preprocessed frame.
    pub fn push_preprocessed_frame(&mut self, beg_time: f64, points: Vec<Point>) {
        if beg_time < self.last_timestamp_lidar {
            self.lidar_buffer.clear();
        }
        self.lidar_buffer.push_back((beg_time, points));
        self.last_timestamp_lidar = beg_time;
    }

    /// Processes every frame whose IMU coverage is complete.
    pub fn step(&mut self) -> Vec<FrameOutput> {
        let mut out = Vec::new();
        while self.sync_packages() {
            out.push(self.process_frame());
        }
        out
    }

    /// `sync_packages`.
    fn sync_packages(&mut self) -> bool {
        if self.lidar_buffer.is_empty() || self.imu_buffer.is_empty() {
            return false;
        }
        if !self.lidar_pushed {
            // The cloud moves rather than copies; the emptied entry is popped
            // below once the IMU covers the frame, as FAST-LIO pops its pointer.
            let (beg, cloud) = self.lidar_buffer.front_mut().unwrap();
            self.meas.lidar = std::mem::take(cloud);
            self.meas.lidar_beg_time = *beg;
            let last_ms = self
                .meas
                .lidar
                .last()
                .map_or(0.0, |p| f64::from(p.curvature));
            let end = if self.meas.lidar.len() <= 1
                || last_ms / 1000.0 < 0.5 * self.lidar_mean_scantime
            {
                self.meas.lidar_beg_time + self.lidar_mean_scantime
            } else {
                self.scan_num += 1;
                self.lidar_mean_scantime +=
                    (last_ms / 1000.0 - self.lidar_mean_scantime) / self.scan_num as f64;
                self.meas.lidar_beg_time + last_ms / 1000.0
            };
            self.meas.lidar_end_time = end;
            self.lidar_pushed = true;
        }
        if self.last_timestamp_imu < self.meas.lidar_end_time {
            return false;
        }
        self.meas.imu.clear();
        let mut imu_time = self.imu_buffer.front().unwrap().t;
        while let Some(front) = self.imu_buffer.front() {
            if imu_time >= self.meas.lidar_end_time {
                break;
            }
            imu_time = front.t;
            if imu_time > self.meas.lidar_end_time {
                break;
            }
            self.meas.imu.push(*front);
            self.imu_buffer.pop_front();
        }
        self.lidar_buffer.pop_front();
        self.lidar_pushed = false;
        true
    }

    fn output(
        &self,
        kind: FrameKind,
        timeline: Option<Timeline>,
        down: usize,
        eff: usize,
    ) -> FrameOutput {
        let mut state = self.kf.x;
        if matches!(kind, FrameKind::FirstScan | FrameKind::ImuInit) {
            // FAST-LIO puts the configured extrinsic into the state only when
            // the IMU initialisation completes (`IMU_init`); until then the
            // state holds the identity. Report the configured one, as the
            // initialisation will set it, so these frames' rays use the real
            // mounting. The pose itself is the identity either way.
            state.offset_t_l_i = Vec3::from_array(self.cfg.extrinsic_t);
            state.offset_r_l_i = Quat::from_matrix(&Mat3::from_row_slice(&self.cfg.extrinsic_r));
        }
        FrameOutput {
            kind,
            lidar_beg_time: self.meas.lidar_beg_time,
            lidar_end_time: self.meas.lidar_end_time,
            state,
            timeline,
            downsampled_points: down,
            effective_features: eff,
            map_points: self.tree.valid_num(),
            residual_mean: if eff > 0 {
                self.last_stats.0 / eff as f64
            } else {
                0.0
            },
            prior_map_features: self.last_stats.1,
            prior: self.last_prior,
            probe: None,
            plane: self.plane_stats,
        }
    }

    /// The frame's raw points, sorted by time (the order the compensation gives them), de-skewed
    /// by the rerun's track instead of the IMU: each point moved by the track's motion from its
    /// time to the frame's end. None without a track or where it does not cover the frame.
    fn track_deskew(&self, raw: &[Point], state: &State) -> Option<Vec<Point>> {
        let r = self.rerun.as_ref()?;
        let first = raw.first()?;
        if r.track.is_empty() {
            return None;
        }
        let beg = self.meas.lidar_beg_time;
        let e = prior::interpolate(&r.track, self.meas.lidar_end_time)?;
        prior::interpolate(&r.track, beg + f64::from(first.curvature) / 1000.0)?;
        let (er, rli, tli) = (e.rot.conjugate(), state.offset_r_l_i, state.offset_t_l_i);
        let track = &r.track;
        Some(
            raw.par_iter()
                .map(|p| {
                    let t = beg + f64::from(p.curvature) / 1000.0;
                    let Some(q) = prior::interpolate(track, t) else {
                        return *p;
                    };
                    let v = Vec3::new(f64::from(p.x), f64::from(p.y), f64::from(p.z));
                    let imu = rli.rotate(&v) + tli;
                    let c = er.rotate(&(q.rot.rotate(&imu) + q.pos - e.pos));
                    let l = rli.conjugate().rotate(&(c - tli));
                    Point {
                        x: l[0] as f32,
                        y: l[1] as f32,
                        z: l[2] as f32,
                        ..*p
                    }
                })
                .collect(),
        )
    }

    /// One pass of `main`'s loop body after a successful `sync_packages`.
    fn process_frame(&mut self) -> FrameOutput {
        if self.flg_first_scan {
            self.first_lidar_time = self.meas.lidar_beg_time;
            self.flg_first_scan = false;
            return self.output(FrameKind::FirstScan, None, 0, 0);
        }
        self.last_stats = (0.0, 0);
        self.plane_stats = PlaneStats::default();
        self.last_prior = None;
        let meas = std::mem::take(&mut self.meas);
        if self.cfg.imu_substeps > 1 {
            self.imu.set_next_imu(self.imu_buffer.front().copied());
        }
        // The level hold needs the state the last frame ended with, beside the one carried on.
        let before = self.level.is_some().then_some(self.kf.x);
        let processed = self.imu.process(&meas, &mut self.kf);
        self.meas = meas;
        if let (Some(level), Some(before)) = (self.level.as_mut(), before) {
            level.feed(
                &self.meas.imu,
                self.meas.lidar_end_time,
                &before,
                &self.kf.x,
                processed.is_some(),
            );
        }
        let Some((undistorted, timeline)) = processed else {
            return self.output(FrameKind::ImuInit, None, 0, 0);
        };
        if self.rerun.as_ref().is_some_and(|r| r.input.is_some()) {
            self.install_rerun();
        }
        let state = self.kf.x;
        if undistorted.is_empty() {
            return self.output(FrameKind::Skipped, Some(timeline), 0, 0);
        }
        let tracked = self.rerun.as_ref().is_some_and(|r| !r.track.is_empty());
        let raw = if self.probe || self.cfg.redeskew > 0 || tracked {
            let mut v = self.meas.lidar.clone();
            v.sort_by(|a, b| a.curvature.total_cmp(&b.curvature));
            v
        } else {
            Vec::new()
        };
        let mut undistorted = undistorted;
        let first = self.probe.then(|| undistorted.clone());
        if tracked && let Some(t) = self.track_deskew(&raw, &state) {
            undistorted = t;
        }
        let flg_ekf_inited = self.meas.lidar_beg_time - self.first_lidar_time >= INIT_TIME;

        let pos_lid = state.pos + state.rot.rotate(&state.offset_t_l_i);
        let boxes = self.lasermap_fov_segment(&pos_lid);
        if !boxes.is_empty() {
            self.tree.delete_point_boxes(&boxes);
        }

        let down_body = voxel::downsample(&undistorted, self.cfg.filter_size_surf as f32);
        if self.tree.is_empty() {
            if down_body.len() > 5 {
                self.tree
                    .set_downsample_param(self.cfg.filter_size_map as f32);
                let mut world: Vec<Point> =
                    down_body.iter().map(|p| body_to_world(p, &state)).collect();
                if self.cfg.nearer_view.is_some() {
                    for (w, p) in world.iter_mut().zip(&down_body) {
                        w.curvature = p.sq_dist(&Point::default()).sqrt();
                    }
                }
                self.tree.build(world);
            }
            return self.output(FrameKind::MapInit, Some(timeline), down_body.len(), 0);
        }
        if down_body.len() < 5 {
            return self.output(FrameKind::Skipped, Some(timeline), down_body.len(), 0);
        }

        let prior_now = self.prior_at(self.meas.lidar_end_time);
        let rerun_frame = self.rerun.as_ref().map(|r| (r.lv, r.up, r.cfg));
        let before = match (prior_now, rerun_frame) {
            (Some(p), Some((lv, up, cfg))) => Some(
                prior::prior_rows(
                    &p,
                    &cfg,
                    None,
                    &lv,
                    &up,
                    &self.kf.x.pos,
                    &self.kf.x.rot,
                    LASER_POINT_COV,
                )
                .2,
            ),
            _ => None,
        };
        let (x_prop, p_prop) = (self.kf.x, self.kf.p);
        let mut down_body = down_body;
        let mut effective = self.iterated_update(&down_body, prior_now);
        for _ in 0..self.cfg.redeskew {
            let end = self.kf.x;
            let poses = backward_timeline(&timeline, &end);
            let mut pts = raw.clone();
            if self.cfg.first_pose_time {
                compensate_each(&mut pts, &poses, &end);
            } else {
                compensate(&mut pts, &poses, &end);
            }
            let down = voxel::downsample(&pts, self.cfg.filter_size_surf as f32);
            if down.len() < 5 {
                break;
            }
            undistorted = pts;
            down_body = down;
            self.kf.x = x_prop;
            self.kf.p = p_prop;
            effective = self.iterated_update(&down_body, prior_now);
        }
        if let (Some(p), Some((lv, up, cfg)), Some(before)) = (prior_now, rerun_frame, before) {
            let (_, _, after, weight) = prior::prior_rows(
                &p,
                &cfg,
                None,
                &lv,
                &up,
                &self.kf.x.pos,
                &self.kf.x.rot,
                LASER_POINT_COV,
            );
            self.last_prior = Some(PriorUse {
                t: p.t,
                before,
                after,
                weight,
            });
        }
        let corrected = self.kf.x;
        self.map_incremental(&down_body, &corrected, flg_ekf_inited);
        let mut out = self.output(
            FrameKind::Updated,
            Some(timeline),
            down_body.len(),
            effective,
        );
        out.probe = first.map(|first| FrameProbe {
            raw,
            first,
            used: undistorted,
        });
        out
    }

    /// The iterated update of one frame's downsampled points (and the rerun's prior, if one is
    /// due), from the filter's current state. Returns the effective features.
    fn iterated_update(&mut self, down_body: &[Point], prior_now: Option<PosePrior>) -> usize {
        let n = down_body.len();
        if self.point_selected_surf.len() < n {
            self.point_selected_surf.resize(n, true);
        }
        self.nearest_points.resize(n, Vec::new());
        self.point_from_prior.resize(n, false);
        self.plane_held.clear();
        self.plane_held.resize(n, None);
        let mut effective = 0;
        let mut stats = (0.0, 0);
        let mut plane_stats = PlaneStats::default();
        let plane = PlaneJob {
            options: self.cfg.plane,
            frame: self.meas.lidar_beg_time.to_bits(),
        };
        let mut log = self.match_log.take();
        let rerun_frame = self.rerun.as_ref().map(|r| (r.lv, r.up, r.cfg));
        {
            let tree = &self.tree;
            let prior_map = self.rerun.as_ref().and_then(|r| r.map.as_ref());
            let selected = &mut self.point_selected_surf[..n];
            let nearest = &mut self.nearest_points[..];
            let from_prior = &mut self.point_from_prior[..n];
            let held = &mut self.plane_held[..n];
            let extrinsic_est = self.cfg.extrinsic_est_en;
            let weights = RowWeights {
                power: self.cfg.incidence_weight,
                scope: self.cfg.incidence_scope,
                all: self.cfg.match_weight,
                residual: self.cfg.residual_weight,
            };
            let level = self.level.as_ref();
            let body = down_body;
            self.kf.update_iterated_dyn_share_modified(
                LASER_POINT_COV,
                self.cfg.max_iteration,
                &self.limit,
                |s, d| {
                    let (eff, st, ps) = h_share_model(
                        s,
                        body,
                        tree,
                        prior_map,
                        nearest,
                        selected,
                        from_prior,
                        held,
                        extrinsic_est,
                        &weights,
                        &plane,
                        log.as_mut(),
                        d,
                    );
                    effective = eff;
                    stats = st;
                    plane_stats = ps;
                    if let (Some(p), Some((lv, up, cfg))) = (prior_now, rerun_frame) {
                        let sig = (cfg.share > 0.0).then(|| {
                            prior::share_sigmas(
                                &d.h_x,
                                &lv,
                                &up,
                                &s.rot,
                                cfg.share,
                                LASER_POINT_COV,
                            )
                        });
                        let (rows, h, _, _) = prior::prior_rows(
                            &p,
                            &cfg,
                            sig,
                            &lv,
                            &up,
                            &s.pos,
                            &s.rot,
                            LASER_POINT_COV,
                        );
                        d.h_x.extend_from_slice(&rows);
                        d.h.extend_from_slice(&h);
                        d.valid = true;
                    }
                    if let Some(level) = level {
                        let (given, freed) =
                            level.rows(s, LASER_POINT_COV, eff, &mut d.h_x, &mut d.h);
                        d.freed = freed;
                        d.valid |= given;
                    }
                },
            );
        }
        self.last_stats = stats;
        self.plane_stats = plane_stats;
        self.match_log = log;
        effective
    }

    /// `lasermap_fov_segment`: slides the local map cube with the sensor and
    /// returns the regions that fall out of it.
    fn lasermap_fov_segment(&mut self, pos: &Vec3) -> Vec<BoxPoint> {
        let half = self.cfg.cube_side_length / 2.0;
        let Some(local) = self.local_map else {
            self.local_map = Some(BoxPoint {
                min: [0, 1, 2].map(|i| (pos[i] - half) as f32),
                max: [0, 1, 2].map(|i| (pos[i] + half) as f32),
            });
            return Vec::new();
        };
        let det = self.cfg.det_range;
        let mut dist = [[0.0f32; 2]; 3];
        let mut need_move = false;
        for i in 0..3 {
            dist[i][0] = (pos[i] - f64::from(local.min[i])).abs() as f32;
            dist[i][1] = (pos[i] - f64::from(local.max[i])).abs() as f32;
            if dist[i][0] <= MOV_THRESHOLD * det || dist[i][1] <= MOV_THRESHOLD * det {
                need_move = true;
            }
        }
        if !need_move {
            return Vec::new();
        }
        let mut new_local = local;
        let mov_dist = ((self.cfg.cube_side_length
            - 2.0 * f64::from(MOV_THRESHOLD) * f64::from(det))
            * 0.5
            * 0.9)
            .max(f64::from(det * (MOV_THRESHOLD - 1.0))) as f32;
        let mut boxes = Vec::new();
        for (i, d) in dist.iter().enumerate() {
            let mut tmp = local;
            if d[0] <= MOV_THRESHOLD * det {
                new_local.max[i] -= mov_dist;
                new_local.min[i] -= mov_dist;
                tmp.min[i] = local.max[i] - mov_dist;
                boxes.push(tmp);
            } else if d[1] <= MOV_THRESHOLD * det {
                new_local.max[i] += mov_dist;
                new_local.min[i] += mov_dist;
                tmp.max[i] = local.min[i] + mov_dist;
                boxes.push(tmp);
            }
        }
        self.local_map = Some(new_local);
        boxes
    }

    /// `map_incremental`.
    fn map_incremental(&mut self, down_body: &[Point], state: &State, flg_ekf_inited: bool) {
        if let Some(rule) = self.cfg.nearer_view {
            self.map_nearer(&rule, down_body, state, flg_ekf_inited);
            return;
        }
        let f = self.cfg.filter_size_map;
        let mut to_add = Vec::with_capacity(down_body.len());
        let mut no_need_downsample = Vec::with_capacity(down_body.len());
        for (i, p) in down_body.iter().enumerate() {
            let world = body_to_world(p, state);
            let near = &self.nearest_points[i];
            if near.is_empty() || !flg_ekf_inited {
                to_add.push(world);
                continue;
            }
            let mid = |v: f32| ((f64::from(v) / f).floor() * f + 0.5 * f) as f32;
            let mid_point = Point::new(mid(world.x), mid(world.y), mid(world.z));
            let dist = world.sq_dist(&mid_point);
            let half = 0.5 * f;
            if f64::from((near[0].x - mid_point.x).abs()) > half
                && f64::from((near[0].y - mid_point.y).abs()) > half
                && f64::from((near[0].z - mid_point.z).abs()) > half
            {
                no_need_downsample.push(world);
                continue;
            }
            let mut need_add = true;
            for q in near.iter().take(NUM_MATCH_POINTS) {
                if near.len() < NUM_MATCH_POINTS {
                    break;
                }
                if q.sq_dist(&mid_point) < dist {
                    need_add = false;
                    break;
                }
            }
            if need_add {
                to_add.push(world);
            }
        }
        self.tree.add_points(&to_add, true);
        self.tree.add_points(&no_need_downsample, false);
    }

    /// [`Self::map_incremental`] with [`LioConfig::nearer_view`]: FAST-LIO's choice for each point,
    /// worked out as there, then the rule by range on top.
    fn map_nearer(&mut self, rule: &NearerView, down_body: &[Point], state: &State, inited: bool) {
        let f = self.cfg.filter_size_map;
        let world: Vec<(Point, Usual)> = down_body
            .iter()
            .zip(&self.nearest_points)
            .map(|(p, near)| {
                let w = Point {
                    curvature: p.sq_dist(&Point::default()).sqrt(),
                    ..body_to_world(p, state)
                };
                if near.is_empty() || !inited {
                    return (w, Usual::Cube);
                }
                let mid = |v: f32| ((f64::from(v) / f).floor() * f + 0.5 * f) as f32;
                let mid_point = Point::new(mid(w.x), mid(w.y), mid(w.z));
                let far = |a: f32, b: f32| f64::from((a - b).abs()) > 0.5 * f;
                if far(near[0].x, mid_point.x)
                    && far(near[0].y, mid_point.y)
                    && far(near[0].z, mid_point.z)
                {
                    return (w, Usual::Plain);
                }
                let dist = w.sq_dist(&mid_point);
                let taken = near.len() >= NUM_MATCH_POINTS
                    && near[..NUM_MATCH_POINTS]
                        .iter()
                        .any(|q| q.sq_dist(&mid_point) < dist);
                (w, if taken { Usual::Skip } else { Usual::Cube })
            })
            .collect();
        nearer::add(&mut self.tree, rule, &world, f as f32);
    }
}

/// `pointBodyToWorld`: LiDAR-frame point to world, through the IMU.
pub fn body_to_world(p: &Point, s: &State) -> Point {
    let b = Vec3::new(f64::from(p.x), f64::from(p.y), f64::from(p.z));
    let w = s.rot.rotate(&(s.offset_r_l_i.rotate(&b) + s.offset_t_l_i)) + s.pos;
    Point {
        x: w[0] as f32,
        y: w[1] as f32,
        z: w[2] as f32,
        intensity: p.intensity,
        curvature: p.curvature,
    }
}

/// Per-point result of the correspondence search: plane normal and the
/// signed point-to-plane distance.
type Match = Option<([f32; 3], f32)>;

/// The weights of the point-to-plane rows that are not FAST-LIO's: [`LioConfig::incidence_weight`],
/// [`LioConfig::incidence_scope`], [`LioConfig::match_weight`] and [`LioConfig::residual_weight`].
struct RowWeights {
    power: f64,
    scope: WeightScope,
    all: f64,
    residual: Option<ResidualWeight>,
}

impl RowWeights {
    /// Whether the rows are weighted the way that came with the scope (false: the code as it
    /// was before, the same arithmetic in the same order).
    fn scoped(&self) -> bool {
        self.all != 1.0 || (self.power != 0.0 && self.scope.active())
    }
}

/// [`LioConfig::plane`] with what its random drop hashes for this frame.
struct PlaneJob {
    options: PlaneOptions,
    frame: u64,
}

/// `h_share_model`: matches each downsampled point to a plane in the map and
/// fills the measurement Jacobian and residuals. Returns the number of
/// effective features, and (sum of their |residuals|, how many of them matched
/// the rerun's corrected map). With a corrected map (`prior_map`, rerun only),
/// each point looks for its neighbours there first and in `tree` only if that
/// map has too few near it.
#[allow(clippy::too_many_arguments)]
fn h_share_model(
    s: &State,
    body: &[Point],
    tree: &IkdTree,
    prior_map: Option<&IkdTree>,
    nearest: &mut [Vec<Point>],
    selected: &mut [bool],
    from_prior: &mut [bool],
    held: &mut [Option<MatchRecord>],
    extrinsic_est: bool,
    weights: &RowWeights,
    plane: &PlaneJob,
    mut log: Option<&mut Vec<MatchRecord>>,
    d: &mut DynShare,
) -> (usize, (f64, usize), PlaneStats) {
    let search = d.converge;
    // The neighbourhoods are measured only with a switch of `flat` on or for the match log.
    let measure = plane.options.active() || log.is_some();
    let logging = log.is_some();
    let matches: Vec<(Match, bool, Option<MatchRecord>)> = body
        .par_iter()
        .zip(nearest.par_iter_mut())
        .zip(selected.par_iter_mut())
        .zip(from_prior.par_iter_mut())
        .zip(held.par_iter_mut())
        .enumerate()
        .map_init(Vec::new, |dists, (index, (point, held))| {
            let (((pb, near), sel), fp) = point;
            let p_body = Vec3::new(f64::from(pb.x), f64::from(pb.y), f64::from(pb.z));
            let g = s
                .rot
                .rotate(&(s.offset_r_l_i.rotate(&p_body) + s.offset_t_l_i))
                + s.pos;
            let world = Point::new(g[0] as f32, g[1] as f32, g[2] as f32);
            if search {
                let mut found = false;
                if let Some(pm) = prior_map {
                    pm.nearest_search(&world, NUM_MATCH_POINTS, f32::INFINITY, near, dists);
                    found = near.len() >= NUM_MATCH_POINTS && dists[NUM_MATCH_POINTS - 1] <= 5.0;
                }
                if !found {
                    tree.nearest_search(&world, NUM_MATCH_POINTS, f32::INFINITY, near, dists);
                }
                *sel = near.len() >= NUM_MATCH_POINTS && dists[NUM_MATCH_POINTS - 1] <= 5.0;
                *fp = found;
                *held = None;
            }
            let from_prior = *fp;
            if !*sel {
                // Left out by `flat` at the last search: FAST-LIO does not look at the point
                // again until the next search, and it is still counted.
                return (None, false, *held);
            }
            *sel = false;
            let record =
                |residual: f32, outcome: Outcome, weight: f64, spread: Spread, normal: [f32; 3]| {
                    MatchRecord {
                        point: [world.x, world.y, world.z],
                        spread,
                        residual,
                        outcome,
                        weight,
                        normal,
                    }
                };
            let Some(abcd) = esti_plane(near, 0.1) else {
                let r = logging.then(|| {
                    record(
                        f32::NAN,
                        Outcome::OffPlane,
                        0.0,
                        Spread::of(near),
                        [f32::NAN; 3],
                    )
                });
                return (None, false, r);
            };
            let normal = [abcd[0], abcd[1], abcd[2]];
            let pd2 = abcd[0] * world.x + abcd[1] * world.y + abcd[2] * world.z + abcd[3];
            // `float s = 1 - 0.9 * fabs(pd2) / sqrt(p_body.norm())`: computed in
            // double, stored as float, compared in double.
            let score = (1.0 - 0.9 * f64::from(pd2.abs()) / p_body.norm().sqrt()) as f32;
            if f64::from(score) > 0.9 {
                if measure {
                    let spread = Spread::of(near);
                    let (verdict, weight) =
                        flat::judge(&plane.options, &spread, plane.frame, index);
                    let r = Some(record(
                        pd2,
                        Outcome::Judged(verdict),
                        weight,
                        spread,
                        normal,
                    ));
                    if verdict != Verdict::Kept {
                        *held = r;
                        return (None, false, r);
                    }
                    *sel = true;
                    return (Some(([abcd[0], abcd[1], abcd[2]], pd2)), from_prior, r);
                }
                *sel = true;
                (Some(([abcd[0], abcd[1], abcd[2]], pd2)), from_prior, None)
            } else {
                let r = logging
                    .then(|| record(pd2, Outcome::FarFromPlane, 0.0, Spread::of(near), normal));
                (None, false, r)
            }
        })
        .collect();
    let mut stats = (0.0, 0);
    let mut plane_stats = PlaneStats::default();
    if let Some(l) = log.as_deref_mut() {
        l.clear();
    }

    d.h_x.clear();
    d.h.clear();
    let scoped = weights.scoped();
    // With the scope: each row's weight from the incidence, and the scan point it belongs to.
    let (mut scoped_w, mut scoped_i) = (Vec::new(), Vec::new());
    // With the residual weight: each row's distance from its plane.
    let mut distances = Vec::new();
    for (i, (m, from_prior, rec)) in matches.iter().enumerate() {
        // 1 unless the spread weight is on: the square root of the row's weight.
        let mut plane_sw = 1.0;
        if let Some(r) = rec {
            if let Outcome::Judged(v) = r.outcome {
                plane_stats.candidates += 1;
                match v {
                    Verdict::Kept => {
                        plane_stats.weight_sum += r.weight;
                        plane_sw = r.weight.sqrt();
                    }
                    Verdict::Narrow => plane_stats.narrow += 1,
                    Verdict::Thick => plane_stats.thick += 1,
                    Verdict::Dropped => plane_stats.dropped += 1,
                    Verdict::Weightless => plane_stats.weightless += 1,
                }
            }
            if let Some(l) = log.as_deref_mut() {
                l.push(*r);
            }
        }
        let Some((normal, pd2)) = m else { continue };
        if !selected[i] {
            continue;
        }
        stats.0 += f64::from(pd2.abs());
        stats.1 += usize::from(*from_prior);
        if weights.residual.is_some() {
            distances.push(f64::from(*pd2));
        }
        let pb = &body[i];
        let be = Vec3::new(f64::from(pb.x), f64::from(pb.y), f64::from(pb.z));
        let point_this = s.offset_r_l_i.rotate(&be) + s.offset_t_l_i;
        let norm_vec = Vec3::new(
            f64::from(normal[0]),
            f64::from(normal[1]),
            f64::from(normal[2]),
        );
        let c = s.rot.conjugate().rotate(&norm_vec);
        let a = point_this.hat() * c;
        let mut row = [0.0; 12];
        row[0..3].copy_from_slice(&[norm_vec[0], norm_vec[1], norm_vec[2]]);
        row[3..6].copy_from_slice(&[a[0], a[1], a[2]]);
        if extrinsic_est {
            let b = be.hat() * s.offset_r_l_i.conjugate().to_matrix() * c;
            row[6..9].copy_from_slice(&[b[0], b[1], b[2]]);
            row[9..12].copy_from_slice(&[c[0], c[1], c[2]]);
        }
        if scoped {
            // The row with the weight of its neighbours' shape alone; what the incidence gives it
            // is kept apart until every row of the frame is known ([`WeightScope::settle`]).
            let mut w = 1.0;
            if weights.power != 0.0 {
                let (range, cos, cos_up) = incidence(s, &be, &norm_vec);
                if weights.scope.holds(cos_up, range) {
                    w = weights
                        .scope
                        .cosine(cos, range, INCIDENCE_FLOOR_COS)
                        .powf(weights.power);
                }
            }
            for v in &mut row {
                *v *= plane_sw;
            }
            d.h_x.push(row);
            d.h.push(-f64::from(*pd2) * plane_sw);
            scoped_w.push(w);
            scoped_i.push(i);
            continue;
        }
        if weights.power != 0.0 {
            // The ray in the world (from the LiDAR to the point) against the plane's normal.
            let ray = s.rot.rotate(&s.offset_r_l_i.rotate(&be));
            let (rl, nl) = (ray.norm(), norm_vec.norm());
            let c = if rl > 0.0 && nl > 0.0 {
                ((ray[0] * norm_vec[0] + ray[1] * norm_vec[1] + ray[2] * norm_vec[2]) / (rl * nl))
                    .abs()
                    .min(1.0)
            } else {
                1.0
            };
            let sw = c.max(INCIDENCE_FLOOR_COS).powf(weights.power).sqrt() * plane_sw;
            for v in &mut row {
                *v *= sw;
            }
            d.h_x.push(row);
            d.h.push(-f64::from(*pd2) * sw);
            continue;
        }
        if plane_sw != 1.0 {
            for v in &mut row {
                *v *= plane_sw;
            }
            d.h_x.push(row);
            d.h.push(-f64::from(*pd2) * plane_sw);
            continue;
        }
        d.h_x.push(row);
        d.h.push(-f64::from(*pd2));
    }
    if scoped {
        weights
            .scope
            .settle(&mut scoped_w, &scoped_i, plane.frame, weights.all);
        for ((row, h), w) in d.h_x.iter_mut().zip(d.h.iter_mut()).zip(&scoped_w) {
            let sw = w.sqrt();
            for v in row.iter_mut() {
                *v *= sw;
            }
            *h *= sw;
        }
    }
    if let Some(r) = &weights.residual {
        let w = r.weights(&distances);
        for ((row, h), w) in d.h_x.iter_mut().zip(d.h.iter_mut()).zip(&w) {
            let sw = w.sqrt();
            for v in row.iter_mut() {
                *v *= sw;
            }
            *h *= sw;
        }
    }
    if d.h_x.is_empty() {
        d.valid = false;
    }
    (d.h_x.len(), stats, plane_stats)
}

/// For one match: the return's range (m), |cos| of the incidence of its ray on the plane, and
/// |cos| of the angle between the plane's normal and the filter's up (minus its gravity).
fn incidence(s: &State, be: &Vec3, norm_vec: &Vec3) -> (f64, f64, f64) {
    let ray = s.rot.rotate(&s.offset_r_l_i.rotate(be));
    let (rl, nl) = (ray.norm(), norm_vec.norm());
    let cos = if rl > 0.0 && nl > 0.0 {
        ((ray[0] * norm_vec[0] + ray[1] * norm_vec[1] + ray[2] * norm_vec[2]) / (rl * nl))
            .abs()
            .min(1.0)
    } else {
        1.0
    };
    let g = s.grav.vec;
    let gl = g.norm();
    let cos_up = if gl > 0.0 && nl > 0.0 {
        ((g[0] * norm_vec[0] + g[1] * norm_vec[1] + g[2] * norm_vec[2]) / (gl * nl))
            .abs()
            .min(1.0)
    } else {
        1.0
    };
    (rl, cos, cos_up)
}

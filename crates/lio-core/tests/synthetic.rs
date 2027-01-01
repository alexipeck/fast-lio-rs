//! Synthetic end-to-end test with ground truth.
//!
//! A JT128-like LiDAR and a 200 Hz IMU move through a box-shaped room with box
//! obstacles:
//! - **LiDAR:** 128 beams from −5° to +89°, 1° azimuth steps, ±2 cm range
//!   noise. It is mounted like the JT128's, turned 180° about z, and offset
//!   from the IMU.
//! - **Motion:** the sensor is still for 2 s, then moves smoothly. It turns up
//!   to 1 rad and travels up to 1.6 m.
//!
//! Two things are checked:
//! - **End-of-frame poses** against the truth. A box room's corners bias
//!   FAST-LIO's point-to-plane matching by a centimetre or two. That bias is
//!   FAST-LIO's, not this port's.
//! - **Every point's ray**, also after taking out its frame's end-pose error.
//!   That measures what the per-point interpolation along the frame's IMU
//!   timeline adds.

use std::collections::VecDeque;
use std::f64::consts::TAU;

use lio_core::imu_init::ImuMeasurement;
use lio_core::lio::{FrameKind, FrameOutput, Lio, LioConfig};
use lio_core::mat::{Mat3, Vec3};
use lio_core::point::Point;
use lio_core::rays::{RawPoint, Ray, frame_rays};
use lio_core::so3::{self, Quat};

const G: f64 = 9.81;
const IMU_RATE: f64 = 200.0;
const FRAME: f64 = 0.1;
const STILL: f64 = 2.0;
const FRAMES: usize = 100;
const CHANNELS: usize = 128;
const COLUMNS: usize = 360;
/// Full width of the uniform range noise, m.
const NOISE: f64 = 0.04;
/// LiDAR mounting in the IMU frame.
const EXT_R: [f64; 9] = [-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0];
const EXT_T: [f64; 3] = [0.03, -0.02, 0.06];

struct Aabb {
    min: [f64; 3],
    max: [f64; 3],
}

const ROOM: Aabb = Aabb {
    min: [-5.0, -4.0, -1.5],
    max: [5.0, 4.0, 2.5],
};
const OBSTACLES: [Aabb; 4] = [
    Aabb {
        min: [2.5, 1.5, -1.5],
        max: [3.5, 2.5, 0.5],
    },
    Aabb {
        min: [-3.0, -2.5, -1.5],
        max: [-2.0, -1.0, 1.0],
    },
    Aabb {
        min: [-1.5, 2.5, -1.5],
        max: [0.0, 3.2, -0.3],
    },
    Aabb {
        min: [3.0, -2.0, -1.5],
        max: [3.4, -1.6, 2.5],
    },
];

/// Distance along the unit ray `o + s·d` to the first surface, from inside the room.
fn cast(o: &Vec3, d: &Vec3) -> f64 {
    let mut best = f64::INFINITY;
    for a in 0..3 {
        if d[a] > 0.0 {
            best = best.min((ROOM.max[a] - o[a]) / d[a]);
        } else if d[a] < 0.0 {
            best = best.min((ROOM.min[a] - o[a]) / d[a]);
        }
    }
    for b in &OBSTACLES {
        let (mut near, mut far) = (f64::NEG_INFINITY, f64::INFINITY);
        for a in 0..3 {
            if d[a] == 0.0 {
                if o[a] < b.min[a] || o[a] > b.max[a] {
                    near = f64::INFINITY;
                }
                continue;
            }
            let (t0, t1) = ((b.min[a] - o[a]) / d[a], (b.max[a] - o[a]) / d[a]);
            near = near.max(t0.min(t1));
            far = far.min(t0.max(t1));
        }
        if near <= far && near > 0.0 {
            best = best.min(near);
        }
    }
    best
}

fn axis(x: f64, y: f64, z: f64) -> Quat {
    so3::exp(&Vec3::new(x, y, z), 1.0)
}

/// The IMU's pose in the world (z up) at `t`: still until [`STILL`], then a
/// smooth motion that starts from rest.
fn imu_pose(t: f64) -> (Vec3, Quat) {
    let s = (t - STILL).max(0.0);
    let c = |amp: f64, w: f64| amp * (1.0 - (w * s).cos());
    let pos = Vec3::new(c(0.8, 0.6), c(0.6, 0.45), c(0.15, 0.9));
    let q =
        axis(0.0, 0.0, c(0.5, 1.0)) * axis(0.0, c(-0.08, 1.1), 0.0) * axis(c(0.1, 0.7), 0.0, 0.0);
    (pos, q)
}

fn lidar_pose(t: f64) -> (Vec3, Quat) {
    let (p, q) = imu_pose(t);
    let r_il = Quat::from_matrix(&Mat3::from_row_slice(&EXT_R));
    (p + q.rotate(&Vec3::from_array(EXT_T)), q * r_il)
}

/// Noise-free IMU sample: body angular rate, and specific force in g.
fn imu_sample(t: f64) -> ImuMeasurement {
    let h = 1e-4;
    let ((p0, q0), (p1, q1), (p2, q2)) = (imu_pose(t - h), imu_pose(t), imu_pose(t + h));
    let acc_world = (p2 - p1 * 2.0 + p0) / (h * h);
    let gyro = so3::log(&(q0.conjugate() * q2)) / (2.0 * h);
    let force = q1.conjugate().rotate(&(acc_world + Vec3::new(0.0, 0.0, G)));
    ImuMeasurement {
        t,
        acc: force / G,
        gyro,
    }
}

/// A point's ground truth: the LiDAR's position and beam direction.
struct Truth {
    origin: Vec3,
    direction: Vec3,
}

/// One revolution starting at `t0`.
fn scan(t0: f64, rng: &mut u64) -> (Vec<RawPoint>, Vec<Truth>) {
    let (mut raw, mut truth) = (Vec::new(), Vec::new());
    for col in 0..COLUMNS {
        let dt = col as f64 / COLUMNS as f64 * FRAME;
        let (p, q) = lidar_pose(t0 + dt);
        let az = col as f64 / COLUMNS as f64 * TAU;
        for ch in 0..CHANNELS {
            let el = (-5.0 + 94.0 * ch as f64 / (CHANNELS - 1) as f64).to_radians();
            let d = Vec3::new(el.cos() * az.sin(), el.cos() * az.cos(), el.sin());
            let dw = q.rotate(&d);
            // xorshift64
            *rng ^= *rng << 13;
            *rng ^= *rng >> 7;
            *rng ^= *rng << 17;
            let noise = ((*rng >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * NOISE;
            let r = cast(&p, &dw) + noise;
            let pl = d * r;
            raw.push(RawPoint {
                x: pl[0] as f32,
                y: pl[1] as f32,
                z: pl[2] as f32,
                dt,
                range: r as f32,
                intensity: 100.0,
                channel: ch as u8,
                echo: 0,
            });
            truth.push(Truth {
                origin: p,
                direction: dw,
            });
        }
    }
    (raw, truth)
}

fn angle(a: &Quat, b: &Quat) -> f64 {
    so3::log(&(a.conjugate() * *b)).norm()
}

fn f64s(v: [f32; 3]) -> Vec3 {
    Vec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]))
}

#[derive(Default)]
struct Errors {
    /// End-of-frame LiDAR pose against the truth.
    pose_pos: f64,
    pose_rot: f64,
    /// Ray end points against the true ones at the measured range.
    endpoint: Vec<f64>,
    /// Ray origin and direction after taking out the frame's end-pose error.
    rel_origin: f64,
    rel_direction: f64,
}

impl Errors {
    fn add(&mut self, out: &FrameOutput, rays: &[Ray], truth: &[Truth]) {
        let s = &out.state;
        let (est_p, est_q) = (
            s.pos + s.rot.rotate(&s.offset_t_l_i),
            s.rot * s.offset_r_l_i,
        );
        let (true_p, true_q) = lidar_pose(out.lidar_end_time);
        self.pose_pos = self.pose_pos.max((est_p - true_p).norm());
        self.pose_rot = self.pose_rot.max(angle(&est_q, &true_q));
        // The end-pose error as a world transform: x ↦ e·(x − true_p) + est_p.
        let e = est_q * true_q.conjugate();
        for (ray, t) in rays.iter().zip(truth) {
            let (o, d) = (f64s(ray.origin), f64s(ray.direction));
            let r = f64::from(ray.range);
            self.endpoint
                .push((o + d * r - (t.origin + t.direction * r)).norm());
            let o_rel = e.rotate(&(t.origin - true_p)) + est_p;
            let d_rel = e.rotate(&t.direction);
            self.rel_origin = self.rel_origin.max((o - o_rel).norm());
            self.rel_direction = self
                .rel_direction
                .max(d.dot(&d_rel).clamp(-1.0, 1.0).acos());
        }
    }

    /// Median and maximum ray end-point error.
    fn report(&mut self, what: &str) -> (f64, f64) {
        self.endpoint.sort_by(f64::total_cmp);
        let q = |f: f64| self.endpoint[((self.endpoint.len() - 1) as f64 * f) as usize];
        eprintln!(
            "{what}: {} rays. End pose within {:.2} mm and {:.3}°. Ray end points: median {:.2} mm, \
             99% {:.2} mm, max {:.2} mm. Within the frame: origin {:.3} mm, direction {:.4}°",
            self.endpoint.len(),
            self.pose_pos * 1e3,
            self.pose_rot.to_degrees(),
            q(0.5) * 1e3,
            q(0.99) * 1e3,
            q(1.0) * 1e3,
            self.rel_origin * 1e3,
            self.rel_direction.to_degrees(),
        );
        (q(0.5), q(1.0))
    }
}

#[test]
fn synthetic_imu_integrates_back_to_the_trajectory() {
    let dt = 1.0 / IMU_RATE;
    let (mut p, mut q) = imu_pose(0.0);
    let mut v = Vec3::new(0.0, 0.0, 0.0);
    let mut prev = imu_sample(0.0);
    for i in 1..=(FRAMES as f64 * FRAME * IMU_RATE) as usize {
        let t = i as f64 * dt;
        let cur = imu_sample(t);
        let q1 = q * so3::exp(&((prev.gyro + cur.gyro) * 0.5), dt);
        let up = Vec3::new(0.0, 0.0, G);
        let a = (q.rotate(&(prev.acc * G)) - up + q1.rotate(&(cur.acc * G)) - up) * 0.5;
        p += v * dt + a * (0.5 * dt * dt);
        v += a * dt;
        q = q1;
        prev = cur;
    }
    let (tp, tq) = imu_pose(FRAMES as f64 * FRAME);
    assert!(
        (p - tp).norm() < 1e-3,
        "dead reckoning ends {:.2} mm off",
        (p - tp).norm() * 1e3
    );
    assert!(
        angle(&q, &tq) < 1e-5,
        "dead reckoning ends {:e} rad off",
        angle(&q, &tq)
    );
}

#[test]
fn poses_and_rays_match_the_ground_truth() {
    let cfg = LioConfig {
        extrinsic_r: EXT_R,
        extrinsic_t: EXT_T,
        filter_size_surf: 0.25,
        filter_size_map: 0.25,
        ..LioConfig::default()
    };
    let mut lio = Lio::new(cfg);
    for i in 0..=(FRAMES as f64 * FRAME * IMU_RATE) as usize + 2 {
        lio.push_imu(imu_sample(i as f64 / IMU_RATE));
    }

    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut pending = VecDeque::new();
    let (mut still, mut moving) = (Errors::default(), Errors::default());
    let mut kinds = Vec::new();
    for k in 0..FRAMES {
        let t0 = k as f64 * FRAME;
        let (raw, truth) = scan(t0, &mut rng);
        let points = raw.iter().map(|p| Point {
            x: p.x,
            y: p.y,
            z: p.z,
            intensity: p.intensity,
            curvature: (p.dt * 1000.0) as f32,
        });
        lio.push_frame(t0, points);
        pending.push_back((raw, truth));
        for out in lio.step() {
            let (raw, truth) = pending.pop_front().unwrap();
            let mut rays = Vec::new();
            frame_rays(
                &raw,
                out.lidar_beg_time,
                out.timeline.as_ref(),
                &out.state,
                &mut rays,
            );
            let errors = if out.lidar_end_time < STILL {
                &mut still
            } else {
                &mut moving
            };
            errors.add(&out, &rays, &truth);
            kinds.push(out.kind);
        }
    }

    assert_eq!(kinds.len(), FRAMES, "every frame is processed");
    assert_eq!(
        &kinds[..3],
        [FrameKind::FirstScan, FrameKind::ImuInit, FrameKind::MapInit]
    );
    assert!(
        kinds[3..].iter().all(|k| *k == FrameKind::Updated),
        "{kinds:?}"
    );
    still.report("still");
    let (median, max) = moving.report("moving");

    // Rays use the configured mounting from the first frame, before the IMU
    // initialises; with the state's identity extrinsic they would be 180° and
    // 70 mm off. The run gives 9 mm and 0.11°.
    assert!(
        still.pose_rot.to_degrees() < 0.25,
        "still: end pose {:.3}° off",
        still.pose_rot.to_degrees()
    );
    assert!(
        still.pose_pos < 0.02,
        "still: end pose {:.1} mm off",
        still.pose_pos * 1e3
    );
    // Within a frame, rays follow FAST-LIO's IMU timeline. What that misses
    // of the true motion (the velocity and bias estimates) stays at about
    // 2 mm and 0.02°.
    for e in [&still, &moving] {
        assert!(
            e.rel_origin < 5e-3,
            "ray origin {:.3} mm off within its frame",
            e.rel_origin * 1e3
        );
        assert!(
            e.rel_direction.to_degrees() < 0.05,
            "ray direction {:.4}° off",
            e.rel_direction.to_degrees()
        );
    }
    // Absolute accuracy, mostly the room's corner bias: the run gives 13 mm,
    // 0.12°, and end points with a 10 mm median and 24 mm at worst.
    assert!(
        moving.pose_pos < 0.025,
        "end pose {:.1} mm off",
        moving.pose_pos * 1e3
    );
    assert!(
        moving.pose_rot.to_degrees() < 0.25,
        "end pose {:.3}° off",
        moving.pose_rot.to_degrees()
    );
    assert!(
        median < 0.02,
        "median ray end point {:.1} mm off",
        median * 1e3
    );
    assert!(max < 0.05, "worst ray end point {:.1} mm off", max * 1e3);
}

/// The room walked with a given configuration: every frame's output, and with `log` the
/// number of match records the last frame left.
fn walk(cfg: LioConfig, log: bool) -> (Vec<FrameOutput>, usize) {
    let (outs, lio) = walk_lio(cfg, log);
    let logged = lio.match_log.as_ref().map_or(0, Vec::len);
    (outs, logged)
}

/// As [`walk`], handing back the filter itself.
fn walk_lio(cfg: LioConfig, log: bool) -> (Vec<FrameOutput>, Lio) {
    let mut lio = Lio::new(cfg);
    if log {
        lio.match_log = Some(Vec::new());
    }
    for i in 0..=(FRAMES as f64 * FRAME * IMU_RATE) as usize + 2 {
        lio.push_imu(imu_sample(i as f64 / IMU_RATE));
    }
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut outs = Vec::new();
    for k in 0..FRAMES {
        let t0 = k as f64 * FRAME;
        let (raw, _) = scan(t0, &mut rng);
        lio.push_frame(
            t0,
            raw.iter().map(|p| Point {
                x: p.x,
                y: p.y,
                z: p.z,
                intensity: p.intensity,
                curvature: (p.dt * 1000.0) as f32,
            }),
        );
        outs.extend(lio.step());
    }
    (outs, lio)
}

fn room_config() -> LioConfig {
    LioConfig {
        extrinsic_r: EXT_R,
        extrinsic_t: EXT_T,
        filter_size_surf: 0.25,
        filter_size_map: 0.25,
        ..LioConfig::default()
    }
}

fn worst_end_pose(outs: &[FrameOutput]) -> f64 {
    outs.iter()
        .filter(|o| o.kind == FrameKind::Updated)
        .map(|o| (o.state.pos - imu_pose(o.lidar_end_time).0).norm())
        .fold(0.0, f64::max)
}

#[test]
fn the_match_log_changes_no_pose() {
    let (plain, _) = walk(room_config(), false);
    let (logged, records) = walk(room_config(), true);
    assert!(records > 100, "{records} match records in the last frame");
    assert_eq!(plain.len(), logged.len());
    for (a, b) in plain.iter().zip(&logged) {
        assert_eq!(a.state.pos, b.state.pos);
        assert_eq!(a.state.rot, b.state.rot);
        assert_eq!(a.effective_features, b.effective_features);
        // Without a switch and without the log nothing is measured.
        assert_eq!(a.plane, lio_core::flat::PlaneStats::default());
    }
    let last = logged.last().unwrap();
    assert_eq!(last.plane.candidates, last.effective_features);
    assert_eq!(last.plane.kept(), last.effective_features);
}

#[test]
fn the_flatness_gate_keeps_a_room_of_planes() {
    use lio_core::flat::{PlaneGate, PlaneOptions};
    let mut cfg = room_config();
    cfg.plane = PlaneOptions {
        gate: Some(PlaneGate {
            max_thickness_ratio: 0.25,
            min_width: 0.05,
        }),
        ..PlaneOptions::default()
    };
    let (outs, _) = walk(cfg, false);
    let (mut candidates, mut kept) = (0, 0);
    for o in outs.iter().filter(|o| o.kind == FrameKind::Updated) {
        assert_eq!(o.plane.kept(), o.effective_features);
        candidates += o.plane.candidates;
        kept += o.plane.kept();
    }
    // What the gate leaves out is counted at every iteration, not only where the neighbours were
    // searched again: the candidates are about as many as the matches of the plain run.
    let (plain, _) = walk(room_config(), false);
    let plain: usize = plain.iter().map(|o| o.effective_features).sum();
    eprintln!("{candidates} candidates with the gate, {plain} matches without");
    assert!(
        (candidates as f64 / plain as f64 - 1.0).abs() < 0.05,
        "{candidates} candidates with the gate, {plain} matches without"
    );
    let share = kept as f64 / candidates as f64;
    eprintln!(
        "gate 0.25, 0.05 m in the room: {kept} of {candidates} kept ({share:.3}), worst end pose {:.1} mm",
        worst_end_pose(&outs) * 1e3
    );
    assert!(
        share > 0.6,
        "a room of planes lost {:.0} % of its matches",
        (1.0 - share) * 100.0
    );
    assert!(worst_end_pose(&outs) < 0.03);
}

#[test]
fn the_random_drop_takes_its_share_of_the_matches() {
    use lio_core::flat::PlaneOptions;
    let mut cfg = room_config();
    cfg.plane = PlaneOptions {
        random_drop: 0.5,
        random_seed: 1,
        ..PlaneOptions::default()
    };
    let (outs, _) = walk(cfg.clone(), false);
    let (mut candidates, mut dropped) = (0, 0);
    for o in outs.iter().filter(|o| o.kind == FrameKind::Updated) {
        assert_eq!(o.plane.kept(), o.effective_features);
        candidates += o.plane.candidates;
        dropped += o.plane.dropped;
    }
    let share = dropped as f64 / candidates as f64;
    assert!((0.48..0.52).contains(&share), "dropped {share:.3}");
    let (again, _) = walk(cfg, false);
    assert!(
        outs.iter()
            .zip(&again)
            .all(|(a, b)| a.state.pos == b.state.pos)
    );
    assert!(worst_end_pose(&outs) < 0.03);
}

#[test]
fn the_spread_weight_weights_and_still_tracks() {
    use lio_core::flat::PlaneOptions;
    let mut cfg = room_config();
    cfg.plane = PlaneOptions {
        spread_weight: 1.0,
        ..PlaneOptions::default()
    };
    let (outs, _) = walk(cfg, false);
    let (mut kept, mut weight) = (0, 0.0);
    for o in outs.iter().filter(|o| o.kind == FrameKind::Updated) {
        kept += o.plane.kept();
        weight += o.plane.weight_sum;
    }
    let mean = weight / kept as f64;
    eprintln!(
        "spread weight 1 in the room: mean weight {mean:.3}, worst end pose {:.1} mm",
        worst_end_pose(&outs) * 1e3
    );
    assert!(mean > 0.3 && mean < 1.0, "mean weight {mean:.3}");
    assert!(worst_end_pose(&outs) < 0.03);
}

/// The room walked with the level hold on, given in each of its two ways: the hold begins from
/// the two seconds of standing, takes the accelerometer's readings while the sensor swings about,
/// agrees with the filter's own gravity, and the path is the room's as before.
#[test]
fn the_level_hold_begins_from_standing_and_keeps_the_room() {
    use lio_core::level::{Give, LevelHold};
    let (plain, lio) = walk_lio(room_config(), false);
    assert!(
        lio.level_report().is_none(),
        "the hold is off unless asked for"
    );
    let ends = |outs: &[FrameOutput]| outs.last().map(|o| (o.state.pos, o.state.rot));
    let mut seen = vec![ends(&plain)];
    for give in [Give::Apart, Give::Joint] {
        let mut cfg = room_config();
        cfg.level = Some(LevelHold {
            stand: 1.5,
            give,
            ..LevelHold::default()
        });
        let (outs, lio) = walk_lio(cfg, false);
        let r = lio.level_report().expect("a report with the hold on");
        let (t0, t1) = r.stand.expect("the hold began");
        eprintln!(
            "level hold {give:?}: stood {t0:.3} to {t1:.3} s, {} frames, {} of {} readings taken, \
             {:.2} mrad from the filter's gravity, worst end pose {:.1} mm (plain {:.1} mm)",
            r.frames,
            r.accepted,
            r.judged,
            r.against_gravity * 1e3,
            worst_end_pose(&outs) * 1e3,
            worst_end_pose(&plain) * 1e3
        );
        assert!(t0 <= 0.2 && t1 <= STILL, "stood from {t0} to {t1}");
        assert!(r.bias.norm() < 1e-6 && r.restarts == 0);
        let updated = outs.iter().filter(|o| o.kind == FrameKind::Updated).count();
        assert!(
            r.frames + 20 >= updated && r.frames <= outs.len(),
            "{} of {updated}",
            r.frames
        );
        assert!(
            r.accepted * 10 >= r.judged * 9,
            "{} of {} readings taken",
            r.accepted,
            r.judged
        );
        assert!(
            r.against_gravity < 5e-3,
            "{} rad from the filter's gravity",
            r.against_gravity
        );
        assert!(worst_end_pose(&outs) < 0.03);
        // The level of the poses: with the hold it is the true one more nearly than without.
        let level = |outs: &[FrameOutput]| {
            let up = Vec3::new(0.0, 0.0, 1.0);
            let off = outs
                .iter()
                .filter(|o| o.kind == FrameKind::Updated && o.lidar_end_time > 3.0)
                .map(|o| {
                    let seen = o.state.rot.conjugate().rotate(&up);
                    seen.cross(&imu_pose(o.lidar_end_time).1.conjugate().rotate(&up))
                        .norm()
                });
            let (mut worst, mut sum, mut n) = (0.0f64, 0.0, 0.0);
            for v in off {
                worst = worst.max(v);
                sum += v * v;
                n += 1.0;
            }
            (worst, (sum / n).sqrt())
        };
        let ((held_worst, held_rms), (plain_worst, plain_rms)) = (level(&outs), level(&plain));
        eprintln!(
            "level off the true one after 3 s, mrad: held worst {:.3} rms {:.3}; plain worst {:.3} rms {:.3}",
            held_worst * 1e3,
            held_rms * 1e3,
            plain_worst * 1e3,
            plain_rms * 1e3
        );
        assert!(held_worst < 3e-3, "level off by {held_worst} rad");
        // The hold reaches the update, and each way of giving it is a different update: no two
        // of the three walks end on the same bits.
        assert!(
            !seen.contains(&ends(&outs)),
            "{give:?} ends as a walk before it did"
        );
        seen.push(ends(&outs));
    }
}

/// How far two walks of the room part at their worst (m).
fn worst_apart(a: &[FrameOutput], b: &[FrameOutput]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x.state.pos - y.state.pos).norm())
        .fold(0.0, f64::max)
}

#[test]
fn the_weight_scope_narrows_the_incidence_weight() {
    use lio_core::scope::WeightScope;
    let (plain, _) = walk(room_config(), false);
    let weighted = |scope: WeightScope| {
        let mut cfg = room_config();
        cfg.incidence_weight = 2.0;
        cfg.incidence_scope = scope;
        walk(cfg, false).0
    };
    let whole = weighted(WeightScope::default());
    assert!(
        worst_apart(&plain, &whole) > 1e-6,
        "the weight moved nothing"
    );
    // A scope that takes every match in is the weight itself, one that takes none in is FAST-LIO:
    // both to rounding, as the scoped rows are multiplied in another order.
    let all_in = weighted(WeightScope {
        within_range: Some(1e9),
        ..WeightScope::default()
    });
    assert!(worst_apart(&whole, &all_in) < 1e-6);
    let none_in = weighted(WeightScope {
        beyond_range: Some(1e9),
        ..WeightScope::default()
    });
    assert!(worst_apart(&plain, &none_in) < 1e-6);
    // A lever length beyond every lever leaves every weight at 1: FAST-LIO, to rounding.
    let no_lever = weighted(WeightScope {
        lever: Some(1e12),
        ..WeightScope::default()
    });
    assert!(worst_apart(&plain, &no_lever) < 1e-6);
    // Each narrower form is a path of its own, still on the true one, and the same made twice.
    let forms = [
        WeightScope {
            level_within_deg: Some(30.0),
            ..WeightScope::default()
        },
        WeightScope {
            steep_beyond_deg: Some(30.0),
            ..WeightScope::default()
        },
        WeightScope {
            beyond_range: Some(3.0),
            ..WeightScope::default()
        },
        WeightScope {
            within_range: Some(3.0),
            ..WeightScope::default()
        },
        WeightScope {
            same_total: true,
            ..WeightScope::default()
        },
        WeightScope {
            deal: Some(1),
            ..WeightScope::default()
        },
        WeightScope {
            lever: Some(2.0),
            ..WeightScope::default()
        },
    ];
    for scope in forms {
        let outs = weighted(scope);
        assert!(worst_apart(&plain, &outs) > 1e-7, "{scope:?} is FAST-LIO");
        assert!(
            worst_apart(&whole, &outs) > 1e-7,
            "{scope:?} is the whole weight"
        );
        assert!(worst_end_pose(&outs) < 0.03, "{scope:?}");
        assert_eq!(worst_apart(&outs, &weighted(scope)), 0.0, "{scope:?}");
    }
}

#[test]
fn one_weight_for_every_match_is_its_own_path_and_one_is_fast_lio() {
    let (plain, _) = walk(room_config(), false);
    let mut cfg = room_config();
    cfg.match_weight = 1.0;
    assert_eq!(worst_apart(&plain, &walk(cfg.clone(), false).0), 0.0);
    cfg.match_weight = 0.25;
    let outs = walk(cfg, false).0;
    assert!(worst_apart(&plain, &outs) > 1e-7);
    assert!(worst_end_pose(&outs) < 0.03);
}

#[test]
fn the_residual_weight_is_its_own_path_and_a_wide_scale_is_fast_lio() {
    use lio_core::residual::{Falloff, ResidualWeight};
    let (plain, _) = walk(room_config(), false);
    let weighted = |falloff, scale| {
        let mut cfg = room_config();
        cfg.residual_weight = Some(ResidualWeight { falloff, scale });
        walk(cfg, false).0
    };
    for (falloff, scale) in [(Falloff::GemanMcClure, 0.04), (Falloff::Tukey, 0.06)] {
        // A scale beyond every distance leaves every weight at 1: FAST-LIO, to rounding.
        assert!(worst_apart(&plain, &weighted(falloff, 1e9)) < 1e-6);
        let outs = weighted(falloff, scale);
        assert!(
            worst_apart(&plain, &outs) > 1e-7,
            "{falloff:?} moved nothing"
        );
        assert!(worst_end_pose(&outs) < 0.03, "{falloff:?}");
        assert_eq!(worst_apart(&outs, &weighted(falloff, scale)), 0.0);
    }
}

#[test]
fn the_nearer_view_is_its_own_path_and_leaves_what_is_near_to_fast_lio() {
    use lio_core::nearer::NearerView;
    let (plain, _) = walk(room_config(), false);
    let ruled = |beyond, ratio, reach| {
        let mut cfg = room_config();
        cfg.nearer_view = Some(NearerView {
            beyond,
            ratio,
            reach,
        });
        walk(cfg, false).0
    };
    // Nothing lies beyond 1 km, so no view counts as nearer: FAST-LIO but for the order in which a
    // frame's points enter the map, a fraction of a millimetre here.
    let idle = worst_apart(&plain, &ruled(1000.0, 0.75, 0.25));
    assert!(idle < 1e-3, "{idle}");
    for reach in [0.0, 0.25] {
        let outs = ruled(0.0, 0.75, reach);
        assert!(worst_apart(&plain, &outs) > 1e-7, "{reach} moved nothing");
        assert!(worst_end_pose(&outs) < 0.03, "{reach}");
        assert_eq!(worst_apart(&outs, &ruled(0.0, 0.75, reach)), 0.0);
    }
}

#[test]
fn the_match_log_holds_each_plane_normal() {
    let mut lio = Lio::new(room_config());
    lio.match_log = Some(Vec::new());
    for i in 0..=(FRAMES as f64 * FRAME * IMU_RATE) as usize + 2 {
        lio.push_imu(imu_sample(i as f64 / IMU_RATE));
    }
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    for k in 0..FRAMES {
        let t0 = k as f64 * FRAME;
        let (raw, _) = scan(t0, &mut rng);
        lio.push_frame(
            t0,
            raw.iter().map(|p| Point {
                x: p.x,
                y: p.y,
                z: p.z,
                intensity: p.intensity,
                curvature: (p.dt * 1000.0) as f32,
            }),
        );
        lio.step();
    }
    let log = lio.match_log.as_ref().unwrap();
    let kept: Vec<_> = log
        .iter()
        .filter(|r| matches!(r.outcome, lio_core::flat::Outcome::Judged(_)))
        .collect();
    assert!(kept.len() > 100);
    for r in kept {
        let n = r.normal.map(f64::from);
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-3, "normal of length {len}");
    }
}

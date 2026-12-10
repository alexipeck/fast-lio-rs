//! FAST-LIO's IMU front end, `ImuProcess` in `src/IMU_Processing.hpp`:
//! initialisation over the first frames, then per frame the forward
//! propagation at every IMU sample (the frame's motion timeline) and the
//! backward motion compensation of each point into the end-of-frame body.

use rayon::prelude::*;

use crate::esekf::Esekf;
use crate::imu_init::{G_M_S2, ImuInit, ImuMeasurement};
use crate::mat::{Mat3, Vec3};
use crate::point::Point;
use crate::process::{Input, ProcessNoise, process_noise_cov};
use crate::so3;
use crate::state::State;

/// One LiDAR frame and the IMU samples that cover it (`MeasureGroup`).
#[derive(Clone, Debug, Default)]
pub struct MeasureGroup {
    pub lidar_beg_time: f64,
    pub lidar_end_time: f64,
    /// Points with `curvature` = time since `lidar_beg_time`, in ms.
    pub lidar: Vec<Point>,
    pub imu: Vec<ImuMeasurement>,
}

/// The state at one IMU sample of a frame (`Pose6D`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimelinePose {
    /// Seconds since `lidar_beg_time`.
    pub offset_time: f64,
    /// Acceleration in the world frame, gravity included.
    pub acc: Vec3,
    /// Bias-corrected angular rate in the body frame.
    pub gyr: Vec3,
    pub vel: Vec3,
    pub pos: Vec3,
    pub rot: Mat3,
}

/// A frame's motion timeline: the IMU-rate poses and the propagated state at
/// the frame's end, before the LiDAR correction.
#[derive(Clone, Debug)]
pub struct Timeline {
    pub lidar_beg_time: f64,
    pub poses: Vec<TimelinePose>,
    pub end_state: State,
    /// Where the first pose really is: the previous frame's end, in seconds since
    /// `lidar_beg_time` (FAST-LIO labels it 0; it is a few µs earlier).
    pub start_offset: f64,
    /// The frame's end (`end_state`'s time), in seconds since `lidar_beg_time`.
    pub end_offset: f64,
}

/// `Exp(ang_vel, dt)` from `include/so3_math.h`: Rodrigues' formula, identity
/// below 1e-7 rad/s.
pub fn exp_rate(ang_vel: &Vec3, dt: f64) -> Mat3 {
    let norm = ang_vel.norm();
    if norm > 0.0000001 {
        let k = (*ang_vel / norm).hat();
        let r_ang = norm * dt;
        // One sincos call, as GCC emits for FAST-LIO's adjacent sin and cos.
        let (sin, cos) = r_ang.sin_cos();
        Mat3::identity() + k * sin + k * (1.0 - cos) * k
    } else {
        Mat3::identity()
    }
}

#[derive(Clone, Debug)]
pub struct ImuProcess {
    q: ProcessNoise,
    cov_acc: Vec3,
    cov_gyr: Vec3,
    cov_acc_scale: Vec3,
    cov_gyr_scale: Vec3,
    cov_bias_gyr: Vec3,
    cov_bias_acc: Vec3,
    lidar_t_wrt_imu: Vec3,
    lidar_r_wrt_imu: Mat3,
    init: ImuInit,
    imu_need_init: bool,
    last_imu: ImuMeasurement,
    angvel_last: Vec3,
    acc_s_last: Vec3,
    last_lidar_end_time: f64,
}

impl ImuProcess {
    pub fn new(
        lidar_t_wrt_imu: Vec3,
        lidar_r_wrt_imu: Mat3,
        gyr_cov: f64,
        acc_cov: f64,
        b_gyr_cov: f64,
        b_acc_cov: f64,
    ) -> Self {
        let c = |v: f64| Vec3::new(v, v, v);
        Self {
            q: process_noise_cov(),
            cov_acc: c(0.1),
            cov_gyr: c(0.1),
            cov_acc_scale: c(acc_cov),
            cov_gyr_scale: c(gyr_cov),
            cov_bias_gyr: c(b_gyr_cov),
            cov_bias_acc: c(b_acc_cov),
            lidar_t_wrt_imu,
            lidar_r_wrt_imu,
            init: ImuInit::default(),
            imu_need_init: true,
            last_imu: ImuMeasurement {
                t: 0.0,
                acc: Vec3::zeros(),
                gyro: Vec3::zeros(),
            },
            angvel_last: Vec3::zeros(),
            acc_s_last: Vec3::zeros(),
            last_lidar_end_time: 0.0,
        }
    }

    pub fn initialised(&self) -> bool {
        !self.imu_need_init
    }

    /// `Process`. While initialising, returns `None`. Afterwards it propagates
    /// `kf` to the frame's end and returns the frame's points compensated into
    /// the end-of-frame LiDAR frame (sorted by time), with the timeline used.
    pub fn process(
        &mut self,
        meas: &MeasureGroup,
        kf: &mut Esekf,
    ) -> Option<(Vec<Point>, Timeline)> {
        let last = *meas.imu.last()?;
        if self.imu_need_init {
            let done = self.init.feed(
                &meas.imu,
                meas.lidar_beg_time,
                kf,
                &self.lidar_t_wrt_imu,
                &self.lidar_r_wrt_imu,
            );
            self.last_imu = last;
            if done {
                self.imu_need_init = false;
                self.cov_acc = self.cov_acc_scale;
                self.cov_gyr = self.cov_gyr_scale;
            }
            return None;
        }
        Some(self.undistort(meas, kf))
    }

    /// `UndistortPcl`.
    fn undistort(&mut self, meas: &MeasureGroup, kf: &mut Esekf) -> (Vec<Point>, Timeline) {
        let mut v_imu = Vec::with_capacity(meas.imu.len() + 1);
        v_imu.push(self.last_imu);
        v_imu.extend_from_slice(&meas.imu);
        let imu_end_time = v_imu.last().unwrap().t;
        let pcl_beg_time = meas.lidar_beg_time;
        let pcl_end_time = meas.lidar_end_time;

        let mut pcl_out = meas.lidar.clone();
        pcl_out.sort_by(|a, b| a.curvature.total_cmp(&b.curvature));

        let start_offset = self.last_lidar_end_time - pcl_beg_time;
        let mut imu_state = kf.x;
        let mut poses = vec![TimelinePose {
            offset_time: 0.0,
            acc: self.acc_s_last,
            gyr: self.angvel_last,
            vel: imu_state.vel,
            pos: imu_state.pos,
            rot: imu_state.rot.to_matrix(),
        }];

        let mut input = Input::default();
        let mean_acc_norm = self.init.mean_acc().norm();
        for w in v_imu.windows(2) {
            let (head, tail) = (&w[0], &w[1]);
            if tail.t < self.last_lidar_end_time {
                continue;
            }
            let angvel_avr = (head.gyro + tail.gyro) * 0.5;
            let acc_avr = (head.acc + tail.acc) * 0.5 * G_M_S2 / mean_acc_norm;
            let dt = if head.t < self.last_lidar_end_time {
                tail.t - self.last_lidar_end_time
            } else {
                tail.t - head.t
            };
            input.acc = acc_avr;
            input.gyro = angvel_avr;
            for i in 0..3 {
                self.q[(i, i)] = self.cov_gyr[i];
                self.q[(3 + i, 3 + i)] = self.cov_acc[i];
                self.q[(6 + i, 6 + i)] = self.cov_bias_gyr[i];
                self.q[(9 + i, 9 + i)] = self.cov_bias_acc[i];
            }
            kf.predict(dt, &self.q, &input);

            imu_state = kf.x;
            self.angvel_last = angvel_avr - imu_state.bg;
            self.acc_s_last = imu_state.rot.rotate(&(acc_avr - imu_state.ba)) + imu_state.grav.vec;
            poses.push(TimelinePose {
                offset_time: tail.t - pcl_beg_time,
                acc: self.acc_s_last,
                gyr: self.angvel_last,
                vel: imu_state.vel,
                pos: imu_state.pos,
                rot: imu_state.rot.to_matrix(),
            });
        }

        // Predict to the frame's end. FAST-LIO takes |pcl_end - imu_end|, so it
        // always steps forward.
        let note = if pcl_end_time > imu_end_time {
            1.0
        } else {
            -1.0
        };
        let dt = note * (pcl_end_time - imu_end_time);
        kf.predict(dt, &self.q, &input);
        imu_state = kf.x;
        self.last_imu = *meas.imu.last().unwrap();
        self.last_lidar_end_time = pcl_end_time;

        compensate(&mut pcl_out, &poses, &imu_state);
        (
            pcl_out,
            Timeline {
                lidar_beg_time: pcl_beg_time,
                poses,
                end_state: imu_state,
                start_offset,
                end_offset: pcl_end_time - pcl_beg_time,
            },
        )
    }
}

/// The frame's timeline integrated backward from another end-of-frame state `end` (the
/// corrected one, say) through the same IMU readings: the exact inverse of the forward
/// propagation's steps, with `end`'s biases and gravity. With `end` = the timeline's own
/// `end_state` it gives the timeline back (to rounding). The readings are recovered from the
/// timeline (the bias-corrected rate plus the propagated bias; the world acceleration turned
/// back by the pose's attitude, less gravity, plus the bias). Compensating with these poses and
/// `end` re-de-skews a frame with the corrected velocity, attitude, biases and gravity.
pub fn backward_timeline(tl: &Timeline, end: &State) -> Vec<TimelinePose> {
    let n = tl.poses.len();
    let mut out = tl.poses.clone();
    if n < 2 {
        return out;
    }
    let pred = &tl.end_state;
    let g_old = pred.grav.vec;
    let g = end.grav.vec;
    // Segment k (1..n) ends at pose k; reading k-1 of `raw`.
    let raw: Vec<(Vec3, Vec3)> = tl.poses[1..]
        .iter()
        .map(|p| {
            (
                p.gyr + pred.bg,
                p.rot.transpose() * (p.acc - g_old) + pred.ba,
            )
        })
        .collect();
    let (mut rot, mut vel, mut pos) = (end.rot, end.vel, end.pos);
    // One backward step over `dt` with reading (w, a): the inverse of `oplus` with `get_f`.
    let step =
        |rot: &mut so3::Quat, vel: &mut Vec3, pos: &mut Vec3, w: &Vec3, a: &Vec3, dt: f64| {
            *rot = *rot * so3::exp(&(*w - end.bg), -dt);
            *vel -= (rot.rotate(&(*a - end.ba)) + g) * dt;
            *pos -= *vel * dt;
        };
    let (w, a) = raw[n - 2];
    let dt = (tl.end_offset - tl.poses[n - 1].offset_time).abs();
    step(&mut rot, &mut vel, &mut pos, &w, &a, dt);
    for k in (1..n).rev() {
        let p = &mut out[k];
        let (w, a) = raw[k - 1];
        p.rot = rot.to_matrix();
        p.vel = vel;
        p.pos = pos;
        p.gyr = w - end.bg;
        p.acc = rot.rotate(&(a - end.ba)) + g;
        let head = if k == 1 {
            tl.start_offset
        } else {
            tl.poses[k - 1].offset_time
        };
        step(
            &mut rot,
            &mut vel,
            &mut pos,
            &w,
            &a,
            tl.poses[k].offset_time - head,
        );
    }
    out[0].rot = rot.to_matrix();
    out[0].vel = vel;
    out[0].pos = pos;
    out
}

/// One point compensated into the end-of-frame LiDAR frame as [`compensate`] moves it: by the
/// segment whose head is the last pose before the point's time; a point not later than the
/// first pose stays as it is. (`compensate` moves only the frame's first point differently,
/// once per segment it is later than.)
pub fn deskew_one(p: &mut Point, poses: &[TimelinePose], end: &State) {
    let t = f64::from(p.curvature) / 1000.0;
    let k = poses.partition_point(|q| q.offset_time < t);
    if k == 0 || poses.len() < 2 {
        return;
    }
    let k = k.min(poses.len() - 1);
    compensate_point(p, &poses[k - 1], &poses[k], end);
}

/// The backward compensation loop of `UndistortPcl`. The C++ walks the points
/// back from the newest: each segment's points use its head pose, and points
/// not later than the first pose stay as they are. Once the walk reaches the
/// first point it stays there, so that point is compensated again for every
/// earlier segment whose head it is later than.
///
/// The walk is replayed here on times alone, to find the segment, or for the
/// first point the segments, each point gets. Every point is then compensated
/// on its own, in parallel, with the same arithmetic in the same order.
pub fn compensate(pcl: &mut [Point], poses: &[TimelinePose], end: &State) {
    if pcl.is_empty() {
        return;
    }
    // Tail pose of each point's segment; 0 leaves the point as it is.
    let mut segment = vec![0usize; pcl.len()];
    let mut first_again = Vec::new();
    let mut i = pcl.len() - 1;
    for k in (1..poses.len()).rev() {
        let head = &poses[k - 1];
        loop {
            if f64::from(pcl[i].curvature) / 1000.0 <= head.offset_time {
                break;
            }
            if i == 0 {
                if segment[0] == 0 {
                    segment[0] = k;
                } else {
                    first_again.push(k);
                }
                break;
            }
            segment[i] = k;
            i -= 1;
        }
    }
    pcl.par_iter_mut()
        .zip(segment.par_iter())
        .filter(|(_, k)| **k > 0)
        .for_each(|(p, &k)| compensate_point(p, &poses[k - 1], &poses[k], end));
    for k in first_again {
        compensate_point(&mut pcl[0], &poses[k - 1], &poses[k], end);
    }
}

/// Moves one point, measured during the segment from `head` to `tail`, into
/// the end-of-frame LiDAR frame.
fn compensate_point(p: &mut Point, head: &TimelinePose, tail: &TimelinePose, end: &State) {
    let dt = f64::from(p.curvature) / 1000.0 - head.offset_time;
    let r_i = head.rot * exp_rate(&tail.gyr, dt);
    let p_i = Vec3::new(f64::from(p.x), f64::from(p.y), f64::from(p.z));
    let t_ei = head.pos + head.vel * dt + tail.acc * 0.5 * dt * dt - end.pos;
    let in_imu = end.offset_r_l_i.rotate(&p_i) + end.offset_t_l_i;
    let world_rel = r_i * in_imu + t_ei;
    let p_c = end
        .offset_r_l_i
        .conjugate()
        .rotate(&(end.rot.conjugate().rotate(&world_rel) - end.offset_t_l_i));
    p.x = p_c[0] as f32;
    p.y = p_c[1] as f32;
    p.z = p_c[2] as f32;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::so3;

    /// The C++ loop as written, one point after another.
    fn compensate_serial(pcl: &mut [Point], poses: &[TimelinePose], end: &State) {
        if pcl.is_empty() {
            return;
        }
        let mut i = pcl.len() - 1;
        for k in (1..poses.len()).rev() {
            loop {
                if f64::from(pcl[i].curvature) / 1000.0 <= poses[k - 1].offset_time {
                    break;
                }
                compensate_point(&mut pcl[i], &poses[k - 1], &poses[k], end);
                if i == 0 {
                    break;
                }
                i -= 1;
            }
        }
    }

    /// xorshift64, uniform in [-1, 1).
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        }

        fn vec(&mut self, scale: f64) -> Vec3 {
            Vec3::new(self.next(), self.next(), self.next()) * scale
        }
    }

    /// Integrating back from the propagated end state gives the forward timeline back, and
    /// compensating with it the same points; a different end velocity bends the frame by the
    /// velocity difference times each point's time to the end.
    #[test]
    fn backward_timeline_inverts_the_propagation() {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        let mut imu = ImuProcess::new(Vec3::zeros(), Mat3::identity(), 0.1, 0.1, 1e-4, 1e-4);
        imu.imu_need_init = false;
        imu.last_lidar_end_time = 9.999_997;
        imu.last_imu = ImuMeasurement {
            t: 9.998,
            acc: Vec3::new(0.0, 0.0, -1.0) + rng.vec(0.1),
            gyro: rng.vec(0.5),
        };
        let mut kf = Esekf::default();
        kf.x.vel = rng.vec(1.0);
        kf.x.pos = rng.vec(5.0);
        kf.x.rot = so3::exp(&rng.vec(1.0), 1.0);
        kf.x.bg = rng.vec(0.01);
        kf.x.ba = rng.vec(0.05);
        let meas = MeasureGroup {
            lidar_beg_time: 10.0,
            lidar_end_time: 10.0998,
            lidar: (0..3000)
                .map(|j| {
                    let v = rng.vec(20.0);
                    Point {
                        curvature: (0.01 + f64::from(j) * 0.0333) as f32,
                        ..Point::new(v[0] as f32, v[1] as f32, v[2] as f32)
                    }
                })
                .collect(),
            imu: (1..=20)
                .map(|k| ImuMeasurement {
                    t: 9.998 + f64::from(k) * 0.005,
                    acc: Vec3::new(0.0, 0.0, -1.0) + rng.vec(0.1),
                    gyro: rng.vec(0.5),
                })
                .collect(),
        };
        let (pts, tl) = imu.undistort(&meas, &mut kf);
        let back = backward_timeline(&tl, &tl.end_state);
        for (a, b) in back.iter().zip(&tl.poses) {
            assert!((a.pos - b.pos).norm() < 1e-9 && (a.vel - b.vel).norm() < 1e-9);
            assert!((a.rot - b.rot).trace().abs() < 1e-9 && (a.acc - b.acc).norm() < 1e-9);
        }
        let mut again = meas.lidar.clone();
        again.sort_by(|a, b| a.curvature.total_cmp(&b.curvature));
        let raw = again.clone();
        compensate(&mut again, &back, &tl.end_state);
        for (a, b) in again.iter().zip(&pts) {
            assert!(
                (a.x - b.x).abs() < 2e-5 && (a.y - b.y).abs() < 2e-5 && (a.z - b.z).abs() < 2e-5
            );
        }
        for (r, a) in raw.iter().zip(&pts).skip(1) {
            let mut one = *r;
            deskew_one(&mut one, &tl.poses, &tl.end_state);
            assert_eq!((one.x, one.y, one.z), (a.x, a.y, a.z));
        }
        // End velocity off by dv: a point tau before the end moves by -Rᵀ·dv·tau.
        let dv = Vec3::new(0.1, -0.05, 0.02);
        let mut end = tl.end_state;
        end.vel += dv;
        let bent = backward_timeline(&tl, &end);
        let mut moved = raw.clone();
        compensate(&mut moved, &bent, &end);
        for (m, (a, r)) in moved.iter().zip(pts.iter().zip(&raw)).skip(1) {
            let tau = tl.end_offset - f64::from(r.curvature) / 1000.0;
            let want = end.rot.conjugate().rotate(&(dv * -tau));
            let got = Vec3::new(
                f64::from(m.x - a.x),
                f64::from(m.y - a.y),
                f64::from(m.z - a.z),
            );
            assert!((got - want).norm() < 1e-4, "{got:?} vs {want:?}");
        }
    }

    #[test]
    fn parallel_compensation_matches_the_serial_walk() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let end = State {
            pos: rng.vec(2.0),
            rot: so3::exp(&rng.vec(1.0), 1.0),
            offset_r_l_i: so3::exp(&rng.vec(1.0), 1.0),
            offset_t_l_i: rng.vec(0.1),
            ..State::default()
        };
        // Pose offsets in ms, and the first point's time in ms.
        let cases: [(&[f64], f64); 5] = [
            // A usual frame: the first point at the start.
            (&[0.0, 5.0, 10.0, 15.0], 0.0),
            // The first point is later than three poses, so the C++ loop
            // compensates it three times.
            (&[0.0, 0.002, 0.004, 5.0], 1.0),
            // An IMU sample just before the frame start.
            (&[0.0, -1.0, 4.0, 9.0], 0.5),
            // A single pose: nothing moves.
            (&[0.0], 0.0),
            // Points before the first pose stay as they are.
            (&[0.0, 5.0], -1.0),
        ];
        for (offsets_ms, first_ms) in cases {
            let poses: Vec<TimelinePose> = offsets_ms
                .iter()
                .map(|ms| TimelinePose {
                    offset_time: ms / 1000.0,
                    acc: rng.vec(3.0),
                    gyr: rng.vec(2.0),
                    vel: rng.vec(1.0),
                    pos: rng.vec(1.0),
                    rot: so3::exp(&rng.vec(1.0), 1.0).to_matrix(),
                })
                .collect();
            let mut points: Vec<Point> = (0..2000)
                .map(|j| {
                    let v = rng.vec(20.0);
                    Point {
                        curvature: (first_ms + f64::from(j) * 0.01) as f32,
                        ..Point::new(v[0] as f32, v[1] as f32, v[2] as f32)
                    }
                })
                .collect();
            let mut serial = points.clone();
            compensate_serial(&mut serial, &poses, &end);
            compensate(&mut points, &poses, &end);
            for (a, b) in points.iter().zip(&serial) {
                for (u, v) in [(a.x, b.x), (a.y, b.y), (a.z, b.z)] {
                    assert_eq!(u.to_bits(), v.to_bits(), "{offsets_ms:?}");
                }
            }
        }
    }
}

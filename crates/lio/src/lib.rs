//! The feeder stage: JT128 UDP payloads in, per-point rays and the corrected
//! path out.
//!
//! [`Pipeline`] chains the `jt128` decoder, FAST-LIO (`lio-core`) and the ray
//! computation. Embed it in a processing pipeline by pushing each UDP payload
//! as it arrives; every completed frame comes back with one ray per raw point.
//!
//! The stages can also run on separate threads: a [`Decoder`] turns payloads
//! into [`Event`]s, an [`Estimator`] runs FAST-LIO on those events in order,
//! and [`Processed::rays`] computes each finished frame's rays. The results
//! are the same either way.

use std::collections::VecDeque;
use std::io::{self, Write};
use std::time::{Duration, Instant};

use jt128::{AngleCorrection, Decoder, DecoderConfig, Event, Firetimes, ReturnName};
use lio_core::imu_init::ImuMeasurement;
use lio_core::lio::{FrameKind, FrameOutput, Lio, LioConfig};
use lio_core::mat::Vec3;
use lio_core::point::Point;
use lio_core::rays::{RawPoint, Ray, frame_rays};

/// FAST-LIO's Mid-360 settings with the JT128's values where they differ,
/// measured on the first capture (docs/plan.md, 2026-10-29): `blind` 1.0 m and
/// 0.25 m voxels. The identity extrinsic stays: with the unit's own angle
/// file, the IMU's axes are the LiDAR's. These are the `lio` binary's defaults.
pub fn jt128_config() -> LioConfig {
    LioConfig {
        blind: 1.0,
        filter_size_surf: 0.25,
        filter_size_map: 0.25,
        ..LioConfig::default()
    }
}

/// One processed frame.
#[derive(Clone, Debug)]
pub struct FrameResult {
    pub output: FrameOutput,
    /// One ray per raw point of the frame, in the decoder's point order.
    pub rays: Vec<Ray>,
}

pub struct Pipeline {
    decoder: Decoder,
    estimator: Estimator,
    events: Vec<Event>,
}

impl Pipeline {
    /// `firetimes` is the JT128 firing table. With `None` the decoder gives every point its
    /// packet's time and leaves the firing delay out of its bearing: the `lio` program refuses
    /// to run that way, and `None` is here only for comparing with such a decode.
    pub fn new(
        angles: &AngleCorrection,
        firetimes: Option<&Firetimes>,
        decoder: DecoderConfig,
        lio: LioConfig,
    ) -> Self {
        Self {
            decoder: Decoder::new(angles, firetimes, decoder),
            estimator: Estimator::new(lio),
            events: Vec::new(),
        }
    }

    /// See [`Estimator::dump_input_to`].
    pub fn dump_input_to(&mut self, w: Box<dyn Write + Send>) {
        self.estimator.dump_input_to(w);
    }

    pub fn decoder_stats(&self) -> &jt128::DecoderStats {
        &self.decoder.stats
    }

    pub fn lio(&self) -> &Lio {
        self.estimator.lio()
    }

    pub fn lio_mut(&mut self) -> &mut Lio {
        self.estimator.lio_mut()
    }

    /// Feeds one UDP payload. Frames completed by it are appended to `out`.
    pub fn push_packet(
        &mut self,
        payload: &[u8],
        out: &mut Vec<FrameResult>,
    ) -> Result<(), jt128::packet::PacketError> {
        self.decoder.push(payload, &mut self.events)?;
        self.drain(out);
        Ok(())
    }

    /// Ends the stream: the frame in progress is decoded and processed if the
    /// IMU already covers it.
    pub fn finish(&mut self, out: &mut Vec<FrameResult>) {
        self.decoder.flush(&mut self.events);
        self.drain(out);
    }

    fn drain(&mut self, out: &mut Vec<FrameResult>) {
        for event in self.events.drain(..) {
            self.estimator.push_event(event, out);
        }
    }
}

/// A frame FAST-LIO has finished, before its rays are computed.
pub struct Processed {
    pub output: FrameOutput,
    frame: jt128::Frame,
}

impl Processed {
    /// Computes one ray per raw point of the frame. Each ray keeps its point's time, strength
    /// (`intensity`), laser (`channel`) and place among its shot's returns (`echo`, for
    /// [`jt128::Echo::from_byte`]); the decoder's confidence byte is not carried. In a two-return
    /// recording both returns get a ray.
    pub fn rays(self) -> FrameResult {
        let Self { output, frame } = self;
        debug_assert_eq!(frame.t0, output.lidar_beg_time);
        let raw: Vec<RawPoint> = frame
            .points
            .iter()
            .map(|p| RawPoint {
                x: p.x,
                y: p.y,
                z: p.z,
                dt: f64::from(p.dt_ms) / 1000.0,
                range: p.range,
                intensity: p.intensity,
                channel: p.channel,
                echo: p.echo.to_byte(),
            })
            .collect();
        let mut rays = Vec::with_capacity(raw.len());
        frame_rays(
            &raw,
            frame.t0,
            output.timeline.as_ref(),
            &output.state,
            &mut rays,
        );
        FrameResult { output, rays }
    }
}

/// FAST-LIO on decoder events: events in, finished frames out.
pub struct Estimator {
    lio: Lio,
    /// Frames pushed and not yet given out, in order.
    pending: VecDeque<jt128::Frame>,
    lost_frames: usize,
    path_return: Option<ReturnName>,
    input_dump: Option<Box<dyn Write + Send>>,
    busy: Duration,
    processed: Vec<Processed>,
}

impl Estimator {
    pub fn new(lio: LioConfig) -> Self {
        Self {
            lio: Lio::new(lio),
            pending: VecDeque::new(),
            lost_frames: 0,
            path_return: None,
            input_dump: None,
            busy: Duration::ZERO,
            processed: Vec::new(),
        }
    }

    /// Which return of a shot with two FAST-LIO is given: it expects one a beam. `None` (the
    /// default) is the one the recording's return mode names first, whose name always holds
    /// ([`jt128::echo`]). A name the recording does not hold leaves out every shot with two
    /// different returns. Single-return recordings are not affected.
    pub fn set_path_return(&mut self, pick: Option<ReturnName>) {
        self.path_return = pick;
    }

    /// Frames FAST-LIO threw away unprocessed: it empties its buffer when a frame begins before
    /// the last one, that is, when the scanner's clock steps back.
    pub fn lost_frames(&self) -> usize {
        self.lost_frames
    }

    /// Time spent so far in FAST-LIO, rays excluded.
    pub fn busy(&self) -> Duration {
        self.busy
    }

    /// Records exactly what FAST-LIO is fed, for replaying through the C++
    /// reference (`fixtures/src/run_fastlio.cpp`). Little-endian events: tag 1
    /// is an IMU sample (`f64` t, acc×3, gyro×3); tag 2 is a preprocessed frame
    /// (`f64` begin time, `u32` count, then `f32` x, y, z, intensity and
    /// curvature per point).
    pub fn dump_input_to(&mut self, w: Box<dyn Write + Send>) {
        self.input_dump = Some(w);
    }

    pub fn lio(&self) -> &Lio {
        &self.lio
    }

    pub fn lio_mut(&mut self) -> &mut Lio {
        &mut self.lio
    }

    /// Feeds one decoder event. Frames it completes are appended to `out`,
    /// with their rays.
    pub fn push_event(&mut self, event: Event, out: &mut Vec<FrameResult>) {
        let mut done = std::mem::take(&mut self.processed);
        self.process(event, &mut done);
        out.extend(done.drain(..).map(Processed::rays));
        self.processed = done;
    }

    /// Feeds one decoder event. Frames it completes are appended to `out`;
    /// their rays are left to [`Processed::rays`].
    pub fn process(&mut self, event: Event, out: &mut Vec<Processed>) {
        let t = Instant::now();
        match event {
            Event::Imu(s) => {
                if let Some(w) = self.input_dump.as_mut() {
                    let mut rec = vec![1u8];
                    for v in std::iter::once(s.t).chain(s.acc).chain(s.gyro) {
                        rec.extend_from_slice(&v.to_le_bytes());
                    }
                    w.write_all(&rec).expect("input dump write failed");
                }
                self.lio.push_imu(ImuMeasurement {
                    t: s.t,
                    acc: Vec3::from_array(s.acc),
                    gyro: Vec3::from_array(s.gyro),
                });
            }
            Event::Frame(f) => {
                let pick = self.path_return;
                let points = f.points.iter().filter(|p| p.echo.is(pick)).map(|p| Point {
                    x: p.x,
                    y: p.y,
                    z: p.z,
                    intensity: p.intensity,
                    curvature: p.dt_ms,
                });
                let kept = self.lio.preprocess(points);
                if let Some(w) = self.input_dump.as_mut() {
                    let mut rec = vec![2u8];
                    rec.extend_from_slice(&f.t0.to_le_bytes());
                    rec.extend_from_slice(&(kept.len() as u32).to_le_bytes());
                    for p in &kept {
                        for v in [p.x, p.y, p.z, p.intensity, p.curvature] {
                            rec.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    w.write_all(&rec).expect("input dump write failed");
                }
                self.lio.push_preprocessed_frame(f.t0, kept);
                self.pending.push_back(f);
            }
        }
        for output in self.lio.step() {
            // By time, not by turn: after a step back in time some never come out.
            let at = self
                .pending
                .iter()
                .position(|f| f.t0 == output.lidar_beg_time)
                .expect("every processed frame was pushed");
            self.lost_frames += at;
            let frame = self.pending.drain(..=at).next_back().expect("at least one");
            out.push(Processed { output, frame });
        }
        self.busy += t.elapsed();
    }
}

/// The LiDAR pose (position, quaternion w,x,y,z) at a frame's end.
pub fn lidar_pose(o: &FrameOutput) -> ([f64; 3], [f64; 4]) {
    let s = &o.state;
    let p = s.pos + s.rot.rotate(&s.offset_t_l_i);
    let q = s.rot * s.offset_r_l_i;
    ([p[0], p[1], p[2]], [q.w, q.x, q.y, q.z])
}

/// Binary ray stream, little-endian: the 8-byte magic `LIORAYS1`, then per
/// frame a `u32` ray count, `f64` frame begin and end times and a `u8` frame
/// kind, then that many 40-byte records of `f64 t`, `f32×3 origin`,
/// `f32×3 direction`, `f32 range`, `f32 intensity`. The stream keeps each
/// return's time and strength; it does not hold the laser ([`Ray::channel`]) or
/// which of a shot's returns it is ([`Ray::echo`]).
pub struct RayWriter<W: Write> {
    w: W,
    stride: usize,
    /// One frame's records, written in a single call.
    buf: Vec<u8>,
}

pub const RAY_MAGIC: &[u8; 8] = b"LIORAYS1";

impl<W: Write> RayWriter<W> {
    /// Keeps every `stride`-th ray (1 keeps all).
    pub fn new(mut w: W, stride: usize) -> io::Result<Self> {
        w.write_all(RAY_MAGIC)?;
        Ok(Self {
            w,
            stride: stride.max(1),
            buf: Vec::new(),
        })
    }

    pub fn write_frame(&mut self, r: &FrameResult) -> io::Result<()> {
        let kept = r.rays.len().div_ceil(self.stride);
        let b = &mut self.buf;
        b.clear();
        b.reserve(21 + 40 * kept);
        b.extend_from_slice(&(kept as u32).to_le_bytes());
        b.extend_from_slice(&r.output.lidar_beg_time.to_le_bytes());
        b.extend_from_slice(&r.output.lidar_end_time.to_le_bytes());
        b.push(kind_code(r.output.kind));
        for ray in r.rays.iter().step_by(self.stride) {
            b.extend_from_slice(&ray.t.to_le_bytes());
            for v in ray.origin.iter().chain(&ray.direction) {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b.extend_from_slice(&ray.range.to_le_bytes());
            b.extend_from_slice(&ray.intensity.to_le_bytes());
        }
        // Flushed per frame, so a reader on a pipe gets each frame as it is done.
        self.w.write_all(b)?;
        self.w.flush()
    }

    pub fn into_inner(self) -> W {
        self.w
    }
}

pub fn kind_code(k: FrameKind) -> u8 {
    match k {
        FrameKind::FirstScan => 0,
        FrameKind::ImuInit => 1,
        FrameKind::MapInit => 2,
        FrameKind::Updated => 3,
        FrameKind::Skipped => 4,
    }
}

/// Writes points as an ASCII PCD file (`x y z intensity`).
pub fn write_pcd(w: &mut impl Write, points: &[Point]) -> io::Result<()> {
    writeln!(w, "# .PCD v0.7 - Point Cloud Data file format")?;
    writeln!(
        w,
        "VERSION 0.7\nFIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1"
    )?;
    writeln!(
        w,
        "WIDTH {}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {}\nDATA ascii",
        points.len(),
        points.len()
    )?;
    for p in points {
        writeln!(w, "{} {} {} {}", p.x, p.y, p.z, p.intensity)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// From the decoder's frame to the rays: every ray is its decoder point's, in the decoder's
    /// order, with that point's laser, strength and time. The frame is a first scan (no pose
    /// yet), which is enough: the rays of every kind of frame are made from the same points.
    #[test]
    fn rays_carry_the_decoder_s_laser_strength_and_time() {
        let t0 = 1_795_019_043.5;
        // Lasers out of order and one of them twice, as a real frame has them.
        let lasers = [5u8, 127, 0, 26, 26, 88];
        let points: Vec<jt128::Point> = lasers
            .iter()
            .enumerate()
            .map(|(j, &channel)| {
                let (x, y, z) = (2.0 + j as f32, 3.0, -1.0f32);
                jt128::Point {
                    x,
                    y,
                    z,
                    intensity: 200.0 - 7.0 * j as f32,
                    dt_ms: 0.111 * j as f32,
                    range: (x * x + y * y + z * z).sqrt(),
                    confidence: 0,
                    channel,
                    echo: Default::default(),
                }
            })
            .collect();
        let mut estimator = Estimator::new(jt128_config());
        let mut out = Vec::new();
        let frame = jt128::Frame {
            t0,
            points: points.clone(),
        };
        estimator.push_event(Event::Frame(frame), &mut out);
        assert!(out.is_empty(), "no IMU sample covers the frame yet");
        for k in 0..4 {
            let imu = jt128::ImuSample {
                t: t0 + 0.005 * f64::from(k),
                acc: [0.0, 0.0, 1.0],
                gyro: [0.0; 3],
            };
            estimator.push_event(Event::Imu(imu), &mut out);
        }
        assert_eq!(out.len(), 1);
        let result = &out[0];
        assert_eq!(result.output.kind, FrameKind::FirstScan);
        assert_eq!(result.rays.len(), points.len());
        for (p, ray) in points.iter().zip(&result.rays) {
            assert_eq!(ray.channel, p.channel);
            assert_eq!(ray.intensity, p.intensity);
            assert_eq!(ray.range, p.range);
            assert_eq!(ray.t, t0 + f64::from(p.dt_ms) / 1000.0);
        }
    }

    /// A made-up room seen by a still scanner: `n` points on the walls of a cube 4 m about it.
    fn room(t0: f64, n: usize, tag: f32) -> jt128::Frame {
        let points = (0..n)
            .map(|j| {
                let (a, b) = (j as f32 * 0.7 % 8.0 - 4.0, j as f32 * 0.31 % 8.0 - 4.0);
                let (x, y, z) = match j % 3 {
                    0 => (4.0, a, b),
                    1 => (a, 4.0, b),
                    _ => (a, b, -4.0),
                };
                jt128::Point {
                    x,
                    y,
                    z,
                    intensity: tag,
                    dt_ms: 99.8 * j as f32 / n as f32,
                    range: (x * x + y * y + z * z).sqrt(),
                    confidence: 0,
                    channel: (j % 128) as u8,
                    echo: Default::default(),
                }
            })
            .collect();
        jt128::Frame { t0, points }
    }

    fn still(t: f64) -> Event {
        Event::Imu(jt128::ImuSample {
            t,
            acc: [0.0, 0.0, 1.0],
            gyro: [0.0; 3],
        })
    }

    /// The scanner's clock steps back by 0.15 s while turns wait for IMU samples. FAST-LIO throws
    /// the waiting turns away; every turn it does finish must still come out with its own shots.
    #[test]
    fn a_step_back_in_time_does_not_shift_the_turns() {
        let mut est = Estimator::new(jt128_config());
        let mut out = Vec::new();
        // Turn k carries strength k. The scanner is 0.15 s ahead of the IMU until turn 10.
        let mut imu = 0;
        for k in 0..30 {
            let true_t0 = 100.0 + 0.1 * f64::from(k);
            let ahead = if k < 10 { 0.15 } else { 0.0 };
            while 100.0 + 0.005 * f64::from(imu) < true_t0 + 0.1 {
                est.push_event(still(100.0 + 0.005 * f64::from(imu)), &mut out);
                imu += 1;
            }
            est.push_event(
                Event::Frame(room(true_t0 + ahead, 3000, k as f32)),
                &mut out,
            );
        }
        assert!(out.len() > 20, "{} turns", out.len());
        for r in &out {
            let k = f64::from(r.rays[0].intensity);
            let own = 100.0 + 0.1 * k + if k < 10.0 { 0.15 } else { 0.0 };
            assert!(
                (r.output.lidar_beg_time - own).abs() < 1e-9 && (r.rays[0].t - own).abs() < 1e-9,
                "turn {k} came out as the one of {}",
                r.output.lidar_beg_time
            );
        }
        assert!(est.lost_frames() > 0);
    }

    /// Of a shot with two returns FAST-LIO is given one, by name; both get a ray.
    #[test]
    fn one_return_makes_the_path_and_both_make_rays() {
        use jt128::{Echo, ReturnName};
        // The first return at 4 m and the strongest 1.5 times as far.
        let two = |t0: f64| {
            let mut f = room(t0, 600, 1.0);
            f.points = f
                .points
                .iter()
                .flat_map(|p| {
                    let echo = |name, far| Echo {
                        name,
                        second_block: far,
                        farther: far,
                        split: true,
                    };
                    let near = jt128::Point {
                        echo: echo(ReturnName::First, false),
                        ..*p
                    };
                    let far = jt128::Point {
                        x: 1.5 * p.x,
                        y: 1.5 * p.y,
                        z: 1.5 * p.z,
                        range: 1.5 * p.range,
                        echo: echo(ReturnName::Strongest, true),
                        ..*p
                    };
                    [near, far]
                })
                .collect();
            f
        };
        for (pick, wall) in [
            (None, 4.0f32),
            (Some(ReturnName::First), 4.0),
            (Some(ReturnName::Strongest), 6.0),
        ] {
            let mut est = Estimator::new(jt128_config());
            est.set_path_return(pick);
            let mut out = Vec::new();
            let mut imu = 0;
            for k in 0..8 {
                let t0 = 100.0 + 0.1 * f64::from(k);
                est.push_event(Event::Frame(two(t0)), &mut out);
                while 100.0 + 0.005 * f64::from(imu) < t0 + 0.1 {
                    est.push_event(still(100.0 + 0.005 * f64::from(imu)), &mut out);
                    imu += 1;
                }
            }
            let last = out.last().unwrap();
            assert_eq!(last.rays.len(), 1200);
            for (j, ray) in last.rays.iter().enumerate() {
                assert_eq!(Echo::from_byte(ray.echo).number(), 1 + (j % 2) as u8);
            }
            let map = est.lio_mut().tree.flatten();
            assert!(map.len() > 100);
            for p in &map {
                let r = p.x.abs().max(p.y.abs()).max(p.z.abs());
                assert!((r - wall).abs() < 0.2, "{pick:?}: a map point at {r}");
            }
        }
    }
}

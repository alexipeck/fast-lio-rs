//! Keyframes: every metre or so of travel, the last second of points as one small cloud in
//! the sensor's frame, with the odometry pose that placed it. The redetection step and the
//! pose graph work on these, not on single frames.

use std::collections::{HashSet, VecDeque};
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::math::{Pose, V3, mul, norm, sub, transpose};

#[derive(Clone, Debug)]
pub struct Keyframe {
    pub id: u32,
    /// Sensor clock, s.
    pub t: f64,
    /// Path length up to here, m.
    pub travel: f64,
    /// The odometry's pose of the sensor (levelled world).
    pub pose: Pose,
    /// Points in the sensor's frame at `pose`, one a `voxel` cube.
    pub points: Vec<[f32; 3]>,
}

#[derive(Clone, Copy, Debug)]
pub struct KeyframeConfig {
    /// A new keyframe after this much travel (m),
    pub step: f64,
    /// this much turning (rad),
    pub turn: f64,
    /// or this long (s), whichever comes first.
    pub period: f64,
    /// The stretch of frames gathered into one keyframe's cloud (s): ten frames at 10 Hz,
    /// twenty at 20 Hz.
    pub window: f64,
    /// One point kept a cube of this side (m).
    pub voxel: f64,
    /// Every n-th point of a frame is offered.
    pub stride: usize,
}

impl Default for KeyframeConfig {
    fn default() -> Self {
        Self {
            step: 1.0,
            turn: 20f64.to_radians(),
            period: 10.0,
            window: 1.0,
            voxel: 0.15,
            stride: 3,
        }
    }
}

/// Packs a cell's three indices into one key.
pub fn cell_key(p: [f32; 3], cell: f32) -> u64 {
    let k = |v: f32| ((v / cell).floor() as i64 + (1 << 20)) as u64 & 0x1f_ffff;
    k(p[0]) | k(p[1]) << 21 | k(p[2]) << 42
}

pub struct KeyframeBuilder {
    cfg: KeyframeConfig,
    recent: VecDeque<(f64, Vec<[f32; 3]>)>,
    last: Option<Pose>,
    last_key: Option<(f64, Pose)>,
    travel: f64,
    next_id: u32,
}

impl KeyframeBuilder {
    pub fn new(cfg: KeyframeConfig) -> Self {
        Self {
            cfg,
            recent: VecDeque::new(),
            last: None,
            last_key: None,
            travel: 0.0,
            next_id: 0,
        }
    }

    /// One frame: its end time, the sensor's pose then, and its points in the world. Returns
    /// a keyframe when one is due.
    pub fn push(
        &mut self,
        t: f64,
        pose: &Pose,
        world: impl Iterator<Item = [f32; 3]>,
    ) -> Option<Keyframe> {
        if let Some(prev) = &self.last {
            self.travel += norm(sub(pose.t, prev.t));
        }
        self.last = Some(*pose);
        // Half a frame of slack at 20 Hz, so a frame exactly `window` old goes.
        while self
            .recent
            .front()
            .is_some_and(|(t0, _)| t - t0 > self.cfg.window - 0.025)
        {
            self.recent.pop_front();
        }
        self.recent
            .push_back((t, world.step_by(self.cfg.stride.max(1)).collect()));
        let due = match &self.last_key {
            // The first keyframe once half a window is in.
            None => t - self.recent[0].0 >= 0.4 * self.cfg.window,
            Some((tk, pk)) => {
                let turned = Pose {
                    r: mul(&transpose(&pk.r), &pose.r),
                    t: [0.0; 3],
                }
                .angle();
                norm(sub(pose.t, pk.t)) >= self.cfg.step
                    || turned >= self.cfg.turn
                    || t - tk >= self.cfg.period
            }
        };
        if !due {
            return None;
        }
        self.last_key = Some((t, *pose));
        let inv = pose.inv();
        let mut seen = HashSet::new();
        let mut points = Vec::new();
        let cell = self.cfg.voxel as f32;
        // Newest frame first, so the cloud is as the sensor sees it now where frames differ.
        for (_, frame) in self.recent.iter().rev() {
            for &p in frame {
                if seen.insert(cell_key(p, cell)) {
                    let b = inv.apply([f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]);
                    points.push([b[0] as f32, b[1] as f32, b[2] as f32]);
                }
            }
        }
        let id = self.next_id;
        self.next_id += 1;
        Some(Keyframe {
            id,
            t,
            travel: self.travel,
            pose: *pose,
            points,
        })
    }
}

pub const KEYFRAME_MAGIC: &[u8; 8] = b"LIOKEYF1";

/// Keyframe stream, little-endian: the magic, then per keyframe `u32` id, `f64` time, `f64`
/// travel, position (3 `f64`), quaternion x y z w (4 `f64`), `u32` point count and that many
/// `f32×3` points.
pub struct KeyframeWriter<W: Write> {
    w: W,
}

impl<W: Write> KeyframeWriter<W> {
    pub fn new(mut w: W) -> io::Result<Self> {
        w.write_all(KEYFRAME_MAGIC)?;
        Ok(Self { w })
    }

    pub fn write(&mut self, k: &Keyframe) -> io::Result<()> {
        self.w.write_all(&k.id.to_le_bytes())?;
        self.w.write_all(&k.t.to_le_bytes())?;
        self.w.write_all(&k.travel.to_le_bytes())?;
        for v in k.pose.t.iter().chain(k.pose.quat().iter()) {
            self.w.write_all(&v.to_le_bytes())?;
        }
        self.w.write_all(&(k.points.len() as u32).to_le_bytes())?;
        let mut buf = Vec::with_capacity(k.points.len() * 12);
        for p in &k.points {
            for v in p {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        self.w.write_all(&buf)
    }

    pub fn finish(mut self) -> io::Result<()> {
        self.w.flush()
    }
}

pub fn create_keyframes(path: &Path) -> io::Result<KeyframeWriter<BufWriter<File>>> {
    KeyframeWriter::new(BufWriter::with_capacity(1 << 20, File::create(path)?))
}

pub fn read_keyframes(path: &Path) -> io::Result<Vec<Keyframe>> {
    let mut r = BufReader::with_capacity(1 << 20, File::open(path)?);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != KEYFRAME_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not a keyframe file",
        ));
    }
    let mut out = Vec::new();
    loop {
        let mut head = [0u8; 4 + 8 + 8 + 56 + 4];
        match r.read_exact(&mut head) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        }
        let f = |o: usize| f64::from_le_bytes(head[o..o + 8].try_into().unwrap());
        let id = u32::from_le_bytes(head[0..4].try_into().unwrap());
        let t: V3 = [f(20), f(28), f(36)];
        let q = [f(44), f(52), f(60), f(68)];
        let n = u32::from_le_bytes(head[76..80].try_into().unwrap()) as usize;
        let mut raw = vec![0u8; n * 12];
        r.read_exact(&mut raw)?;
        let points = raw
            .chunks_exact(12)
            .map(|c| [0, 4, 8].map(|o| f32::from_le_bytes(c[o..o + 4].try_into().unwrap())))
            .collect();
        out.push(Keyframe {
            id,
            t: f(4),
            travel: f(12),
            pose: Pose::from_quat(t, q),
            points,
        });
    }
    Ok(out)
}

/// A TUM path: time, pose per line (`t x y z qx qy qz qw`).
pub fn read_tum(path: &Path) -> io::Result<Vec<(f64, Pose)>> {
    let mut out = Vec::new();
    for line in BufReader::new(File::open(path)?).lines() {
        let line = line?;
        let v: Vec<f64> = line
            .split_whitespace()
            .filter_map(|x| x.parse().ok())
            .collect();
        if v.len() == 8 {
            out.push((
                v[0],
                Pose::from_quat([v[1], v[2], v[3]], [v[4], v[5], v[6], v[7]]),
            ));
        }
    }
    Ok(out)
}

pub fn write_tum(path: &Path, poses: &[(f64, Pose)]) -> io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    for (t, p) in poses {
        let q = p.quat();
        writeln!(
            w,
            "{t:.9} {:.6} {:.6} {:.6} {:.9} {:.9} {:.9} {:.9}",
            p.t[0], p.t[1], p.t[2], q[0], q[1], q[2], q[3]
        )?;
    }
    w.flush()
}

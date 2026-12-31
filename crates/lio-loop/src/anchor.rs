//! Tree anchors: a second pass over a recording, with the trees a first pass found.
//!
//! A trunk stands still. Each keyframe that sees one holds a piece of it in its own frame, and
//! the pieces of one trunk must land on one centre. The points themselves are never changed:
//! only the keyframes' poses move, so what is corrected is the path.
//!
//! 1. [`read_trees`]: the trees of the first pass's cloud (Arbor's `qsm-stats.csv`), those with
//!    a measured stem. They are used only to say which returns belong to which trunk.
//! 2. [`TrunkWriter`]: on a second run through the recording, the returns near each trunk, in
//!    the sensor's frame of their frame, each with the laser that made it, its strength and
//!    its time ([`TrunkReturn`]).
//! 3. [`group`]: those returns gathered by keyframe and tree, in the keyframe's frame.
//! 4. [`radii`] and [`fits`]: in half-metre slices of height, a circle through each keyframe's
//!    piece of the trunk. The radius is the tree's (the median over single sightings with a
//!    wide arc); the centre is the sighting.
//! 5. [`solve`]: the pose graph again, with each slice of each trunk a landmark shared by its
//!    sightings ([`crate::graph::Landmark`]). Trunks hold a keyframe across and in heading; they
//!    say nothing about height.
//! 6. [`score`]: how far apart the passes over a trunk put its centre, also for trees kept out
//!    of the solve; and [`trial`]: whether those trees say the solve helped.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::graph::{self, CAL, Edge, Landmark, M2, PointObs, inv2};
use crate::keyframe::Keyframe;
use crate::math::{M3, Pose, V3};

/// A trunk's slices start this far below the tree's breast-height point (m),
pub const BELOW: f64 = 0.8;
/// end this far above it,
pub const ABOVE: f64 = 2.2;
/// and are this tall.
pub const SLICE: f64 = 0.5;
pub const SLICES: usize = 6;

#[derive(Clone, Debug)]
pub struct Tree {
    /// Arbor's treeID.
    pub id: u32,
    /// The stem at breast height, in the first pass's world (m).
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub dbh: f64,
}

/// Arbor's `qsm-stats.csv`: the trees with a measured stem (an empty note) of at least
/// `min_dbh`, thickest first. Of trees nearer each other than `merge` the thickest is kept: a
/// trunk the first pass drew twice is one tree.
pub fn read_trees(path: &Path, min_dbh: f64, merge: f64) -> io::Result<Vec<Tree>> {
    let bad = |m: String| io::Error::new(io::ErrorKind::InvalidData, m);
    let mut lines = BufReader::new(File::open(path)?).lines();
    let head = lines
        .next()
        .ok_or_else(|| bad("empty tree table".into()))??;
    let names: Vec<String> = head
        .split(',')
        .map(|s| s.trim().trim_matches('"').to_string())
        .collect();
    let col = |n: &str| {
        names
            .iter()
            .position(|c| c == n)
            .ok_or_else(|| bad(format!("tree table has no column {n}")))
    };
    let (id, x, y, z, dbh, note) = (
        col("treeID")?,
        col("X_bh")?,
        col("Y_bh")?,
        col("Z_bh")?,
        col("DBH")?,
        col("note")?,
    );
    let mut all = Vec::new();
    for line in lines {
        let line = line?;
        let f: Vec<&str> = line
            .split(',')
            .map(|s| s.trim().trim_matches('"'))
            .collect();
        if f.len() < names.len() || !f[note].is_empty() {
            continue;
        }
        let n = |k: usize| f[k].parse::<f64>().ok();
        let (Some(i), Some(x), Some(y), Some(z), Some(d)) = (n(id), n(x), n(y), n(z), n(dbh))
        else {
            continue;
        };
        if d >= min_dbh {
            all.push(Tree {
                id: i as u32,
                x,
                y,
                z,
                dbh: d,
            });
        }
    }
    all.sort_by(|a, b| b.dbh.total_cmp(&a.dbh).then(a.id.cmp(&b.id)));
    let mut kept: Vec<Tree> = Vec::new();
    for t in all {
        if kept.iter().all(|k| (k.x - t.x).hypot(k.y - t.y) >= merge) {
            kept.push(t);
        }
    }
    Ok(kept)
}

/// Finds the trunk a point belongs to.
pub struct TreeIndex {
    trees: Vec<Tree>,
    cells: HashMap<(i32, i32), Vec<u32>>,
    reach: f64,
}

const INDEX_CELL: f64 = 2.0;

impl TreeIndex {
    /// `reach`: how far outside a trunk's surface a point may lie and still be taken as its
    /// (m): the drift allowed for.
    pub fn new(trees: Vec<Tree>, reach: f64) -> TreeIndex {
        let mut cells: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
        for (i, t) in trees.iter().enumerate() {
            let r = t.dbh / 2.0 + reach.max(GROUND_OUT);
            let cell = |v: f64| (v / INDEX_CELL).floor() as i32;
            for cx in cell(t.x - r)..=cell(t.x + r) {
                for cy in cell(t.y - r)..=cell(t.y + r) {
                    cells.entry((cx, cy)).or_default().push(i as u32);
                }
            }
        }
        TreeIndex {
            trees,
            cells,
            reach,
        }
    }

    pub fn trees(&self) -> &[Tree] {
        &self.trees
    }

    /// The nearest trunk within reach of `p` (the first pass's world), as an index.
    pub fn nearest(&self, p: V3) -> Option<u32> {
        let cell = |v: f64| (v / INDEX_CELL).floor() as i32;
        let mut best: Option<(f64, u32)> = None;
        for &i in self.cells.get(&(cell(p[0]), cell(p[1])))? {
            let t = &self.trees[i as usize];
            if p[2] < t.z - BELOW || p[2] >= t.z + ABOVE {
                continue;
            }
            let d = (p[0] - t.x).hypot(p[1] - t.y) - t.dbh / 2.0;
            if d <= self.reach && best.is_none_or(|(b, _)| d < b) {
                best = Some((d, i));
            }
        }
        best.map(|(_, i)| i)
    }

    /// The tree whose ground `p` is (the first pass's world): between [`GROUND_IN`] and
    /// [`GROUND_OUT`] from the trunk's surface, from [`GROUND_BELOW`] to [`GROUND_ABOVE`] below
    /// breast height (wide, for the height drift allowed for). Of several, the nearest trunk.
    pub fn ground(&self, p: V3) -> Option<u32> {
        let cell = |v: f64| (v / INDEX_CELL).floor() as i32;
        let mut best: Option<(f64, u32)> = None;
        for &i in self.cells.get(&(cell(p[0]), cell(p[1])))? {
            let t = &self.trees[i as usize];
            if p[2] < t.z - GROUND_BELOW || p[2] > t.z - GROUND_ABOVE {
                continue;
            }
            let d = (p[0] - t.x).hypot(p[1] - t.y) - t.dbh / 2.0;
            if (GROUND_IN..=GROUND_OUT).contains(&d) && best.is_none_or(|(b, _)| d < b) {
                best = Some((d, i));
            }
        }
        best.map(|(_, i)| i)
    }
}

/// The ground around a trunk: this far from its surface (m),
pub const GROUND_IN: f64 = 0.3;
pub const GROUND_OUT: f64 = 1.5;
/// and this far below its breast-height point (the ground is 1.3 m below it).
pub const GROUND_BELOW: f64 = 2.4;
pub const GROUND_ABOVE: f64 = 0.6;

/// The magic of the trunk-points layout written now (the second: see [`TrunkWriter`]).
pub const TRUNK_MAGIC: &[u8; 8] = b"LIOTRNK2";
/// The magic of the first layout, which had the tree and the point only. Still read.
pub const TRUNK_MAGIC_V1: &[u8; 8] = b"LIOTRNK1";
/// A return's record in the layout written now, and in the first (bytes).
pub const TRUNK_RECORD: usize = 24;
pub const TRUNK_RECORD_V1: usize = 16;
/// What follows the magic in the layout written now: to a reader of the first layout that
/// does not check the magic, a frame numbered 4,294,967,295 with no returns.
const TRUNK_GUARD: [u8; 8] = [0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0];

/// Bits of a record's byte 22: which of the laser, the strength and the time it holds.
const HAS_LASER: u8 = 1;
const HAS_STRENGTH: u8 = 2;
const HAS_TIME: u8 = 4;

/// One return near a trunk (in a ground file: on the ground around one). Besides the tree and
/// the place it says which laser made the return, how strong it was and when it was taken, so
/// that what is found on a trunk can be traced to a laser and to a time inside the frame. Each
/// of the three is `None` where it was not recorded: every return of a file in the first
/// layout, and returns from a writer that was not given them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrunkReturn {
    /// Arbor's treeID.
    pub tree: u32,
    /// The point in the sensor's frame at its frame's pose (m).
    pub p: [f32; 3],
    /// The laser that made the return, as the decoder numbers it (JT128: 0 to 127, the angle
    /// file's channel less 1).
    pub laser: Option<u8>,
    /// How strong the return was, as the scanner reports it (JT128: the reflectivity byte, 0
    /// to 255).
    pub strength: Option<u8>,
    /// When the return was taken: nanoseconds after its frame's time, which is the time on the
    /// frame's line of `frames.tum`. That is the frame's end, so most returns are before it
    /// and negative.
    pub dt_ns: Option<i32>,
}

impl TrunkReturn {
    /// A return of which only the tree and the place are known.
    pub fn bare(tree: u32, p: [f32; 3]) -> Self {
        Self {
            tree,
            p,
            laser: None,
            strength: None,
            dt_ns: None,
        }
    }

    /// A return with its laser, strength and time, as a ray holds them (`lio_core::rays::Ray`:
    /// `channel`, `intensity`, `t`). `frame_t` is the time of the return's frame (s, the clock
    /// of `t`). See [`TrunkReturn::strength_byte`] and [`TrunkReturn::offset_ns`] for what is
    /// kept of the two numbers.
    pub fn of(tree: u32, p: [f32; 3], laser: u8, strength: f32, t: f64, frame_t: f64) -> Self {
        Self {
            tree,
            p,
            laser: Some(laser),
            strength: Self::strength_byte(strength),
            dt_ns: Self::offset_ns(t, frame_t),
        }
    }

    /// A strength as the byte a record holds: rounded to a whole number. None where it is not a
    /// number from 0 to 255: a strength is never cut to fit.
    pub fn strength_byte(strength: f32) -> Option<u8> {
        let r = strength.round();
        (0.0..=255.0).contains(&r).then_some(r as u8)
    }

    /// The time a record holds for a return taken at `t` in a frame whose time is `frame_t` (s,
    /// one clock): the difference in whole nanoseconds. None where either is not a number or
    /// they are further apart than a record can say (2.1 s). It is as fine as the two times:
    /// times of day held as `f64` seconds since 1970 step by 238 ns.
    pub fn offset_ns(t: f64, frame_t: f64) -> Option<i32> {
        let ns = ((t - frame_t) * 1e9).round();
        (ns.abs() <= f64::from(i32::MAX)).then_some(ns as i32)
    }

    /// The return's own time (s), given its frame's.
    pub fn time(&self, frame_t: f64) -> Option<f64> {
        self.dt_ns.map(|ns| frame_t + f64::from(ns) * 1e-9)
    }

    fn put(&self, buf: &mut Vec<u8>) {
        buf.extend_from_slice(&self.tree.to_le_bytes());
        for v in self.p {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&self.dt_ns.unwrap_or(0).to_le_bytes());
        buf.push(self.laser.unwrap_or(0));
        buf.push(self.strength.unwrap_or(0));
        let bit = |recorded: bool, bit: u8| if recorded { bit } else { 0 };
        buf.push(
            bit(self.laser.is_some(), HAS_LASER)
                | bit(self.strength.is_some(), HAS_STRENGTH)
                | bit(self.dt_ns.is_some(), HAS_TIME),
        );
        buf.push(0);
    }

    /// From a record of the first layout ([`TRUNK_RECORD_V1`] bytes) or of the one written now
    /// ([`TRUNK_RECORD`] bytes).
    fn get(c: &[u8]) -> Self {
        let mut r = Self::bare(
            u32::from_le_bytes(c[0..4].try_into().unwrap()),
            [4, 8, 12].map(|o| f32::from_le_bytes(c[o..o + 4].try_into().unwrap())),
        );
        if c.len() >= TRUNK_RECORD {
            let has = c[22];
            r.dt_ns =
                (has & HAS_TIME != 0).then(|| i32::from_le_bytes(c[16..20].try_into().unwrap()));
            r.laser = (has & HAS_LASER != 0).then_some(c[20]);
            r.strength = (has & HAS_STRENGTH != 0).then_some(c[21]);
        }
        r
    }
}

/// Writes the returns near trunks (`trunk.bin`; the ground around them is laid out the same).
///
/// The layout written now is the second, `LIOTRNK2`. Everything is little-endian.
///
/// | bytes | type | what |
/// | --- | --- | --- |
/// | 8 | | the magic, `LIOTRNK2` |
/// | 8 | `u32`, `u32` | the guard: 4,294,967,295, then 0 |
/// | then per frame: 4 | `u32` | the frame's number: its line in `frames.tum`, from 0 |
/// | 4 | `u32` | the count of its returns |
/// | 24 × count | | its returns |
///
/// One return, 24 bytes:
///
/// | at | type | what |
/// | --- | --- | --- |
/// | 0 | `u32` | treeID |
/// | 4 | `f32×3` | the point in the sensor's frame at the frame's pose (m) |
/// | 16 | `i32` | when it was taken (ns after the frame's time) |
/// | 20 | `u8` | the laser that made it (JT128: 0 to 127) |
/// | 21 | `u8` | its strength as the scanner reports it (JT128: reflectivity, 0 to 255) |
/// | 22 | `u8` | which of the last three are recorded |
/// | 23 | `u8` | spare, written as 0 |
///
/// - The frame's time is the time on its line of `frames.tum`: the frame's end. A return taken
///   before it has a negative time.
/// - Byte 22: bit 0 says the laser is recorded, bit 1 the strength, bit 2 the time. One that
///   is not recorded is written as 0 and must not be read as a 0.
/// - Frames with no returns are left out.
///
/// The first layout, `LIOTRNK1`, had no guard and 16-byte returns: the treeID and the point
/// only. [`read_trunk_points`] reads both and tells them apart by the magic.
///
/// A reader written for the first layout would misread a file of this one, taking 16 bytes
/// for a return that has 24. One that checks the magic refuses the file. One that skips the
/// magic unchecked meets the guard first, which to it is a frame numbered 4,294,967,295 with
/// no returns. No path holds that frame, so it stops there.
pub struct TrunkWriter<W: Write> {
    w: W,
    /// One frame's records, written in a single call.
    buf: Vec<u8>,
}

impl<W: Write> TrunkWriter<W> {
    pub fn new(mut w: W) -> io::Result<Self> {
        w.write_all(TRUNK_MAGIC)?;
        w.write_all(&TRUNK_GUARD)?;
        Ok(Self { w, buf: Vec::new() })
    }

    /// One frame's returns, the frame numbered by its line in `frames.tum`.
    pub fn returns(&mut self, frame: u32, returns: &[TrunkReturn]) -> io::Result<()> {
        if returns.is_empty() {
            return Ok(());
        }
        let invalid = |m: &str| io::Error::new(io::ErrorKind::InvalidInput, m.to_string());
        if frame == u32::MAX {
            return Err(invalid("frame 4,294,967,295 is the trunk-points guard"));
        }
        let count = u32::try_from(returns.len())
            .map_err(|_| invalid("more returns in a frame than a trunk-points file can count"))?;
        self.buf.clear();
        self.buf.reserve(8 + returns.len() * TRUNK_RECORD);
        self.buf.extend_from_slice(&frame.to_le_bytes());
        self.buf.extend_from_slice(&count.to_le_bytes());
        for r in returns {
            r.put(&mut self.buf);
        }
        self.w.write_all(&self.buf)
    }

    /// One frame's returns with the tree and the place only: what the first layout held. Kept
    /// so that callers written for it still build; their returns go out with no laser, strength
    /// or time recorded.
    #[deprecated(
        note = "records no laser, strength or time: build `TrunkReturn`s and call `returns`"
    )]
    pub fn frame(&mut self, frame: u32, points: &[(u32, [f32; 3])]) -> io::Result<()> {
        let bare: Vec<TrunkReturn> = points
            .iter()
            .map(|&(tree, p)| TrunkReturn::bare(tree, p))
            .collect();
        self.returns(frame, &bare)
    }

    pub fn finish(mut self) -> io::Result<()> {
        self.w.flush()
    }
}

pub fn create_trunk_points(path: &Path) -> io::Result<TrunkWriter<BufWriter<File>>> {
    TrunkWriter::new(BufWriter::with_capacity(1 << 20, File::create(path)?))
}

/// One frame's returns near trunks: the frame's number (its line in `frames.tum`) and the
/// returns.
pub type TrunkFrame = (u32, Vec<TrunkReturn>);

pub fn read_trunk_points(path: &Path) -> io::Result<Vec<TrunkFrame>> {
    read_trunk_from(BufReader::with_capacity(1 << 20, File::open(path)?))
}

/// Fills `buf` from `r`. False at a clean end (nothing left to read); an error where the
/// stream ends part of the way through `buf`.
fn fill_or_end(r: &mut impl Read, buf: &mut [u8]) -> io::Result<bool> {
    let mut have = 0;
    while have < buf.len() {
        match r.read(&mut buf[have..]) {
            Ok(0) if have == 0 => return Ok(false),
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "the trunk-points file ends inside a frame's header",
                ));
            }
            Ok(n) => have += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

/// Reads a trunk-points stream in either layout (see [`TrunkWriter`]). Returns of the first
/// layout come back with no laser, strength or time. A file that is neither, a later layout
/// this reader does not know, and a file that ends part of the way through a frame are errors.
pub fn read_trunk_from(mut r: impl Read) -> io::Result<Vec<TrunkFrame>> {
    let bad = |m: String| io::Error::new(io::ErrorKind::InvalidData, m);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    let record = if &magic == TRUNK_MAGIC {
        let mut guard = [0u8; 8];
        r.read_exact(&mut guard)?;
        if guard != TRUNK_GUARD {
            return Err(bad(
                "a trunk-points file (LIOTRNK2) without its guard: damaged".into(),
            ));
        }
        TRUNK_RECORD
    } else if &magic == TRUNK_MAGIC_V1 {
        TRUNK_RECORD_V1
    } else if magic.starts_with(b"LIOTRNK") {
        return Err(bad(format!(
            "a trunk-points file of a layout this reader does not know ({}): it reads LIOTRNK1 and LIOTRNK2",
            String::from_utf8_lossy(&magic)
        )));
    } else {
        return Err(bad("not a trunk-points file".into()));
    };
    let mut out = Vec::new();
    let mut raw = Vec::new();
    let mut head = [0u8; 8];
    while fill_or_end(&mut r, &mut head)? {
        let frame = u32::from_le_bytes(head[0..4].try_into().unwrap());
        let n = u32::from_le_bytes(head[4..8].try_into().unwrap()) as usize;
        // Read as far as the count says and no further, without trusting the count for the
        // memory: a damaged count cannot ask for more than the file holds.
        let want = n as u64 * record as u64;
        raw.clear();
        r.by_ref().take(want).read_to_end(&mut raw)?;
        if raw.len() as u64 != want {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "the trunk-points file ends inside frame {frame}: {} of {want} bytes",
                    raw.len()
                ),
            ));
        }
        let returns = raw.chunks_exact(record).map(TrunkReturn::get).collect();
        out.push((frame, returns));
    }
    Ok(out)
}

/// One keyframe's piece of one trunk: the returns in the keyframe's frame.
#[derive(Clone, Debug)]
pub struct Group {
    pub k: usize,
    /// Index into the tree list.
    pub tree: usize,
    pub points: Vec<[f32; 3]>,
}

/// Gathers the trunk returns by keyframe and tree. A frame goes to the keyframe nearest in
/// time, carried there by the odometry between the two. Only the places go into a group: a
/// return's laser, strength and time stay behind in `trunk` ([`TrunkReturn`]).
pub fn group(
    kfs: &[Keyframe],
    frames: &[(f64, Pose)],
    trunk: &[TrunkFrame],
    trees: &[Tree],
) -> Vec<Group> {
    let by_id: HashMap<u32, usize> = trees.iter().enumerate().map(|(i, t)| (t.id, i)).collect();
    let mut map: BTreeMap<(usize, usize), Vec<[f32; 3]>> = BTreeMap::new();
    let mut k = 0;
    for (frame, points) in trunk {
        let Some((t, pose)) = frames.get(*frame as usize) else {
            continue;
        };
        while k + 1 < kfs.len() && (kfs[k + 1].t - t).abs() <= (kfs[k].t - t).abs() {
            k += 1;
        }
        while k > 0 && (kfs[k - 1].t - t).abs() < (kfs[k].t - t).abs() {
            k -= 1;
        }
        let carry = kfs[k].pose.inv().mul(pose);
        for TrunkReturn { tree: id, p, .. } in points {
            let Some(&tree) = by_id.get(id) else { continue };
            let q = carry.apply([f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]);
            map.entry((k, tree))
                .or_default()
                .push([q[0] as f32, q[1] as f32, q[2] as f32]);
        }
    }
    map.into_iter()
        .map(|((k, tree), points)| Group { k, tree, points })
        .collect()
}

#[derive(Clone, Copy, Debug)]
pub struct AnchorConfig {
    /// A tree's radius is read from a pass of at most this long (s), laid together, with at
    /// least this arc (rad), this many returns and at most this RMS (m).
    pub radius_span: f64,
    pub radius_arc: f64,
    pub radius_points: usize,
    pub radius_rms: f64,
    /// A sighting needs this many returns on the circle (within `inlier` m),
    pub min_inliers: usize,
    pub inlier: f64,
    /// that share of the slice's returns,
    pub min_share: f64,
    /// and this arc (rad).
    pub min_arc: f64,
    /// A return's noise (m), for a sighting's information,
    pub sigma_point: f64,
    /// what a sighting is trusted to at best (m),
    pub sigma_floor: f64,
    /// the same for a sighting that is not on its trunk's straight line (0: as `sigma_floor`),
    pub sigma_loose: f64,
    /// and the extra doubt along the line of sight (m). The fitted centres lie too near the
    /// sensor by several centimetres (branches in front of the bark, or the sensor's spread
    /// in depth); across the line of sight they do not. A sighting therefore says where the
    /// trunk is across the ray, and little about how far.
    pub sigma_ray: f64,
    /// Each landmark is held to where the first pass put it, this loosely (m).
    pub hold: f64,
    /// Every fitted centre is moved along its line of sight by −(`offset[0]` + `offset[1]` ×
    /// range) m: the sightings' common offset, which [`solve`] measures from them.
    pub offset: [f64; 2],
    /// The offset's slope (per metre of range) held at this rather than measured (`--ray-slope`;
    /// default `Some(0.0)`: only the constant offset is measured; `None`: measured). A slope is a
    /// scale on every sighting's range, which to the trunks is one with a scale on the path: left
    /// free it absorbs scale error on the path into a fake range slope, and unlike a constant
    /// offset it is not cancelled by [`Pair::across`] when two passes see a trunk at unequal
    /// ranges.
    pub ray_slope: Option<f64>,
    /// A keyframe's sightings count as at most this many.
    pub keyframe_cap: f64,
    /// A sighting is pulled onto its trunk from at most this far (m).
    pub pull: f64,
    /// A keyframe's sightings of a trunk must lie within this of one straight line (m),
    pub straight: f64,
    /// in at least this many slices (0: no such test, the best-voted candidate of each slice).
    pub straight_slices: usize,
    /// A new pass over a tree after this long without a sighting (s).
    pub pass_gap: f64,
    /// Rounds of fitting and solving stop when no keyframe moves this far (m), or at `rounds`.
    pub settle: f64,
    pub rounds: usize,
    /// Whether the solve runs at all ([`drift`]),
    pub gate: Gate,
    /// by how many times the sightings' own scatter the passes over a trunk must lie apart,
    pub gate_factor: f64,
    /// judged from at least this many pairs of passes.
    pub gate_pairs: usize,
    /// [`Gate::Trial`] draws the trees kept out of the solve again by squares of the map this
    /// wide (m): neighbouring trees go wrong together, so single trees are not independent.
    pub trial_patch: f64,
    /// It judges a move by at least this many such squares that hold a tree kept out of the
    /// solve and seen on two passes. With fewer, the interval [`trial`] reads is too narrow to
    /// be trusted: on made-up units that agree no better, 10 let up to 3.9 in 100 through and 4
    /// let 8.
    pub trial_patches: usize,
    /// It refuses a move for rougher passes only if they are rougher by more than chance and the
    /// change at the median is at least this (m). Without it a roughening too small to matter,
    /// if it is sure, undoes a move that brings the passes together.
    pub trial_rough: f64,
    /// Pairs of passes further apart in time than this (s) are also reported on their own.
    pub gate_far: f64,
    /// Each return in a sighting's circle fit weighted by cos^k θ, θ its ray's incidence on the
    /// circle where the ray meets it (cos held at or above cos 85°: no return is dropped for it);
    /// this is k. 0 (the default): every return alike.
    pub incidence_weight: f64,
}

/// When the tree-anchor solve runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gate {
    /// Only where the path shows drift ([`drift`]).
    Check,
    Always,
    Never,
    /// Always, but the result is kept only if the trees kept out of the solve agree better for
    /// it ([`trial`]); with too few of them to judge by, not at all.
    Trial,
}

impl Default for AnchorConfig {
    fn default() -> Self {
        Self {
            radius_span: 15.0,
            radius_arc: 120f64.to_radians(),
            radius_points: 60,
            radius_rms: 0.02,
            min_inliers: 40,
            inlier: 0.03,
            min_share: 0.6,
            min_arc: 90f64.to_radians(),
            sigma_point: 0.02,
            sigma_floor: 0.01,
            sigma_loose: 0.0,
            sigma_ray: 0.12,
            hold: 0.3,
            offset: [0.0; 2],
            ray_slope: Some(0.0),
            keyframe_cap: 12.0,
            pull: 0.5,
            straight: 0.03,
            straight_slices: 3,
            pass_gap: 20.0,
            settle: 0.001,
            rounds: 10,
            gate: Gate::Check,
            gate_factor: 3.0,
            gate_pairs: 10,
            trial_patch: 10.0,
            trial_patches: 10,
            trial_rough: 0.001,
            gate_far: 150.0,
            incidence_weight: 0.0,
        }
    }
}

type P2 = [f64; 2];

fn huber(e: f64, k: f64) -> f64 {
    if e.abs() <= k { 1.0 } else { k / e.abs() }
}

/// A circle through `p` with centre and radius free: an algebraic start, then the distances to
/// the circle (Huber, 2 cm) by Gauss-Newton. Returns the centre, the radius and the RMS.
fn fit_free(p: &[P2]) -> Option<(P2, f64, f64)> {
    let n = p.len() as f64;
    let m = [
        p.iter().map(|q| q[0]).sum::<f64>() / n,
        p.iter().map(|q| q[1]).sum::<f64>() / n,
    ];
    // x² + y² = 2 a x + 2 b y + c about the mean.
    let (mut sxx, mut sxy, mut syy, mut sxz, mut syz, mut sz) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for q in p {
        let (x, y) = (q[0] - m[0], q[1] - m[1]);
        let z = x * x + y * y;
        sxx += x * x;
        sxy += x * y;
        syy += y * y;
        sxz += x * z;
        syz += y * z;
        sz += z;
    }
    let i = inv2(&[[sxx, sxy], [sxy, syy]])?;
    let a = 0.5 * (i[0][0] * sxz + i[0][1] * syz);
    let b = 0.5 * (i[1][0] * sxz + i[1][1] * syz);
    let mut c = [m[0] + a, m[1] + b];
    let mut r = (a * a + b * b + sz / n).max(0.0).sqrt();
    for _ in 0..12 {
        let (mut h, mut g) = ([[0.0; 3]; 3], [0.0; 3]);
        for q in p {
            let d = [q[0] - c[0], q[1] - c[1]];
            let l = d[0].hypot(d[1]);
            if l < 1e-6 {
                continue;
            }
            let e = l - r;
            let w = huber(e, 0.02);
            let j = [-d[0] / l, -d[1] / l, -1.0];
            for u in 0..3 {
                g[u] += w * j[u] * e;
                for v in 0..3 {
                    h[u][v] += w * j[u] * j[v];
                }
            }
        }
        let s = solve3(&h, &g)?;
        c = [c[0] - s[0], c[1] - s[1]];
        r -= s[2];
        if r.is_nan() || r <= 0.0 || !r.is_finite() {
            return None;
        }
        if s.iter().all(|v| v.abs() < 1e-5) {
            break;
        }
    }
    let ss: f64 = p
        .iter()
        .map(|q| ((q[0] - c[0]).hypot(q[1] - c[1]) - r).powi(2))
        .sum();
    Some((c, r, (ss / n).sqrt()))
}

pub(crate) fn solve3(h: &[[f64; 3]; 3], g: &[f64; 3]) -> Option<[f64; 3]> {
    let mut a = [[0.0; 4]; 3];
    for i in 0..3 {
        a[i][..3].copy_from_slice(&h[i]);
        a[i][3] = g[i];
    }
    for i in 0..3 {
        let p = (i..3).max_by(|x, y| a[*x][i].abs().total_cmp(&a[*y][i].abs()))?;
        a.swap(i, p);
        if a[i][i].abs() < 1e-12 {
            return None;
        }
        for r in 0..3 {
            if r != i {
                let f = a[r][i] / a[i][i];
                for c in i..4 {
                    a[r][c] -= f * a[i][c];
                }
            }
        }
    }
    Some([a[0][3] / a[0][0], a[1][3] / a[1][1], a[2][3] / a[2][2]])
}

/// The arc the points cover about `c` (rad): the full turn less the widest empty gap.
pub(crate) fn arc(p: &[P2], c: P2) -> f64 {
    let mut a: Vec<f64> = p.iter().map(|q| (q[1] - c[1]).atan2(q[0] - c[0])).collect();
    if a.len() < 2 {
        return 0.0;
    }
    a.sort_by(f64::total_cmp);
    let mut gap = a[0] + std::f64::consts::TAU - a[a.len() - 1];
    for w in a.windows(2) {
        gap = gap.max(w[1] - w[0]);
    }
    std::f64::consts::TAU - gap
}

/// A circle of radius `r` through `p`, from the centre `c`. Returns the centre, Σ n nᵀ over
/// the returns on the circle, those returns and their RMS.
pub(crate) fn fit_fixed(
    p: &[P2],
    r: f64,
    c: P2,
    cut: f64,
    inlier: f64,
) -> Option<(P2, M2, Vec<P2>, f64)> {
    fit_fixed_seen(p, r, c, cut, inlier, None)
}

/// The weight cos^k θ of a return at `q` seen from `sensor` on the circle (`c`, `r`): θ where its
/// ray meets the circle (at the return itself, noise would lend weight to returns that read short
/// on grazing rays and pull the centre towards the sensor); a ray that misses it takes the floor.
pub(crate) fn incidence_weight(q: P2, sensor: P2, c: P2, r: f64, k: f64) -> f64 {
    const FLOOR: f64 = 0.087_155_742_747_658_17; // cos 85°
    let d = [q[0] - sensor[0], q[1] - sensor[1]];
    let l = d[0].hypot(d[1]);
    if l < 1e-9 {
        return 1.0;
    }
    let u = [d[0] / l, d[1] / l];
    let o = [sensor[0] - c[0], sensor[1] - c[1]];
    let b = o[0] * u[0] + o[1] * u[1];
    let disc = b * b - (o[0] * o[0] + o[1] * o[1] - r * r);
    let cos = if disc < 0.0 || r <= 0.0 {
        FLOOR
    } else {
        let t = -b - disc.sqrt();
        let h = [o[0] + t * u[0], o[1] + t * u[1]];
        (-(h[0] * u[0] + h[1] * u[1]) / r).clamp(FLOOR, 1.0)
    };
    cos.powf(k)
}

/// As [`fit_fixed`], each return weighted by its incidence as seen from `seen.0` with power
/// `seen.1` ([`incidence_weight`]) where given.
pub(crate) fn fit_fixed_seen(
    p: &[P2],
    r: f64,
    mut c: P2,
    cut: f64,
    inlier: f64,
    seen: Option<(P2, f64)>,
) -> Option<(P2, M2, Vec<P2>, f64)> {
    for _ in 0..15 {
        let (mut h, mut g) = ([[0.0; 2]; 2], [0.0; 2]);
        for q in p {
            let d = [q[0] - c[0], q[1] - c[1]];
            let l = d[0].hypot(d[1]);
            if l < 1e-6 {
                continue;
            }
            let e = l - r;
            // Returns far off the circle are something else (a branch, the next stem).
            let mut w = if e.abs() > cut { 0.0 } else { huber(e, 0.02) };
            if let Some((sensor, k)) = seen
                && w > 0.0
            {
                w *= incidence_weight(*q, sensor, c, r, k);
            }
            let n = [d[0] / l, d[1] / l];
            for u in 0..2 {
                g[u] += w * n[u] * e;
                for v in 0..2 {
                    h[u][v] += w * n[u] * n[v];
                }
            }
        }
        let i = inv2(&h)?;
        let s = [
            i[0][0] * g[0] + i[0][1] * g[1],
            i[1][0] * g[0] + i[1][1] * g[1],
        ];
        c = [c[0] + s[0], c[1] + s[1]];
        if s[0].abs() < 1e-5 && s[1].abs() < 1e-5 {
            break;
        }
    }
    let (mut h, mut on, mut ss) = ([[0.0; 2]; 2], Vec::new(), 0.0);
    for q in p {
        let d = [q[0] - c[0], q[1] - c[1]];
        let l = d[0].hypot(d[1]);
        let e = l - r;
        if l < 1e-6 || e.abs() > inlier {
            continue;
        }
        let n = [d[0] / l, d[1] / l];
        for u in 0..2 {
            for v in 0..2 {
                h[u][v] += n[u] * n[v];
            }
        }
        ss += e * e;
        on.push(*q);
    }
    if on.is_empty() {
        return None;
    }
    let rms = (ss / on.len() as f64).sqrt();
    Some((c, h, on, rms))
}

/// The slice of a tree a world height falls in.
pub fn slice_of(tree: &Tree, z: f64) -> Option<usize> {
    let s = ((z - (tree.z - BELOW)) / SLICE).floor();
    (s >= 0.0 && (s as usize) < SLICES).then_some(s as usize)
}

pub(crate) fn slice_mid(tree: &Tree, s: usize) -> f64 {
    tree.z - BELOW + (s as f64 + 0.5) * SLICE
}

/// A group's returns in the world at `pose`, by slice (horizontal place only).
pub(crate) fn slices(g: &Group, tree: &Tree, pose: &Pose) -> [Vec<P2>; SLICES] {
    let mut out: [Vec<P2>; SLICES] = Default::default();
    for p in &g.points {
        let w = pose.apply([f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]);
        if let Some(s) = slice_of(tree, w[2]) {
            out[s].push([w[0], w[1]]);
        }
    }
    out
}

pub(crate) fn median(v: &mut [f64]) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    Some(v[v.len() / 2])
}

/// A trunk found in one slice's returns.
pub(crate) struct Sight {
    pub(crate) c: P2,
    /// Σ n nᵀ over the returns on the circle.
    pub(crate) h: M2,
    pub(crate) on: Vec<P2>,
    pub(crate) rms: f64,
    pub(crate) arc: f64,
}

const VOTE_CELL: f64 = 0.02;

/// Finds the trunk of radius `r` in a slice's returns `p`, which also hold branches, brush and
/// other stems. Each return lies on the face towards the sensor, so the centre is a radius
/// behind it, in a direction within 70° of the line of sight: every return votes for those
/// centres, and the best-voted one within `pull` of where the tree was mapped (`expect`)
/// starts a fit of the circle. Kept when enough returns lie on the circle over a wide enough
/// arc, on the sensor's side, with little inside it or cluttering its face.
fn sight(p: &[P2], r: f64, sensor: P2, expect: P2, cfg: &AnchorConfig) -> Option<Sight> {
    sights(p, r, sensor, expect, cfg).into_iter().next()
}

/// As [`sight`], every candidate: the three best-voted centres at least a radius (and 0.1 m)
/// from each other, each fitted and tested, best-voted first. Which of them is the trunk is
/// settled across the slices ([`straight`]).
pub(crate) fn sights(p: &[P2], r: f64, sensor: P2, expect: P2, cfg: &AnchorConfig) -> Vec<Sight> {
    if p.len() < cfg.min_inliers {
        return Vec::new();
    }
    let mut votes: HashMap<(i32, i32), u32> = HashMap::new();
    for q in p {
        let v = [sensor[0] - q[0], sensor[1] - q[1]];
        let l = v[0].hypot(v[1]);
        if l < 0.3 {
            continue;
        }
        let base = v[1].atan2(v[0]);
        for step in -14..=14 {
            let a = base + f64::from(step) * 5f64.to_radians();
            let c = [q[0] - r * a.cos(), q[1] - r * a.sin()];
            if (c[0] - expect[0]).hypot(c[1] - expect[1]) <= cfg.pull + 0.1 {
                let cell = (
                    (c[0] / VOTE_CELL).floor() as i32,
                    (c[1] / VOTE_CELL).floor() as i32,
                );
                *votes.entry(cell).or_default() += 1;
            }
        }
    }
    // Most votes first; of equals the smallest cell, so a run repeats.
    let mut cells: Vec<((i32, i32), u32)> = votes.into_iter().collect();
    cells.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let apart = r.max(0.1);
    let mut starts: Vec<P2> = Vec::new();
    for (cell, n) in cells {
        if (n as usize) < cfg.min_inliers / 2 || starts.len() == 3 {
            break;
        }
        let c = [
            (f64::from(cell.0) + 0.5) * VOTE_CELL,
            (f64::from(cell.1) + 0.5) * VOTE_CELL,
        ];
        if starts
            .iter()
            .all(|o| (o[0] - c[0]).hypot(o[1] - c[1]) >= apart)
        {
            starts.push(c);
        }
    }
    let mut out: Vec<Sight> = Vec::new();
    for start in starts {
        let seen = (cfg.incidence_weight != 0.0).then_some((sensor, cfg.incidence_weight));
        let Some((c, h, on, rms)) = fit_fixed_seen(p, r, start, 0.08, cfg.inlier, seen) else {
            continue;
        };
        if out
            .iter()
            .any(|o| (o.c[0] - c[0]).hypot(o.c[1] - c[1]) < 0.5 * apart)
        {
            continue;
        }
        let to = [c[0] - sensor[0], c[1] - sensor[1]];
        let near = on
            .iter()
            .filter(|q| (q[0] - c[0]) * to[0] + (q[1] - c[1]) * to[1] < 0.0)
            .count();
        let (mut inside, mut about) = (0usize, 0usize);
        for q in p {
            let l = (q[0] - c[0]).hypot(q[1] - c[1]);
            inside += usize::from(l < r - 0.05);
            about += usize::from(l < r + 0.10);
        }
        let a = arc(&on, c);
        if on.len() >= cfg.min_inliers
            && a >= cfg.min_arc
            && near * 10 >= on.len() * 8
            && inside * 100 <= on.len() * 15
            && on.len() as f64 >= cfg.min_share * about as f64
        {
            out.push(Sight {
                c,
                h,
                on,
                rms,
                arc: a,
            });
        }
    }
    out
}

/// A trunk is straight over a few metres of height and a branch is not. Of the candidates of
/// one keyframe in each slice (`found[slice]`, with the slices' middle heights `z`), keeps at
/// most one a slice: those within `cfg.straight` of the straight line, leaning at most 15°,
/// that the most slices have a candidate on (of equals the line they lie nearest to). None
/// when fewer than `cfg.straight_slices` slices are on it.
pub(crate) fn straight(found: &[Vec<Sight>], z: &[f64], cfg: &AnchorConfig) -> Vec<Option<usize>> {
    let none = vec![None; found.len()];
    let mut best: Option<(usize, f64, Vec<Option<usize>>)> = None;
    for a in 0..found.len() {
        for b in a + 1..found.len() {
            for ca in &found[a] {
                for cb in &found[b] {
                    let dz = z[b] - z[a];
                    let lean = [(cb.c[0] - ca.c[0]) / dz, (cb.c[1] - ca.c[1]) / dz];
                    if lean[0].hypot(lean[1]) > 15f64.to_radians().tan() {
                        continue;
                    }
                    let (mut pick, mut count, mut sum) = (none.clone(), 0usize, 0.0);
                    for (s, list) in found.iter().enumerate() {
                        let at = [
                            ca.c[0] + lean[0] * (z[s] - z[a]),
                            ca.c[1] + lean[1] * (z[s] - z[a]),
                        ];
                        let near = list
                            .iter()
                            .enumerate()
                            .map(|(i, c)| ((c.c[0] - at[0]).hypot(c.c[1] - at[1]), i))
                            .min_by(|x, y| x.0.total_cmp(&y.0));
                        if let Some((d, i)) = near
                            && d <= cfg.straight
                        {
                            pick[s] = Some(i);
                            count += 1;
                            sum += d;
                        }
                    }
                    if best
                        .as_ref()
                        .is_none_or(|(n, e, _)| count > *n || (count == *n && sum < *e))
                    {
                        best = Some((count, sum, pick));
                    }
                }
            }
        }
    }
    match best {
        Some((n, _, pick)) if n >= cfg.straight_slices => pick,
        _ => none,
    }
}

/// Runs `f` over `items` on every core, keeping the order.
pub(crate) fn in_parallel<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let chunk = items.len().div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        let handles: Vec<_> = items
            .chunks(chunk)
            .map(|c| scope.spawn(|| c.iter().map(&f).collect::<Vec<R>>()))
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("a fitting thread panicked"))
            .collect()
    })
}

/// Each tree's radius in each slice (m), and how many of them were measured here (the rest
/// are the tree's other slices' median, or Arbor's DBH). A radius is the median over passes:
/// the returns on the trunk in one pass's sightings (a few seconds, in which drift is
/// millimetres) laid together and a free circle fitted, kept when the arc is wide. Passes are
/// never laid on each other, which drift would smear. Done twice, the second time finding the
/// trunk with the first's radii.
pub fn radii(
    groups: &[Group],
    trees: &[Tree],
    kfs: &[Keyframe],
    poses: &[Pose],
    cfg: &AnchorConfig,
) -> (Vec<[f64; SLICES]>, usize) {
    let mut by_tree: Vec<Vec<&Group>> = vec![Vec::new(); trees.len()];
    for g in groups {
        by_tree[g.tree].push(g);
    }
    for list in &mut by_tree {
        list.sort_by_key(|g| g.k);
    }
    let work: Vec<(&Tree, &Vec<&Group>)> = trees.iter().zip(&by_tree).collect();
    let mut radius: Vec<[f64; SLICES]> = trees.iter().map(|t| [t.dbh / 2.0; SLICES]).collect();
    let mut measured = 0;
    for _ in 0..2 {
        let found = in_parallel(&work, |(tree, list)| {
            let now = radius[list.first().map_or(0, |g| g.tree)];
            let mut seen: [Vec<f64>; SLICES] = Default::default();
            let mut i = 0;
            while i < list.len() {
                // A pass: sightings without a long gap, cut at `radius_span`.
                let mut j = i + 1;
                while j < list.len()
                    && kfs[list[j].k].t - kfs[list[j - 1].k].t <= cfg.pass_gap
                    && kfs[list[j].k].t - kfs[list[i].k].t <= cfg.radius_span
                {
                    j += 1;
                }
                let mut laid: [Vec<P2>; SLICES] = Default::default();
                for g in &list[i..j] {
                    let pose = &poses[g.k];
                    for (s, p) in slices(g, tree, pose).iter().enumerate() {
                        let sensor = [pose.t[0], pose.t[1]];
                        if let Some(found) = sight(p, now[s], sensor, [tree.x, tree.y], cfg) {
                            laid[s].extend(found.on);
                        }
                    }
                }
                for (s, p) in laid.iter().enumerate() {
                    if p.len() < cfg.radius_points {
                        continue;
                    }
                    let Some((c, r, rms)) = fit_free(p) else {
                        continue;
                    };
                    if rms <= cfg.radius_rms
                        && (0.5 * now[s]..=1.6 * now[s] + 0.02).contains(&r)
                        && arc(p, c) >= cfg.radius_arc
                    {
                        seen[s].push(r);
                    }
                }
                i = j;
            }
            let own: Vec<Option<f64>> = seen.iter_mut().map(|v| median(v)).collect();
            let mut all: Vec<f64> = own.iter().flatten().copied().collect();
            (own, median(&mut all))
        });
        measured = 0;
        for ((own, fallback), (r, tree)) in found.iter().zip(radius.iter_mut().zip(trees)) {
            measured += own.iter().flatten().count();
            *r = [fallback.unwrap_or(tree.dbh / 2.0); SLICES];
            for (s, v) in own.iter().enumerate() {
                if let Some(v) = v {
                    r[s] = *v;
                }
            }
        }
    }
    (radius, measured)
}

/// One keyframe's sighting of one slice of one trunk.
#[derive(Clone, Copy, Debug)]
pub struct Fit {
    pub k: usize,
    pub tree: usize,
    pub slice: usize,
    /// The trunk's centre in the keyframe's frame, at the slice's middle height.
    pub q: V3,
    /// Its information in the world's horizontal plane.
    pub w: M2,
    /// The unit vector from the sensor to the centre, horizontal.
    pub view: P2,
    /// How far the centre is from the sensor, horizontally (m).
    pub range: f64,
    /// On the straight line through the keyframe's sightings of this trunk ([`straight`]).
    pub straight: bool,
    pub inliers: usize,
    pub arc: f64,
    pub rms: f64,
    /// A photo's bearing to the trunk's axis ([`bearing_fits`]), not a LiDAR sighting: it
    /// holds the centre across the camera's line of sight only (`w` of rank one).
    pub photo: bool,
    /// For a photo whose lens's calibration is solved: the lens and how `q` moves with its
    /// unknowns ([`graph::PointObs::cal`]).
    pub cal: Option<(usize, [[f64; CAL]; 3])>,
}

/// Every sighting at the poses given: the trunk found in each keyframe's returns in each
/// slice ([`sight`]), with the tree's radius.
pub fn fits(
    groups: &[Group],
    trees: &[Tree],
    radius: &[[f64; SLICES]],
    poses: &[Pose],
    cfg: &AnchorConfig,
) -> Vec<Fit> {
    let per_group = in_parallel(groups, |g| {
        let (tree, pose) = (&trees[g.tree], &poses[g.k]);
        let sensor = [pose.t[0], pose.t[1]];
        let mut out = Vec::new();
        let found: Vec<Vec<Sight>> = slices(g, tree, pose)
            .iter()
            .enumerate()
            .map(|(s, p)| sights(p, radius[g.tree][s], sensor, [tree.x, tree.y], cfg))
            .collect();
        let z: Vec<f64> = (0..SLICES).map(|s| slice_mid(tree, s)).collect();
        let pick: Vec<Option<usize>> = if cfg.straight_slices == 0 {
            found.iter().map(|l| (!l.is_empty()).then_some(0)).collect()
        } else {
            straight(&found, &z, cfg)
        };
        for (s, i) in pick.iter().enumerate() {
            // Off the line, or with no line: the best-voted candidate, trusted less.
            let on_line = i.is_some() && cfg.straight_slices > 0;
            let Some(found) = i.map(|i| &found[s][i]).or(found[s].first()) else {
                continue;
            };
            let (c, h) = (found.c, found.h);
            let to = [c[0] - sensor[0], c[1] - sensor[1]];
            let range = to[0].hypot(to[1]);
            if range < 0.3 {
                continue;
            }
            let view = [to[0] / range, to[1] / range];
            let back = cfg.offset[0] + cfg.offset[1] * range;
            let c = [c[0] - back * view[0], c[1] - back * view[1]];
            let range = range - back;
            // Covariance: the fit's, a floor, and the doubt along the line of sight.
            let scale = 1.0 / (cfg.sigma_point * cfg.sigma_point);
            let Some(cov) = inv2(&[
                [h[0][0] * scale, h[0][1] * scale],
                [h[1][0] * scale, h[1][1] * scale],
            ]) else {
                continue;
            };
            let floor = if on_line || cfg.sigma_loose <= 0.0 {
                cfg.sigma_floor
            } else {
                cfg.sigma_loose
            };
            let (f, b) = (floor.powi(2), cfg.sigma_ray.powi(2));
            let Some(w) = inv2(&[
                [
                    cov[0][0] + f + b * view[0] * view[0],
                    cov[0][1] + b * view[0] * view[1],
                ],
                [
                    cov[1][0] + b * view[1] * view[0],
                    cov[1][1] + f + b * view[1] * view[1],
                ],
            ]) else {
                continue;
            };
            out.push(Fit {
                k: g.k,
                tree: g.tree,
                slice: s,
                q: pose.inv().apply([c[0], c[1], slice_mid(tree, s)]),
                w,
                view,
                range,
                straight: on_line,
                inliers: found.on.len(),
                arc: found.arc,
                rms: found.rms,
                photo: false,
                cal: None,
            });
        }
        out
    });
    per_group.into_iter().flatten().collect()
}

/// The landmarks of the sightings for which `used(tree)` holds: one a slice of a trunk, with
/// a keyframe's sightings scaled so that they count as at most `keyframe_cap`. A sighting
/// further than `pull` from where most of its trunk's sightings put the centre (their median,
/// at `poses`) is left out: it is another stem, or more drift than this pass corrects. Each
/// landmark is held loosely (`hold`) to that median at the poses `start`.
pub fn landmarks(
    fits: &[Fit],
    poses: &[Pose],
    start: &[Pose],
    used: &dyn Fn(usize) -> bool,
    cfg: &AnchorConfig,
) -> Vec<Landmark> {
    let mut by: BTreeMap<(usize, usize), Vec<&Fit>> = BTreeMap::new();
    for f in fits.iter().filter(|f| used(f.tree)) {
        by.entry((f.tree, f.slice)).or_default().push(f);
    }
    let mut kept: Vec<Vec<&Fit>> = Vec::new();
    let mut held: Vec<P2> = Vec::new();
    for list in by.into_values() {
        let c: Vec<V3> = list.iter().map(|f| poses[f.k].apply(f.q)).collect();
        let mid = |axis: usize| median(&mut c.iter().map(|v| v[axis]).collect::<Vec<f64>>());
        let (Some(mx), Some(my)) = (mid(0), mid(1)) else {
            continue;
        };
        let near: Vec<&Fit> = list
            .iter()
            .zip(&c)
            .filter(|(_, v)| (v[0] - mx).hypot(v[1] - my) <= cfg.pull)
            .map(|(f, _)| *f)
            .collect();
        if near.len() >= 2 {
            let at = |axis: usize| {
                median(
                    &mut list
                        .iter()
                        .map(|f| start[f.k].apply(f.q)[axis])
                        .collect::<Vec<f64>>(),
                )
                .unwrap_or(0.0)
            };
            held.push([at(0), at(1)]);
            kept.push(near);
        }
    }
    let mut count: HashMap<usize, f64> = HashMap::new();
    for f in kept.iter().flatten().filter(|f| !f.photo) {
        *count.entry(f.k).or_default() += 1.0;
    }
    kept.iter()
        .zip(&held)
        .map(|(list, at)| Landmark {
            prior: Some((*at, 1.0 / (cfg.hold * cfg.hold))),
            obs: list
                .iter()
                .map(|f| {
                    let s = if f.photo {
                        1.0
                    } else {
                        (cfg.keyframe_cap / count[&f.k]).min(1.0)
                    };
                    PointObs {
                        k: f.k,
                        q: f.q,
                        cal: f.cal,
                        w: [
                            [s * f.w[0][0], s * f.w[0][1]],
                            [s * f.w[1][0], s * f.w[1][1]],
                        ],
                    }
                })
                .collect(),
        })
        .collect()
}

/// Two passes over one slice of one trunk.
#[derive(Clone, Copy, Debug)]
pub struct Pair {
    pub tree: usize,
    pub slice: usize,
    /// The passes' middle times (s, sensor clock).
    pub t: [f64; 2],
    /// The second pass's centre less the first's (m).
    pub d: [f64; 2],
    /// The second pass's mean line of sight less the first's (unit vectors).
    pub e: [f64; 2],
    /// The mean range of the two passes' sightings (m).
    pub range: f64,
    /// The part of `d` a shift of every centre along its line of sight would explain (m,
    /// positive: centres lie too far from the sensor), where the two views differ enough.
    pub along_ray: Option<f64>,
}

impl Pair {
    pub fn gap(&self) -> f64 {
        self.d[0].hypot(self.d[1])
    }

    /// The gap without its part along the difference of the two lines of sight (m): what no
    /// offset of the centres along their lines of sight can explain. The whole gap where the
    /// two views are too alike to tell.
    pub fn across(&self) -> f64 {
        match self.along_ray {
            Some(a) => (self.d[0] - a * self.e[0]).hypot(self.d[1] - a * self.e[1]),
            None => self.gap(),
        }
    }
}

pub struct Score {
    /// Per pass with three or more sightings: the RMS distance of its sightings' centres from
    /// their mean (m). What a sighting is worth, drift apart.
    pub within: Vec<f64>,
    /// The same across each sighting's line of sight only (m).
    pub across: Vec<f64>,
    /// The tree each of those passes is over.
    pub of: Vec<usize>,
    pub pairs: Vec<Pair>,
}

/// How the sightings of each slice of each trunk agree at the poses given.
pub fn score(fits: &[Fit], kfs: &[Keyframe], poses: &[Pose], cfg: &AnchorConfig) -> Score {
    let mut by: BTreeMap<(usize, usize), Vec<&Fit>> = BTreeMap::new();
    for f in fits {
        by.entry((f.tree, f.slice)).or_default().push(f);
    }
    let (mut within, mut across, mut of, mut pairs) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for ((tree, slice), mut list) in by {
        list.sort_by_key(|f| f.k);
        let mut passes: Vec<Vec<&Fit>> = Vec::new();
        for f in list {
            match passes.last_mut() {
                Some(p) if kfs[f.k].t - kfs[p[p.len() - 1].k].t <= cfg.pass_gap => p.push(f),
                _ => passes.push(vec![f]),
            }
        }
        // (middle time, mean centre, mean view) of each pass with two or more sightings.
        let mut means = Vec::new();
        for p in passes.iter().filter(|p| p.len() >= 2) {
            let n = p.len() as f64;
            let c: Vec<V3> = p.iter().map(|f| poses[f.k].apply(f.q)).collect();
            let m = [
                c.iter().map(|v| v[0]).sum::<f64>() / n,
                c.iter().map(|v| v[1]).sum::<f64>() / n,
            ];
            if p.len() >= 3 {
                let ss: f64 = c
                    .iter()
                    .map(|v| (v[0] - m[0]).powi(2) + (v[1] - m[1]).powi(2))
                    .sum();
                within.push((ss / n).sqrt());
                let ss: f64 = c
                    .iter()
                    .zip(p.iter())
                    .map(|(v, f)| ((v[0] - m[0]) * -f.view[1] + (v[1] - m[1]) * f.view[0]).powi(2))
                    .sum();
                across.push((ss / n).sqrt());
                of.push(tree);
            }
            let v = [
                p.iter().map(|f| f.view[0]).sum::<f64>() / n,
                p.iter().map(|f| f.view[1]).sum::<f64>() / n,
            ];
            let t = p.iter().map(|f| kfs[f.k].t).sum::<f64>() / n;
            let r = p.iter().map(|f| f.range).sum::<f64>() / n;
            means.push((t, m, v, r));
        }
        for a in 0..means.len() {
            for b in a + 1..means.len() {
                let d = [means[b].1[0] - means[a].1[0], means[b].1[1] - means[a].1[1]];
                let e = [means[b].2[0] - means[a].2[0], means[b].2[1] - means[a].2[1]];
                let e2 = e[0] * e[0] + e[1] * e[1];
                pairs.push(Pair {
                    tree,
                    slice,
                    t: [means[a].0, means[b].0],
                    d,
                    e,
                    range: 0.5 * (means[a].3 + means[b].3),
                    along_ray: (e2 > 0.5).then(|| (d[0] * e[0] + d[1] * e[1]) / e2),
                });
            }
        }
    }
    Score {
        within,
        across,
        of,
        pairs,
    }
}

/// The common offset of the fitted centres along the line of sight as `a + b × range` (m,
/// positive: too far), by least squares over the pairs of passes that see a trunk from
/// different sides, twice, the second time without the pairs far off the first line. Drift
/// between two passes has no side it prefers, so what the pairs share is the sightings' own:
/// returns in front of the bark (branches), or the sensor's spread in depth. Which is not
/// established.
pub fn ray_offset(pairs: &[Pair]) -> Option<[f64; 2]> {
    ray_offset_held(pairs, None)
}

/// As [`ray_offset`], the slope held at `slope` where given (only the constant is fitted).
pub fn ray_offset_held(pairs: &[Pair], slope: Option<f64>) -> Option<[f64; 2]> {
    let mut use_: Vec<(f64, f64)> = pairs
        .iter()
        .filter_map(|p| p.along_ray.map(|a| (p.range, a)))
        .collect();
    let mut line = None;
    for _ in 0..2 {
        if use_.len() < 30 {
            return line;
        }
        let n = use_.len() as f64;
        let (mx, my) = (
            use_.iter().map(|v| v.0).sum::<f64>() / n,
            use_.iter().map(|v| v.1).sum::<f64>() / n,
        );
        let sxx: f64 = use_.iter().map(|v| (v.0 - mx).powi(2)).sum();
        let sxy: f64 = use_.iter().map(|v| (v.0 - mx) * (v.1 - my)).sum();
        let b = match slope {
            Some(b) => b,
            None if sxx > 1e-9 => sxy / sxx,
            None => 0.0,
        };
        let a = my - b * mx;
        line = Some([a, b]);
        use_.retain(|v| (v.1 - a - b * v.0).abs() <= 0.3);
    }
    line
}

/// What the trunks say of a path's drift, before anything is solved.
#[derive(Clone, Copy, Debug)]
pub struct Drift {
    /// How far apart two passes put a trunk, across the line of sight (m, median over `pairs`).
    pub gap: f64,
    pub pairs: usize,
    /// The same over the pairs more than `gate_far` apart in time, where there are any.
    pub far: Option<(f64, usize)>,
    /// A pass's own scatter across the line of sight (m, median RMS): what `gap` is with no
    /// drift at all.
    pub noise: f64,
    /// Whether the solve should run: `gap` over `gate_factor` × `noise`, from enough pairs.
    pub run: bool,
}

/// Whether the path at `poses` shows drift the trunks could take out: the gap between the passes
/// over each trunk for which `used` holds, against the scatter within a pass. Read from the
/// sightings on a straight trunk where there are any. A path whose passes agree to the
/// sightings' own scatter is left alone: solving it moves it by that scatter and no nearer.
pub fn drift(
    sightings: &[Fit],
    kfs: &[Keyframe],
    poses: &[Pose],
    used: &dyn Fn(usize) -> bool,
    cfg: &AnchorConfig,
) -> Drift {
    let any_straight = sightings.iter().any(|f| f.straight);
    let own: Vec<Fit> = sightings
        .iter()
        .filter(|f| used(f.tree) && (f.straight || !any_straight))
        .copied()
        .collect();
    let mut s = score(&own, kfs, poses, cfg);
    let mut all: Vec<f64> = s.pairs.iter().map(Pair::across).collect();
    let mut far: Vec<f64> = s
        .pairs
        .iter()
        .filter(|p| (p.t[1] - p.t[0]).abs() > cfg.gate_far)
        .map(Pair::across)
        .collect();
    let gap = median(&mut all).unwrap_or(0.0);
    let noise = median(&mut s.across).unwrap_or(f64::INFINITY);
    let run = match cfg.gate {
        Gate::Always | Gate::Trial => true,
        Gate::Never => false,
        Gate::Check => all.len() >= cfg.gate_pairs && gap > cfg.gate_factor * noise,
    };
    Drift {
        gap,
        pairs: all.len(),
        far: median(&mut far).map(|m| (m, far.len())),
        noise,
        run,
    }
}

/// What a [`trial`] makes of a move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Too few patches to judge by: the path is left, and nothing was solved.
    Unjudged,
    /// The passes over a trunk come together, and a pass is not rougher: the move is kept.
    Kept,
    /// The passes do not come together by more than chance.
    NotBetter,
    /// They do, but a single pass is rougher by more than chance.
    Rougher,
}

/// What the trees kept out of a solve say of the move it made ([`trial`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Trial {
    /// The trees kept out of the solve that were seen on two passes, the patches that hold one,
    /// and their pairs of passes.
    pub trees: usize,
    pub patches: usize,
    pub pairs: usize,
    /// How far apart two passes put such a trunk across the line of sight (m, median over the
    /// pairs), on the path as it came and on the moved one.
    pub before: f64,
    pub after: f64,
    /// The 95 % interval of the change from the one to the other (m). None: too few patches.
    pub interval: Option<(f64, f64)>,
    /// The passes of three or more sightings over trees kept out of the solve.
    pub passes: usize,
    /// What such a pass scatters across the line of sight (m, median over the passes), on the
    /// path as it came and on the moved one.
    pub scatter: (f64, f64),
    /// The change of that pass by pass (m, median over the passes), and its 95 % interval.
    /// None: too few patches, or no such pass.
    pub rougher: f64,
    pub rougher_interval: Option<(f64, f64)>,
    pub verdict: Verdict,
    /// Whether the move is to be kept ([`Verdict::Kept`]).
    pub keep: bool,
}

/// Redraws of the patches behind [`Trial::interval`], and the seed they start from.
const TRIAL_DRAWS: usize = 10_000;
const TRIAL_SEED: u64 = 27;

/// SplitMix64: whole numbers only, so the same seed gives the same draws on every machine.
struct Draws(u64);

impl Draws {
    /// One of `0..n`.
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((u128::from(z) * n as u128) >> 64) as usize
    }
}

/// The passes over the trees kept out of the solve (those for which `used` does not hold) and
/// the pairs of them, read as [`drift`] reads the others: from the sightings on a straight trunk
/// where there are any.
fn kept_out(
    sightings: &[Fit],
    kfs: &[Keyframe],
    poses: &[Pose],
    used: &dyn Fn(usize) -> bool,
    cfg: &AnchorConfig,
) -> Score {
    let any_straight = sightings.iter().any(|f| f.straight);
    let own: Vec<Fit> = sightings
        .iter()
        .filter(|f| !used(f.tree) && (f.straight || !any_straight))
        .copied()
        .collect();
    score(&own, kfs, poses, cfg)
}

/// The square of the map a tree stands in ([`AnchorConfig::trial_patch`]).
fn patch(tree: &Tree, cfg: &AnchorConfig) -> (i64, i64) {
    (
        (tree.x / cfg.trial_patch).floor() as i64,
        (tree.y / cfg.trial_patch).floor() as i64,
    )
}

/// How many patches hold a tree with one of the pairs.
fn patches_in(pairs: &[Pair], trees: &[Tree], cfg: &AnchorConfig) -> usize {
    let mut cells: Vec<(i64, i64)> = pairs.iter().map(|p| patch(&trees[p.tree], cfg)).collect();
    cells.sort_unstable();
    cells.dedup();
    cells.len()
}

/// How many trees the pairs are of ([`score`] gives a tree's pairs one after another).
fn trees_in(pairs: &[Pair]) -> usize {
    pairs.chunk_by(|a, b| a.tree == b.tree).count()
}

/// Whether the trees kept out of a solve say that it helped: they had no part in it, so a move
/// that only fits the trunks in the solve to each other does not bring their passes together.
///
/// Two things are read, at `poses` against `start`. The gap: how far apart two passes put such a
/// trunk across the line of sight (the median over the pairs of passes, after less before). The
/// scatter: how rough one pass of three or more sightings draws it (after less before for each
/// pass, and the median of that). The move is to be kept when the passes come together by more
/// than chance, and a single pass is not rougher by more than chance.
///
/// Chance is told apart by drawing the trees again, [`TRIAL_DRAWS`] times. They are drawn by
/// patches of the map ([`AnchorConfig::trial_patch`]), as many as there are, some more than
/// once, each with all its trees, pairs and passes: neighbouring trees go wrong together, and
/// one bad trunk spoils every pair it has, so neither trees nor pairs are independent. The gap
/// is smaller by more than chance when 97.5 % of the draws show it smaller, and a pass rougher
/// when 97.5 % show it rougher. The draws start from a fixed seed: the same sightings and poses
/// always give the same answer.
pub fn trial(
    sightings: &[Fit],
    trees: &[Tree],
    kfs: &[Keyframe],
    start: &[Pose],
    poses: &[Pose],
    used: &dyn Fn(usize) -> bool,
    cfg: &AnchorConfig,
) -> Trial {
    // The passes are told by time alone, so both have the same pairs and passes in the same
    // order.
    let (was, now) = (
        kept_out(sightings, kfs, start, used, cfg),
        kept_out(sightings, kfs, poses, used, cfg),
    );
    // The patches that count, in the order of their squares: those of a tree with a pair, or
    // with a pass of three sightings.
    let mut cells: Vec<(i64, i64)> = (was.pairs.iter().map(|p| p.tree))
        .chain(was.of.iter().copied())
        .map(|tree| patch(&trees[tree], cfg))
        .collect();
    cells.sort_unstable();
    cells.dedup();
    let of = |tree: usize| cells.binary_search(&patch(&trees[tree], cfg)).unwrap_or(0);
    // Each value and which of the patches it is of, smallest first.
    let sorted = |mut v: Vec<(f64, usize)>| {
        v.sort_by(|a, b| a.0.total_cmp(&b.0));
        v
    };
    let gaps = |s: &Score| sorted(s.pairs.iter().map(|p| (p.across(), of(p.tree))).collect());
    let (gap_was, gap_now) = (gaps(&was), gaps(&now));
    let scatters = |v: &[f64]| sorted(v.iter().zip(&was.of).map(|(a, t)| (*a, of(*t))).collect());
    debug_assert!(now.across.len() == was.across.len() && now.pairs.len() == was.pairs.len());
    let change: Vec<f64> = (now.across.iter().zip(&was.across))
        .map(|(a, b)| a - b)
        .collect();
    let rough = scatters(&change);
    // The median where each patch counts `times` over: the smallest value with half of what
    // was drawn at or under it. None: nothing was drawn.
    let drawn = |v: &[(f64, usize)], times: &[usize]| -> Option<f64> {
        let all: usize = v.iter().map(|(_, patch)| times[*patch]).sum();
        let mut under = 0;
        for (value, patch) in v {
            under += times[*patch];
            if under > 0 && 2 * under >= all {
                return Some(*value);
            }
        }
        None
    };
    let mut times = vec![1usize; cells.len()];
    // What is printed is the same median as in the draws, every patch counted once.
    let mid = |v: &[(f64, usize)]| drawn(v, &times).unwrap_or(f64::NAN);
    let patches = patches_in(&was.pairs, trees, cfg);
    let mut out = Trial {
        trees: trees_in(&was.pairs),
        patches,
        pairs: gap_was.len(),
        before: mid(&gap_was),
        after: mid(&gap_now),
        interval: None,
        passes: rough.len(),
        scatter: (mid(&scatters(&was.across)), mid(&scatters(&now.across))),
        rougher: mid(&rough),
        rougher_interval: None,
        verdict: Verdict::Unjudged,
        keep: false,
    };
    if patches < cfg.trial_patches.max(1) {
        return out;
    }
    let mut draws = Draws(TRIAL_SEED);
    let (mut gap, mut pass) = (Vec::new(), Vec::new());
    for _ in 0..TRIAL_DRAWS {
        times.fill(0);
        for _ in 0..cells.len() {
            times[draws.below(cells.len())] += 1;
        }
        // A draw without a pair speaks against the move; one without a pass shows no change.
        gap.push(match (drawn(&gap_now, &times), drawn(&gap_was, &times)) {
            (Some(now), Some(was)) => now - was,
            _ => f64::INFINITY,
        });
        pass.push(drawn(&rough, &times).unwrap_or(0.0));
    }
    let interval = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        let at = |q: f64| {
            let x = q * (v.len() - 1) as f64;
            let (i, u) = (x.floor() as usize, x.fract());
            let (a, b) = (v[i], v[(i + 1).min(v.len() - 1)]);
            // Two draws without a pair are both without end, and so is what lies between them.
            if u == 0.0 || a == b {
                a
            } else {
                a + u * (b - a)
            }
        };
        (at(0.025), at(0.975))
    };
    let together = interval(&mut gap);
    out.interval = Some(together);
    if !rough.is_empty() {
        out.rougher_interval = Some(interval(&mut pass));
    }
    out.verdict = match out.rougher_interval {
        _ if together.1 >= 0.0 => Verdict::NotBetter,
        Some((lo, _)) if lo > 0.0 && out.rougher >= cfg.trial_rough => Verdict::Rougher,
        _ => Verdict::Kept,
    };
    out.keep = out.verdict == Verdict::Kept;
    out
}

pub struct Solution {
    pub poses: Vec<Pose>,
    /// What the trunks said of the starting path, and with it whether the solve ran.
    pub drift: Drift,
    /// The sightings' offset along the line of sight taken out of every sighting ([`ray_offset`]).
    pub offset: [f64; 2],
    /// The pairs of passes at the start, before that offset was taken out.
    pub raw: Vec<Pair>,
    /// The sightings at the poses the pass started from, and at those it ended on.
    pub before: Vec<Fit>,
    pub after: Vec<Fit>,
    pub landmarks: usize,
    /// The sigma a sighting was trusted to at best (m), on a straight trunk and off it.
    pub sigma: f64,
    pub sigma_loose: f64,
    /// How far the keyframe that moved most moved in each round (m).
    pub rounds: Vec<f64>,
    /// Each lens's calibration as solved (empty unless asked for), and its covariance.
    pub calib: Vec<[f64; CAL]>,
    pub calib_cov: Option<Vec<Vec<f64>>>,
    /// With `--wide`: its plan (which sightings, the LiDAR's then the photos', are of one trunk;
    /// the constellation edges), and how many of `rounds` were coarse.
    pub wide: Option<crate::wide::Plan>,
    pub coarse: usize,
    /// With [`Gate::Trial`]: what the solve left behind elsewhere, as it was before.
    traces: Option<graph::Traces>,
}

impl Solution {
    /// Undoes the solve and whatever solves followed it: what is left is what the pass gives
    /// with [`Gate::Never`]. For a trial whose move is not kept.
    pub fn put_back(&mut self, start: &[Pose], theta0: &[[f64; CAL]]) {
        self.poses = start.to_vec();
        self.landmarks = 0;
        self.rounds = Vec::new();
        self.calib = theta0.to_vec();
        self.calib_cov = None;
        self.coarse = 0;
        if let Some(t) = self.traces.take() {
            t.put_back();
        }
    }
}

/// The tree-anchor pass: finds every sighting at the poses `start`, then (where [`drift`] says
/// the path needs it, or for a [`trial`] the caller is to make of the result) solves the graph of
/// `edges` with the trunks of the trees for which `used` holds as landmarks, and again from
/// the result (choosing each trunk's sightings afresh) until the keyframes settle.
#[allow(clippy::too_many_arguments)]
pub fn solve(
    kfs: &[Keyframe],
    start: &[Pose],
    edges: &[Edge],
    groups: &[Group],
    trees: &[Tree],
    radius: &[[f64; SLICES]],
    used: &dyn Fn(usize) -> bool,
    heights: &[graph::HeightMark],
    height_drift: bool,
    photos: &[Fit],
    theta0: &[[f64; CAL]],
    cfg: &AnchorConfig,
    graph_cfg: &graph::GraphConfig,
) -> Solution {
    solve_wide(
        kfs,
        start,
        edges,
        groups,
        trees,
        radius,
        used,
        heights,
        height_drift,
        photos,
        theta0,
        cfg,
        graph_cfg,
        None,
    )
}

/// What `--wide` adds to [`solve`]: from the sightings (the LiDAR's, then the photos') and the
/// settings the pass arrived at, its plan ([`crate::wide::Plan`]), and the coarse rounds'
/// settings.
pub type WideHook<'a> = (
    &'a dyn Fn(&[Fit], &AnchorConfig) -> crate::wide::Plan,
    crate::wide::WideConfig,
);

/// As [`solve`]; with `wide`, the solve runs on its association ([`crate::wide::settle`]).
#[allow(clippy::too_many_arguments)]
pub fn solve_wide(
    kfs: &[Keyframe],
    start: &[Pose],
    edges: &[Edge],
    groups: &[Group],
    trees: &[Tree],
    radius: &[[f64; SLICES]],
    used: &dyn Fn(usize) -> bool,
    heights: &[graph::HeightMark],
    height_drift: bool,
    photos: &[Fit],
    theta0: &[[f64; CAL]],
    cfg: &AnchorConfig,
    graph_cfg: &graph::GraphConfig,
    wide: Option<WideHook>,
) -> Solution {
    let odo: Vec<Pose> = kfs.iter().map(|k| k.pose).collect();
    // The sightings' offset along the line of sight, from the trees in the solve.
    let raw = score(&fits(groups, trees, radius, start, cfg), kfs, start, cfg).pairs;
    let own: Vec<Pair> = raw.iter().filter(|p| used(p.tree)).copied().collect();
    let offset =
        ray_offset_held(&own, cfg.ray_slope).unwrap_or([0.0, cfg.ray_slope.unwrap_or(0.0)]);
    let cfg = &AnchorConfig { offset, ..*cfg };
    // What a sighting is worth is measured: the scatter of a pass's sightings of one trunk
    // across the line of sight, where drift plays no part, becomes the floor of every
    // sighting's sigma.
    // Measured apart for the sightings on a straight trunk and for the rest.
    let found = fits(groups, trees, radius, start, cfg);
    let floor_of = |want: bool| {
        let part: Vec<Fit> = found
            .iter()
            .filter(|f| f.straight == want)
            .copied()
            .collect();
        median(&mut score(&part, kfs, start, cfg).across)
    };
    let tight = floor_of(true)
        .unwrap_or(cfg.sigma_floor)
        .max(cfg.sigma_floor);
    let cfg = &AnchorConfig {
        sigma_floor: tight,
        sigma_loose: floor_of(false).unwrap_or(tight).max(tight),
        ..*cfg
    };
    // The sightings are found once, at the first pass's poses: a trunk's centre in its
    // keyframe's own frame does not depend on where the keyframe is put, so the solve moves
    // the poses under one fixed set of sightings.
    let before = fits(groups, trees, radius, start, cfg);
    let drift = drift(&before, kfs, start, used, cfg);
    let all = [before.as_slice(), photos].concat();
    let plan = wide.as_ref().map(|(make, _)| make(&all, cfg));
    // A trial with too few patches of trees to judge the move by is not solved. One that is may
    // be undone.
    let trial = cfg.gate == Gate::Trial;
    let judged = !trial
        || patches_in(&kept_out(&before, kfs, start, used, cfg).pairs, trees, cfg)
            >= cfg.trial_patches;
    let traces = trial.then(|| graph::traces(graph_cfg));
    let mut coarse = 0;
    let (poses, count, rounds, calib, calib_cov) =
        if judged && (drift.run || (height_drift && cfg.gate != Gate::Never)) {
            // Photo bearings join the trunks' landmarks in the solve only: the drift check and
            // the scores stay the LiDAR's. With --wide and a pattern match, its settle (the lens
            // calibration then stays as given).
            match (&plan, &wide) {
                (Some(plan), Some((_, wcfg))) if wcfg.solve && !plan.plain => {
                    let more = [edges, plan.edges.as_slice()].concat();
                    let (p, n, r, c) = crate::wide::settle(
                        &odo,
                        &plan.from,
                        &plan.from,
                        &more,
                        &all,
                        &plan.assoc,
                        used,
                        heights,
                        cfg,
                        wcfg,
                        graph_cfg,
                    );
                    coarse = c;
                    (p, n, r, theta0.to_vec(), None)
                }
                _ => {
                    let s = settle_cal(
                        &odo, start, start, theta0, edges, &all, used, heights, cfg, graph_cfg,
                    );
                    (s.poses, s.landmarks, s.rounds, s.theta, s.cov)
                }
            }
        } else {
            (start.to_vec(), 0, Vec::new(), theta0.to_vec(), None)
        };
    Solution {
        poses,
        drift,
        offset,
        raw,
        after: before.clone(),
        before,
        landmarks: count,
        sigma: cfg.sigma_floor,
        sigma_loose: cfg.sigma_loose,
        rounds,
        calib,
        calib_cov,
        wide: plan,
        coarse,
        traces,
    }
}

/// One photo's bearing to a trunk's axis (`rescan bearings`): the shutter time, the camera's
/// centre and the horizontal bearing from it to the axis, measured between the trunk's two
/// outline edges in the image (the radius cancels), in the world of the path the camera job
/// was placed on; and the horizontal distance to the axis the tree table gives.
#[derive(Clone, Copy, Debug)]
pub struct Bearing {
    pub t: f64,
    pub tree: u32,
    pub c: V3,
    pub az: f64,
    pub dist: f64,
    /// The lens, an index into the names [`read_bearings_lenses`] gives.
    pub lens: usize,
    /// The camera and the body at the shutter time, where the file has them.
    pub cam: Option<CamAt>,
}

/// A photo's camera as its job placed it, and the body's motion at its shutter time (`rescan
/// bearings --traj`), all in the world of the job's path.
#[derive(Clone, Copy, Debug)]
pub struct CamAt {
    /// The camera's rotation (camera to world).
    pub r_wc: M3,
    /// The measured ray to the trunk's axis, in the camera's frame.
    pub m: V3,
    /// The body's rotation (body to world).
    pub r_wb: M3,
    /// The body's angular rate in the world (rad/s) and the camera centre's velocity (m/s).
    pub w: V3,
    pub v: V3,
}

/// `bearings.tsv` of `rescan bearings` (columns t, frame, lens, tree, cx, cy, cz, az_rad,
/// dist_m, ...).
pub fn read_bearings(path: &Path) -> io::Result<Vec<Bearing>> {
    Ok(read_bearings_lenses(path)?.0)
}

/// As [`read_bearings`], with the lenses' names (sorted; [`Bearing::lens`] indexes them) and,
/// where the file has the columns (qx..qw, mx..mz, bqx..bqw, wx..wz, vx..vz), each photo's
/// camera and body ([`CamAt`]).
pub fn read_bearings_lenses(path: &Path) -> io::Result<(Vec<Bearing>, Vec<String>)> {
    let mut lines = BufReader::new(File::open(path)?).lines();
    let head: Vec<String> = match lines.next() {
        Some(h) => h?.split('\t').map(str::to_owned).collect(),
        None => return Ok((Vec::new(), Vec::new())),
    };
    let at = |n: &str| head.iter().position(|h| h == n);
    let names = |ns: &[&str]| -> Option<Vec<usize>> { ns.iter().map(|n| at(n)).collect() };
    let q_wc = names(&["qx", "qy", "qz", "qw"]);
    let ray = names(&["mx", "my", "mz"]);
    let q_wb = names(&["bqx", "bqy", "bqz", "bqw"]);
    let rate = names(&["wx", "wy", "wz"]);
    let vel = names(&["vx", "vy", "vz"]);
    let mut rows = Vec::new();
    for line in lines {
        let line = line?;
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 9 {
            continue;
        }
        let n = |i: usize| f.get(i).and_then(|v| v.parse::<f64>().ok());
        let vals = |c: &Option<Vec<usize>>| -> Option<Vec<f64>> {
            c.as_ref()?
                .iter()
                .map(|&i| n(i).filter(|v| v.is_finite()))
                .collect()
        };
        let cam = (|| {
            let (q, m, b, w, v) = (
                vals(&q_wc)?,
                vals(&ray)?,
                vals(&q_wb)?,
                vals(&rate)?,
                vals(&vel)?,
            );
            Some(CamAt {
                r_wc: Pose::from_quat([0.0; 3], [q[0], q[1], q[2], q[3]]).r,
                m: [m[0], m[1], m[2]],
                r_wb: Pose::from_quat([0.0; 3], [b[0], b[1], b[2], b[3]]).r,
                w: [w[0], w[1], w[2]],
                v: [v[0], v[1], v[2]],
            })
        })();
        if let (Some(t), Ok(tree), Some(x), Some(y), Some(z), Some(az), Some(dist)) =
            (n(0), f[3].parse::<u32>(), n(4), n(5), n(6), n(7), n(8))
        {
            rows.push((
                f[2].to_owned(),
                Bearing {
                    t,
                    tree,
                    c: [x, y, z],
                    az,
                    dist,
                    lens: 0,
                    cam,
                },
            ));
        }
    }
    let mut lenses: Vec<String> = rows.iter().map(|(l, _)| l.clone()).collect();
    lenses.sort();
    lenses.dedup();
    let out = rows
        .into_iter()
        .map(|(l, mut b)| {
            b.lens = lenses.binary_search(&l).unwrap_or(0);
            b
        })
        .collect();
    Ok((out, lenses))
}

/// How a photo's bearing point moves with its lens's calibration θ ([`graph::CAL`], each the
/// job's error: the mount's turn ε in the body's frame, the clock τ = the job's stamp less the
/// true shutter time, the centre's shift δ in the body's frame): the true camera is
/// R_true = Exp(Ω) R_job with Ω = −R_wb ε − ω τ, its bearing az + a · Ω for
/// a = (−tan e · cos az, −tan e · sin az, 1) and e the measured ray's elevation, and its centre
/// c − v τ − R_wb δ. The point on the true bearing at the tree's distance then lies n (g · θ)
/// from the measured one, n the bearing's normal (anticlockwise); this gives g.
pub fn bearing_row(az: f64, dist: f64, cam: &CamAt) -> [f64; CAL] {
    let (ca, sa) = (az.cos(), az.sin());
    let m = crate::math::apply(&cam.r_wc, cam.m);
    let h = m[0].hypot(m[1]);
    let tan_e = if h > 1e-9 { m[2] / h } else { 0.0 };
    let a = [-tan_e * ca, -tan_e * sa, 1.0];
    let n = [-sa, ca, 0.0];
    let mut g = [0.0; CAL];
    for j in 0..3 {
        // ∂az/∂ε_j = −(a · R_wb e_j); ∂(n · c)/∂δ_j = −(n · R_wb e_j)
        let (mut ar, mut nr) = (0.0, 0.0);
        for i in 0..3 {
            ar += a[i] * cam.r_wb[i][j];
            nr += n[i] * cam.r_wb[i][j];
        }
        g[j] = -dist * ar;
        g[4 + j] = -nr;
    }
    let aw: f64 = (0..3).map(|i| a[i] * cam.w[i]).sum();
    let nv: f64 = (0..3).map(|i| n[i] * cam.v[i]).sum();
    g[3] = -dist * aw - nv;
    g
}

/// The photo bearings as sightings of their trunk's breast-height slice: the point on the
/// measured bearing at the tree table's distance, carried into the frame of the keyframe
/// nearest in time by `path` (the poses the camera job was placed on), with information
/// 1/(distance × `sigma`)² across the bearing and none along it, turned into the world of
/// `start` (the poses the solve starts from). Bearings of trees not in `trees` are dropped.
pub fn bearing_fits(
    bearings: &[Bearing],
    kfs: &[Keyframe],
    path: &[Pose],
    start: &[Pose],
    trees: &[Tree],
    sigma: f64,
    calib: bool,
) -> Vec<Fit> {
    let by_id: HashMap<u32, usize> = trees.iter().enumerate().map(|(i, t)| (t.id, i)).collect();
    let slice = ((BELOW / SLICE) as usize).min(SLICES - 1);
    let turn = |r: &Pose, v: V3| {
        Pose {
            r: r.r,
            t: [0.0; 3],
        }
        .apply(v)
    };
    let back = |r: &Pose, v: V3| {
        Pose {
            r: r.r,
            t: [0.0; 3],
        }
        .inv()
        .apply(v)
    };
    let mut out = Vec::new();
    for b in bearings {
        let Some(&tree) = by_id.get(&b.tree) else {
            continue;
        };
        let i = kfs.partition_point(|k| k.t < b.t);
        let k = match (i.checked_sub(1), kfs.get(i)) {
            (Some(a), Some(_)) if (b.t - kfs[a].t) <= (kfs[i].t - b.t) => a,
            (Some(a), None) => a,
            (_, Some(_)) => i,
            (None, None) => continue,
        };
        let (ca, sa) = (b.az.cos(), b.az.sin());
        let p = [b.c[0] + b.dist * ca, b.c[1] + b.dist * sa, trees[tree].z];
        let q = path[k].inv().apply(p);
        // The bearing's normal, through the keyframe's own frame into the start's world.
        let n = turn(&start[k], back(&path[k], [-sa, ca, 0.0]));
        let nn = n[0].hypot(n[1]);
        let v = turn(&start[k], back(&path[k], [ca, sa, 0.0]));
        let vn = v[0].hypot(v[1]);
        if nn < 0.5 || vn < 0.5 || b.dist <= 0.0 {
            continue;
        }
        let (nx, ny) = (n[0] / nn, n[1] / nn);
        let info = 1.0 / (b.dist * sigma).powi(2);
        // With the calibration solved: the point moves across the bearing by g · θ, in the
        // job's world, carried into the keyframe's frame as the point is.
        let cal = match (calib, &b.cam) {
            (true, Some(cam)) => {
                let g = bearing_row(b.az, b.dist, cam);
                let world = [g.map(|v| -sa * v), g.map(|v| ca * v), [0.0; CAL]];
                let r = &path[k].r;
                let mut d = [[0.0; CAL]; 3];
                for (m, row) in d.iter_mut().enumerate() {
                    for (p, v) in row.iter_mut().enumerate() {
                        *v = (0..3).map(|i| r[i][m] * world[i][p]).sum();
                    }
                }
                Some((b.lens, d))
            }
            _ => None,
        };
        out.push(Fit {
            k,
            tree,
            slice,
            q,
            w: [
                [info * nx * nx, info * nx * ny],
                [info * ny * nx, info * ny * ny],
            ],
            view: [v[0] / vn, v[1] / vn],
            range: b.dist,
            straight: false,
            inliers: 0,
            arc: 0.0,
            rms: 0.0,
            photo: true,
            cal,
        });
    }
    out
}

/// The solve under a fixed set of sightings: the graph of `edges` from the poses `start`, with
/// the trunks of the trees for which `used` holds as landmarks, and again from the result
/// (choosing each trunk's sightings afresh) until the keyframes settle. Roll and pitch are
/// held to `odo`'s. Returns the poses, the number of landmarks and how far the keyframe that
/// moved most moved in each round (m).
#[allow(clippy::too_many_arguments)]
pub fn settle(
    odo: &[Pose],
    start: &[Pose],
    edges: &[Edge],
    sightings: &[Fit],
    used: &dyn Fn(usize) -> bool,
    heights: &[graph::HeightMark],
    cfg: &AnchorConfig,
    graph_cfg: &graph::GraphConfig,
) -> (Vec<Pose>, usize, Vec<f64>) {
    settle_from(
        odo, start, start, edges, sightings, used, heights, cfg, graph_cfg,
    )
}

/// What [`settle_cal`] gives.
pub struct Settled {
    pub poses: Vec<Pose>,
    pub landmarks: usize,
    pub rounds: Vec<f64>,
    pub theta: Vec<[f64; CAL]>,
    pub cov: Option<Vec<Vec<f64>>>,
}

/// As [`settle_from`], with the lenses' calibration solved with the poses from `theta0` (empty:
/// none), carried from round to round ([`graph::solve_cal`]).
#[allow(clippy::too_many_arguments)]
pub fn settle_cal(
    odo: &[Pose],
    start: &[Pose],
    from: &[Pose],
    theta0: &[[f64; CAL]],
    edges: &[Edge],
    sightings: &[Fit],
    used: &dyn Fn(usize) -> bool,
    heights: &[graph::HeightMark],
    cfg: &AnchorConfig,
    graph_cfg: &graph::GraphConfig,
) -> Settled {
    let mut poses = from.to_vec();
    let mut theta = theta0.to_vec();
    let (mut rounds, mut count, mut cov) = (Vec::new(), 0, None);
    for _ in 0..cfg.rounds {
        let marks = landmarks(sightings, &poses, start, used, cfg);
        count = marks.len();
        let next = graph::solve_cal(odo, &poses, &theta, edges, &marks, heights, graph_cfg);
        let moved = poses
            .iter()
            .zip(&next.poses)
            .map(|(a, b)| graph::apart(a, b))
            .fold(0.0f64, f64::max);
        poses = next.poses;
        theta = next.theta;
        cov = next.cov;
        rounds.push(moved);
        if moved < cfg.settle {
            break;
        }
    }
    Settled {
        poses,
        landmarks: count,
        rounds,
        theta,
        cov,
    }
}

/// As [`settle`], from the poses `from` (an earlier solve's) rather than `start`; the trunks are
/// still held loosely to where `start` puts them.
#[allow(clippy::too_many_arguments)]
pub fn settle_from(
    odo: &[Pose],
    start: &[Pose],
    from: &[Pose],
    edges: &[Edge],
    sightings: &[Fit],
    used: &dyn Fn(usize) -> bool,
    heights: &[graph::HeightMark],
    cfg: &AnchorConfig,
    graph_cfg: &graph::GraphConfig,
) -> (Vec<Pose>, usize, Vec<f64>) {
    let mut poses = from.to_vec();
    let (mut rounds, mut count) = (Vec::new(), 0);
    for _ in 0..cfg.rounds {
        let marks = landmarks(sightings, &poses, start, used, cfg);
        count = marks.len();
        let next = graph::solve_with(odo, &poses, edges, &marks, heights, graph_cfg);
        let moved = poses
            .iter()
            .zip(&next)
            .map(|(a, b)| graph::apart(a, b))
            .fold(0.0f64, f64::max);
        poses = next;
        rounds.push(moved);
        if moved < cfg.settle {
            break;
        }
    }
    (poses, count, rounds)
}

/// One keyframe's sighting of the ground at a trunk: the ground under the trunk's centre, in
/// the keyframe's frame. Like a trunk sighting it is found once, at the first pass's poses, and
/// does not depend on where the keyframe is put.
#[derive(Clone, Copy, Debug)]
pub struct GroundFit {
    pub k: usize,
    pub tree: usize,
    pub q: V3,
    pub points: usize,
    /// The returns on the ground's lower envelope, their RMS about it (m).
    pub rms: f64,
    /// The fitted ground's slope (rise over run).
    pub slope: f64,
}

/// A ground sighting needs this many returns, spread at least this far (m, the smaller
/// standard deviation across the ground) round the trunk.
pub const GROUND_POINTS: usize = 30;
pub const GROUND_SPREAD: f64 = 0.2;
/// Returns more than this above the fitted ground are brush, litter or the trunk's foot (m).
pub const GROUND_LIFT: f64 = 0.04;

/// The ground under each trunk, by keyframe ([`GroundFit`]). `ground` holds each keyframe's
/// returns round each trunk ([`group`] of `ground.bin`). The ground is a plane fitted to their
/// lower envelope (returns above it are dropped and the plane fitted again), read at the
/// trunk's centre: that keyframe's own sighting of the trunk's lowest slice where it has one,
/// so that sideways drift on a slope does not turn into height, else where the tree was mapped.
pub fn ground_fits(
    ground: &[Group],
    fits: &[Fit],
    trees: &[Tree],
    start: &[Pose],
) -> Vec<GroundFit> {
    let mut centre: HashMap<(usize, usize), (usize, V3)> = HashMap::new();
    for f in fits {
        let e = centre.entry((f.k, f.tree)).or_insert((f.slice, f.q));
        if f.slice < e.0 {
            *e = (f.slice, f.q);
        }
    }
    let one = |g: &Group| -> Option<GroundFit> {
        if g.points.len() < GROUND_POINTS {
            return None;
        }
        let pose = &start[g.k];
        let c = match centre.get(&(g.k, g.tree)) {
            Some((_, q)) => {
                let w = pose.apply(*q);
                [w[0], w[1]]
            }
            None => [trees[g.tree].x, trees[g.tree].y],
        };
        let p: Vec<V3> = g
            .points
            .iter()
            .map(|q| {
                let w = pose.apply([f64::from(q[0]), f64::from(q[1]), f64::from(q[2])]);
                [w[0] - c[0], w[1] - c[1], w[2]]
            })
            .collect();
        let n = p.len() as f64;
        let (mx, my) = (
            p.iter().map(|v| v[0]).sum::<f64>() / n,
            p.iter().map(|v| v[1]).sum::<f64>() / n,
        );
        let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
        for v in &p {
            sxx += (v[0] - mx).powi(2);
            syy += (v[1] - my).powi(2);
            sxy += (v[0] - mx) * (v[1] - my);
        }
        let (sxx, syy, sxy) = (sxx / n, syy / n, sxy / n);
        let least = 0.5 * (sxx + syy) - (0.25 * (sxx - syy).powi(2) + sxy * sxy).sqrt();
        if least.max(0.0).sqrt() < GROUND_SPREAD {
            return None;
        }
        let mut keep: Vec<bool> = vec![true; p.len()];
        let mut plane = [0.0; 3];
        let mut rms = 0.0;
        for _ in 0..8 {
            let mut h = [[0.0; 3]; 3];
            let mut b = [0.0; 3];
            for (v, _) in p.iter().zip(&keep).filter(|(_, k)| **k) {
                let row = [1.0, v[0], v[1]];
                for i in 0..3 {
                    b[i] += row[i] * v[2];
                    for j in 0..3 {
                        h[i][j] += row[i] * row[j];
                    }
                }
            }
            plane = solve3(&h, &b)?;
            let res = |v: &V3| v[2] - (plane[0] + plane[1] * v[0] + plane[2] * v[1]);
            let next: Vec<bool> = p.iter().map(|v| res(v) <= GROUND_LIFT).collect();
            let kept: Vec<f64> = p
                .iter()
                .zip(&next)
                .filter(|(_, k)| **k)
                .map(|(v, _)| res(v))
                .collect();
            if kept.len() < GROUND_POINTS {
                return None;
            }
            rms = (kept.iter().map(|r| r * r).sum::<f64>() / kept.len() as f64).sqrt();
            if next == keep {
                break;
            }
            keep = next;
        }
        Some(GroundFit {
            k: g.k,
            tree: g.tree,
            q: pose.inv().apply([c[0], c[1], plane[0]]),
            points: keep.iter().filter(|k| **k).count(),
            rms,
            slope: plane[1].hypot(plane[2]),
        })
    };
    in_parallel(ground, one).into_iter().flatten().collect()
}

/// How the ground under the trunks agrees with itself at `poses`: the passes over each tree
/// (split where `pass_gap` passes without a sighting), each pass's median height.
#[derive(Clone, Debug, Default)]
pub struct HeightCheck {
    pub sightings: usize,
    pub trees: usize,
    /// Trees seen on two passes or more.
    pub trees_passes: usize,
    /// A sighting's distance from its pass's median (m, median): the noise of one sighting.
    pub within: f64,
    /// Two passes' medians apart (m, median, 90 %), over this many pairs of passes.
    pub gap: f64,
    pub gap90: f64,
    pub pairs: usize,
    /// Whether the height drift is worth a solve: `gap` over `gate_factor` × `within`.
    pub run: bool,
}

pub fn height_check(
    gf: &[GroundFit],
    kfs: &[Keyframe],
    poses: &[Pose],
    pick: &dyn Fn(usize) -> bool,
    cfg: &AnchorConfig,
) -> HeightCheck {
    let mut by: BTreeMap<usize, Vec<(f64, f64)>> = BTreeMap::new();
    for g in gf.iter().filter(|g| pick(g.tree)) {
        by.entry(g.tree)
            .or_default()
            .push((kfs[g.k].t, poses[g.k].apply(g.q)[2]));
    }
    let (mut within, mut gaps) = (Vec::new(), Vec::new());
    let mut out = HeightCheck {
        sightings: by.values().map(Vec::len).sum(),
        trees: by.len(),
        ..HeightCheck::default()
    };
    for list in by.values_mut() {
        list.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut passes: Vec<Vec<f64>> = vec![vec![list[0].1]];
        for w in list.windows(2) {
            if w[1].0 - w[0].0 > cfg.pass_gap {
                passes.push(Vec::new());
            }
            passes.last_mut().unwrap().push(w[1].1);
        }
        let mids: Vec<f64> = passes
            .iter_mut()
            .map(|p| {
                let m = median(&mut p.clone()).unwrap_or(0.0);
                within.extend(p.iter().map(|z| (z - m).abs()));
                m
            })
            .collect();
        if mids.len() > 1 {
            out.trees_passes += 1;
        }
        for i in 0..mids.len() {
            for j in i + 1..mids.len() {
                gaps.push((mids[i] - mids[j]).abs());
            }
        }
    }
    out.within = median(&mut within).unwrap_or(0.0);
    out.pairs = gaps.len();
    gaps.sort_by(f64::total_cmp);
    if !gaps.is_empty() {
        out.gap = gaps[gaps.len() / 2];
        out.gap90 = gaps[((gaps.len() - 1) as f64 * 0.9).round() as usize];
    }
    out.run = out.pairs >= cfg.gate_pairs && out.gap > cfg.gate_factor * out.within;
    out
}

/// The height landmarks: the ground under each tree for which `used` holds, seen from two
/// keyframes or more, each sighting trusted to `sigma` (m), a keyframe's sightings counting as
/// at most `keyframe_cap`, each height held to where `start` puts it by `hold`.
pub fn height_marks(
    gf: &[GroundFit],
    start: &[Pose],
    used: &dyn Fn(usize) -> bool,
    sigma: f64,
    cfg: &AnchorConfig,
) -> Vec<graph::HeightMark> {
    let mut by: BTreeMap<usize, Vec<&GroundFit>> = BTreeMap::new();
    let mut count: HashMap<usize, f64> = HashMap::new();
    for g in gf.iter().filter(|g| used(g.tree)) {
        by.entry(g.tree).or_default().push(g);
        *count.entry(g.k).or_default() += 1.0;
    }
    by.into_values()
        .filter(|list| list.len() >= 2)
        .map(|list| {
            let at = median(
                &mut list
                    .iter()
                    .map(|g| start[g.k].apply(g.q)[2])
                    .collect::<Vec<f64>>(),
            )
            .unwrap_or(0.0);
            graph::HeightMark {
                prior: Some((at, 1.0 / (cfg.hold * cfg.hold))),
                obs: list
                    .iter()
                    .map(|g| graph::HeightObs {
                        k: g.k,
                        q: g.q,
                        w: (cfg.keyframe_cap / count[&g.k]).min(1.0) / (sigma * sigma),
                    })
                    .collect(),
            }
        })
        .collect()
}

/// A plain table of the sightings, for figures: tree, slice, keyframe, time, the centre at
/// `a` and at `b`, the radius and the fit's quality.
#[allow(clippy::too_many_arguments)]
pub fn write_fits(
    path: &Path,
    fits: &[Fit],
    kfs: &[Keyframe],
    trees: &[Tree],
    radius: &[[f64; SLICES]],
    a: &[Pose],
    b: &[Pose],
    held: &dyn Fn(usize) -> bool,
) -> io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    writeln!(
        w,
        "tree\tslice\theld\tkeyframe\tt\tx_before\ty_before\tx_after\ty_after\tradius\tinliers\tarc_deg\trms\tstraight"
    )?;
    for f in fits {
        let (p, q) = (a[f.k].apply(f.q), b[f.k].apply(f.q));
        writeln!(
            w,
            "{}\t{}\t{}\t{}\t{:.3}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{:.0}\t{:.4}\t{}",
            trees[f.tree].id,
            f.slice,
            u8::from(held(f.tree)),
            f.k,
            kfs[f.k].t,
            p[0],
            p[1],
            q[0],
            q[1],
            radius[f.tree][f.slice],
            f.inliers,
            f.arc.to_degrees(),
            f.rms,
            u8::from(f.straight)
        )?;
    }
    w.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A solve undone gives back the path it started from and the lens calibration it was given,
    /// and keeps no count of the solve.
    #[test]
    fn a_solve_undone_leaves_the_path_and_the_lens_calibration_as_given() {
        let start = vec![Pose::IDENTITY; 3];
        let theta0 = vec![[0.0; CAL]; 2];
        let mut moved = start.clone();
        moved[1].t[0] = 0.1;
        let mut sol = Solution {
            poses: moved,
            drift: Drift {
                gap: 0.1,
                pairs: 12,
                far: None,
                noise: 0.01,
                run: true,
            },
            offset: [0.0; 2],
            raw: Vec::new(),
            before: Vec::new(),
            after: Vec::new(),
            landmarks: 7,
            sigma: 0.01,
            sigma_loose: 0.03,
            rounds: vec![0.1, 0.01],
            calib: vec![[0.01; CAL]; 2],
            calib_cov: Some(vec![vec![1.0]]),
            wide: None,
            coarse: 1,
            traces: None,
        };
        sol.put_back(&start, &theta0);
        assert!(sol.poses.iter().all(|p| p.t == [0.0; 3]));
        assert_eq!(sol.calib, theta0);
        assert!(sol.calib_cov.is_none());
        assert!(sol.landmarks == 0 && sol.rounds.is_empty() && sol.coarse == 0);
    }

    #[test]
    fn incidence_weight_on_the_circle() {
        // Square on: 1; a ray past the circle: the floor; 60° on its way in: 0.5^k.
        let (c, r) = ([0.0, 0.0], 1.0);
        assert!((incidence_weight([-1.0, 0.0], [-5.0, 0.0], c, r, 2.0) - 1.0).abs() < 1e-12);
        let floor = incidence_weight([-1.0, 3.0], [-5.0, 3.0], c, r, 1.0);
        assert!((floor - 85f64.to_radians().cos()).abs() < 1e-12);
        let h = [-(60f64.to_radians().cos()), 60f64.to_radians().sin()];
        let w = incidence_weight(h, [-5.0, h[1]], c, r, 2.0);
        assert!((w - 0.25).abs() < 1e-9, "{w}");
        // Off: the same fit, bit for bit.
        let p = arc_points([3.0, -2.0], 0.12, 2.0, 4.5, 60);
        let a = fit_fixed(&p, 0.12, [3.05, -1.95], 0.15, 0.03).unwrap();
        let b = fit_fixed_seen(&p, 0.12, [3.05, -1.95], 0.15, 0.03, None).unwrap();
        assert_eq!(a.0, b.0);
        // On, an arc with its grazing ends pushed 2 cm out: the centre moves less towards the sensor.
        let sensor = [3.0 - 6.0 * 3.25f64.cos(), -2.0 - 6.0 * 3.25f64.sin()];
        let biased: Vec<P2> = p
            .iter()
            .map(|q| {
                let d = [q[0] - 3.0, q[1] + 2.0];
                let l = d[0].hypot(d[1]);
                let to = [sensor[0] - 3.0, sensor[1] + 2.0];
                let cos = (d[0] * to[0] + d[1] * to[1]) / (l * to[0].hypot(to[1]));
                let push = 0.02 * (1.0 - cos.max(0.0));
                [q[0] + push * d[0] / l, q[1] + push * d[1] / l]
            })
            .collect();
        let plain = fit_fixed(&biased, 0.12, [3.05, -1.95], 0.15, 0.05)
            .unwrap()
            .0;
        let seen = fit_fixed_seen(
            &biased,
            0.12,
            [3.05, -1.95],
            0.15,
            0.05,
            Some((sensor, 2.0)),
        )
        .unwrap()
        .0;
        let err = |c: P2| (c[0] - 3.0).hypot(c[1] + 2.0);
        assert!(err(seen) < err(plain), "{} {}", err(seen), err(plain));
    }

    fn arc_points(c: P2, r: f64, from: f64, to: f64, n: usize) -> Vec<P2> {
        (0..n)
            .map(|i| {
                let a = from + (to - from) * i as f64 / (n - 1) as f64;
                // A fixed ripple of a few millimetres stands in for range noise.
                let e = 0.004 * ((i * 7919) % 13) as f64 / 13.0 - 0.002;
                [c[0] + (r + e) * a.cos(), c[1] + (r + e) * a.sin()]
            })
            .collect()
    }

    #[test]
    fn a_third_of_a_circle_gives_its_centre_and_radius() {
        let p = arc_points([3.0, -2.0], 0.12, 0.4, 0.4 + 2.2, 80);
        let (c, r, rms) = fit_free(&p).unwrap();
        assert!(
            (c[0] - 3.0).abs() < 0.004 && (c[1] + 2.0).abs() < 0.004,
            "{c:?}"
        );
        assert!((r - 0.12).abs() < 0.004, "{r}");
        assert!(rms < 0.003);
        assert!((arc(&p, c).to_degrees() - 126.0).abs() < 5.0);
        let (c, _, on, _) = fit_fixed(&p, 0.12, [3.05, -1.95], 0.15, 0.03).unwrap();
        assert!(
            (c[0] - 3.0).abs() < 0.003 && (c[1] + 2.0).abs() < 0.003,
            "{c:?}"
        );
        assert_eq!(on.len(), 80);
    }

    #[test]
    fn the_nearest_trunk_within_reach() {
        let tree = |id, x: f64| Tree {
            id,
            x,
            y: 0.0,
            z: 1.3,
            dbh: 0.2,
        };
        let index = TreeIndex::new(vec![tree(7, 0.0), tree(9, 1.9)], 0.6);
        assert_eq!(index.nearest([0.3, 0.1, 1.0]), Some(0));
        assert_eq!(index.nearest([1.5, 0.0, 2.0]), Some(1));
        assert_eq!(index.nearest([0.3, 0.1, 4.0]), None);
        assert_eq!(index.nearest([0.9, 0.9, 1.0]), None);
        assert_eq!(index.ground([0.0, -0.8, 0.0]), Some(0));
        assert_eq!(index.ground([1.9, 1.0, 0.1]), Some(1));
        assert_eq!(index.ground([0.2, 0.0, 0.0]), None);
        assert_eq!(index.ground([0.0, -0.8, 1.0]), None);
    }

    /// Three frames of returns as a writer is given them: every return with its laser,
    /// strength and time, save one with none of the three and one with the laser alone.
    fn some_frames() -> Vec<TrunkFrame> {
        let full = |tree, p, laser, strength, dt_ns| TrunkReturn {
            tree,
            p,
            laser: Some(laser),
            strength: Some(strength),
            dt_ns: Some(dt_ns),
        };
        vec![
            (
                0,
                vec![
                    full(7, [1.5, -2.25, 0.125], 0, 255, -99_894_180),
                    full(7, [1.5, -2.5, 0.25], 127, 0, 105_820),
                    full(900_123, [-8.0, 0.5, 3.0], 26, 31, -1),
                ],
            ),
            (
                3,
                vec![
                    TrunkReturn::bare(7, [0.0, 4.0, -1.0]),
                    TrunkReturn {
                        laser: Some(88),
                        ..TrunkReturn::bare(9, [2.0, 2.0, 2.0])
                    },
                ],
            ),
            (70_000, vec![full(9, [3.0, 1.0, 0.5], 64, 200, i32::MIN)]),
        ]
    }

    fn written(frames: &[TrunkFrame]) -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut w = TrunkWriter::new(&mut bytes).unwrap();
        for (f, r) in frames {
            w.returns(*f, r).unwrap();
        }
        w.finish().unwrap();
        bytes
    }

    #[test]
    fn trunk_returns_come_back_as_written() {
        let frames = some_frames();
        let bytes = written(&frames);
        let returns: usize = frames.iter().map(|f| f.1.len()).sum();
        assert_eq!(bytes.len(), 16 + 8 * frames.len() + TRUNK_RECORD * returns);
        let back = read_trunk_from(&bytes[..]).unwrap();
        assert_eq!(back, frames);
        // The three that the first layout did not hold, spelled out.
        let r = &back[0].1;
        assert_eq!(r[0].laser, Some(0));
        assert_eq!(r[1].laser, Some(127));
        assert_eq!(r[2].laser, Some(26));
        assert_eq!(r[0].strength, Some(255));
        assert_eq!(r[1].strength, Some(0));
        assert_eq!(r[2].strength, Some(31));
        assert_eq!(r[0].dt_ns, Some(-99_894_180));
        assert_eq!(r[1].dt_ns, Some(105_820));
        assert_eq!(r[2].dt_ns, Some(-1));
        // A laser, a strength and a time of 0 that are recorded are not taken for missing
        // ones, nor missing ones for 0.
        let three = |r: &TrunkReturn| (r.laser, r.strength, r.dt_ns);
        assert_eq!(three(&back[1].1[0]), (None, None, None));
        assert_eq!(three(&back[1].1[1]), (Some(88), None, None));
        assert_eq!(back[2].1[0].dt_ns, Some(i32::MIN));
        // A return's own time from its frame's.
        let t = r[0].time(1_795_019_043.75).unwrap();
        assert!((t - (1_795_019_043.75 - 0.099_894_180)).abs() < 3e-7, "{t}");
        assert_eq!(back[1].1[0].time(1_795_019_043.75), None);
    }

    /// The bytes of a file with one frame of one return, as the layout's description has them.
    /// The Python readers are written to the same description.
    #[test]
    fn the_trunk_layout_is_as_described() {
        let one = TrunkReturn {
            tree: 0x0102_0304,
            p: [1.0, -2.0, 0.5],
            laser: Some(26),
            strength: Some(200),
            dt_ns: Some(-2),
        };
        let bytes = written(&[(5, vec![one])]);
        #[rustfmt::skip]
        let want: [u8; 48] = [
            b'L', b'I', b'O', b'T', b'R', b'N', b'K', b'2',
            0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0, // the guard
            5, 0, 0, 0, // frame 5
            1, 0, 0, 0, // one return
            0x04, 0x03, 0x02, 0x01, // treeID
            0x00, 0x00, 0x80, 0x3F, // x = 1.0
            0x00, 0x00, 0x00, 0xC0, // y = -2.0
            0x00, 0x00, 0x00, 0x3F, // z = 0.5
            0xFE, 0xFF, 0xFF, 0xFF, // 2 ns before the frame's time
            26,  // the laser
            200, // the strength
            7,   // all three recorded
            0,   // spare
        ];
        assert_eq!(bytes, want);
        // With nothing recorded the three are written as 0 and byte 22 says so.
        let bytes = written(&[(5, vec![TrunkReturn::bare(1, [0.0; 3])])]);
        let mut bare = [0u8; TRUNK_RECORD];
        bare[0] = 1;
        assert_eq!(bytes[24..], bare);
    }

    /// One frame of the first layout: its number, then each return's tree and point.
    type FirstFrame = (u32, Vec<(u32, [f32; 3])>);

    /// A file in the first layout (16-byte returns, no guard), written out by hand.
    fn first_layout(frames: &[FirstFrame]) -> Vec<u8> {
        let mut bytes = TRUNK_MAGIC_V1.to_vec();
        for (f, points) in frames {
            bytes.extend_from_slice(&f.to_le_bytes());
            bytes.extend_from_slice(&(points.len() as u32).to_le_bytes());
            for (tree, p) in points {
                bytes.extend_from_slice(&tree.to_le_bytes());
                for v in p {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        bytes
    }

    #[test]
    fn the_first_trunk_layout_is_still_read() {
        let old = vec![
            (2, vec![(7, [1.5, -2.25, 0.125]), (8, [0.0, 4.0, -1.0])]),
            (9, vec![(7, [3.0, 1.0, 0.5])]),
        ];
        let back = read_trunk_from(&first_layout(&old)[..]).unwrap();
        let want: Vec<TrunkFrame> = old
            .iter()
            .map(|(f, points)| {
                let returns = points.iter().map(|&(t, p)| TrunkReturn::bare(t, p));
                (*f, returns.collect())
            })
            .collect();
        assert_eq!(back, want);
        // Read and written again (as a merge of sessions does) it is in the layout written
        // now, with nothing recorded that the old file did not hold.
        let again = read_trunk_from(&written(&back)[..]).unwrap();
        assert_eq!(again, want);
    }

    /// The writer for callers of the first layout still takes (tree, point) pairs: they go out
    /// in the layout written now, with no laser, strength or time recorded.
    #[test]
    #[allow(deprecated)]
    fn the_old_call_writes_returns_with_nothing_recorded() {
        let mut bytes = Vec::new();
        let mut w = TrunkWriter::new(&mut bytes).unwrap();
        w.frame(4, &[(7, [1.0, 2.0, 3.0]), (8, [4.0, 5.0, 6.0])])
            .unwrap();
        w.frame(5, &[]).unwrap();
        w.finish().unwrap();
        let back = read_trunk_from(&bytes[..]).unwrap();
        assert_eq!(
            back,
            vec![(
                4,
                vec![
                    TrunkReturn::bare(7, [1.0, 2.0, 3.0]),
                    TrunkReturn::bare(8, [4.0, 5.0, 6.0])
                ]
            )]
        );
    }

    #[test]
    fn what_is_not_a_whole_trunk_file_is_refused() {
        let kind = |bytes: &[u8]| read_trunk_from(bytes).unwrap_err().kind();
        let text = |bytes: &[u8]| read_trunk_from(bytes).unwrap_err().to_string();
        let good = written(&some_frames());
        assert!(read_trunk_from(&good[..]).is_ok());
        // Another file, and a layout from a later writer.
        assert_eq!(
            kind(b"LIOKEYF1\0\0\0\0\0\0\0\0"),
            io::ErrorKind::InvalidData
        );
        let mut later = good.clone();
        later[7] = b'3';
        assert_eq!(kind(&later), io::ErrorKind::InvalidData);
        assert!(text(&later).contains("LIOTRNK3"), "{}", text(&later));
        // A damaged guard.
        let mut damaged = good.clone();
        damaged[12] = 1;
        assert_eq!(kind(&damaged), io::ErrorKind::InvalidData);
        // Cut short: inside the guard, inside a frame's header and inside its returns.
        for cut in [12, 20, good.len() - 1, good.len() - TRUNK_RECORD] {
            assert_eq!(kind(&good[..cut]), io::ErrorKind::UnexpectedEof, "{cut}");
        }
        // A count far beyond what the file holds is an error, not a request for memory.
        let mut greedy = good.clone();
        greedy[20..24].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(kind(&greedy), io::ErrorKind::UnexpectedEof);
        // An empty file of either layout is a file with no frames.
        assert_eq!(read_trunk_from(&good[..16]).unwrap(), vec![]);
        assert_eq!(read_trunk_from(&TRUNK_MAGIC_V1[..]).unwrap(), vec![]);
    }

    /// What a reader written for the first layout sees in a file of this one. One that checks
    /// the magic finds another. One that skips it reads a frame number and a count next: the
    /// guard, a frame no path holds, with no returns to read.
    #[test]
    fn a_reader_of_the_first_layout_cannot_take_the_new_one_for_its_own() {
        let bytes = written(&some_frames());
        assert_ne!(&bytes[..8], TRUNK_MAGIC_V1);
        let frame = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let count = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
        assert_eq!((frame, count), (u32::MAX, 0));
        // The guard's frame number cannot be written as a frame.
        let mut w = TrunkWriter::new(Vec::new()).unwrap();
        let one = [TrunkReturn::bare(1, [0.0; 3])];
        assert!(w.returns(u32::MAX, &one).is_err());
        assert!(w.returns(u32::MAX - 1, &one).is_ok());
    }

    #[test]
    fn a_return_from_a_ray_s_numbers() {
        // A JT128 ray: laser 26, reflectivity 200, taken 2.5 ms before its frame's end.
        let (frame_t, t) = (1_795_019_043.855_567, 1_795_019_043.853_067);
        let r = TrunkReturn::of(7, [1.0, 2.0, 3.0], 26, 200.0, t, frame_t);
        assert_eq!((r.tree, r.p), (7, [1.0, 2.0, 3.0]));
        assert_eq!((r.laser, r.strength), (Some(26), Some(200)));
        // As fine as the two times: at this time of day an `f64` steps by 238 ns.
        let dt = r.dt_ns.unwrap();
        assert!((dt + 2_500_000).abs() <= 240, "{dt}");
        // Small times, as a recording with no time of day has them, are exact.
        assert_eq!(TrunkReturn::offset_ns(12.25, 12.5), Some(-250_000_000));
        assert_eq!(TrunkReturn::offset_ns(12.5, 12.5), Some(0));
        assert_eq!(TrunkReturn::offset_ns(12.500_105_82, 12.5), Some(105_820));
        // Too far apart to say, or not a number: not recorded.
        assert_eq!(TrunkReturn::offset_ns(15.0, 12.5), None);
        assert_eq!(TrunkReturn::offset_ns(f64::NAN, 12.5), None);
        assert_eq!(TrunkReturn::offset_ns(12.5, f64::INFINITY), None);
        // A strength is rounded, never cut to fit.
        assert_eq!(TrunkReturn::strength_byte(0.0), Some(0));
        assert_eq!(TrunkReturn::strength_byte(254.6), Some(255));
        assert_eq!(TrunkReturn::strength_byte(255.6), None);
        assert_eq!(TrunkReturn::strength_byte(-1.0), None);
        assert_eq!(TrunkReturn::strength_byte(f32::NAN), None);
    }

    /// The groups hold the returns' places as before, whether or not the returns say more.
    #[test]
    fn groups_are_the_same_with_and_without_the_new_fields() {
        let kf = |id: u32, t: f64, x: f64| Keyframe {
            id,
            t,
            travel: x,
            pose: Pose {
                r: crate::math::I3,
                t: [x, 0.0, 0.0],
            },
            points: Vec::new(),
        };
        let kfs = [kf(0, 0.0, 0.0), kf(1, 1.0, 1.0)];
        let frames: Vec<(f64, Pose)> = (0..11)
            .map(|i| {
                let x = f64::from(i) * 0.1;
                (x, kf(0, x, x).pose)
            })
            .collect();
        let trees = [
            Tree {
                id: 7,
                x: 3.0,
                y: 1.0,
                z: 1.3,
                dbh: 0.3,
            },
            Tree {
                id: 9,
                x: 5.0,
                y: -1.0,
                z: 1.3,
                dbh: 0.2,
            },
        ];
        let tagged: Vec<TrunkFrame> = vec![
            (
                2,
                vec![
                    TrunkReturn::of(7, [2.8, 1.0, 1.0], 26, 200.0, 0.15, 0.2),
                    TrunkReturn::of(9, [4.8, -1.0, 1.2], 88, 31.0, 0.17, 0.2),
                ],
            ),
            (
                9,
                vec![
                    TrunkReturn::of(7, [2.1, 1.0, 1.1], 27, 190.0, 0.85, 0.9),
                    // A tree that is not in the table is left out.
                    TrunkReturn::of(8, [1.0, 1.0, 1.0], 5, 1.0, 0.86, 0.9),
                ],
            ),
        ];
        let bare: Vec<TrunkFrame> = tagged
            .iter()
            .map(|(f, r)| {
                (
                    *f,
                    r.iter().map(|r| TrunkReturn::bare(r.tree, r.p)).collect(),
                )
            })
            .collect();
        let (a, b) = (
            group(&kfs, &frames, &tagged, &trees),
            group(&kfs, &frames, &bare, &trees),
        );
        let key = |g: &[Group]| -> Vec<(usize, usize, Vec<[f32; 3]>)> {
            g.iter().map(|g| (g.k, g.tree, g.points.clone())).collect()
        };
        assert_eq!(key(&a), key(&b));
        // Frame 2 goes to keyframe 0 and frame 9 to keyframe 1, each carried by the odometry.
        assert_eq!(a.len(), 3);
        assert_eq!((a[0].k, a[0].tree), (0, 0));
        assert!((a[0].points[0][0] - 3.0).abs() < 1e-6);
        assert_eq!((a[2].k, a[2].tree), (1, 0));
        assert!((a[2].points[0][0] - 2.0).abs() < 1e-6);
    }

    use crate::math::{add, apply, cross, exp, mul, norm, scale, sub, transpose};

    /// A camera on a moving body as a job with calibration errors `theta` ([`graph::CAL`])
    /// places it: the body at `rb0`, `p0` at the true shutter time, turning at `w` (world) and
    /// moving at `vb`; the lens's mount `mount`, `mt` (body). Returns the job's [`CamAt`] (the
    /// true ray to `tree` in the camera's frame), its bearing to the tree and its centre.
    #[allow(clippy::too_many_arguments)]
    fn job_view(
        rb0: M3,
        p0: V3,
        mount: M3,
        mt: V3,
        w: V3,
        vb: V3,
        theta: [f64; CAL],
        tree: V3,
    ) -> (CamAt, f64, V3) {
        let (eps, tau, delta) = (
            [theta[0], theta[1], theta[2]],
            theta[3],
            [theta[4], theta[5], theta[6]],
        );
        let (r_true, c_true) = (mul(&rb0, &mount), add(p0, apply(&rb0, mt)));
        let to = sub(tree, c_true);
        let m = apply(&transpose(&r_true), scale(to, 1.0 / norm(to)));
        let rb = mul(&exp(scale(w, tau)), &rb0);
        let pb = add(p0, scale(vb, tau));
        let r_job = mul(&mul(&rb, &exp(eps)), &mount);
        let c_job = add(pb, apply(&rb, add(mt, delta)));
        let mw = apply(&r_job, m);
        let v = add(vb, cross(w, sub(c_job, pb)));
        let cam = CamAt {
            r_wc: r_job,
            m,
            r_wb: rb,
            w,
            v,
        };
        (cam, mw[1].atan2(mw[0]), c_job)
    }

    /// The true trunk lies across the job's bearing by g · θ ([`bearing_row`]), to first order in
    /// θ, for each part of the calibration and for all together.
    #[test]
    fn a_bearing_moves_with_the_calibration() {
        let rb0 = mul(&exp([0.0, 0.0, 0.7]), &exp([0.17, -0.06, 0.0]));
        let (p0, mt) = ([2.0, -1.0, 0.3], [0.03, 0.08, 0.18]);
        let mount = exp([-1.4, 0.1, 0.2]);
        let (w, vb) = ([0.05, -0.08, 0.35], [0.5, 0.2, 0.05]);
        let tree = [2.0 + 4.5 * 0.7f64.cos() - 1.0, -1.0 + 4.5, -0.4];
        let parts: [[f64; CAL]; 4] = [
            [0.0, 0.0, 0.006, 0.0, 0.0, 0.0, 0.0],
            [0.003, -0.004, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.03, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.02, -0.03, 0.04],
        ];
        let all: [f64; CAL] = std::array::from_fn(|p| parts.iter().map(|t| t[p]).sum());
        for theta in parts.iter().chain([&all]) {
            let err = |k: f64| {
                let t = theta.map(|v| v * k);
                let (cam, az, c) = job_view(rb0, p0, mount, mt, w, vb, t, tree);
                let n = [-az.sin(), az.cos()];
                let across = n[0] * (tree[0] - c[0]) + n[1] * (tree[1] - c[1]);
                let dist = (tree[0] - c[0]).hypot(tree[1] - c[1]);
                let g = bearing_row(az, dist, &cam);
                let lin: f64 = (0..CAL).map(|p| g[p] * t[p]).sum();
                (across, lin)
            };
            let (a1, l1) = err(1.0);
            let (a2, l2) = err(0.5);
            assert!(a1.abs() > 1e-3, "{theta:?}: {a1}");
            assert!((a1 - l1).abs() < 0.03 * a1.abs(), "{theta:?}: {a1} {l1}");
            // The error left is second order: halving θ quarters it.
            let (e1, e2) = ((a1 - l1).abs(), (a2 - l2).abs());
            assert!(e2 < 0.35 * e1 + 1e-9, "{theta:?}: {e1} {e2}");
        }
    }

    /// A walk with two side-looking lenses whose job has each mount turned and the clock late:
    /// trunks seen by the LiDAR and in the photos give back each lens's yaw and clock.
    #[test]
    fn the_solve_finds_each_lens_s_yaw_and_clock() {
        let n = 40;
        let truth: Vec<Pose> = (0..n)
            .map(|k| {
                let k = k as f64;
                Pose {
                    r: exp([0.0, 0.0, 0.25 * (0.7 * k).sin()]),
                    t: [k, 0.3 * (0.5 * k).sin(), 0.0],
                }
            })
            .collect();
        let rate = |k: usize| [0.0, 0.0, 0.25 * 0.7 * (0.7 * k as f64).cos() * 0.8];
        let mounts = [
            exp([-std::f64::consts::FRAC_PI_2, 0.0, 0.0]),
            exp([std::f64::consts::FRAC_PI_2, 0.0, 0.0]),
        ];
        let mt = [0.0, 0.0, 0.5];
        let injected: [[f64; CAL]; 2] = [
            [0.0, 0.0, 0.5f64.to_radians(), 0.03, 0.0, 0.0, 0.0],
            [0.0, 0.0, -0.3f64.to_radians(), 0.03, 0.0, 0.0, 0.0],
        ];
        let sigma = 0.05f64.to_radians();
        let mut landmarks = Vec::new();
        for i in 0..14 {
            let tree = [3.0 * i as f64, if i % 2 == 0 { 4.0 } else { -4.0 }, 1.3];
            let mut obs = Vec::new();
            for (k, p) in truth.iter().enumerate() {
                let to = sub(tree, p.t);
                if to[0].hypot(to[1]) > 9.0 {
                    continue;
                }
                obs.push(PointObs {
                    k,
                    q: p.inv().apply(tree),
                    w: [[1e3, 0.0], [0.0, 1e3]],
                    cal: None,
                });
                for (l, mount) in mounts.iter().enumerate() {
                    let axis = apply(&mul(&p.r, mount), [0.0, 0.0, 1.0]);
                    if crate::math::dot(axis, scale(to, 1.0 / norm(to))) < 0.3 {
                        continue;
                    }
                    let vb = apply(&p.r, [0.5, 0.0, 0.0]);
                    let (cam, az, c) =
                        job_view(p.r, p.t, *mount, mt, rate(k), vb, injected[l], tree);
                    let dist = (tree[0] - c[0]).hypot(tree[1] - c[1]);
                    let (ca, sa) = (az.cos(), az.sin());
                    let at = [c[0] + dist * ca, c[1] + dist * sa, tree[2]];
                    let g = bearing_row(az, dist, &cam);
                    let world = [g.map(|v| -sa * v), g.map(|v| ca * v), [0.0; CAL]];
                    let mut d = [[0.0; CAL]; 3];
                    for (m, row) in d.iter_mut().enumerate() {
                        for (q, v) in row.iter_mut().enumerate() {
                            *v = (0..3).map(|j| p.r[j][m] * world[j][q]).sum();
                        }
                    }
                    let info = 1.0 / (dist * sigma).powi(2);
                    obs.push(PointObs {
                        k,
                        q: p.inv().apply(at),
                        w: [
                            [info * sa * sa, -info * sa * ca],
                            [-info * sa * ca, info * ca * ca],
                        ],
                        cal: Some((l, d)),
                    });
                }
            }
            landmarks.push(Landmark {
                obs,
                prior: Some(([tree[0], tree[1]], 1.0 / 0.09)),
            });
        }
        let mut cfg = graph::GraphConfig::default();
        let deg = 1f64.to_radians();
        cfg.cal_info = [1e12, 1e12, 1.0 / (deg * deg), 100.0, 1e12, 1e12, 1e12];
        let edges = graph::odometry_edges(&truth, &cfg);
        let s = graph::solve_cal(
            &truth,
            &truth,
            &[[0.0; CAL]; 2],
            &edges,
            &landmarks,
            &[],
            &cfg,
        );
        for l in 0..2 {
            let (yaw, clock) = (s.theta[l][2].to_degrees(), s.theta[l][3]);
            let want = injected[l][2].to_degrees();
            assert!(
                (yaw - want).abs() < 0.02,
                "lens {l}: yaw {yaw} against {want}"
            );
            assert!((clock - 0.03).abs() < 0.003, "lens {l}: clock {clock}");
            let cov = s.cov.as_ref().unwrap();
            let sd = cov[CAL * l + 2][CAL * l + 2].sqrt().to_degrees();
            assert!(sd > 0.0 && sd < 0.05, "lens {l}: sd {sd}");
        }
        // Without the calibration solved the same sightings bend the path.
        let x = graph::solve_with(&truth, &truth, &edges, &landmarks, &[], &cfg);
        let bent = x
            .iter()
            .zip(&truth)
            .map(|(a, b)| graph::apart(a, b))
            .fold(0.0f64, f64::max);
        let kept = s
            .poses
            .iter()
            .zip(&truth)
            .map(|(a, b)| graph::apart(a, b))
            .fold(0.0f64, f64::max);
        assert!(kept < 0.5 * bent, "solved {kept}, not solved {bent}");
    }

    /// A constant ray offset shifts two passes' centres along the difference of their lines of
    /// sight and cancels identically in [`Pair::across`]. A range slope does not when the two
    /// passes see the trunk at unequal ranges: the extra term is perpendicular to that difference
    /// and lands whole in [`Pair::across`]. The default config holds the slope at zero, so a path
    /// whose passes are slightly contracted in scale does not fit a spurious range slope.
    #[test]
    fn default_ray_slope_is_zero_and_constant_offset_cancels_across() {
        assert_eq!(AnchorConfig::default().ray_slope, Some(0.0));
        // Two passes seeing a trunk from unequal ranges (3 m and 9 m) at 120° apart.
        let v1 = [1.0f64, 0.0];
        let v2 = [-0.5f64, 0.75f64.sqrt()];
        let (r1, r2) = (3.0, 9.0);
        let e = [v2[0] - v1[0], v2[1] - v1[1]];
        let e2 = e[0] * e[0] + e[1] * e[1];
        let make = |a: f64, b: f64| {
            // Shifting each sighting back by a + b * r moves d = c2 - c1 by -(a + b*r2)*v2 + (a + b*r1)*v1.
            let d = [
                -(a + b * r2) * v2[0] + (a + b * r1) * v1[0],
                -(a + b * r2) * v2[1] + (a + b * r1) * v1[1],
            ];
            Pair {
                tree: 0,
                slice: 0,
                t: [0.0, 100.0],
                d,
                e,
                range: 0.5 * (r1 + r2),
                along_ray: Some((d[0] * e[0] + d[1] * e[1]) / e2),
            }
        };
        // A pure constant offset of 50 mm leaves across() at zero.
        assert!(make(0.05, 0.0).across() < 1e-12);
        // A range slope of 6 mm/m injects |b|/2 * |r2 - r1| * |v1 + v2| = 18 mm directly into across().
        let slope_leak = make(0.0, 0.006).across();
        let expected = 0.5 * 0.006 * (r2 - r1) * (v1[0] + v2[0]).hypot(v1[1] + v2[1]);
        assert!((slope_leak - expected).abs() < 1e-12 && slope_leak > 0.015);
        // On pairs from a path shrunk by 0.6 %, a free fit absorbs -0.006 as a +6 mm/m slope,
        // while the default ray_slope (Some(0.0)) holds the slope at zero.
        let pairs: Vec<Pair> = (0..40)
            .map(|i| {
                let r = 3.0 + 0.25 * i as f64;
                Pair {
                    tree: i,
                    slice: 0,
                    t: [0.0, 100.0],
                    d: [-2.0 * 0.006 * r, 0.0],
                    e: [-2.0, 0.0],
                    range: r,
                    along_ray: Some(0.006 * r),
                }
            })
            .collect();
        let free = ray_offset_held(&pairs, None).unwrap();
        assert!((free[1] - 0.006).abs() < 1e-9, "{free:?}");
        let held = ray_offset_held(&pairs, AnchorConfig::default().ray_slope).unwrap();
        assert_eq!(held[1], 0.0, "{held:?}");
    }
}

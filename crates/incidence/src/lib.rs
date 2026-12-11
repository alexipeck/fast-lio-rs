//! Each LiDAR return's angle of incidence: the angle between its ray and the surface's normal where it
//! landed (0° square on, 90° grazing), worked out in the sensor's frame from one sweep.
//!
//! - [`image`]: the normal from the sensor's own range image (neighbours by laser ring × azimuth, not a
//!   k-NN over the sweep), and a flag for returns at a depth jump (silhouette edges, mixed pixels).
//! - [`model`]: a better normal where a model of the surface exists: radial from a trunk's axis, or a
//!   terrain patch's plane.
//! - [`table`]: the JT128's range error by range × incidence measured on the bench (UAV
//!   `companion/bench/2026-11-02/range_matrix.py`, `matrix.csv`), as a correction to the range.
//! - [`weight`]: weights for fits from the incidence (never zero: no return is discarded for it).
//! - [`las`]: the LAS 1.4 extra-bytes descriptors of the fields every cloud carries.
//!
//! Nothing here changes a point unless a caller asks it to; every use is behind its own switch.

pub mod image;
pub mod las;
pub mod model;
pub mod table;
pub mod weight;

/// Where a return's normal came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum Source {
    /// No normal: too few neighbours on the same surface, or they lie on a line.
    #[default]
    None = 0,
    /// The sensor's range image ([`image`]).
    RangeImage = 1,
    /// Radial from a trunk's axis ([`model::Trunks`]).
    Trunk = 2,
    /// A terrain patch's plane ([`model::Ground`]).
    Ground = 3,
}

/// Edge flags ([`Geom::edge`]), one bit each.
/// A neighbour across a depth jump is farther: the return is on the near side of a silhouette.
pub const EDGE_NEAR: u8 = 1;
/// A neighbour across a depth jump is nearer: the return is just past an occluding edge.
pub const EDGE_FAR: u8 = 2;
/// Its neighbours on opposite sides jump one nearer and one farther: the return lies between two
/// surfaces, a mixed pixel (a beam straddling an edge returns a range between them).
pub const EDGE_MIXED: u8 = 4;

/// One return's geometry in the sensor's frame.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Geom {
    /// Distance from the sensor's origin (m).
    pub range: f32,
    /// Angle between the ray and the normal (degrees, 0–90); NaN without a normal.
    pub incidence: f32,
    /// Unit normal, turned towards the sensor (sensor frame); zero without one.
    pub normal: [f32; 3],
    pub source: Source,
    /// [`EDGE_NEAR`] | [`EDGE_FAR`] | [`EDGE_MIXED`].
    pub edge: u8,
}

impl Geom {
    pub fn has_normal(&self) -> bool {
        self.source != Source::None
    }

    /// cos of the incidence (1 square on); None without a normal.
    pub fn cos_incidence(&self) -> Option<f32> {
        self.has_normal().then(|| self.incidence.to_radians().cos())
    }
}

/// The incidence (degrees) of a ray along `dir` (any length) on a surface with normal `n` (any
/// length, either side).
pub fn incidence_deg(dir: [f64; 3], n: [f64; 3]) -> f64 {
    let d = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    let m = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if d == 0.0 || m == 0.0 {
        return f64::NAN;
    }
    let c = ((dir[0] * n[0] + dir[1] * n[1] + dir[2] * n[2]) / (d * m)).abs();
    c.min(1.0).acos().to_degrees()
}

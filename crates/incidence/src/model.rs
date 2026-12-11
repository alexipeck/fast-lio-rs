//! Normals from a model of the surface, where one exists: radial from a trunk's axis, or a terrain
//! patch's plane. Better than the range image's where they apply: no noise from neighbouring returns
//! and no short window at range.
//!
//! - [`Trunks`]: a tree table (Arbor's `qsm-stats.csv`, lio-loop's or the sim's `trees.csv`: `treeID,
//!   X_bh, Y_bh, Z_bh, DBH`; Arbor's rows with a `note` are trees without a measured stem and are left
//!   out). Each stem is a vertical cylinder through its breast-height centre with half its DBH as
//!   radius, from `below` under breast height to `above` over it (lio-loop's slices: 0.8 and 2.2 m). A
//!   return within `tol` of that surface takes the radial normal. The lean is not in the table and is
//!   left out (1° is 1.7 cm over the band).
//! - [`Ground`]: a grid of terrain planes (`rescan ground-grid` writes it from a cloud). A return
//!   within `tol` of its cell's plane takes the plane's normal.

use std::collections::HashMap;

use crate::Source;

#[derive(Clone, Copy, Debug)]
pub struct Stem {
    pub id: u32,
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub r: f64,
}

pub struct Trunks {
    stems: Vec<Stem>,
    cells: HashMap<(i32, i32), Vec<u32>>,
    pub below: f64,
    pub above: f64,
    pub tol: f64,
}

const CELL: f64 = 2.0;

fn split_csv(l: &str) -> Vec<&str> {
    l.split(',').map(|s| s.trim().trim_matches('"')).collect()
}

/// A tree table's stems with a DBH of at least `min_dbh`.
pub fn read_stems(text: &str, min_dbh: f64) -> Result<Vec<Stem>, String> {
    let mut lines = text.lines();
    let head = split_csv(lines.next().ok_or("empty tree table")?);
    let col = |n: &str| {
        head.iter()
            .position(|c| *c == n)
            .ok_or(format!("tree table has no column {n}"))
    };
    let (ci, cx, cy, cz, cd) = (
        col("treeID")?,
        col("X_bh")?,
        col("Y_bh")?,
        col("Z_bh")?,
        col("DBH")?,
    );
    let cn = head.iter().position(|c| *c == "note");
    let mut out = Vec::new();
    for l in lines {
        let f = split_csv(l);
        if f.len() < head.len() {
            continue;
        }
        if let Some(n) = cn
            && !(f[n].is_empty() || f[n] == "sim")
        {
            continue;
        }
        let v = |k: usize| f[k].parse::<f64>().ok();
        if let (Some(i), Some(x), Some(y), Some(z), Some(d)) = (v(ci), v(cx), v(cy), v(cz), v(cd))
            && d >= min_dbh
        {
            out.push(Stem {
                id: i as u32,
                x,
                y,
                z,
                r: d / 2.0,
            });
        }
    }
    Ok(out)
}

impl Trunks {
    pub fn new(stems: Vec<Stem>, below: f64, above: f64, tol: f64) -> Self {
        let mut cells: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
        for (i, s) in stems.iter().enumerate() {
            cells
                .entry(((s.x / CELL).floor() as i32, (s.y / CELL).floor() as i32))
                .or_default()
                .push(i as u32);
        }
        Self {
            stems,
            cells,
            below,
            above,
            tol,
        }
    }

    pub fn read(
        path: &str,
        min_dbh: f64,
        below: f64,
        above: f64,
        tol: f64,
    ) -> Result<Self, String> {
        let t = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        Ok(Self::new(
            read_stems(&t, min_dbh).map_err(|e| format!("{path}: {e}"))?,
            below,
            above,
            tol,
        ))
    }

    pub fn stems(&self) -> &[Stem] {
        &self.stems
    }

    /// The stem whose surface `p` (world) is on, and the outward radial normal there.
    pub fn normal(&self, p: [f64; 3]) -> Option<(u32, [f64; 3])> {
        let (cx, cy) = ((p[0] / CELL).floor() as i32, (p[1] / CELL).floor() as i32);
        let mut best: Option<(f64, u32, [f64; 3])> = None;
        for dx in -1..=1 {
            for dy in -1..=1 {
                let Some(list) = self.cells.get(&(cx + dx, cy + dy)) else {
                    continue;
                };
                for &i in list {
                    let s = &self.stems[i as usize];
                    if p[2] < s.z - self.below || p[2] > s.z + self.above {
                        continue;
                    }
                    let (ex, ey) = (p[0] - s.x, p[1] - s.y);
                    let d = ex.hypot(ey);
                    let off = (d - s.r).abs();
                    if off <= self.tol && d > 1e-9 && best.is_none_or(|b| off < b.0) {
                        best = Some((off, s.id, [ex / d, ey / d, 0.0]));
                    }
                }
            }
        }
        best.map(|b| (b.1, b.2))
    }
}

/// Terrain planes on a grid: each cell's plane through (centre x, centre y, z) with normal n.
pub struct Ground {
    pub x0: f64,
    pub y0: f64,
    pub cell: f64,
    planes: HashMap<(i32, i32), ([f64; 3], f64)>,
    pub tol: f64,
}

impl Ground {
    pub fn new(x0: f64, y0: f64, cell: f64, tol: f64) -> Self {
        Self {
            x0,
            y0,
            cell,
            planes: HashMap::new(),
            tol,
        }
    }

    pub fn insert(&mut self, ix: i32, iy: i32, z: f64, n: [f64; 3]) {
        self.planes.insert((ix, iy), (n, z));
    }

    pub fn len(&self) -> usize {
        self.planes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.planes.is_empty()
    }

    /// The text form: `# ground-grid x0 y0 cell`, then `ix iy z nx ny nz` a cell.
    pub fn to_text(&self) -> String {
        let mut s = format!("# ground-grid {} {} {}\n", self.x0, self.y0, self.cell);
        let mut keys: Vec<&(i32, i32)> = self.planes.keys().collect();
        keys.sort();
        for k in keys {
            let (n, z) = self.planes[k];
            s.push_str(&format!(
                "{} {} {:.4} {:.6} {:.6} {:.6}\n",
                k.0, k.1, z, n[0], n[1], n[2]
            ));
        }
        s
    }

    pub fn parse(text: &str, tol: f64) -> Result<Self, String> {
        let mut lines = text.lines();
        let head: Vec<&str> = lines
            .next()
            .ok_or("empty ground grid")?
            .split_whitespace()
            .collect();
        if head.len() != 5 || head[1] != "ground-grid" {
            return Err("not a ground grid (# ground-grid x0 y0 cell)".into());
        }
        let num = |s: &str| s.parse::<f64>().map_err(|_| format!("not a number: {s}"));
        let mut g = Ground::new(num(head[2])?, num(head[3])?, num(head[4])?, tol);
        for l in lines {
            let v: Vec<&str> = l.split_whitespace().collect();
            if v.len() < 6 {
                continue;
            }
            g.insert(
                v[0].parse().map_err(|_| format!("bad cell: {l}"))?,
                v[1].parse().map_err(|_| format!("bad cell: {l}"))?,
                num(v[2])?,
                [num(v[3])?, num(v[4])?, num(v[5])?],
            );
        }
        Ok(g)
    }

    pub fn read(path: &str, tol: f64) -> Result<Self, String> {
        let t = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        Self::parse(&t, tol).map_err(|e| format!("{path}: {e}"))
    }

    pub fn key(&self, x: f64, y: f64) -> (i32, i32) {
        (
            ((x - self.x0) / self.cell).floor() as i32,
            ((y - self.y0) / self.cell).floor() as i32,
        )
    }

    /// The plane's normal (up) where `p` (world) lies on its cell's plane.
    pub fn normal(&self, p: [f64; 3]) -> Option<[f64; 3]> {
        let k = self.key(p[0], p[1]);
        let (n, z) = self.planes.get(&k)?;
        let c = [
            self.x0 + (f64::from(k.0) + 0.5) * self.cell,
            self.y0 + (f64::from(k.1) + 0.5) * self.cell,
            *z,
        ];
        let d = (p[0] - c[0]) * n[0] + (p[1] - c[1]) * n[1] + (p[2] - c[2]) * n[2];
        (d.abs() <= self.tol).then_some(*n)
    }
}

/// The surface models a cloud's returns are refined by.
#[derive(Default)]
pub struct Models {
    pub trunks: Option<Trunks>,
    pub ground: Option<Ground>,
}

impl Models {
    pub fn is_empty(&self) -> bool {
        self.trunks.is_none() && self.ground.is_none()
    }

    /// The model normal (world) at `p` (world), trunks first, and its source.
    pub fn normal(&self, p: [f64; 3]) -> Option<(Source, [f64; 3])> {
        if let Some((_, n)) = self.trunks.as_ref().and_then(|t| t.normal(p)) {
            return Some((Source::Trunk, n));
        }
        self.ground
            .as_ref()
            .and_then(|g| g.normal(p))
            .map(|n| (Source::Ground, n))
    }

    /// Refines `g` for a return at `p` (world) seen along `dir` (world, sensor to point): where a
    /// model applies, its incidence, source and normal (turned into the sensor's frame by
    /// `world_to_sensor`, row-major; left in the world's without it). True where one applied.
    pub fn refine(
        &self,
        g: &mut crate::Geom,
        p: [f64; 3],
        dir: [f64; 3],
        world_to_sensor: Option<&[[f64; 3]; 3]>,
    ) -> bool {
        let Some((src, n)) = self.normal(p) else {
            return false;
        };
        const ID: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let world_to_sensor = world_to_sensor.unwrap_or(&ID);
        g.incidence = crate::incidence_deg(dir, n) as f32;
        let ns = [0, 1, 2].map(|i| {
            world_to_sensor[i][0] * n[0]
                + world_to_sensor[i][1] * n[1]
                + world_to_sensor[i][2] * n[2]
        });
        // Towards the sensor: against the ray.
        let ds = [0, 1, 2].map(|i| {
            world_to_sensor[i][0] * dir[0]
                + world_to_sensor[i][1] * dir[1]
                + world_to_sensor[i][2] * dir[2]
        });
        let s = if ns[0] * ds[0] + ns[1] * ds[1] + ns[2] * ds[2] > 0.0 {
            -1.0
        } else {
            1.0
        };
        g.normal = ns.map(|v| (v * s) as f32);
        g.source = src;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trunk_and_ground_normals() {
        let t = "\"treeID\",\"X_bh\",\"Y_bh\",\"Z_bh\",\"DBH\",\"note\"\n1,10,0,1.3,0.4,\"\"\n2,0,10,1.3,0.4,\"no stem\"\n";
        let m = Models {
            trunks: Some(Trunks::new(read_stems(t, 0.07).unwrap(), 0.8, 2.2, 0.05)),
            ground: Some({
                let mut g = Ground::new(0.0, 0.0, 1.0, 0.1);
                g.insert(4, 0, 0.0, [0.0, 0.0, 1.0]);
                Ground::parse(&g.to_text(), 0.1).unwrap()
            }),
        };
        // On the trunk's near face, seen square on from the origin along +x.
        let mut g = crate::Geom::default();
        let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        m.refine(&mut g, [9.8, 0.0, 1.3], [1.0, 0.0, 0.0], Some(&id));
        assert_eq!(g.source, Source::Trunk);
        assert!(g.incidence.abs() < 1e-4);
        assert_eq!(g.normal, [-1.0, 0.0, 0.0]);
        // The second tree has no measured stem: not a model.
        assert!(m.normal([0.0, 9.8, 1.3]).is_none());
        // The ground at 45°.
        let mut g = crate::Geom::default();
        m.refine(&mut g, [4.5, 0.5, 0.02], [1.0, 0.0, -1.0], Some(&id));
        assert_eq!(g.source, Source::Ground);
        assert!((g.incidence - 45.0).abs() < 1e-3);
    }
}

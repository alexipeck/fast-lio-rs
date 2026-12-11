//! The bench's range error by range × incidence, as a correction to each return's range.
//!
//! `range_matrix.py` (UAV `companion/bench/2026-11-02`) writes `matrix.csv`: per cell `range_lo_m,
//! range_hi_m, incidence_lo_deg, incidence_hi_deg, returns, views, correction_mm, …`, the correction
//! being what to add to the range read (+: the range reads short). On cylinder-2 (2 November) it took
//! the held-out views from 19.9 to 7.9 mm RMS. Its rows run 0.2–3.0 m (0.1 m to 1.5 m, then wider)
//! and its columns 0–85° in 5° steps.
//!
//! Applied as `range_matrix.py` applies it: the cell's median, piecewise constant, an empty cell taking
//! its nearest filled cell's value. Past the table's last row nothing is known: [`Beyond::Zero`]
//! (the default) leaves those ranges alone, [`Beyond::Hold`] keeps the last row. Below its first row
//! the first row is held. A return without a normal takes its row's mean over the incidences, weighted
//! by the cells' returns (the table by range alone).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Beyond {
    Zero,
    Hold,
}

#[derive(Clone, Debug)]
pub struct RangeTable {
    pub r_edges: Vec<f64>,
    pub i_edges: Vec<f64>,
    /// Correction (m, + the range reads short) per cell, row-major (range, incidence), filled.
    pub corr: Vec<f64>,
    /// Per row, the returns-weighted mean over its cells (m), for returns without a normal.
    pub by_range: Vec<f64>,
    pub beyond: Beyond,
}

fn edges(mut v: Vec<f64>) -> Vec<f64> {
    v.sort_by(f64::total_cmp);
    v.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    v
}

impl RangeTable {
    /// Reads `matrix.csv`.
    pub fn parse_csv(text: &str, beyond: Beyond) -> Result<Self, String> {
        let mut lines = text.lines();
        let head: Vec<&str> = lines
            .next()
            .ok_or("empty table")?
            .split(',')
            .map(str::trim)
            .collect();
        let col = |n: &str| {
            head.iter()
                .position(|c| *c == n)
                .ok_or(format!("table has no column {n}"))
        };
        let (c_rlo, c_rhi, c_ilo, c_ihi, c_n, c_c) = (
            col("range_lo_m")?,
            col("range_hi_m")?,
            col("incidence_lo_deg")?,
            col("incidence_hi_deg")?,
            col("returns")?,
            col("correction_mm")?,
        );
        let mut rows = Vec::new();
        for (k, l) in lines.enumerate() {
            if l.trim().is_empty() {
                continue;
            }
            let f: Vec<&str> = l.split(',').map(str::trim).collect();
            let num = |c: usize| {
                f.get(c)
                    .and_then(|s| s.parse::<f64>().ok())
                    .ok_or(format!("table row {}: column {c} not a number", k + 2))
            };
            rows.push((
                num(c_rlo)?,
                num(c_rhi)?,
                num(c_ilo)?,
                num(c_ihi)?,
                num(c_n)?,
                num(c_c)? * 1e-3,
            ));
        }
        if rows.is_empty() {
            return Err("table has no cells".into());
        }
        let r_edges = edges(rows.iter().flat_map(|r| [r.0, r.1]).collect());
        let i_edges = edges(rows.iter().flat_map(|r| [r.2, r.3]).collect());
        let (nr, ni) = (r_edges.len() - 1, i_edges.len() - 1);
        let mut corr = vec![f64::NAN; nr * ni];
        let mut n = vec![0.0; nr * ni];
        let find = |e: &[f64], v: f64| e.iter().position(|x| (x - v).abs() < 1e-9);
        for r in &rows {
            let (Some(a), Some(b)) = (find(&r_edges, r.0), find(&i_edges, r.2)) else {
                continue;
            };
            if a < nr && b < ni && r.5.is_finite() {
                corr[a * ni + b] = r.5;
                n[a * ni + b] = r.4;
            }
        }
        let mut by_range = vec![0.0; nr];
        for a in 0..nr {
            let (s, w) = (0..ni)
                .filter(|b| corr[a * ni + b].is_finite())
                .fold((0.0, 0.0), |(s, w), b| {
                    (s + n[a * ni + b] * corr[a * ni + b], w + n[a * ni + b])
                });
            by_range[a] = if w > 0.0 { s / w } else { f64::NAN };
        }
        // Empty cells: the nearest filled cell's value (index distance; of equals the first).
        let filled: Vec<(usize, usize, f64)> = (0..nr * ni)
            .filter(|k| corr[*k].is_finite())
            .map(|k| (k / ni, k % ni, corr[k]))
            .collect();
        let near = |a: usize, b: usize| {
            filled
                .iter()
                .min_by_key(|(x, y, _)| {
                    let (dx, dy) = (*x as i64 - a as i64, *y as i64 - b as i64);
                    dx * dx + dy * dy
                })
                .map_or(0.0, |v| v.2)
        };
        let corr: Vec<f64> = (0..nr * ni)
            .map(|k| {
                if corr[k].is_finite() {
                    corr[k]
                } else {
                    near(k / ni, k % ni)
                }
            })
            .collect();
        let by_range: Vec<f64> = (0..nr)
            .map(|a| {
                if by_range[a].is_finite() {
                    by_range[a]
                } else {
                    near(a, 0)
                }
            })
            .collect();
        Ok(Self {
            r_edges,
            i_edges,
            corr,
            by_range,
            beyond,
        })
    }

    pub fn read(path: &str, beyond: Beyond) -> Result<Self, String> {
        let t = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        Self::parse_csv(&t, beyond).map_err(|e| format!("{path}: {e}"))
    }

    fn row(&self, range: f64) -> Option<usize> {
        let last = *self.r_edges.last().unwrap();
        if range >= last {
            return match self.beyond {
                Beyond::Zero => None,
                Beyond::Hold => Some(self.r_edges.len() - 2),
            };
        }
        let k = self.r_edges.partition_point(|e| *e <= range);
        Some(k.saturating_sub(1).min(self.r_edges.len() - 2))
    }

    /// What to add to a range read at `range` (m) with incidence `incidence_deg` (NaN: unknown).
    pub fn correction(&self, range: f64, incidence_deg: f64) -> f64 {
        let Some(a) = self.row(range) else {
            return 0.0;
        };
        if !incidence_deg.is_finite() {
            return self.by_range[a];
        }
        let ni = self.i_edges.len() - 1;
        let b = self
            .i_edges
            .partition_point(|e| *e <= incidence_deg)
            .saturating_sub(1)
            .min(ni - 1);
        self.corr[a * ni + b]
    }

    /// The last range the table knows (m).
    pub fn max_range(&self) -> f64 {
        *self.r_edges.last().unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CSV: &str = "range_lo_m,range_hi_m,incidence_lo_deg,incidence_hi_deg,returns,views,correction_mm,sigma_mm,view_spread_mm
1.00,1.10,0,5,100,4,14.72,1,1
1.00,1.10,5,10,300,4,16.00,1,1
2.40,3.00,0,5,100,4,-6.85,1,1
2.40,3.00,80,85,100,4,27.83,1,1
";

    #[test]
    fn cells_fill_and_signs() {
        let t = RangeTable::parse_csv(CSV, Beyond::Zero).unwrap();
        assert_eq!(t.r_edges, vec![1.0, 1.1, 2.4, 3.0]);
        // + reads short: add.
        assert!((t.correction(1.05, 2.0) - 0.01472).abs() < 1e-12);
        assert!((t.correction(1.05, 7.0) - 0.016).abs() < 1e-12);
        // Unknown incidence: the row's returns-weighted mean.
        assert!((t.correction(1.05, f64::NAN) - (14.72 + 3.0 * 16.0) / 4.0e3).abs() < 1e-12);
        assert!((t.correction(2.5, 82.0) - 0.02783).abs() < 1e-12);
        // An empty cell takes its nearest filled one (1.1–2.4 m row, 80° → the 2.4–3.0 m row's 80°).
        assert!((t.correction(2.0, 82.0) - 0.02783).abs() < 1e-12);
        // Below the first row: held; past the last: nothing, or held.
        assert!((t.correction(0.5, 2.0) - 0.01472).abs() < 1e-12);
        assert_eq!(t.correction(3.5, 2.0), 0.0);
        let h = RangeTable::parse_csv(CSV, Beyond::Hold).unwrap();
        assert!((h.correction(30.0, 2.0) + 0.00685).abs() < 1e-12);
    }
}

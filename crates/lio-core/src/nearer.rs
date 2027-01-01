//! Not FAST-LIO: a map that prefers the nearer view of a surface.
//!
//! FAST-LIO's map keeps one point for each cube of `filter_size_map`, the one nearest the cube's
//! middle, whatever distance it was seen from. A beam of real width draws a leaf or a branch too
//! large from afar, and the map then keeps that far view while the scanner comes near. With
//! [`crate::lio::LioConfig::nearer_view`] every map point carries the range it was seen from (in
//! [`Point::curvature`], which nothing reads of a map point), and a view counts as *nearer* than
//! another when its range is under `ratio` times the other's and the other lies beyond `beyond`:
//!
//! * a nearer view replaces the cube's point even where it lies further from the cube's middle;
//! * it is not replaced by a farther one that lies nearer the middle;
//! * with `reach` above 0 it also clears away the map points it is nearer than within `reach`
//!   metres of its cube, so that a swollen edge that no nearer return falls on does not stay.
//!
//! Between views of about the same range FAST-LIO's own choice holds, but the frame's points are
//! added one by one in their order, where FAST-LIO adds those it offers to a cube before the rest.
//! So a run in which no view counts as nearer is FAST-LIO's only to a fraction of a millimetre.

use crate::ikd_tree::{BoxPoint, IkdTree};
use crate::point::Point;

/// The rule's three numbers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NearerView {
    /// A map point seen from no further than this is never replaced for its range (m).
    pub beyond: f64,
    /// A view is nearer when its range is under this share of the other's (0 to 1).
    pub ratio: f64,
    /// How far outside its own cube a nearer view clears farther ones away (m); 0: not at all.
    pub reach: f64,
}

impl NearerView {
    /// Whether a view from range `a` is the nearer one against a view from range `b`.
    pub fn nearer(&self, a: f32, b: f32) -> bool {
        f64::from(b) > self.beyond && f64::from(a) < self.ratio * f64::from(b)
    }
}

/// What becomes of a new point whose cube holds `inside`: `None`, the map stays; `Some(true)`, the
/// point takes the cube for its range; `Some(false)`, FAST-LIO's rule decides.
pub fn verdict(rule: &NearerView, new: &Point, inside: &[Point]) -> Option<bool> {
    if inside
        .iter()
        .any(|q| rule.nearer(q.curvature, new.curvature))
    {
        return None;
    }
    Some(
        !inside.is_empty()
            && inside
                .iter()
                .all(|q| rule.nearer(new.curvature, q.curvature)),
    )
}

/// What FAST-LIO's own rule does with a new point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Usual {
    /// A point of the map is nearer the cube's middle: left out.
    Skip,
    /// Offered to its cube (`Add_Points` with downsampling).
    Cube,
    /// Added as it is (`Add_Points` without).
    Plain,
}

/// Adds the frame's points (`world`, each with its range in `curvature` and what FAST-LIO would
/// do with it) to the map by the rule. Returns how many map points were cleared for a nearer view.
pub fn add(tree: &mut IkdTree, rule: &NearerView, world: &[(Point, Usual)], cube: f32) -> usize {
    let mut cleared = 0;
    let mut inside = Vec::new();
    for (p, usual) in world {
        let (mut lo, mut hi) = ([0.0f32; 3], [0.0f32; 3]);
        for (a, v) in [p.x, p.y, p.z].into_iter().enumerate() {
            lo[a] = (v / cube).floor() * cube;
            hi[a] = lo[a] + cube;
        }
        tree.points_in(&BoxPoint { min: lo, max: hi }, &mut inside);
        let Some(takes) = verdict(rule, p, &inside) else {
            continue;
        };
        if takes {
            cleared += tree.delete_points(&inside);
            tree.add_points(&[*p], false);
        } else if *usual != Usual::Skip {
            tree.add_points(&[*p], *usual == Usual::Cube);
        }
        if rule.reach > 0.0 {
            let r = rule.reach as f32;
            let wide = BoxPoint {
                min: lo.map(|v| v - r),
                max: hi.map(|v| v + r),
            };
            tree.points_in(&wide, &mut inside);
            inside.retain(|q| rule.nearer(p.curvature, q.curvature));
            cleared += tree.delete_points(&inside);
        }
    }
    cleared
}

#[cfg(test)]
mod tests {
    use super::*;

    const RULE: NearerView = NearerView {
        beyond: 6.0,
        ratio: 0.75,
        reach: 0.0,
    };

    fn seen(x: f32, range: f32) -> Point {
        Point {
            curvature: range,
            ..Point::new(x, 0.1, 0.1)
        }
    }

    fn map(points: &[Point], rule: &NearerView) -> Vec<Point> {
        let mut t = IkdTree::default();
        t.set_downsample_param(0.25);
        // A far corner, so that the tree is not empty.
        t.build(vec![seen(50.0, 1.0)]);
        for p in points {
            add(&mut t, rule, &[(*p, Usual::Cube)], 0.25);
        }
        let mut v = t.flatten();
        v.retain(|p| p.x < 40.0);
        v.sort_by(|a, b| a.x.total_cmp(&b.x));
        v
    }

    #[test]
    fn what_counts_as_nearer() {
        assert!(RULE.nearer(7.0, 10.0));
        assert!(!RULE.nearer(8.0, 10.0));
        assert!(!RULE.nearer(1.0, 5.9));
    }

    #[test]
    fn a_nearer_view_takes_the_cube_and_keeps_it() {
        // 0.12 is the nearest to the cube's middle; the nearer view lies at its rim.
        let far = seen(0.12, 20.0);
        let near = seen(0.02, 8.0);
        for order in [[far, near], [near, far]] {
            let m = map(&order, &RULE);
            assert_eq!((m.len(), m[0].x), (1, 0.02));
        }
    }

    #[test]
    fn alike_views_go_by_the_cubes_middle() {
        for order in [
            [seen(0.12, 20.0), seen(0.02, 18.0)],
            [seen(0.02, 18.0), seen(0.12, 20.0)],
            [seen(0.12, 5.0), seen(0.02, 1.0)],
        ] {
            let m = map(&order, &RULE);
            assert_eq!((m.len(), m[0].x), (1, 0.12));
        }
    }

    #[test]
    fn the_reach_clears_farther_views_beside_it_and_no_others() {
        let all = [
            seen(0.3, 20.0),
            seen(0.6, 20.0),
            seen(-0.1, 9.0),
            seen(0.1, 8.0),
        ];
        let wide = NearerView { reach: 0.1, ..RULE };
        let x = |v: Vec<Point>| v.iter().map(|p| p.x).collect::<Vec<_>>();
        assert_eq!(x(map(&all, &RULE)), [-0.1, 0.1, 0.3, 0.6]);
        assert_eq!(x(map(&all, &wide)), [-0.1, 0.1, 0.6]);
    }
}

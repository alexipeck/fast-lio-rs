//! The LAS 1.4 extra-bytes fields of the incidence (record 4 of user `LASF_Spec`, 192 bytes a
//! field, R15 Table 24), as raw bytes so any LAS writer can add them after its own fields.
//!
//! - `incidence` float32, degrees (0 square on, 90 grazing); no-data −1 where there is no normal;
//! - `normal_source` uint8: 0 none, 1 the range image, 2 a trunk's axis, 3 a terrain patch;
//! - `edge` uint8: bit 0 the near side of a depth jump, bit 1 just past an occluding edge, bit 2 a
//!   mixed pixel between two surfaces;
//! - with a range correction, `range_correction` float32, m, what was added to the range.

use crate::Geom;

/// Bytes the fields take in each point: 6, or 10 with the range correction.
pub fn size(with_correction: bool) -> u16 {
    if with_correction { 10 } else { 6 }
}

/// What a reader finds where the incidence is unknown.
pub const NO_INCIDENCE: f32 = -1.0;

fn descriptor(data_type: u8, name: &str, description: &str, no_data: Option<f64>) -> Vec<u8> {
    let mut d = vec![0u8; 192];
    d[2] = data_type;
    d[4..4 + name.len()].copy_from_slice(name.as_bytes());
    if let Some(v) = no_data {
        // options bit 0: no_data is set; for float types it is a double at offset 40.
        d[3] = 1;
        d[40..48].copy_from_slice(&v.to_le_bytes());
    }
    d[160..160 + description.len()].copy_from_slice(description.as_bytes());
    d
}

/// The descriptors of the fields, in order, to append to a writer's own extra-bytes record.
pub fn descriptors(with_correction: bool) -> Vec<u8> {
    let mut v = descriptor(
        9,
        "incidence",
        "ray to surface normal, deg",
        Some(f64::from(NO_INCIDENCE)),
    );
    v.extend(descriptor(
        1,
        "normal_source",
        "0 none 1 image 2 trunk 3 ground",
        None,
    ));
    v.extend(descriptor(
        1,
        "edge",
        "depth jump: 1 near 2 far 4 mixed",
        None,
    ));
    if with_correction {
        v.extend(descriptor(
            9,
            "range_correction",
            "added to the range, m",
            None,
        ));
    }
    v
}

/// One point's field bytes, appended to `out`.
pub fn push_bytes(g: &Geom, correction: Option<f32>, out: &mut Vec<u8>) {
    let inc = if g.has_normal() && g.incidence.is_finite() {
        g.incidence
    } else {
        NO_INCIDENCE
    };
    out.extend_from_slice(&inc.to_le_bytes());
    out.push(g.source as u8);
    out.push(g.edge);
    if let Some(c) = correction {
        out.extend_from_slice(&c.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout() {
        let d = descriptors(true);
        assert_eq!(d.len(), 4 * 192);
        assert_eq!(&d[4..13], b"incidence");
        assert_eq!(d[192 + 2], 1);
        let mut b = Vec::new();
        push_bytes(&Geom::default(), Some(0.5), &mut b);
        assert_eq!(b.len(), usize::from(size(true)));
        assert_eq!(
            f32::from_le_bytes(b[0..4].try_into().unwrap()),
            NO_INCIDENCE
        );
    }
}

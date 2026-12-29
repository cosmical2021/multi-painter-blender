//! Brush footprint geometry (CPU side) and the dab uniform block.

use bytemuck::{Pod, Zeroable};

pub const HEAL_GRID: u32 = 48;
pub const GRID_CAP: usize = 64 * 64;

/// Axis-aligned texel box in image coordinates, `x0 <= x < x1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bbox {
    pub x0: i32,
    pub y0: i32,
    pub x1: i32,
    pub y1: i32,
}

impl Bbox {
    pub fn union(a: Option<Bbox>, b: Bbox) -> Bbox {
        match a {
            None => b,
            Some(a) => Bbox {
                x0: a.x0.min(b.x0),
                y0: a.y0.min(b.y0),
                x1: a.x1.max(b.x1),
                y1: a.y1.max(b.y1),
            },
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Footprint {
    pub x0: i32,
    pub y0: i32,
    pub nx: u32,
    pub ny: u32,
    pub cx: f32,
    pub cy: f32,
    pub inv: [f32; 4],
    /// Reach of the brush (without padding) in texels.
    pub ext: f32,
}

impl Footprint {
    /// Texels touched, clamped to the image (wrapping dabs cover whole rows/columns).
    pub fn clamped_bbox(&self, w: u32, h: u32) -> Bbox {
        let (w, h) = (w as i32, h as i32);
        let x1 = self.x0 + self.nx as i32;
        let y1 = self.y0 + self.ny as i32;
        let (bx0, bx1) = if self.x0 < 0 || x1 > w { (0, w) } else { (self.x0, x1) };
        let (by0, by1) = if self.y0 < 0 || y1 > h { (0, h) } else { (self.y0, y1) };
        Bbox { x0: bx0, y0: by0, x1: bx1, y1: by1 }
    }
}

/// Build the dab footprint in texture space.
///
/// `jpx` is the row-major 2x2 matrix mapping a screen-pixel offset to a
/// texture-pixel offset at the dab centre. `pad` widens the box (heal ring).
/// `square` footprints (alpha texture without falloff) cover the rotated
/// square of the brush.
pub fn compute_footprint(w: u32, h: u32, uv: [f64; 2], jpx: [f64; 4], radius: f64, pad: f64, square: bool) -> Option<Footprint> {
    let [j00, j01, j10, j11] = jpx;
    let det = j00 * j11 - j01 * j10;
    if !det.is_finite() || det.abs() < 1e-12 || radius <= 0.0 {
        return None;
    }
    let inv = [j11 / det, -j01 / det, -j10 / det, j00 / det];
    let reach = radius * if square { std::f64::consts::SQRT_2 } else { 1.0 };
    let mut ex = reach * j00.hypot(j01);
    let mut ey = reach * j10.hypot(j11);
    let ext = ex.max(ey);
    ex = (ex + pad).min((w as f64 - 1.0) * 0.5);
    ey = (ey + pad).min((h as f64 - 1.0) * 0.5);
    let cx = uv[0] * w as f64;
    let cy = uv[1] * h as f64;
    if !(cx.is_finite() && cy.is_finite()) {
        return None;
    }
    let x0 = (cx - ex).floor() as i64;
    let mut x1 = (cx + ex).ceil() as i64 + 1;
    let y0 = (cy - ey).floor() as i64;
    let mut y1 = (cy + ey).ceil() as i64 + 1;
    x1 = x1.min(x0 + w as i64);
    y1 = y1.min(y0 + h as i64);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some(Footprint {
        x0: x0 as i32,
        y0: y0 as i32,
        nx: (x1 - x0) as u32,
        ny: (y1 - y0) as u32,
        cx: cx as f32,
        cy: cy as f32,
        inv: inv.map(|v| v as f32),
        ext: ext as f32,
    })
}

/// Heal grid parameters for a footprint: (cell size f, grid w, grid h, blur radius).
pub fn heal_grid(fp: &Footprint) -> Option<(u32, u32, u32, u32)> {
    let f = (fp.nx.max(fp.ny)).div_ceil(HEAL_GRID).max(1);
    let count = |n: u32| if n > f / 2 { (n - f / 2).div_ceil(f) } else { 0 };
    let gw = count(fp.nx);
    let gh = count(fp.ny);
    if gw == 0 || gh == 0 || (gw * gh) as usize > GRID_CAP {
        return None;
    }
    let r = ((fp.ext * 0.5 / f as f32).ceil() as u32 + 1).max(1);
    Some((f, gw, gh, r))
}

pub const MODE_PAINT: u32 = 0;
pub const MODE_CLONE: u32 = 1;
pub const MODE_MASK: u32 = 2;

/// Must match `struct Dab` in dab.wgsl (192 bytes, 16-byte aligned rows).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct DabUniform {
    pub x0: i32,
    pub y0: i32,
    pub nx: u32,
    pub ny: u32,
    pub w: u32,
    pub h: u32,
    pub mode: u32,
    pub blend: u32,
    pub cx: f32,
    pub cy: f32,
    pub i00: f32,
    pub i01: f32,
    pub i10: f32,
    pub i11: f32,
    pub cos_a: f32,
    pub sin_a: f32,
    pub inv_rx: f32,
    pub inv_ry: f32,
    pub hardness: f32,
    pub strength: f32,
    pub square: u32,
    pub use_tip: u32,
    pub tip_lod: f32,
    pub heal: u32,
    pub color: [f32; 4],
    pub tint: [f32; 4],
    pub src_w: u32,
    pub src_h: u32,
    pub src_sx: f32,
    pub src_sy: f32,
    pub src_cx: f32,
    pub src_cy: f32,
    pub src_cos: f32,
    pub src_sin: f32,
    pub grid_w: u32,
    pub grid_h: u32,
    pub grid_f: u32,
    pub blur_r: u32,
    pub tile_base: u32,
    pub tile_count: u32,
    pub src_self: u32,
    pub pad1: u32,
}

const _: () = assert!(std::mem::size_of::<DabUniform>() == 192);

pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

pub fn blend_index(name: &str) -> Option<u32> {
    Some(match name {
        "MIX" => 0,
        "ADD" => 1,
        "SUBTRACT" => 2,
        "MULTIPLY" => 3,
        "LIGHTEN" => 4,
        "DARKEN" => 5,
        "ERASE_ALPHA" => 6,
        "ADD_ALPHA" => 7,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn footprint_identity_jacobian() {
        let fp = compute_footprint(64, 64, [0.5, 0.5], [1.0, 0.0, 0.0, 1.0], 10.0, 0.0, false).unwrap();
        assert_eq!((fp.x0, fp.y0), (22, 22));
        assert_eq!((fp.nx, fp.ny), (21, 21));
        assert_eq!(fp.clamped_bbox(64, 64), Bbox { x0: 22, y0: 22, x1: 43, y1: 43 });
        assert!((fp.ext - 10.0).abs() < 1e-6);
    }

    #[test]
    fn footprint_wraps_to_full_rows() {
        let fp = compute_footprint(32, 32, [0.0, 0.5], [1.0, 0.0, 0.0, 1.0], 4.0, 0.0, false).unwrap();
        assert!(fp.x0 < 0);
        let b = fp.clamped_bbox(32, 32);
        assert_eq!((b.x0, b.x1), (0, 32));
        assert!(b.y0 >= 10 && b.y1 <= 22);
    }

    #[test]
    fn footprint_rejects_degenerate() {
        assert!(compute_footprint(64, 64, [0.5, 0.5], [0.0, 0.0, 0.0, 0.0], 10.0, 0.0, false).is_none());
        assert!(compute_footprint(64, 64, [0.5, 0.5], [1.0, 0.0, 0.0, 1.0], 0.0, 0.0, false).is_none());
    }

    #[test]
    fn heal_grid_matches_python_arange() {
        // ny = nx = 97 -> f = 3, arange(1, 97, 3) has 32 entries
        let fp = Footprint { x0: 0, y0: 0, nx: 97, ny: 97, cx: 0.0, cy: 0.0, inv: [1.0; 4], ext: 40.0 };
        let (f, gw, gh, r) = heal_grid(&fp).unwrap();
        assert_eq!((f, gw, gh), (3, 32, 32));
        assert_eq!(r, 8);
        let small = Footprint { nx: 21, ny: 21, ..fp };
        assert_eq!(heal_grid(&small).unwrap(), (1, 21, 21, 21));
    }
}

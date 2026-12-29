//! GPU integration tests for the dab engine (need a GPU adapter).

use multi_paint_gpu::brush::Bbox;
use multi_paint_gpu::{Brush, CloneGeom, DabGeom, Engine, Tool};

const W: u32 = 64;
const H: u32 = 64;
const IDENT: [f64; 4] = [1.0, 0.0, 0.0, 1.0];

fn engine() -> Engine {
    Engine::new(true).expect("GPU engine")
}

fn solid(w: u32, h: u32, rgba: [f32; 4]) -> Vec<f32> {
    (0..w * h).flat_map(|_| rgba).collect()
}

fn px(buf: &[f32], w: u32, x: u32, y: u32) -> [f32; 4] {
    let i = ((y * w + x) * 4) as usize;
    [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
}

fn close(a: [f32; 4], b: [f32; 4], tol: f32) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol)
}

fn dab(uv: [f64; 2], radius: f64, strength: f64) -> DabGeom {
    DabGeom { uv, jpx: IDENT, radius, strength, angle: 0.0 }
}

fn paint_brush(color: [f32; 3]) -> Brush {
    Brush { hardness: 0.5, color, ..Brush::default() }
}

#[test]
fn paint_dab_colours_centre_and_leaves_outside() {
    let mut e = engine();
    let id = e.add_layer("a", W, H, &solid(W, H, [0.0, 0.0, 0.0, 1.0]), false).unwrap();
    e.begin_stroke(Tool::Paint, &[id], paint_brush([1.0, 0.5, 0.0])).unwrap();
    assert!(e.queue_dab(id, &dab([0.5, 0.5], 10.0, 1.0), None).unwrap());
    e.end_stroke().unwrap();
    let mut out = solid(W, H, [0.0, 0.0, 0.0, 1.0]);
    let b = e.flush(id, &mut out).unwrap().unwrap();
    assert_eq!(b, Bbox { x0: 22, y0: 22, x1: 43, y1: 43 });
    assert!(close(px(&out, W, 32, 32), [1.0, 0.5, 0.0, 1.0], 1e-5));
    assert!(close(px(&out, W, 5, 5), [0.0, 0.0, 0.0, 1.0], 0.0));
    // soft edge: partially painted between hardness radius and full radius
    let edge = px(&out, W, 32 + 8, 32);
    assert!(edge[0] > 0.0 && edge[0] < 1.0, "edge {edge:?}");
    assert!(e.flush(id, &mut out).unwrap().is_none(), "flush clears dirty");
}

#[test]
fn coverage_cap_limits_overlapping_dabs() {
    let mut e = engine();
    let id = e.add_layer("a", W, H, &solid(W, H, [0.0, 0.0, 0.0, 1.0]), false).unwrap();
    e.begin_stroke(Tool::Paint, &[id], paint_brush([1.0, 1.0, 1.0])).unwrap();
    for _ in 0..5 {
        e.queue_dab(id, &dab([0.5, 0.5], 10.0, 0.5), None).unwrap();
    }
    e.end_stroke().unwrap();
    let out = e.read_layer(id).unwrap();
    assert!(close(px(&out, W, 32, 32), [0.5, 0.5, 0.5, 1.0], 1e-4), "{:?}", px(&out, W, 32, 32));
    // A new stroke accumulates on top.
    e.begin_stroke(Tool::Paint, &[id], paint_brush([1.0, 1.0, 1.0])).unwrap();
    e.queue_dab(id, &dab([0.5, 0.5], 10.0, 0.5), None).unwrap();
    e.end_stroke().unwrap();
    let out = e.read_layer(id).unwrap();
    assert!(close(px(&out, W, 32, 32), [0.75, 0.75, 0.75, 1.0], 1e-4));
}

#[test]
fn blend_modes_and_linear_colour() {
    let mut e = engine();
    let id = e.add_layer("lin", W, H, &solid(W, H, [0.5, 0.5, 0.5, 1.0]), true).unwrap();
    let mut b = paint_brush([0.5, 0.5, 0.5]);
    b.blend = 1; // ADD
    e.begin_stroke(Tool::Paint, &[id], b).unwrap();
    e.queue_dab(id, &dab([0.5, 0.5], 10.0, 1.0), None).unwrap();
    e.end_stroke().unwrap();
    let out = e.read_layer(id).unwrap();
    let lin = ((0.5f32 + 0.055) / 1.055).powf(2.4);
    assert!(close(px(&out, W, 32, 32), [0.5 + lin, 0.5 + lin, 0.5 + lin, 1.0], 1e-4));
    let mut b = paint_brush([0.0, 0.0, 0.0]);
    b.blend = 6; // ERASE_ALPHA
    e.begin_stroke(Tool::Paint, &[id], b).unwrap();
    e.queue_dab(id, &dab([0.5, 0.5], 10.0, 1.0), None).unwrap();
    e.end_stroke().unwrap();
    let out = e.read_layer(id).unwrap();
    assert!((px(&out, W, 32, 32)[3]).abs() < 1e-5);
}

#[test]
fn dab_wraps_around_the_border() {
    let mut e = engine();
    let id = e.add_layer("a", W, H, &solid(W, H, [0.0, 0.0, 0.0, 1.0]), false).unwrap();
    e.begin_stroke(Tool::Paint, &[id], paint_brush([1.0, 1.0, 1.0])).unwrap();
    e.queue_dab(id, &dab([0.0, 0.5], 6.0, 1.0), None).unwrap();
    e.end_stroke().unwrap();
    let out = e.read_layer(id).unwrap();
    assert!(close(px(&out, W, 0, 32), [1.0; 4], 1e-4));
    assert!(close(px(&out, W, W - 1, 32), [1.0; 4], 1e-4));
    assert!(close(px(&out, W, 32, 32), [0.0, 0.0, 0.0, 1.0], 0.0));
}

#[test]
fn clone_copies_from_offset_source() {
    let mut e = engine();
    // horizontal gradient: r = x / W
    let grad: Vec<f32> = (0..H).flat_map(|_| (0..W).flat_map(|x| [x as f32 / W as f32, 0.0, 0.0, 1.0])).collect();
    let id = e.add_layer("g", W, H, &grad, false).unwrap();
    let b = Brush { hardness: 1.0, ..Brush::default() };
    e.begin_stroke(Tool::Clone, &[id], b).unwrap();
    let cg = CloneGeom { src_layer: id, src_uv: [0.25, 0.5], src_angle: 0.0 };
    e.queue_dab(id, &dab([0.75, 0.5], 6.0, 1.0), Some(&cg)).unwrap();
    e.end_stroke().unwrap();
    let out = e.read_layer(id).unwrap();
    // texel 48 (u=0.75) now carries the value of texel 16 (u=0.25)
    assert!((px(&out, W, 48, 32)[0] - 16.0 / W as f32).abs() < 1e-3, "{:?}", px(&out, W, 48, 32));
    assert!((px(&out, W, 48, 10)[0] - 48.0 / W as f32).abs() < 1e-6);
}

#[test]
fn clone_from_other_layer_with_heal_matches_surroundings() {
    let mut e = engine();
    let dst = e.add_layer("dst", W, H, &solid(W, H, [0.8, 0.8, 0.8, 1.0]), false).unwrap();
    let src = e.add_layer("src", W, H, &solid(W, H, [0.2, 0.2, 0.2, 1.0]), false).unwrap();
    let b = Brush { hardness: 1.0, heal: true, pad: 6.0, ..Brush::default() };
    e.begin_stroke(Tool::Clone, &[dst], b).unwrap();
    let cg = CloneGeom { src_layer: src, src_uv: [0.5, 0.5], src_angle: 0.0 };
    e.queue_dab(dst, &dab([0.5, 0.5], 8.0, 1.0), Some(&cg)).unwrap();
    e.end_stroke().unwrap();
    let out = e.read_layer(dst).unwrap();
    // Heal lifts the dark source to the bright destination level.
    let c = px(&out, W, 32, 32);
    assert!((c[0] - 0.8).abs() < 0.05, "healed {c:?}");
    // Without heal the plain clone would give 0.2.
    e.begin_stroke(Tool::Clone, &[dst], Brush { hardness: 1.0, ..Brush::default() }).unwrap();
    e.queue_dab(dst, &dab([0.5, 0.5], 8.0, 1.0), Some(&cg)).unwrap();
    e.end_stroke().unwrap();
    let out = e.read_layer(dst).unwrap();
    assert!(close(px(&out, W, 32, 32), [0.2, 0.2, 0.2, 1.0], 1e-4));
}

#[test]
fn undo_redo_roundtrip_on_two_layers() {
    let mut e = engine();
    let a = e.add_layer("a", W, H, &solid(W, H, [0.0, 0.0, 0.0, 1.0]), false).unwrap();
    let b = e.add_layer("b", 96, 40, &solid(96, 40, [0.0, 0.0, 1.0, 1.0]), false).unwrap();
    e.begin_stroke(Tool::Paint, &[a, b], paint_brush([1.0, 1.0, 1.0])).unwrap();
    for i in 0..6 {
        let uv = [0.1 + 0.15 * i as f64, 0.5];
        e.queue_dab(a, &dab(uv, 5.0, 1.0), None).unwrap();
        e.queue_dab(b, &DabGeom { uv, jpx: [1.5, 0.0, 0.0, 0.6], radius: 5.0, strength: 1.0, angle: 0.3 }, None).unwrap();
    }
    e.end_stroke().unwrap();
    assert_eq!(e.undo.undo.len(), 1);
    let painted_a = e.read_layer(a).unwrap();
    let painted_b = e.read_layer(b).unwrap();
    assert!(painted_a.iter().step_by(4).any(|&r| r > 0.5));
    assert!(painted_b.iter().step_by(4).any(|&r| r > 0.5));

    assert_eq!(e.undo_peek(false), vec!["a".to_string(), "b".to_string()]);
    let changed = e.undo(false).unwrap();
    assert_eq!(changed.len(), 2);
    assert_eq!(e.read_layer(a).unwrap(), solid(W, H, [0.0, 0.0, 0.0, 1.0]));
    assert_eq!(e.read_layer(b).unwrap(), solid(96, 40, [0.0, 0.0, 1.0, 1.0]));
    assert!(e.dirty_layers().contains(&a));

    e.undo(true).unwrap();
    assert_eq!(e.read_layer(a).unwrap(), painted_a);
    assert_eq!(e.read_layer(b).unwrap(), painted_b);
    assert!(e.undo(true).unwrap().is_empty(), "nothing left to redo");
}

#[test]
fn alpha_texture_tip_shapes_the_dab() {
    let mut e = engine();
    let id = e.add_layer("a", W, H, &solid(W, H, [0.0, 0.0, 0.0, 1.0]), false).unwrap();
    // 8x8 tip: left half opaque, right half transparent
    let tip: Vec<f32> = (0..8).flat_map(|_| (0..8).map(|x| if x < 4 { 1.0 } else { 0.0 })).collect();
    e.set_tip(Some((8, 8, &tip))).unwrap();
    let b = Brush { hardness: 1.0, tip_falloff: false, ..paint_brush([1.0, 1.0, 1.0]) };
    e.begin_stroke(Tool::Paint, &[id], b).unwrap();
    e.queue_dab(id, &dab([0.5, 0.5], 8.0, 1.0), None).unwrap();
    e.end_stroke().unwrap();
    let out = e.read_layer(id).unwrap();
    assert!(px(&out, W, 28, 32)[0] > 0.9, "left side painted");
    assert!(px(&out, W, 36, 32)[0] < 0.1, "right side masked by tip");
    e.set_tip(None).unwrap();
}

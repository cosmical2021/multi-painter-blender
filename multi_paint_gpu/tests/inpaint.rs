//! GPU inpainting tests (need a GPU adapter).

use multi_paint_gpu::{Brush, DabGeom, Engine, InpaintParams, Method, Tool};

const W: u32 = 96;
const H: u32 = 96;

fn engine() -> Engine {
    Engine::new(true).expect("GPU engine")
}

fn px(buf: &[f32], x: u32, y: u32) -> [f32; 4] {
    let i = ((y * W + x) * 4) as usize;
    [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
}

fn stripes() -> Vec<f32> {
    // vertical stripes of period 8, plus a vertical gradient in blue
    (0..H).flat_map(|y| (0..W).flat_map(move |x| [if (x / 4) % 2 == 0 { 0.9 } else { 0.1 }, 0.5, y as f32 / H as f32, 1.0])).collect()
}

fn mask_stroke(e: &mut Engine, ids: &[usize], radius: f64) {
    e.begin_stroke(Tool::Inpaint, ids, Brush { hardness: 1.0, ..Brush::default() }).unwrap();
    for &id in ids {
        let g = DabGeom { uv: [0.5, 0.5], jpx: [1.0, 0.0, 0.0, 1.0], radius, strength: 1.0, angle: 0.0 };
        e.queue_dab(id, &g, None).unwrap();
    }
    e.process().unwrap();
}

fn hole_error(out: &[f32], reference: &[f32], radius: f32) -> (f32, f32) {
    let (mut sum, mut max, mut n) = (0.0f32, 0.0f32, 0);
    for y in 0..H {
        for x in 0..W {
            let d = ((x as f32 + 0.5 - 48.0).powi(2) + (y as f32 + 0.5 - 48.0).powi(2)).sqrt();
            if d < radius {
                let a = px(out, x, y);
                let b = px(reference, x, y);
                let e = (0..3).map(|c| (a[c] - b[c]).abs()).fold(0.0f32, f32::max);
                sum += e;
                max = max.max(e);
                n += 1;
            }
        }
    }
    (sum / n as f32, max)
}

/// Texture statistics of the red channel inside the hole: (std over the hole,
/// mean per-column std). Stripes give a high overall std and a tiny column
/// std regardless of their phase; a smooth (diffusion-like) fill gives neither.
fn stripe_stats(out: &[f32], radius: f32) -> (f32, f32) {
    let mut vals = Vec::new();
    let mut cols: Vec<Vec<f32>> = vec![Vec::new(); W as usize];
    for y in 0..H {
        for x in 0..W {
            let d = ((x as f32 + 0.5 - 48.0).powi(2) + (y as f32 + 0.5 - 48.0).powi(2)).sqrt();
            if d < radius {
                let v = px(out, x, y)[0];
                vals.push(v);
                cols[x as usize].push(v);
            }
        }
    }
    let std = |v: &[f32]| {
        let m = v.iter().sum::<f32>() / v.len() as f32;
        (v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / v.len() as f32).sqrt()
    };
    let col_stds: Vec<f32> = cols.iter().filter(|c| c.len() > 3).map(|c| std(c)).collect();
    (std(&vals), col_stds.iter().sum::<f32>() / col_stds.len() as f32)
}

#[test]
fn inpaint_mask_preview_is_tinted_then_removed_by_diffusion() {
    let mut e = engine();
    let flat: Vec<f32> = (0..W * H).flat_map(|_| [0.3, 0.6, 0.9, 1.0]).collect();
    let id = e.add_layer("flat", W, H, &flat, false).unwrap();
    mask_stroke(&mut e, &[id], 12.0);
    let preview = e.read_layer(id).unwrap();
    let c = px(&preview, 48, 48);
    assert!(c[0] > 0.6 && c[1] < 0.4, "tinted preview {c:?}");
    e.finish_inpaint(&InpaintParams { method: Method::Diffusion, ..Default::default() }).unwrap();
    e.end_stroke().unwrap();
    let out = e.read_layer(id).unwrap();
    let (mean, max) = hole_error(&out, &flat, 12.0);
    assert!(max < 1e-3, "diffusion on a flat image must reproduce it (mean {mean}, max {max})");
    assert_eq!(px(&out, 5, 5), [0.3, 0.6, 0.9, 1.0]);
    // Undo restores the original (not the tinted preview).
    e.undo(false).unwrap();
    assert_eq!(e.read_layer(id).unwrap(), flat);
}

#[test]
fn patch_inpaint_reconstructs_stripes() {
    let mut e = engine();
    let img = stripes();
    let id = e.add_layer("stripes", W, H, &img, false).unwrap();
    mask_stroke(&mut e, &[id], 10.0);
    e.finish_inpaint(&InpaintParams::default()).unwrap();
    e.end_stroke().unwrap();
    let out = e.read_layer(id).unwrap();
    let (std, col_std) = stripe_stats(&out, 10.0);
    assert!(std > 0.3, "patch fill must keep the stripe contrast (std {std})");
    assert!(col_std < 0.2, "stripes must stay vertical (column std {col_std})");
    let (mean, _) = hole_error(&out, &img, 10.0);
    assert!(mean < 0.35, "fill differs from the pattern too much (mean error {mean})");
    // Nothing outside the crop changed.
    assert_eq!(px(&out, 2, 2), px(&img, 2, 2));
    assert!(e.dirty_layers().contains(&id));
}

#[test]
fn shared_inpaint_fills_both_layers() {
    let mut e = engine();
    let a = stripes();
    let b: Vec<f32> = a.iter().map(|v| 1.0 - v).collect();
    let b: Vec<f32> = b.chunks(4).flat_map(|c| [c[0], c[1], c[2], 1.0]).collect();
    let ia = e.add_layer("a", W, H, &a, false).unwrap();
    let ib = e.add_layer("b", W, H, &b, false).unwrap();
    mask_stroke(&mut e, &[ia, ib], 10.0);
    e.finish_inpaint(&InpaintParams { shared: true, ..Default::default() }).unwrap();
    e.end_stroke().unwrap();
    let oa = e.read_layer(ia).unwrap();
    let ob = e.read_layer(ib).unwrap();
    let (sa, ca) = stripe_stats(&oa, 10.0);
    let (sb, cb) = stripe_stats(&ob, 10.0);
    assert!(sa > 0.3 && sb > 0.3 && ca < 0.2 && cb < 0.2, "shared fill stats {sa} {ca} / {sb} {cb}");
    // Shared correspondence: the layers stay complementary inside the hole.
    let (mut diff, mut n) = (0.0f32, 0);
    for y in 40..56 {
        for x in 40..56 {
            diff += (px(&oa, x, y)[0] + px(&ob, x, y)[0] - 1.0).abs();
            n += 1;
        }
    }
    let avg = diff / n as f32;
    assert!(avg < 0.05, "layers no longer aligned: {avg}");
}

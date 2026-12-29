// Dab shaders: brush footprint evaluation, paint/clone/heal/mask dabs and
// tile backup/restore for undo.
//
// Image buffers are row-major vec4<f32> (RGBA), row 0 = bottom (v = 0), like
// Blender. All passes of one dab share one bind group; the uniform block is
// selected with a dynamic offset.

const TILE: u32 = 64u;
const TILE2: u32 = 4096u;

struct Dab {
    x0: i32, y0: i32, nx: u32, ny: u32,
    W: u32, H: u32, mode: u32, blend: u32,
    cx: f32, cy: f32, i00: f32, i01: f32,
    i10: f32, i11: f32, cos_a: f32, sin_a: f32,
    inv_rx: f32, inv_ry: f32, hardness: f32, strength: f32,
    square: u32, use_tip: u32, tip_lod: f32, heal: u32,
    color: vec4<f32>,
    tint: vec4<f32>,
    src_w: u32, src_h: u32, src_sx: f32, src_sy: f32,
    src_cx: f32, src_cy: f32, src_cos: f32, src_sin: f32,
    grid_w: u32, grid_h: u32, grid_f: u32, blur_r: u32,
    tile_base: u32, tile_count: u32, src_self: u32, pad1: u32,
};

@group(0) @binding(0) var<uniform> d: Dab;
@group(0) @binding(1) var<storage, read_write> pix: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> mask: array<f32>;
@group(0) @binding(3) var<storage, read> orig: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> outb: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> grid_a: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> grid_b: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> tiles: array<vec4<u32>>;
@group(0) @binding(9) var<storage, read_write> pool: array<vec4<f32>>;
@group(0) @binding(10) var tip_tex: texture_2d<f32>;
@group(0) @binding(11) var tip_samp: sampler;

fn wrap(v: i32, n: i32) -> i32 {
    let m = v % n;
    return select(m, m + n, m < 0);
}

fn falloff(dist: f32, hardness: f32) -> f32 {
    let h = clamp(hardness, 0.0, 0.999);
    let t = clamp((dist - h) / (1.0 - h), 0.0, 1.0);
    var a = 1.0 - t * t * (3.0 - 2.0 * t);
    if (dist >= 1.0) {
        a = 0.0;
    }
    return a;
}

fn tip_sample(bx: f32, by: f32) -> f32 {
    if (abs(bx) > 1.0 || abs(by) > 1.0) {
        return 0.0;
    }
    let uv = vec2<f32>((bx + 1.0) * 0.5, (by + 1.0) * 0.5);
    return textureSampleLevel(tip_tex, tip_samp, uv, d.tip_lod).r;
}

// Brush alpha of the footprint-local texel (lx, ly).
fn brush_alpha(lx: u32, ly: u32) -> f32 {
    let X = f32(d.x0 + i32(lx)) + 0.5 - d.cx;
    let Y = f32(d.y0 + i32(ly)) + 0.5 - d.cy;
    let sx = d.i00 * X + d.i01 * Y;
    let sy = d.i10 * X + d.i11 * Y;
    let rx = d.cos_a * sx + d.sin_a * sy;
    let ry = d.cos_a * sy - d.sin_a * sx;
    let bx = rx * d.inv_rx;
    let by = ry * d.inv_ry;
    if (d.square != 0u) {
        return tip_sample(bx, by);
    }
    let dist = sqrt(bx * bx + by * by);
    var a = falloff(dist, d.hardness);
    if (d.use_tip != 0u) {
        a = a * tip_sample(bx, by);
    }
    return a;
}

fn src_at(x: i32, y: i32) -> vec4<f32> {
    let idx = u32(wrap(y, i32(d.src_h))) * d.src_w + u32(wrap(x, i32(d.src_w)));
    if (d.src_self != 0u) {
        return pix[idx];
    }
    return src[idx];
}

fn src_bilinear(fx: f32, fy: f32) -> vec4<f32> {
    let x0f = floor(fx);
    let y0f = floor(fy);
    let tx = fx - x0f;
    let ty = fy - y0f;
    let x0 = i32(x0f);
    let y0 = i32(y0f);
    let c00 = src_at(x0, y0);
    let c10 = src_at(x0 + 1, y0);
    let c01 = src_at(x0, y0 + 1);
    let c11 = src_at(x0 + 1, y0 + 1);
    let top = c00 + (c10 - c00) * tx;
    let bot = c01 + (c11 - c01) * tx;
    return top + (bot - top) * ty;
}

// Clone source colour for the footprint-local texel (lx, ly): the texel at
// offset D from the dab centre receives the source texel at src_centre + R * D.
fn clone_value(lx: u32, ly: u32) -> vec4<f32> {
    let dx = f32(d.x0 + i32(lx)) + 0.5 - d.cx;
    let dy = f32(d.y0 + i32(ly)) + 0.5 - d.cy;
    let rx = d.src_cos * dx - d.src_sin * dy;
    let ry = d.src_sin * dx + d.src_cos * dy;
    return src_bilinear(d.src_cx + rx * d.src_sx, d.src_cy + ry * d.src_sy);
}

fn dest_index(lx: u32, ly: u32) -> u32 {
    let px = u32(wrap(d.x0 + i32(lx), i32(d.W)));
    let py = u32(wrap(d.y0 + i32(ly), i32(d.H)));
    return py * d.W + px;
}

// ---------------------------------------------------------------------------
// Heal: low-frequency (destination - source) difference measured on the ring
// around the brush, smoothed on a coarse grid.
// ---------------------------------------------------------------------------

@compute @workgroup_size(8, 8, 1)
fn heal_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= d.grid_w || gid.y >= d.grid_h) {
        return;
    }
    let f = d.grid_f;
    let lx = min(gid.x * f + f / 2u, d.nx - 1u);
    let ly = min(gid.y * f + f / 2u, d.ny - 1u);
    let a = brush_alpha(lx, ly);
    let ring = select(0.0, 1.0, a <= 1e-3);
    let n = d.grid_w * d.grid_h;
    let gi = gid.y * d.grid_w + gid.x;
    var diff = vec4<f32>(0.0);
    if (ring > 0.0) {
        diff = pix[dest_index(lx, ly)] - clone_value(lx, ly);
    }
    grid_a[gi] = diff;
    grid_a[n + gi] = vec4<f32>(ring, 0.0, 0.0, 0.0);
}

@compute @workgroup_size(8, 8, 1)
fn blur_rows(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= d.grid_w || gid.y >= d.grid_h || gid.z >= 2u) {
        return;
    }
    let n = d.grid_w * d.grid_h;
    let base = gid.z * n + gid.y * d.grid_w;
    let r = i32(d.blur_r);
    var acc = vec4<f32>(0.0);
    for (var k = -r; k <= r; k++) {
        let x = clamp(i32(gid.x) + k, 0, i32(d.grid_w) - 1);
        acc += grid_a[base + u32(x)];
    }
    grid_b[base + gid.x] = acc / f32(2 * r + 1);
}

@compute @workgroup_size(8, 8, 1)
fn blur_cols(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= d.grid_w || gid.y >= d.grid_h || gid.z >= 2u) {
        return;
    }
    let n = d.grid_w * d.grid_h;
    let base = gid.z * n;
    let r = i32(d.blur_r);
    var acc = vec4<f32>(0.0);
    for (var k = -r; k <= r; k++) {
        let y = clamp(i32(gid.y) + k, 0, i32(d.grid_h) - 1);
        acc += grid_b[base + u32(y) * d.grid_w + gid.x];
    }
    grid_a[base + gid.y * d.grid_w + gid.x] = acc / f32(2 * r + 1);
}

fn low_at(gx: u32, gy: u32) -> vec4<f32> {
    let n = d.grid_w * d.grid_h;
    let gi = gy * d.grid_w + gx;
    let den = grid_a[n + gi].x;
    if (den < 1e-4) {
        return vec4<f32>(0.0);
    }
    return grid_a[gi] / den;
}

fn heal_low(lx: u32, ly: u32) -> vec4<f32> {
    let f = f32(d.grid_f);
    let hf = f32(d.grid_f / 2u);
    let cxg = clamp((f32(lx) - hf) / f, 0.0, f32(d.grid_w) - 1.0);
    let cyg = clamp((f32(ly) - hf) / f, 0.0, f32(d.grid_h) - 1.0);
    let x0 = u32(floor(cxg));
    let y0 = u32(floor(cyg));
    let x1 = min(x0 + 1u, d.grid_w - 1u);
    let y1 = min(y0 + 1u, d.grid_h - 1u);
    let tx = cxg - f32(x0);
    let ty = cyg - f32(y0);
    let top = low_at(x0, y0) * (1.0 - tx) + low_at(x1, y0) * tx;
    let bot = low_at(x0, y1) * (1.0 - tx) + low_at(x1, y1) * tx;
    return top * (1.0 - ty) + bot * ty;
}

// ---------------------------------------------------------------------------
// Dab: pass A computes the new colours into `outb`, pass B writes them back
// (so clone sources that alias the destination are read before any write).
// ---------------------------------------------------------------------------

fn blend_target(cur: vec4<f32>) -> vec4<f32> {
    let c = d.color.rgb;
    switch (d.blend) {
        case 1u: { return vec4<f32>(cur.rgb + c, cur.a); }
        case 2u: { return vec4<f32>(max(cur.rgb - c, vec3<f32>(0.0)), cur.a); }
        case 3u: { return vec4<f32>(cur.rgb * c, cur.a); }
        case 4u: { return vec4<f32>(max(cur.rgb, c), cur.a); }
        case 5u: { return vec4<f32>(min(cur.rgb, c), cur.a); }
        case 6u: { return vec4<f32>(cur.rgb, 0.0); }
        case 7u: { return vec4<f32>(cur.rgb, 1.0); }
        default: { return vec4<f32>(c, 1.0); }
    }
}

@compute @workgroup_size(16, 16, 1)
fn dab_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lx = gid.x;
    let ly = gid.y;
    if (lx >= d.nx || ly >= d.ny) {
        return;
    }
    let li = ly * d.nx + lx;
    let idx = dest_index(lx, ly);
    let alpha = brush_alpha(lx, ly);
    let cur = pix[idx];
    if (d.mode == 2u) {
        // Inpaint brush: accumulate the hole mask and show a tinted preview.
        let m = max(mask[idx], alpha);
        mask[idx] = m;
        let k = m * 0.6;
        outb[li] = orig[idx] * (1.0 - k) + d.tint * k;
        return;
    }
    // Per-stroke coverage cap: overlapping dabs never exceed `amount`.
    let amount = alpha * d.strength;
    let old = mask[idx];
    let cov = max(old, amount);
    let w = clamp((cov - old) / max(1.0 - old, 1e-6), 0.0, 1.0);
    mask[idx] = cov;
    if (w <= 0.0) {
        outb[li] = cur;
        return;
    }
    var tgt: vec4<f32>;
    if (d.mode == 0u) {
        tgt = blend_target(cur);
    } else {
        tgt = clone_value(lx, ly);
        if (d.heal != 0u) {
            tgt += heal_low(lx, ly);
        }
    }
    var o = cur + (tgt - cur) * w;
    o.w = clamp(o.w, 0.0, 1.0);
    outb[li] = o;
}

@compute @workgroup_size(16, 16, 1)
fn dab_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= d.nx || gid.y >= d.ny) {
        return;
    }
    pix[dest_index(gid.x, gid.y)] = outb[gid.y * d.nx + gid.x];
}

// ---------------------------------------------------------------------------
// Undo tiles: copy TILE x TILE blocks between the image and the tile pool.
// tiles[] entries are (tx, ty, pool slot, unused).
// ---------------------------------------------------------------------------

@compute @workgroup_size(256, 1, 1)
fn backup_tiles(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= d.tile_count * TILE2) {
        return;
    }
    let t = tiles[d.tile_base + i / TILE2];
    let local = i % TILE2;
    let x = t.x * TILE + local % TILE;
    let y = t.y * TILE + local / TILE;
    if (x >= d.W || y >= d.H) {
        return;
    }
    pool[t.z * TILE2 + local] = pix[y * d.W + x];
}

@compute @workgroup_size(256, 1, 1)
fn restore_tiles(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= d.tile_count * TILE2) {
        return;
    }
    let t = tiles[d.tile_base + i / TILE2];
    let local = i % TILE2;
    let x = t.x * TILE + local % TILE;
    let y = t.y * TILE + local / TILE;
    if (x >= d.W || y >= d.H) {
        return;
    }
    pix[y * d.W + x] = pool[t.z * TILE2 + local];
}

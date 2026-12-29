// Content-aware fill: multi-scale diffusion and PatchMatch + voting
// (Wexler-style image completion), channel-agnostic over `nl` stacked image
// planes so several layers can share one patch correspondence.
//
// Generic binding slots (bound per dispatch, see inpaint.rs):
//   V0..V3  vec4 images (planes: index = plane * w * h + y * w + x)
//   U0..U3  u32 masks
//   F0..F2  f32 fields (distance, patch costs)
//   I0..I1  vec2<i32> nearest-neighbour fields
//   VL      list of valid source pixels

struct P {
    w: u32, h: u32, nl: u32, plane: u32,
    sw: u32, sh: u32, r: u32, step: u32,
    x0: i32, y0: i32, lw: u32, lh: u32,
    seed: u32, iter: u32, nvalid: u32, flags: u32,
    scale: f32, gamma: f32, dir: u32, pad: u32,
};

const FLAG_IGNORE_TRANSPARENT: u32 = 1u;
const FLAG_HAS_COARSE: u32 = 2u;
const FLAG_UNIFORM_WEIGHTS: u32 = 4u;
const BIG: f32 = 1.0e9;

@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> V0: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> V1: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> V2: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> V3: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> U0: array<u32>;
@group(0) @binding(6) var<storage, read_write> U1: array<u32>;
@group(0) @binding(7) var<storage, read_write> U2: array<u32>;
@group(0) @binding(8) var<storage, read_write> U3: array<u32>;
@group(0) @binding(9) var<storage, read_write> F0: array<f32>;
@group(0) @binding(10) var<storage, read_write> F1: array<f32>;
@group(0) @binding(11) var<storage, read_write> F2: array<f32>;
@group(0) @binding(12) var<storage, read_write> I0: array<vec2<i32>>;
@group(0) @binding(13) var<storage, read_write> I1: array<vec2<i32>>;
@group(0) @binding(14) var<storage, read> VL: array<vec2<i32>>;

fn hash(x: u32) -> u32 {
    var v = x * 747796405u + 2891336453u;
    v = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (v >> 22u) ^ v;
}

fn rnd(i: u32, salt: u32) -> u32 {
    return hash(hash(i ^ (p.seed * 0x9E3779B9u)) ^ (salt * 0x85EBCA6Bu) ^ (p.iter * 0xC2B2AE35u));
}

fn rnd_range(i: u32, salt: u32, radius: i32) -> i32 {
    return i32(rnd(i, salt) % u32(2 * radius + 1)) - radius;
}

fn inside(x: i32, y: i32) -> bool {
    return x >= 0 && y >= 0 && x < i32(p.w) && y < i32(p.h);
}

// ---------------------------------------------------------------------------
// Crop extraction / composition (V0 = layer orig, V1 = layer pixels,
// F0 = layer stroke mask, V2 = crop planes, U0 = hole, U1 = src ok)
// ---------------------------------------------------------------------------

@compute @workgroup_size(16, 16, 1)
fn extract(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.w || gid.y >= p.h) {
        return;
    }
    let i = gid.y * p.w + gid.x;
    let li = u32(p.y0 + i32(gid.y)) * p.lw + u32(p.x0 + i32(gid.x));
    let c = V0[li];
    V2[p.plane * p.w * p.h + i] = c;
    let m = select(0u, 1u, F0[li] > 0.02);
    var okv = select(0u, 1u, (p.flags & FLAG_IGNORE_TRANSPARENT) == 0u || c.a > 1e-3);
    if (p.plane == 0u) {
        U0[i] = m;
        U1[i] = okv;
    } else {
        U0[i] = U0[i] | m;
        U1[i] = U1[i] & okv;
    }
}

@compute @workgroup_size(16, 16, 1)
fn finalize_masks(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.w || gid.y >= p.h) {
        return;
    }
    let i = gid.y * p.w + gid.x;
    U1[i] = U1[i] & (1u - U0[i]);
}

@compute @workgroup_size(16, 16, 1)
fn compose(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.w || gid.y >= p.h) {
        return;
    }
    let i = gid.y * p.w + gid.x;
    let li = u32(p.y0 + i32(gid.y)) * p.lw + u32(p.x0 + i32(gid.x));
    let o = V0[li];
    if (U0[i] == 0u) {
        V1[li] = o;
        return;
    }
    let r = V2[p.plane * p.w * p.h + i];
    let b = clamp(F0[li] * 2.0, 0.0, 1.0);
    V1[li] = o + (r - o) * b;
}

// ---------------------------------------------------------------------------
// Pyramid (V0/U0/U1 = source level sw x sh, V1/U2/U3 = destination w x h).
// Odd sizes replicate the last row/column.
// ---------------------------------------------------------------------------

fn src_idx(x: u32, y: u32) -> u32 {
    return min(y, p.sh - 1u) * p.sw + min(x, p.sw - 1u);
}

@compute @workgroup_size(16, 16, 1)
fn down(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.w || gid.y >= p.h) {
        return;
    }
    let i = gid.y * p.w + gid.x;
    let a = src_idx(2u * gid.x, 2u * gid.y);
    let b = src_idx(2u * gid.x + 1u, 2u * gid.y);
    let c = src_idx(2u * gid.x, 2u * gid.y + 1u);
    let d = src_idx(2u * gid.x + 1u, 2u * gid.y + 1u);
    let sn = p.sw * p.sh;
    let dn = p.w * p.h;
    for (var k = 0u; k < p.nl; k++) {
        V1[k * dn + i] = 0.25 * (V0[k * sn + a] + V0[k * sn + b] + V0[k * sn + c] + V0[k * sn + d]);
    }
    U2[i] = U0[a] | U0[b] | U0[c] | U0[d];
    U3[i] = U1[a] & U1[b] & U1[c] & U1[d];
}

// Diffusion pyramid: known-weighted average, hole where no known pixel.
@compute @workgroup_size(16, 16, 1)
fn diff_down(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.w || gid.y >= p.h) {
        return;
    }
    let i = gid.y * p.w + gid.x;
    let idx = array<u32, 4>(
        src_idx(2u * gid.x, 2u * gid.y), src_idx(2u * gid.x + 1u, 2u * gid.y),
        src_idx(2u * gid.x, 2u * gid.y + 1u), src_idx(2u * gid.x + 1u, 2u * gid.y + 1u));
    let sn = p.sw * p.sh;
    let dn = p.w * p.h;
    var n = 0.0;
    for (var j = 0u; j < 4u; j++) {
        n += select(1.0, 0.0, U0[idx[j]] != 0u);
    }
    for (var k = 0u; k < p.nl; k++) {
        var s = vec4<f32>(0.0);
        for (var j = 0u; j < 4u; j++) {
            if (U0[idx[j]] == 0u) {
                s += V0[k * sn + idx[j]];
            }
        }
        V1[k * dn + i] = s / max(n, 1e-8);
    }
    U2[i] = select(0u, 1u, n <= 0.0);
}

// Coarsest level (at most 4x4): fill holes with the mean of the known pixels.
@compute @workgroup_size(1, 1, 1)
fn diff_mean() {
    let n = p.w * p.h;
    for (var k = 0u; k < p.nl; k++) {
        var s = vec4<f32>(0.0);
        var c = 0.0;
        for (var i = 0u; i < n; i++) {
            if (U0[i] == 0u) {
                s += V0[k * n + i];
                c += 1.0;
            }
        }
        var m = vec4<f32>(0.5);
        if (c > 0.0) {
            m = s / c;
        }
        for (var i = 0u; i < n; i++) {
            if (U0[i] != 0u) {
                V0[k * n + i] = m;
            }
        }
    }
}

// Nearest upsample of the coarse image (V0, sw x sh) into the holes of the fine one (V1, U0).
@compute @workgroup_size(16, 16, 1)
fn diff_up(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.w || gid.y >= p.h) {
        return;
    }
    let i = gid.y * p.w + gid.x;
    if (U0[i] == 0u) {
        return;
    }
    let s = src_idx(gid.x / 2u, gid.y / 2u);
    let sn = p.sw * p.sh;
    let dn = p.w * p.h;
    for (var k = 0u; k < p.nl; k++) {
        V1[k * dn + i] = V0[k * sn + s];
    }
}

// One Jacobi step: hole pixels become the edge-clamped 4-neighbour average (V0 -> V1).
@compute @workgroup_size(16, 16, 1)
fn diff_jacobi(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.w || gid.y >= p.h) {
        return;
    }
    let i = gid.y * p.w + gid.x;
    let n = p.w * p.h;
    if (U0[i] == 0u) {
        for (var k = 0u; k < p.nl; k++) {
            V1[k * n + i] = V0[k * n + i];
        }
        return;
    }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let xm = u32(max(x - 1, 0));
    let xp = u32(min(x + 1, i32(p.w) - 1));
    let ym = u32(max(y - 1, 0));
    let yp = u32(min(y + 1, i32(p.h) - 1));
    for (var k = 0u; k < p.nl; k++) {
        let b = k * n;
        V1[b + i] = 0.25 * (V0[b + ym * p.w + gid.x] + V0[b + yp * p.w + gid.x] + V0[b + gid.y * p.w + xm] + V0[b + gid.y * p.w + xp]);
    }
}

// ---------------------------------------------------------------------------
// PatchMatch (U0 = hole, U1 = src ok, U2 = targets, U3 = valid sources,
// F0 = distance inside hole, F1/F2 = patch costs, I0/I1 = NNF, V0/V1 = image)
// ---------------------------------------------------------------------------

@compute @workgroup_size(16, 16, 1)
fn pm_prepare(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.w || gid.y >= p.h) {
        return;
    }
    let i = gid.y * p.w + gid.x;
    let r = i32(p.r);
    var any_hole = false;
    var all_ok = true;
    for (var dy = -r; dy <= r; dy++) {
        for (var dx = -r; dx <= r; dx++) {
            let x = i32(gid.x) + dx;
            let y = i32(gid.y) + dy;
            if (inside(x, y)) {
                let j = u32(y) * p.w + u32(x);
                any_hole = any_hole || (U0[j] != 0u);
                all_ok = all_ok && (U1[j] != 0u) && (U0[j] == 0u);
            } else {
                all_ok = false;
            }
        }
    }
    U2[i] = select(0u, 1u, any_hole);
    U3[i] = select(0u, 1u, all_ok);
    F0[i] = select(0.0, BIG, U0[i] != 0u);
}

// Chessboard distance propagation (F0 -> F1).
@compute @workgroup_size(16, 16, 1)
fn pm_dist_iter(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.w || gid.y >= p.h) {
        return;
    }
    let i = gid.y * p.w + gid.x;
    var d = F0[i];
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let x = i32(gid.x) + dx;
            let y = i32(gid.y) + dy;
            if (inside(x, y)) {
                d = min(d, F0[u32(y) * p.w + u32(x)] + 1.0);
            }
        }
    }
    F1[i] = d;
}

fn gamma_w(a: f32, b: f32) -> f32 {
    let r = f32(p.r);
    return pow(p.gamma, clamp(a - b, -r, r));
}

// Confidence-weighted patch distance between target patch (tx, ty) and source
// patch (sx, sy). The target patch is edge-clamped; sources are always inside.
fn patch_cost(tx: i32, ty: i32, sx: i32, sy: i32) -> f32 {
    let r = i32(p.r);
    let st = select(1, 2, r > 2);
    let n = p.w * p.h;
    let dc = F0[u32(ty) * p.w + u32(tx)];
    var wsum = 0.0;
    var cost = 0.0;
    for (var dy = -r; dy <= r; dy += st) {
        for (var dx = -r; dx <= r; dx += st) {
            let qx = u32(clamp(tx + dx, 0, i32(p.w) - 1));
            let qy = u32(clamp(ty + dy, 0, i32(p.h) - 1));
            let qi = qy * p.w + qx;
            let si = u32(sy + dy) * p.w + u32(sx + dx);
            let wk = gamma_w(dc, F0[qi]);
            wsum += wk;
            var e = 0.0;
            for (var k = 0u; k < p.nl; k++) {
                let diff = V0[k * n + qi] - V0[k * n + si];
                e += dot(diff, diff);
            }
            cost += e * wk;
        }
    }
    return cost / max(wsum, 1e-8);
}

fn random_source(i: u32, salt: u32) -> vec2<i32> {
    return VL[rnd(i, salt) % max(p.nvalid, 1u)];
}

// Initial NNF: upsampled from the coarse level (I1, sw x sh) when possible,
// otherwise a random valid source. Writes I0 and F1.
@compute @workgroup_size(16, 16, 1)
fn pm_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.w || gid.y >= p.h) {
        return;
    }
    let i = gid.y * p.w + gid.x;
    if (U2[i] == 0u) {
        I0[i] = vec2<i32>(-1, -1);
        F1[i] = 0.0;
        return;
    }
    var s = random_source(i, 1u);
    if ((p.flags & FLAG_HAS_COARSE) != 0u) {
        let cx = min(gid.x / 2u, p.sw - 1u);
        let cy = min(gid.y / 2u, p.sh - 1u);
        let pn = I1[cy * p.sw + cx];
        if (pn.x >= 0) {
            let ux = 2 * pn.x + i32(gid.x % 2u);
            let uy = 2 * pn.y + i32(gid.y % 2u);
            if (inside(ux, uy) && U3[u32(uy) * p.w + u32(ux)] != 0u) {
                s = vec2<i32>(ux, uy);
            }
        }
    }
    I0[i] = s;
    F1[i] = patch_cost(i32(gid.x), i32(gid.y), s.x, s.y);
}

// Recompute the costs of the current NNF (I0) with the current image -> F1.
@compute @workgroup_size(16, 16, 1)
fn pm_cost(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.w || gid.y >= p.h) {
        return;
    }
    let i = gid.y * p.w + gid.x;
    let s = I0[i];
    if (s.x < 0) {
        F1[i] = 0.0;
        return;
    }
    F1[i] = patch_cost(i32(gid.x), i32(gid.y), s.x, s.y);
}

fn try_candidate(tx: i32, ty: i32, cand: vec2<i32>, best: ptr<function, vec2<i32>>, bestc: ptr<function, f32>) {
    if (!inside(cand.x, cand.y)) {
        return;
    }
    if (U3[u32(cand.y) * p.w + u32(cand.x)] == 0u) {
        return;
    }
    let c = patch_cost(tx, ty, cand.x, cand.y);
    if (c < *bestc) {
        *bestc = c;
        *best = cand;
    }
}

// Propagation with the given step and direction (I0/F1 -> I1/F2). The four
// directions run as separate passes so later ones see earlier improvements.
@compute @workgroup_size(16, 16, 1)
fn pm_propagate(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.w || gid.y >= p.h) {
        return;
    }
    let i = gid.y * p.w + gid.x;
    var best = I0[i];
    var bestc = F1[i];
    if (best.x < 0) {
        I1[i] = best;
        F2[i] = bestc;
        return;
    }
    let tx = i32(gid.x);
    let ty = i32(gid.y);
    let st = i32(p.step);
    let dirs = array<vec2<i32>, 4>(vec2<i32>(st, 0), vec2<i32>(-st, 0), vec2<i32>(0, st), vec2<i32>(0, -st));
    let d = dirs[p.dir & 3u];
    let nx = tx - d.x;
    let ny = ty - d.y;
    if (inside(nx, ny)) {
        let nb = I0[u32(ny) * p.w + u32(nx)];
        if (nb.x >= 0) {
            try_candidate(tx, ty, nb + d, &best, &bestc);
        }
    }
    I1[i] = best;
    F2[i] = bestc;
}

// Random search around the (progressively improving) current match plus one
// global random source (I0/F1 -> I1/F2).
@compute @workgroup_size(16, 16, 1)
fn pm_random(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.w || gid.y >= p.h) {
        return;
    }
    let i = gid.y * p.w + gid.x;
    var best = I0[i];
    var bestc = F1[i];
    if (best.x < 0) {
        I1[i] = best;
        F2[i] = bestc;
        return;
    }
    let tx = i32(gid.x);
    let ty = i32(gid.y);
    var radius = i32(max(p.w, p.h));
    var salt = 100u;
    while (radius >= 1) {
        let cand = best + vec2<i32>(rnd_range(i, salt, radius), rnd_range(i, salt + 1u, radius));
        try_candidate(tx, ty, cand, &best, &bestc);
        radius = radius / 2;
        salt += 2u;
    }
    try_candidate(tx, ty, random_source(i, salt), &best, &bestc);
    I1[i] = best;
    F2[i] = bestc;
}

// Voting: every hole pixel becomes the weighted average of the source pixels
// proposed by all patches covering it (V0 -> V1).
@compute @workgroup_size(16, 16, 1)
fn pm_vote(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.w || gid.y >= p.h) {
        return;
    }
    let i = gid.y * p.w + gid.x;
    let n = p.w * p.h;
    if (U0[i] == 0u) {
        for (var k = 0u; k < p.nl; k++) {
            V1[k * n + i] = V0[k * n + i];
        }
        return;
    }
    let r = i32(p.r);
    let dp = F0[i];
    var ws = 0.0;
    var acc = array<vec4<f32>, 8>();
    for (var dy = -r; dy <= r; dy++) {
        for (var dx = -r; dx <= r; dx++) {
            let tx = i32(gid.x) - dx;
            let ty = i32(gid.y) - dy;
            if (!inside(tx, ty)) {
                continue;
            }
            let ti = u32(ty) * p.w + u32(tx);
            let s = I0[ti];
            if (s.x < 0) {
                continue;
            }
            var wt = 1.0 + 1e-6;
            if ((p.flags & FLAG_UNIFORM_WEIGHTS) == 0u) {
                wt = exp(-min(F1[ti] / p.scale, 50.0)) + 1e-6;
            }
            let wm = wt * gamma_w(dp, F0[ti]);
            let si = u32(s.y + dy) * p.w + u32(s.x + dx);
            for (var k = 0u; k < p.nl; k++) {
                acc[k] += V0[k * n + si] * wm;
            }
            ws += wm;
        }
    }
    for (var k = 0u; k < p.nl; k++) {
        if (ws > 0.0) {
            V1[k * n + i] = acc[k] / ws;
        } else {
            V1[k * n + i] = V0[k * n + i];
        }
    }
}

// Final pass: hole pixels copy their own best match (keeps fine grain) (V0 -> V1).
@compute @workgroup_size(16, 16, 1)
fn pm_sharpen(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.w || gid.y >= p.h) {
        return;
    }
    let i = gid.y * p.w + gid.x;
    let n = p.w * p.h;
    let s = I0[i];
    var src = i;
    if (U0[i] != 0u && s.x >= 0) {
        src = u32(s.y) * p.w + u32(s.x);
    }
    for (var k = 0u; k < p.nl; k++) {
        V1[k * n + i] = V0[k * n + src];
    }
}

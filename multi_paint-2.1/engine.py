# SPDX-License-Identifier: GPL-3.0-or-later
"""Core paint engine: dab footprints, blending, cloning, healing and undo.

Pure numpy, no bpy dependency. Image buffers are float32 arrays of shape
(H, W, 4) where row 0 is the bottom of the image (v = 0), like Blender.
"""

import math

import numpy as np

TILE = 64
F32 = np.float32


def srgb_to_linear(c):
    c = np.asarray(c, dtype=F32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(F32)


def falloff(dist, hardness):
    h = min(max(float(hardness), 0.0), 0.999)
    t = np.clip((dist - h) / (1.0 - h), 0.0, 1.0)
    a = 1.0 - t * t * (3.0 - 2.0 * t)
    a[dist >= 1.0] = 0.0
    return a.astype(F32)


def box_blur(a, r, axis):
    """Edge-clamped box blur of radius r along one axis."""
    if r <= 0:
        return a
    pad = [(0, 0)] * a.ndim
    pad[axis] = (r + 1, r)
    p = np.pad(a, pad, mode="edge")
    c = np.cumsum(p, axis=axis, dtype=np.float64)
    n = a.shape[axis]
    hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
    lo = np.take(c, np.arange(0, n), axis=axis)
    return ((hi - lo) / (2 * r + 1)).astype(F32)


def smooth2d(a, r, passes=2):
    for _ in range(passes):
        a = box_blur(box_blur(a, r, 0), r, 1)
    return a


def bilinear(buf, fx, fy):
    """Sample buf at fractional pixel coordinates (pixel centers at integers), wrapping."""
    H, W = buf.shape[:2]
    x0f = np.floor(fx)
    y0f = np.floor(fy)
    tx = (fx - x0f).astype(F32)[..., None]
    ty = (fy - y0f).astype(F32)[..., None]
    x0 = x0f.astype(np.int64)
    y0 = y0f.astype(np.int64)
    x0w = x0 % W
    x1w = (x0 + 1) % W
    y0w = y0 % H
    y1w = (y0 + 1) % H
    c00 = buf[y0w, x0w]
    c10 = buf[y0w, x1w]
    c01 = buf[y1w, x0w]
    c11 = buf[y1w, x1w]
    top = c00 + (c10 - c00) * tx
    bot = c01 + (c11 - c01) * tx
    return top + (bot - top) * ty


def sample_uv(buf, u, v):
    H, W = buf.shape[:2]
    return bilinear(buf, u * W - 0.5, v * H - 0.5)


class Footprint:
    """Texels affected by one dab on one layer.

    `ix` indexes the layer buffer: plain slices (fast views) when the dab does
    not wrap around the image border, otherwise an open mesh of indices.
    """

    __slots__ = ("xs", "ys", "ux", "uy", "alpha", "dist", "ext", "x0", "y0", "ix", "contig")


def _half(a):
    h, w = a.shape
    a = a[:h - h % 2 or h, :w - w % 2 or w]
    return 0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2])


class BrushTip:
    """Brush alpha texture (mip-mapped 2D array, row 0 = bottom).

    Sampled in brush space: (-1, -1) .. (1, 1) covers the whole image.
    """

    def __init__(self, alpha):
        a = np.clip(np.asarray(alpha, dtype=F32), 0.0, 1.0)
        self.levels = [a]
        while min(a.shape) >= 4:
            a = _half(a).astype(F32)
            self.levels.append(a)

    def sample(self, bx, by, texels_across):
        h0, w0 = self.levels[0].shape
        ratio = max(w0, h0) / max(float(texels_across), 1.0)
        lvl = int(min(max(math.floor(math.log2(ratio)) if ratio > 1 else 0, 0), len(self.levels) - 1))
        a = self.levels[lvl]
        h, w = a.shape
        fx = np.clip((bx + 1.0) * 0.5 * w - 0.5, 0.0, w - 1.0)
        fy = np.clip((by + 1.0) * 0.5 * h - 0.5, 0.0, h - 1.0)
        x0 = np.floor(fx).astype(np.int64)
        y0 = np.floor(fy).astype(np.int64)
        x1 = np.minimum(x0 + 1, w - 1)
        y1 = np.minimum(y0 + 1, h - 1)
        tx = (fx - x0).astype(F32)
        ty = (fy - y0).astype(F32)
        top = a[y0, x0] + (a[y0, x1] - a[y0, x0]) * tx
        bot = a[y1, x0] + (a[y1, x1] - a[y1, x0]) * tx
        out = top + (bot - top) * ty
        out[(np.abs(bx) > 1.0) | (np.abs(by) > 1.0)] = 0.0
        return out.astype(F32)


def compute_footprint(W, H, uv0, jpx, radius, hardness, pad=0.0,
                      angle=0.0, roundness=1.0, tip=None, tip_falloff=True):
    """Build the dab footprint in texture space.

    jpx: 2x2 matrix mapping a screen-pixel offset to a texture-pixel offset at
    the dab center (local affine approximation of the projection).
    angle: brush rotation in screen space (radians, counter-clockwise).
    roundness: brush height / width (1 = round).
    tip: optional BrushTip alpha texture; without falloff the tip is a square
    covering the whole texture.
    """
    jpx = np.asarray(jpx, dtype=np.float64)
    det = jpx[0, 0] * jpx[1, 1] - jpx[0, 1] * jpx[1, 0]
    if not np.isfinite(det) or abs(det) < 1e-12 or radius <= 0:
        return None
    square = tip is not None and not tip_falloff
    roundness = min(max(float(roundness), 0.01), 1.0)
    inv = np.linalg.inv(jpx)
    reach = radius * (math.sqrt(2.0) if square else 1.0)
    ex = reach * math.hypot(jpx[0, 0], jpx[0, 1])
    ey = reach * math.hypot(jpx[1, 0], jpx[1, 1])
    ext = max(ex, ey)
    ex = min(ex + pad, (W - 1) * 0.5)
    ey = min(ey + pad, (H - 1) * 0.5)
    cx = float(uv0[0]) * W
    cy = float(uv0[1]) * H
    if not (math.isfinite(cx) and math.isfinite(cy)):
        return None
    x0 = math.floor(cx - ex)
    x1 = math.ceil(cx + ex) + 1
    y0 = math.floor(cy - ey)
    y1 = math.ceil(cy + ey) + 1
    x1 = min(x1, x0 + W)
    y1 = min(y1, y0 + H)
    xs_u = np.arange(x0, x1)
    ys_u = np.arange(y0, y1)
    X = (np.arange(x0, x1, dtype=F32) + F32(0.5 - cx))[None, :]
    Y = (np.arange(y0, y1, dtype=F32) + F32(0.5 - cy))[:, None]
    i00, i01, i10, i11 = (F32(v) for v in inv.ravel())
    sx = i00 * X + i01 * Y
    sy = i10 * X + i11 * Y
    if angle:
        c, s = F32(math.cos(angle)), F32(math.sin(angle))
        sx, sy = c * sx + s * sy, c * sy - s * sx
    bx = sx * F32(1.0 / radius)
    by = sy * F32(1.0 / (radius * roundness))
    if square:
        dist = np.maximum(np.abs(bx), np.abs(by))
        alpha = tip.sample(bx, by, 2.0 * ext)
    else:
        dist = np.sqrt(bx * bx + by * by)
        alpha = falloff(dist, hardness)
        if tip is not None:
            alpha = alpha * tip.sample(bx, by, 2.0 * ext)
    fp = Footprint()
    fp.x0 = x0
    fp.y0 = y0
    fp.xs = xs_u % W
    fp.ys = ys_u % H
    fp.ux = (xs_u + 0.5).astype(np.float64)
    fp.uy = (ys_u + 0.5).astype(np.float64)
    fp.contig = 0 <= x0 and x1 <= W and 0 <= y0 and y1 <= H
    if fp.contig:
        fp.ix = (slice(y0, y1), slice(x0, x1))
    else:
        fp.ix = np.ix_(fp.ys, fp.xs)
    fp.dist = dist.astype(F32, copy=False)
    fp.alpha = alpha.astype(F32, copy=False)
    fp.ext = ext
    return fp


def union_footprint(W, H, fps, amounts):
    """Merge several dab footprints into one (alpha = max of alpha * amount).

    With the per-stroke coverage cap, applying the merged footprint once gives
    the same result as applying the dabs one by one. Returns None when the
    dabs wrap around the image border in different ways.
    """
    x0 = min(fp.x0 for fp in fps)
    y0 = min(fp.y0 for fp in fps)
    x1 = max(fp.x0 + len(fp.xs) for fp in fps)
    y1 = max(fp.y0 + len(fp.ys) for fp in fps)
    if x1 - x0 > W or y1 - y0 > H:
        return None
    alpha = np.zeros((y1 - y0, x1 - x0), dtype=F32)
    for fp, amt in zip(fps, amounts):
        ny, nx = fp.alpha.shape
        sub = alpha[fp.y0 - y0:fp.y0 - y0 + ny, fp.x0 - x0:fp.x0 - x0 + nx]
        np.maximum(sub, fp.alpha * F32(amt), out=sub)
    u = Footprint()
    xs_u = np.arange(x0, x1)
    ys_u = np.arange(y0, y1)
    u.x0, u.y0 = x0, y0
    u.xs = xs_u % W
    u.ys = ys_u % H
    u.ux = (xs_u + 0.5).astype(np.float64)
    u.uy = (ys_u + 0.5).astype(np.float64)
    u.contig = 0 <= x0 and x1 <= W and 0 <= y0 and y1 <= H
    u.ix = (slice(y0, y1), slice(x0, x1)) if u.contig else np.ix_(u.ys, u.xs)
    u.alpha = alpha
    u.dist = None
    u.ext = max(fp.ext for fp in fps)
    return u


class Layer:
    """One texture being painted (a numpy copy of a Blender image)."""

    def __init__(self, key, buf, color_mode="RAW", uv_name=None, channels=4):
        self.key = key
        self.buf = buf
        self.H, self.W = buf.shape[:2]
        self.color_mode = color_mode
        self.uv_name = uv_name
        self.channels = channels
        self.undo_tiles = None
        self.mask = None
        self.orig = None
        self.bbox = None
        self.dirty = False

    def begin_stroke(self, keep_orig=False):
        self.undo_tiles = {}
        self.mask = np.zeros((self.H, self.W), dtype=F32)
        self.orig = self.buf.copy() if keep_orig else None
        self.bbox = None

    def end_stroke(self):
        tiles = self.undo_tiles or {}
        self.undo_tiles = None
        self.mask = None
        self.orig = None
        self.bbox = None
        return tiles

    def backup(self, fp):
        """Copy-on-write the tiles touched by the footprint (for undo)."""
        if self.undo_tiles is None:
            self.undo_tiles = {}
        T = TILE
        tiles = self.undo_tiles
        for ty in np.unique(fp.ys // T):
            for tx in np.unique(fp.xs // T):
                key = (int(ty), int(tx))
                if key not in tiles:
                    tiles[key] = self.buf[ty * T:(ty + 1) * T, tx * T:(tx + 1) * T].copy()
        bx0, bx1 = int(fp.xs.min()), int(fp.xs.max()) + 1
        by0, by1 = int(fp.ys.min()), int(fp.ys.max()) + 1
        if self.bbox is None:
            self.bbox = [bx0, bx1, by0, by1]
        else:
            b = self.bbox
            b[0] = min(b[0], bx0)
            b[1] = max(b[1], bx1)
            b[2] = min(b[2], by0)
            b[3] = max(b[3], by1)

    def color(self, rgb):
        if self.color_mode == "LINEAR":
            return srgb_to_linear(rgb)
        return np.asarray(rgb, dtype=F32)

    def coverage_weight(self, fp, amount):
        """Per-stroke coverage cap: overlapping dabs never exceed `amount`.

        Returns the lerp weight that raises the accumulated coverage from
        its previous value to max(previous, amount).
        """
        ix = fp.ix
        old = self.mask[ix]
        new = np.maximum(old, amount)
        w = np.clip((new - old) / np.maximum(1.0 - old, F32(1e-6)), 0.0, 1.0)
        self.mask[ix] = new  # `old` may be a view: compute w first
        return w


# ---------------------------------------------------------------------------
# Dab operations
# ---------------------------------------------------------------------------

def _write_back(layer, fp, region, m, out):
    """Store `out` (values for region[m]) back into the layer buffer."""
    region[m] = out
    if not fp.contig:  # region was a gathered copy
        layer.buf[fp.ix] = region
    layer.dirty = True


def _changed(layer, fp, strength):
    """Backup + coverage; returns (region, mask of changing texels, weights) or None.

    With the per-stroke coverage cap, a new dab usually only raises the
    coverage of a thin crescent of texels, so all further work is limited
    to those texels.
    """
    layer.backup(fp)
    w = layer.coverage_weight(fp, fp.alpha * strength)
    m = w > 0.0
    if not m.any():
        return None
    return layer.buf[fp.ix], m, w[m][:, None]


def dab_paint(layer, fp, rgb, strength, blend="MIX"):
    r = _changed(layer, fp, strength)
    if r is None:
        return
    region, m, wv = r
    cur = region[m]
    c = layer.color(rgb)
    if blend == "MIX":
        _write_back(layer, fp, region, m, cur + (np.append(c, F32(1.0)) - cur) * wv)
        return
    tgt = cur.copy()
    if blend == "ADD":
        tgt[:, :3] = cur[:, :3] + c
    elif blend == "SUBTRACT":
        tgt[:, :3] = np.maximum(cur[:, :3] - c, 0.0)
    elif blend == "MULTIPLY":
        tgt[:, :3] = cur[:, :3] * c
    elif blend == "LIGHTEN":
        tgt[:, :3] = np.maximum(cur[:, :3], c)
    elif blend == "DARKEN":
        tgt[:, :3] = np.minimum(cur[:, :3], c)
    elif blend == "ERASE_ALPHA":
        tgt[:, 3] = 0.0
    elif blend == "ADD_ALPHA":
        tgt[:, 3] = 1.0
    out = cur + (tgt - cur) * wv
    out[:, 3] = np.clip(out[:, 3], 0.0, 1.0)
    _write_back(layer, fp, region, m, out)


def _region(buf, y0, y1, x0, x1):
    """buf[y0:y1, x0:x1] with wrap-around outside the image."""
    H, W = buf.shape[:2]
    if 0 <= y0 and y1 <= H and 0 <= x0 and x1 <= W:
        return buf[y0:y1, x0:x1]
    return buf[np.ix_(np.arange(y0, y1) % H, np.arange(x0, x1) % W)]


class CloneSource:
    """Samples clone source pixels for footprint-local texel indices."""

    def __init__(self, layer, fp, src_buf, src_center_uv, dab_uv, angle=0.0):
        W, H = layer.W, layer.H
        self.fast = not angle and src_buf.shape == layer.buf.shape
        if self.fast:
            # Pure translation: constant bilinear weights over a shifted region.
            ox = (src_center_uv[0] - dab_uv[0]) * W
            oy = (src_center_uv[1] - dab_uv[1]) * H
            ix0, iy0 = math.floor(ox), math.floor(oy)
            self.fx, self.fy = F32(ox - ix0), F32(oy - iy0)
            ny, nx = len(fp.ys), len(fp.xs)
            self.R = _region(src_buf, fp.y0 + iy0, fp.y0 + iy0 + ny + 1, fp.x0 + ix0, fp.x0 + ix0 + nx + 1)
        else:
            self.args = (fp, src_buf, src_center_uv, dab_uv, angle, W, H)

    def at(self, rows, cols):
        if self.fast:
            R, fx, fy = self.R, self.fx, self.fy
            top = R[rows, cols] * (1 - fx) + R[rows, cols + 1] * fx
            bot = R[rows + 1, cols] * (1 - fx) + R[rows + 1, cols + 1] * fx
            return top * (1 - fy) + bot * fy
        fp, src_buf, scu, duv, angle, W, H = self.args
        dx = fp.ux[cols] - duv[0] * W
        dy = fp.uy[rows] - duv[1] * H
        if angle:
            c, s = math.cos(angle), math.sin(angle)
            dx, dy = c * dx - s * dy, s * dx + c * dy
        return sample_uv(src_buf, scu[0] + dx / W, scu[1] + dy / H).astype(F32, copy=False)


HEAL_GRID = 48


def heal_offset(region, fp, src, rows, cols):
    """Membrane-style color matching for the texels (rows, cols).

    The low-frequency difference between destination and source is measured
    only where the brush does not paint (alpha == 0, i.e. the ring around the
    brush) and smoothly interpolated inwards, so the defect under the brush
    does not leak in. The correction is smooth, so it is computed on a coarse
    grid (at most HEAL_GRID cells across) - this keeps large brushes real-time.
    """
    ny, nx = fp.alpha.shape
    f = max(1, int(math.ceil(max(ny, nx) / HEAL_GRID)))
    gr = np.arange(f // 2, ny, f)
    gc = np.arange(f // 2, nx, f)
    GR, GC = np.meshgrid(gr, gc, indexing="ij")
    ring = (fp.alpha[GR, GC] <= 1e-3).astype(F32)
    if not ring.any():
        return 0.0
    diff = (region[GR, GC] - src.at(GR.ravel(), GC.ravel()).reshape(GR.shape + (4,))) * ring[..., None]
    r = max(1, int(math.ceil(fp.ext * 0.5 / f)) + 1)
    num = smooth2d(diff, r)
    den = smooth2d(ring, r)
    low = num / np.maximum(den, F32(1e-4))[..., None]
    low[den < 1e-4] = 0.0
    gh, gw = den.shape

    def axis(idx, n):
        c = np.clip((idx - f // 2) / f, 0.0, n - 1.0).astype(F32)
        i0 = np.floor(c).astype(np.int64)
        return i0, np.minimum(i0 + 1, n - 1), (c - i0)[:, None]

    y0, y1, ty = axis(rows, gh)
    x0, x1, tx = axis(cols, gw)
    top = low[y0, x0] * (1 - tx) + low[y0, x1] * tx
    bot = low[y1, x0] * (1 - tx) + low[y1, x1] * tx
    return top * (1 - ty) + bot * ty


def dab_clone(layer, fp, src_buf, src_center_uv, dab_uv, strength,
              angle=0.0, heal=False, heal_border=4):
    """Clone from src_buf. The texel at offset d (texture px) from the dab
    center receives the source texel at src_center + R(angle) * d."""
    r = _changed(layer, fp, strength)
    if r is None:
        return
    region, m, wv = r
    rows, cols = np.nonzero(m)
    src = CloneSource(layer, fp, src_buf, src_center_uv, dab_uv, angle)
    val = src.at(rows, cols)
    if heal:
        val = val + heal_offset(region, fp, src, rows, cols)
    cur = region[m]
    out = cur + (val - cur) * wv
    out[:, 3] = np.clip(out[:, 3], 0.0, 1.0)
    _write_back(layer, fp, region, m, out)


INPAINT_TINT = np.array([1.0, 0.0, 0.6, 1.0], dtype=F32)


def dab_mask(layer, fp, tint=INPAINT_TINT):
    """Inpaint brush: accumulate the hole mask and show a tinted preview."""
    layer.backup(fp)
    ix = fp.ix
    m = np.maximum(layer.mask[ix], fp.alpha)
    layer.mask[ix] = m
    k = (m * 0.6)[..., None]
    layer.buf[ix] = layer.orig[ix] * (1.0 - k) + tint * k
    layer.dirty = True


# ---------------------------------------------------------------------------
# Path cloning
# ---------------------------------------------------------------------------

class PathEval:
    """Arc-length parametrisation of a source path polyline.

    `pts` are reference-UV points (n, 2). Evaluation returns a segment index,
    a segment fraction and the travel tangent, so the same location can be
    reconstructed on any layer's own UV polyline.
    """

    def __init__(self, pts, closed=False, mode="LOOP"):
        pts = np.asarray(pts, dtype=np.float64)
        if closed and len(pts) > 2:
            pts = np.vstack([pts, pts[:1]])
        self.pts = pts
        self.closed = closed
        self.mode = mode
        seg = np.diff(pts, axis=0)
        self.seglen = np.hypot(seg[:, 0], seg[:, 1])
        self.cum = np.concatenate([[0.0], np.cumsum(self.seglen)])
        self.length = float(self.cum[-1])

    @property
    def nseg(self):
        return len(self.seglen)

    def wrap(self, s):
        L = self.length
        if L <= 0.0:
            return 0.0, 1.0
        if self.closed or self.mode == "LOOP":
            return s % L, 1.0
        m = s % (2.0 * L)
        if m > L:
            return 2.0 * L - m, -1.0
        return m, 1.0

    def eval(self, s):
        m, sign = self.wrap(s)
        i = int(np.searchsorted(self.cum, m, side="right")) - 1
        i = min(max(i, 0), self.nseg - 1)
        sl = self.seglen[i]
        t = (m - self.cum[i]) / sl if sl > 0 else 0.0
        t = min(max(t, 0.0), 1.0)
        tangent = (self.pts[i + 1] - self.pts[i]) * sign
        return i, t, tangent

    @staticmethod
    def point_on(poly, i, t):
        return poly[i] + (poly[i + 1] - poly[i]) * t


def close_poly(poly, closed):
    poly = np.asarray(poly, dtype=np.float64)
    if closed and len(poly) > 2:
        return np.vstack([poly, poly[:1]])
    return poly


# ---------------------------------------------------------------------------
# Undo
# ---------------------------------------------------------------------------

def swap_tiles(buf, tiles):
    """Swap stored tiles with the buffer contents (undo <-> redo symmetric)."""
    T = TILE
    for (ty, tx), tile in tiles.items():
        region = buf[ty * T:ty * T + tile.shape[0], tx * T:tx * T + tile.shape[1]]
        cur = region.copy()
        region[...] = tile
        tiles[(ty, tx)] = cur


class UndoStack:
    def __init__(self, max_steps=64, max_bytes=2 * 1024 ** 3):
        self.undo = []
        self.redo = []
        self.max_steps = max_steps
        self.max_bytes = max_bytes

    @staticmethod
    def _size(step):
        return sum(t.nbytes for tiles in step.values() for t in tiles.values())

    def push(self, step):
        step = {k: v for k, v in step.items() if v}
        if not step:
            return
        self.undo.append(step)
        self.redo.clear()
        total = sum(self._size(s) for s in self.undo)
        while self.undo and (len(self.undo) > self.max_steps or total > self.max_bytes):
            total -= self._size(self.undo.pop(0))

    def clear(self):
        self.undo.clear()
        self.redo.clear()

    def step_back(self):
        if not self.undo:
            return None
        step = self.undo.pop()
        self.redo.append(step)
        return step

    def step_forward(self):
        if not self.redo:
            return None
        step = self.redo.pop()
        self.undo.append(step)
        return step


UNDO = UndoStack()


# ---------------------------------------------------------------------------
# Inpainting (finishing an inpaint stroke)
# ---------------------------------------------------------------------------

def finish_inpaint(layers, method="PATCH", correspondence="INDEPENDENT",
                   patch_size=7, margin=0, quality=3, ignore_transparent=True,
                   seed=0):
    """Replace the masked area of every layer.

    INDEPENDENT: each layer is filled using only its own pixels as source.
    SHARED: all layers are matched jointly (stacked channels) so the same
    source patches are used everywhere, keeping the maps aligned.
    """
    from . import inpaint as ip

    if correspondence == "SHARED" and len({(l.W, l.H) for l in layers}) == 1:
        groups = [list(layers)]
    else:
        groups = [[l] for l in layers]

    for group in groups:
        for l in group:
            if l.bbox is not None:
                x0, x1, y0, y1 = l.bbox
                l.buf[y0:y1, x0:x1] = l.orig[y0:y1, x0:x1]
        hole_full = np.zeros((group[0].H, group[0].W), dtype=bool)
        for l in group:
            hole_full |= l.mask > 0.02
        if not hole_full.any():
            continue
        ys, xs = np.nonzero(hole_full)
        hy0, hy1, hx0, hx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        H, W = hole_full.shape
        m = int(margin) if margin > 0 else max(24, int(0.75 * max(hy1 - hy0, hx1 - hx0)) + 2 * patch_size)
        y0, y1 = max(0, hy0 - m), min(H, hy1 + m)
        x0, x1 = max(0, hx0 - m), min(W, hx1 + m)
        crop = (slice(y0, y1), slice(x0, x1))
        img = np.concatenate([l.orig[crop] for l in group], axis=-1)
        hole = hole_full[crop]
        src_ok = ~hole
        if ignore_transparent:
            for l in group:
                src_ok &= l.orig[crop][..., 3] > 1e-3
        if method == "DIFFUSION":
            res = ip.diffusion_fill(img, hole)
        else:
            res = ip.patch_inpaint(img, hole, src_ok, patch_size=patch_size,
                                   em_iters=quality, seed=seed)
        for k, l in enumerate(group):
            o = l.orig[crop]
            r = res[..., 4 * k:4 * k + 4]
            blend = np.clip(l.mask[crop] * 2.0, 0.0, 1.0)[..., None]
            blend[~hole] = 0.0
            l.buf[crop] = o + (r - o) * blend
    for l in layers:
        l.dirty = True

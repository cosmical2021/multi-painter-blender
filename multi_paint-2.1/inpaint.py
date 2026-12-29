# SPDX-License-Identifier: GPL-3.0-or-later
"""Content-aware fill (inpainting) in pure numpy.

* diffusion_fill: fast multi-scale smooth fill.
* patch_inpaint: multi-scale PatchMatch + expectation-maximisation voting
  (Wexler-style image completion). Channel-agnostic, so several layers can be
  stacked along the channel axis to share one patch correspondence.
"""

import numpy as np

F32 = np.float32


def _pad_even(a):
    h, w = a.shape[:2]
    if h % 2:
        a = np.concatenate([a, a[-1:]], axis=0)
    if w % 2:
        a = np.concatenate([a, a[:, -1:]], axis=1)
    return a


def _sum2(a):
    a = _pad_even(a)
    return a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]


def downsample(img):
    return (_sum2(img) * 0.25).astype(F32)


def down_any(m):
    m = _pad_even(m)
    return m[0::2, 0::2] | m[1::2, 0::2] | m[0::2, 1::2] | m[1::2, 1::2]


def down_all(m):
    m = _pad_even(m)
    return m[0::2, 0::2] & m[1::2, 0::2] & m[0::2, 1::2] & m[1::2, 1::2]


def _neighbor_avg(a):
    p = np.pad(a, ((1, 1), (1, 1), (0, 0)), mode="edge")
    return 0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])


def diffusion_fill(img, hole, iters=40):
    img = np.array(img, dtype=F32, copy=True)
    if not hole.any():
        return img
    known = ~hole
    if not known.any():
        img[:] = 0.5
        return img
    h, w = hole.shape
    if max(h, w) > 4:
        k = known.astype(F32)[..., None]
        s = _sum2(img * k)
        n = _sum2(k)
        small = s / np.maximum(n, 1e-8)
        small = diffusion_fill(small, n[..., 0] <= 0, iters)
        up = np.repeat(np.repeat(small, 2, axis=0), 2, axis=1)[:h, :w]
        img[hole] = up[hole]
    else:
        img[hole] = img[known].mean(axis=0)
    for _ in range(iters):
        avg = _neighbor_avg(img)
        img[hole] = avg[hole]
    return img


def box_sum(a, r):
    """Zero-padded (2r+1)^2 box sum."""
    p = np.pad(a.astype(np.float64), ((r + 1, r), (r + 1, r)))
    c = p.cumsum(0).cumsum(1)
    k = 2 * r + 1
    return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]


def dilate(m, r):
    return box_sum(m, r) > 0.5


def erode(m, r):
    return box_sum(m, r) > (2 * r + 1) ** 2 - 0.5


def _offsets(r, step):
    rng = list(range(-r, r + 1, step))
    if rng[-1] != r:
        rng.append(r)
    return [(dy, dx) for dy in rng for dx in rng]


def distance_inside(hole):
    """Chessboard distance of hole pixels to the nearest known pixel (0 outside)."""
    D = np.where(hole, np.inf, 0.0).astype(F32)
    if not (~hole).any():
        return np.zeros(hole.shape, dtype=F32)
    while True:
        p = np.pad(D, 1, constant_values=np.inf)
        m = np.minimum.reduce([
            p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:],
            p[1:-1, :-2], p[1:-1, 2:],
            p[2:, :-2], p[2:, 1:-1], p[2:, 2:],
        ]) + 1.0
        nd = np.minimum(D, m)
        if np.array_equal(nd, D):
            return D
        D = nd


GAMMA = 1.3


class PatchMatcher:
    def __init__(self, hole, src_ok, r, rng):
        self.h, self.w = hole.shape
        self.r = r
        self.rng = rng
        self.hole = hole
        tgt = dilate(hole, r)
        self.ty, self.tx = np.nonzero(tgt)
        self.n = len(self.ty)
        self.valid = erode(src_ok & ~hole, r)
        self.vy, self.vx = np.nonzero(self.valid)
        self.idx_map = np.full((self.h, self.w), -1, dtype=np.int64)
        self.idx_map[self.ty, self.tx] = np.arange(self.n)
        self.offs = _offsets(r, 1 if r <= 2 else 2)
        # Confidence weights: pixels nearer the known boundary are more reliable.
        self.D = distance_inside(hole)
        Dp = np.pad(self.D, r, mode="edge")
        dc = self.D[self.ty, self.tx]
        self.pix_w = np.stack(
            [GAMMA ** np.clip(dc - Dp[self.ty + dy + r, self.tx + dx + r], -r, r) for dy, dx in self.offs],
            axis=1).astype(F32)
        self.pix_w /= self.pix_w.sum(axis=1, keepdims=True)
        self.img = None
        self.pad = None

    @property
    def has_sources(self):
        return len(self.vy) > 0

    def set_image(self, img):
        r = self.r
        self.img = img
        self.pad = np.pad(img, ((r, r), (r, r), (0, 0)), mode="edge")

    def random_sources(self, count):
        k = self.rng.integers(0, len(self.vy), count)
        return self.vy[k].copy(), self.vx[k].copy()

    def dist(self, sy, sx, sel=None):
        r = self.r
        ty = self.ty if sel is None else self.ty[sel]
        tx = self.tx if sel is None else self.tx[sel]
        pw = self.pix_w if sel is None else self.pix_w[sel]
        d = np.zeros(len(ty), dtype=F32)
        for k, (dy, dx) in enumerate(self.offs):
            diff = self.pad[ty + dy + r, tx + dx + r] - self.img[sy + dy, sx + dx]
            d += np.einsum("ij,ij->i", diff, diff) * pw[:, k]
        return d

    def _improve(self, sy, sx, d, cy, cx, sel):
        ok = (cy >= 0) & (cy < self.h) & (cx >= 0) & (cx < self.w)
        ok[ok] = self.valid[cy[ok], cx[ok]]
        if not ok.any():
            return
        sel, cy, cx = sel[ok], cy[ok], cx[ok]
        nd = self.dist(cy, cx, sel)
        better = nd < d[sel]
        s = sel[better]
        sy[s] = cy[better]
        sx[s] = cx[better]
        d[s] = nd[better]

    def run(self, sy, sx, iters):
        n = self.n
        allidx = np.arange(n)
        d = self.dist(sy, sx)
        for it in range(iters):
            steps = (8, 4, 2, 1) if it == 0 else (2, 1)
            for step in steps:
                for dy, dx in ((0, step), (0, -step), (step, 0), (-step, 0)):
                    ny = self.ty - dy
                    nx = self.tx - dx
                    inb = (ny >= 0) & (ny < self.h) & (nx >= 0) & (nx < self.w)
                    nb = np.full(n, -1, dtype=np.int64)
                    nb[inb] = self.idx_map[ny[inb], nx[inb]]
                    has = nb >= 0
                    if not has.any():
                        continue
                    sel = allidx[has]
                    nbi = nb[has]
                    self._improve(sy, sx, d, sy[nbi] + dy, sx[nbi] + dx, sel)
            R = max(self.h, self.w)
            while R >= 1:
                cy = sy + self.rng.integers(-R, R + 1, n)
                cx = sx + self.rng.integers(-R, R + 1, n)
                self._improve(sy, sx, d, cy, cx, allidx)
                R //= 2
            gy, gx = self.random_sources(n)
            self._improve(sy, sx, d, gy, gx, allidx)
        return d

    def vote(self, sy, sx, d):
        r = self.r
        h, w = self.h, self.w
        img = self.img
        C = img.shape[2]
        acc = np.zeros((h, w, C), dtype=np.float64)
        ws = np.zeros((h, w), dtype=np.float64)
        # Scale from the patches centred inside the hole: border patches often
        # match perfectly (d == 0) and would otherwise make all weights vanish.
        inner = d[self.hole[self.ty, self.tx]]
        ref = float(np.percentile(inner, 75)) if inner.size else float(np.mean(d))
        scale = 2.0 * max(ref, 1e-6 * C)
        wt = np.exp(-np.minimum(d / scale, 50.0)) + 1e-6
        dc = self.D[self.ty, self.tx]
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                py = self.ty + dy
                px = self.tx + dx
                m = (py >= 0) & (py < h) & (px >= 0) & (px < w)
                m[m] = self.hole[py[m], px[m]]
                if not m.any():
                    continue
                py, px = py[m], px[m]
                # patches centred closer to the boundary than this pixel vote stronger
                wm = wt[m] * GAMMA ** np.clip(self.D[py, px] - dc[m], -r, r)
                acc[py, px] += img[sy[m] + dy, sx[m] + dx] * wm[:, None]
                ws[py, px] += wm
        out = img.copy()
        hh = self.hole & (ws > 0)
        out[hh] = (acc[hh] / ws[hh][:, None]).astype(F32)
        return out


def patch_inpaint(img, hole, src_ok=None, patch_size=7, em_iters=3, pm_iters=3, seed=0, sharpen=True,
                  nnf_upsample=True):
    img = np.asarray(img, dtype=F32)
    hole = np.asarray(hole, dtype=bool)
    if not hole.any():
        return img.copy()
    if src_ok is None:
        src_ok = np.ones(hole.shape, dtype=bool)
    patch_size = max(3, int(patch_size) | 1)
    r = patch_size // 2
    rng = np.random.default_rng(seed)

    imgs, holes, oks = [img], [hole], [np.asarray(src_ok, dtype=bool)]
    while True:
        hh = holes[-1]
        h, w = hh.shape
        ys, xs = np.nonzero(hh)
        if len(ys) == 0:
            break
        ext = max(ys.max() - ys.min(), xs.max() - xs.min()) + 1
        if min(h, w) < 4 * patch_size or ext <= 2 * patch_size:
            break
        imgs.append(downsample(imgs[-1]))
        holes.append(down_any(hh))
        oks.append(down_all(oks[-1]))

    L = len(imgs)
    cur = diffusion_fill(imgs[-1], holes[-1])
    prev = None
    for lvl in range(L - 1, -1, -1):
        known, hl, ok = imgs[lvl], holes[lvl], oks[lvl]
        h, w = hl.shape
        if lvl != L - 1:
            up = np.repeat(np.repeat(cur, 2, axis=0), 2, axis=1)[:h, :w]
            cur = known.copy()
            cur[hl] = up[hl]
        pm = PatchMatcher(hl, ok, r, rng)
        if not pm.has_sources or pm.n == 0:
            cur = diffusion_fill(known, hl)
            prev = None
            continue
        sy, sx = pm.random_sources(pm.n)
        if prev is not None:
            ppm, psy, psx = prev
            cy = np.minimum(pm.ty // 2, ppm.h - 1)
            cx = np.minimum(pm.tx // 2, ppm.w - 1)
            pidx = ppm.idx_map[cy, cx]
            has = pidx >= 0
            uy = 2 * psy[pidx[has]] + (pm.ty[has] % 2)
            ux = 2 * psx[pidx[has]] + (pm.tx[has] % 2)
            good = (uy < h) & (ux < w)
            good[good] = pm.valid[uy[good], ux[good]]
            idx = np.nonzero(has)[0][good]
            sy[idx] = uy[good]
            sx[idx] = ux[good]
            if nnf_upsample:
                # Rebuild the estimate from full-resolution source pixels via the
                # upsampled correspondence (keeps detail instead of a blurry upsample).
                pm.set_image(cur)
                cur = pm.vote(sy, sx, np.zeros(pm.n, dtype=F32))
        iters = em_iters + 2 if lvl == L - 1 else (max(1, em_iters - 1) if lvl == 0 else em_iters)
        for _ in range(iters):
            pm.set_image(cur)
            d = pm.run(sy, sx, pm_iters if lvl > 0 else max(2, pm_iters - 1))
            cur = pm.vote(sy, sx, d)
        prev = (pm, sy, sx)
    if prev is not None and sharpen and prev[0].h == hole.shape[0]:
        # Final pass: copy each hole pixel from its own best match (no averaging)
        # so fine texture grain is preserved instead of being blurred.
        pm, sy, sx = prev
        in_hole = pm.hole[pm.ty, pm.tx]
        sharp = cur.copy()
        sharp[pm.ty[in_hole], pm.tx[in_hole]] = cur[sy[in_hole], sx[in_hole]]
        cur = sharp
    out = img.copy()
    out[hole] = cur[hole]
    return out

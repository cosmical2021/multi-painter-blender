# SPDX-License-Identifier: GPL-3.0-or-later
"""Stroke logic shared by the modal operator (independent of events/regions)."""

import collections
import concurrent.futures
import math
import os
import time

import bpy
import numpy as np

from . import engine, geometry, session

PATH_KEY = "multi_paint_path"


def load_path(obj, sampler=None):
    data = obj.get(PATH_KEY) if obj is not None else None
    if data is None:
        return None
    try:
        tris = [int(t) for t in data["tri"]]
        bary = np.array(list(data["bary"]), dtype=np.float64).reshape(-1, 3)
        co = np.array(list(data["co"]), dtype=np.float64).reshape(-1, 3)
    except (KeyError, ValueError, TypeError):
        return None
    if len(tris) < 2 or len(bary) != len(tris) or len(co) != len(tris):
        return None
    if sampler is not None and not all(sampler.valid_tri(t) for t in tris):
        return None
    return tris, bary, co


def path_world(obj, co_local):
    m = np.array(obj.matrix_world, dtype=np.float64)
    return co_local @ m[:3, :3].T + m[:3, 3]


class OverlayData:
    """Things the viewport overlay draws (filled in by the painter)."""

    def __init__(self):
        self.mouse = None
        self.src_world = None
        self.path_world = []
        self.path_src_world = None
        self.drawing_path = []
        self.brush_angle = None


class Stroke:
    pass


class Painter:
    def __init__(self, context, obj, ray_fn, overlay=None, report=None):
        self.obj_name = obj.name
        self.ray = ray_fn
        self.sampler = geometry.SurfaceSampler(context.evaluated_depsgraph_get(), obj)
        self.session = session.Session()
        self.ov = overlay if overlay is not None else OverlayData()
        self.report = report or (lambda level, msg: print(f"Multi-Paint {level}: {msg}"))
        self.stroke = None
        self.path_draw = None
        self._tip_cache = {}

    def brush_tip(self, s):
        img = s.alpha_texture if s.use_alpha_texture else None
        if img is None or not session.image_usable(img):
            return None
        key = (img.name_full, tuple(img.size), s.alpha_channel, s.alpha_invert)
        tip = self._tip_cache.get(key)
        if tip is None:
            self._tip_cache.clear()
            tip = engine.BrushTip(session.tip_alpha(img, s.alpha_channel, s.alpha_invert))
            self._tip_cache[key] = tip
        return tip

    def reload_tip(self):
        self._tip_cache.clear()

    # -- helpers -------------------------------------------------------------

    def obj(self):
        return bpy.data.objects.get(self.obj_name)

    def ensure_sampler(self, context):
        obj = self.obj()
        if obj is None:
            return False
        if not self.sampler.matches(obj):
            self.sampler = geometry.SurfaceSampler(context.evaluated_depsgraph_get(), obj)
        return True

    def refresh_overlay(self, context):
        obj = self.obj()
        s = context.scene.multi_paint
        p = load_path(obj)
        self.ov.path_world = [tuple(c) for c in path_world(obj, p[2])] if p else []
        self.ov.path_src_world = None
        self.ov.src_world = None
        if (s.clone_src_valid and obj is not None and s.clone_src_object == obj.name
                and self.sampler.valid_tri(s.clone_src_tri)):
            self.ov.src_world = tuple(self.sampler.co_at(s.clone_src_tri, s.clone_src_bary))

    def hover(self, context, mx, my):
        """Show where an aligned clone would sample from at the cursor."""
        s = context.scene.multi_paint
        if (s.tool != "CLONE" or not s.clone_aligned or not s.clone_anchor_valid
                or self.ov.src_world is None or not self.sampler.valid_tri(s.clone_anchor_tri)):
            return
        r = self.sampler.ray_cast(*self.ray(mx, my))
        if r is None:
            return
        src = self.sampler.co_at(s.clone_src_tri, s.clone_src_bary)
        anchor = self.sampler.co_at(s.clone_anchor_tri, s.clone_anchor_bary)
        self.ov.path_src_world = tuple(r[1] + src - anchor)

    def undo(self, redo=False):
        step = engine.UNDO.step_forward() if redo else engine.UNDO.step_back()
        if step is None:
            self.report("INFO", "Nothing to redo" if redo else "Nothing to undo")
            return False
        self.session.apply_undo_step(step)
        return True

    # -- clone source / path ------------------------------------------------

    def set_clone_source(self, context, mx, my):
        if not self.ensure_sampler(context):
            return False
        r = self.sampler.ray_cast(*self.ray(mx, my))
        if r is None:
            return False
        tri, loc = r
        s = context.scene.multi_paint
        s.clone_src_valid = True
        s.clone_src_object = self.obj_name
        s.clone_src_tri = int(tri)
        s.clone_src_bary = tuple(self.sampler.barycentric(tri, loc))
        s.clone_anchor_valid = False
        self.ov.src_world = tuple(loc)
        self.ov.path_src_world = None
        return True

    def path_begin(self, context, mx, my):
        if not self.ensure_sampler(context):
            return
        self.path_draw = {"tri": [], "bary": [], "co": [], "last": None}
        self.ov.drawing_path = []
        self.path_add(mx, my)

    def path_add(self, mx, my):
        pd = self.path_draw
        if pd["last"] is not None and math.hypot(mx - pd["last"][0], my - pd["last"][1]) < 4.0:
            return
        r = self.sampler.ray_cast(*self.ray(mx, my))
        if r is None:
            return
        tri, loc = r
        pd["tri"].append(int(tri))
        pd["bary"].extend(self.sampler.barycentric(tri, loc).tolist())
        pd["co"].append(loc)
        pd["last"] = (mx, my)
        self.ov.drawing_path.append(tuple(loc))

    def path_end(self, context):
        pd = self.path_draw
        self.path_draw = None
        self.ov.drawing_path = []
        if pd is None or len(pd["tri"]) < 2:
            self.report("WARNING", "Path too short: Ctrl+Drag over the surface to draw a source path")
            return False
        obj = self.obj()
        inv = np.linalg.inv(np.array(obj.matrix_world, dtype=np.float64))
        co = np.array(pd["co"]) @ inv[:3, :3].T + inv[:3, 3]
        obj[PATH_KEY] = {"tri": pd["tri"], "bary": pd["bary"], "co": co.reshape(-1).tolist()}
        context.scene.multi_paint.path_position = 0.0
        self.refresh_overlay(context)
        self.report("INFO", f"Source path stored ({len(pd['tri'])} points)")
        return True

    # -- strokes ------------------------------------------------------------
    #
    # Mouse input only *queues* dabs (stroke_to). process() turns queued dabs
    # into pixels within a time budget, so the modal operator can keep the
    # viewport refreshing while painting. Queued dabs are merged into one
    # union footprint per layer (exact for paint/clone thanks to the
    # per-stroke coverage cap), and layers are processed in parallel threads.

    def stroke_begin(self, context, mx, my, pressure=1.0):
        s = context.scene.multi_paint
        if not self.ensure_sampler(context):
            return False
        obj = self.obj()
        sampler = self.sampler
        nodes, active = session.gather_target_nodes(obj, s)
        if not nodes:
            self.report("WARNING", "No target layers: select Image Texture nodes in the active material")
            return False
        layers = []
        for n in nodes:
            uvn = sampler.resolve_uv(session.node_uv_map(n))
            if uvn is not None:
                layers.append(self.session.layer_for(n.image, uvn))
        if not layers:
            return False
        if active is not None:
            act = self.session.layer_for(active.image, sampler.resolve_uv(session.node_uv_map(active)))
        else:
            act = layers[0]

        st = Stroke()
        st.tool = s.tool
        st.layers = layers
        st.active = act
        st.last = (mx, my)
        st.last_pressure = pressure
        st.carry = 0.0
        st.offsets = None
        st.tip = self.brush_tip(s)
        st.rake_dir = None
        st.pending = None
        st.queue = collections.deque()

        if st.tool == "CLONE":
            if not (s.clone_src_valid and s.clone_src_object == obj.name and sampler.valid_tri(s.clone_src_tri)):
                self.report("WARNING", "Ctrl+Click on the surface to set the clone source first")
                return False
        elif st.tool == "PATH_CLONE":
            p = load_path(obj, sampler)
            if p is None:
                self.report("WARNING", "Ctrl+Drag on the surface to draw a source path first")
                return False
            tris, bary, co = p
            closed = s.path_closed

            def poly(uv_name):
                return np.array([sampler.uv_at(uv_name, t, b) for t, b in zip(tris, bary)])

            st.path = engine.PathEval(poly(act.uv_name), closed, s.path_mode)
            if st.path.length <= 0.0:
                self.report("WARNING", "Source path has zero length")
                return False
            st.polys = {}
            for l in layers + [act]:
                if l.uv_name not in st.polys:
                    st.polys[l.uv_name] = engine.close_poly(poly(l.uv_name), closed)
            st.path_world = engine.close_poly(path_world(obj, co), closed)
            st.s = s.path_position if s.path_continue else 0.0
            st.prev_ref = None
            st.dir = None

        for l in layers:
            l.begin_stroke(keep_orig=(st.tool == "INPAINT"))
        self.stroke = st
        if s.use_rake:
            # wait for the first movement so the first dab knows the direction
            st.pending = (mx, my, pressure)
        else:
            self._enqueue(s, st, mx, my, pressure)
            self.process(context)
        return True

    def _enqueue(self, s, st, mx, my, pressure):
        angle = s.tip_angle
        if s.use_rake and st.rake_dir is not None:
            angle += math.atan2(st.rake_dir[1], st.rake_dir[0])
        st.queue.append((mx, my, pressure, angle))

    def stroke_to(self, context, mx, my, pressure=1.0):
        st = self.stroke
        s = context.scene.multi_paint
        lx, ly = st.last
        dx, dy = mx - lx, my - ly
        seg = math.hypot(dx, dy)
        if s.use_rake and seg >= 1.0:
            d = np.array([dx, dy]) / seg
            if st.rake_dir is None:
                st.rake_dir = d
            else:
                k = s.rake_smoothing
                nd = st.rake_dir * k + d * (1.0 - k)
                n = math.hypot(nd[0], nd[1])
                st.rake_dir = nd / n if n > 1e-6 else d
        if st.pending is not None:
            if st.rake_dir is None:
                return
            self._enqueue(s, st, *st.pending)
            st.pending = None
        spacing = max(1.0, s.radius * s.spacing / 100.0)
        d = spacing - st.carry
        while d <= seg:
            t = d / seg
            pr = st.last_pressure + (pressure - st.last_pressure) * t
            self._enqueue(s, st, lx + dx * t, ly + dy * t, pr)
            d += spacing
        st.carry = seg - (d - spacing)
        st.last = (mx, my)
        st.last_pressure = pressure

    @property
    def pending_dabs(self):
        return len(self.stroke.queue) if self.stroke is not None else 0

    def process(self, context, budget=None):
        """Paint queued dabs; stop after `budget` seconds (None = all)."""
        st = self.stroke
        if st is None or not st.queue:
            return 0
        s = context.scene.multi_paint
        cfg = self._config(s, st)
        t0 = time.perf_counter()
        while st.queue:
            batch = self._take_batch(st, cfg)
            specs = [sp for sp in (self._prepare(s, st, cfg, item) for item in batch) if sp is not None]
            if specs:
                self._apply(st, cfg, specs)
            if budget is not None and time.perf_counter() - t0 >= budget:
                break
        return len(st.queue)

    @staticmethod
    def _config(s, st):
        c = Stroke()
        c.tool = st.tool
        c.radius = s.radius
        c.strength = s.strength
        c.use_pressure_radius = s.use_pressure_radius
        c.use_pressure_strength = s.use_pressure_strength
        c.hardness = s.hardness
        c.roundness = s.roundness
        c.tip = st.tip
        c.tip_falloff = s.alpha_use_falloff
        c.color = tuple(s.color)
        c.blend = s.blend
        c.shared_source = s.clone_source == "ACTIVE" and st.tool in {"CLONE", "PATH_CLONE"}
        c.heal = s.use_heal and st.tool in {"CLONE", "PATH_CLONE"}
        c.pad = float(s.heal_border) if c.heal else 0.0
        c.path_speed = s.path_speed
        c.path_follow = s.path_follow
        return c

    @staticmethod
    def _take_batch(st, cfg):
        """Pop queued dabs that are close enough to merge into one footprint."""
        q = st.queue
        if cfg.tool == "PATH_CLONE":
            return [q.popleft()]  # the source moves with every dab
        d = 2.0 * cfg.radius
        limit = BATCH_AREA * d * d
        batch = [q.popleft()]
        x0 = x1 = batch[0][0]
        y0 = y1 = batch[0][1]
        while q and len(batch) < BATCH_MAX:
            mx, my = q[0][0], q[0][1]
            nx0, nx1, ny0, ny1 = min(x0, mx), max(x1, mx), min(y0, my), max(y1, my)
            if (nx1 - nx0 + d) * (ny1 - ny0 + d) > limit:
                break
            batch.append(q.popleft())
            x0, x1, y0, y1 = nx0, nx1, ny0, ny1
        return batch

    def _clone_offsets(self, s, st, hit):
        sampler = self.sampler
        if s.clone_aligned and s.clone_anchor_valid and sampler.valid_tri(s.clone_anchor_tri):
            a_tri, a_bary = s.clone_anchor_tri, np.array(s.clone_anchor_bary)
        else:
            a_tri, a_bary = hit.tri, hit.bary
            if s.clone_aligned:
                s.clone_anchor_valid = True
                s.clone_anchor_tri = int(a_tri)
                s.clone_anchor_bary = tuple(a_bary)
        src_tri, src_bary = s.clone_src_tri, np.array(s.clone_src_bary)
        st.offsets = {}
        for l in st.layers:
            st.offsets[l.key] = (sampler.uv_at(l.uv_name, src_tri, src_bary)
                                 - sampler.uv_at(l.uv_name, a_tri, a_bary))
        st.anchor_world = sampler.co_at(a_tri, a_bary)
        st.src_world = sampler.co_at(src_tri, src_bary)

    def _prepare(self, s, st, cfg, item):
        """Main-thread part of a dab: ray cast, clone/path state, overlay."""
        mx, my, pressure, angle = item
        sampler = self.sampler
        p = pressure if pressure > 0.0 else 1.0
        sp = Stroke()
        sp.radius = max(0.5, cfg.radius * (p if cfg.use_pressure_radius else 1.0))
        sp.strength = cfg.strength * (p if cfg.use_pressure_strength else 1.0)
        sp.angle = angle
        sp.src_angle = 0.0
        sp.hit = sampler.hit(self.ray, mx, my, max(1.0, sp.radius * 0.5))
        if sp.hit is None:
            return None
        self.ov.brush_angle = angle
        if cfg.tool == "CLONE":
            if st.offsets is None:
                self._clone_offsets(s, st, sp.hit)
            self.ov.path_src_world = tuple(st.src_world + (sp.hit.co - st.anchor_world))
        elif cfg.tool == "PATH_CLONE":
            uv_ref = sampler.uv_at(st.active.uv_name, sp.hit.tri, sp.hit.bary)
            if st.prev_ref is not None:
                delta = uv_ref - st.prev_ref
                dl = math.hypot(delta[0], delta[1])
                if 0.0 < dl < 0.25:  # ignore jumps across UV seams
                    st.s += dl * cfg.path_speed
                    st.dir = delta if st.dir is None else st.dir * 0.7 + delta * 0.3
            st.prev_ref = uv_ref
            sp.seg, sp.t, tangent = st.path.eval(st.s)
            if cfg.path_follow and st.dir is not None and (tangent[0] or tangent[1]):
                W, H = st.active.W, st.active.H
                sp.src_angle = (math.atan2(tangent[1] * H, tangent[0] * W)
                                - math.atan2(st.dir[1] * H, st.dir[0] * W))
            self.ov.path_src_world = tuple(engine.PathEval.point_on(st.path_world, sp.seg, sp.t))
        return sp

    def _apply(self, st, cfg, specs):
        sampler = self.sampler

        def dab_layer(l, fp, sp, uv0, strength):
            if cfg.tool == "PAINT":
                engine.dab_paint(l, fp, cfg.color, strength, cfg.blend)
            elif cfg.tool == "INPAINT":
                engine.dab_mask(l, fp)
            else:
                src = st.active if cfg.shared_source else l
                if cfg.tool == "CLONE":
                    center = uv0 + st.offsets[l.key]
                else:
                    center = engine.PathEval.point_on(st.polys[l.uv_name], sp.seg, sp.t)
                engine.dab_clone(l, fp, src.buf, center, uv0, strength, sp.src_angle, cfg.heal)

        def work(l):
            items = []
            for sp in specs:
                uv0, jpx = sampler.tex_jacobian(l.uv_name, sp.hit, l.W, l.H)
                fp = engine.compute_footprint(l.W, l.H, uv0, jpx, sp.radius, cfg.hardness, cfg.pad,
                                              sp.angle, cfg.roundness, cfg.tip, cfg.tip_falloff)
                if fp is not None:
                    items.append((fp, sp, uv0))
            if not items:
                return
            if len(items) > 1:
                amounts = [1.0 if cfg.tool == "INPAINT" else sp.strength for _fp, sp, _uv in items]
                u = engine.union_footprint(l.W, l.H, [it[0] for it in items], amounts)
                if u is not None:
                    dab_layer(l, u, items[0][1], items[0][2], 1.0)
                    return
            for fp, sp, uv0 in items:
                dab_layer(l, fp, sp, uv0, sp.strength)

        layers = st.layers
        last = []
        if cfg.shared_source and st.active in layers:
            # everyone reads the active layer: paint it after the others
            layers = [l for l in layers if l is not st.active]
            last = [st.active]
        run_parallel(work, layers)
        run_parallel(work, last)

    def stroke_end(self, context):
        st = self.stroke
        if st is None:
            return
        s = context.scene.multi_paint
        try:
            if st.pending is not None:
                self._enqueue(s, st, *st.pending)  # a click without movement
                st.pending = None
            self.process(context)
        finally:
            self.stroke = None
        try:
            if st.tool == "INPAINT":
                t0 = time.perf_counter()
                engine.finish_inpaint(
                    st.layers, s.inpaint_method, s.inpaint_correspondence, s.inpaint_patch,
                    s.inpaint_margin, s.inpaint_quality, s.inpaint_ignore_transparent)
                self.report("INFO", f"Inpainted {len(st.layers)} layer(s) in {time.perf_counter() - t0:.2f}s")
            elif st.tool == "PATH_CLONE":
                s.path_position = st.s
            elif st.tool == "CLONE":
                self.ov.path_src_world = None
        finally:
            self.ov.brush_angle = None
            engine.UNDO.push({l.key: l.end_stroke() for l in st.layers})


BATCH_MAX = 64
BATCH_AREA = 6.0
_POOL = None


def run_parallel(fn, items):
    """Run fn(item) for every item, in worker threads when there are several."""
    global _POOL
    if len(items) <= 1:
        for it in items:
            fn(it)
        return
    if _POOL is None:
        _POOL = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(2, min(8, os.cpu_count() or 2)), thread_name_prefix="multi_paint")
    for f in [_POOL.submit(fn, it) for it in items]:
        f.result()


def shutdown_pool():
    global _POOL
    if _POOL is not None:
        _POOL.shutdown(wait=True)
        _POOL = None

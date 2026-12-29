# SPDX-License-Identifier: GPL-3.0-or-later
"""Stroke logic shared by the modal operator (independent of events/regions).

Mouse input only *queues* dabs (stroke_to). process() ray-casts the queued
dabs on the main thread, hands them to the GPU engine (one dab per target
layer, same stroke everywhere) and submits them in one batch.
"""

import collections
import math
import time

import bpy
import numpy as np

from . import geometry, session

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
        self.engine = self.session.engine
        self.ov = overlay if overlay is not None else OverlayData()
        self.report = report or (lambda level, msg: print(f"Multi-Paint {level}: {msg}"))
        self.stroke = None
        self.path_draw = None
        self._tip_key = None

    def close(self):
        if self.stroke is not None:
            try:
                self.engine.cancel_stroke()
            except Exception:
                pass
            self.stroke = None
        self.session.close()

    # -- brush tip -----------------------------------------------------------

    def apply_tip(self, s):
        """Upload the brush alpha texture to the engine when it changed."""
        img = s.alpha_texture if s.use_alpha_texture else None
        if img is None or not session.image_usable(img):
            key = None
        else:
            key = (img.name_full, tuple(img.size), s.alpha_channel, s.alpha_invert)
        if key == self._tip_key:
            return key is not None
        if key is None:
            self.engine.set_tip(None)
        else:
            self.engine.set_tip(session.tip_alpha(img, s.alpha_channel, s.alpha_invert))
        self._tip_key = key
        return key is not None

    def reload_tip(self):
        self._tip_key = None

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
        if not self.session.undo(redo):
            self.report("INFO", "Nothing to redo" if redo else "Nothing to undo")
            return False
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
        st.rake_dir = None
        st.pending = None
        st.queue = collections.deque()
        st.cfg = self._config(s, st, self.apply_tip(s))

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

            st.path = PathEval(poly(act.uv_name), closed, s.path_mode)
            if st.path.length <= 0.0:
                self.report("WARNING", "Source path has zero length")
                return False
            st.polys = {}
            for l in layers + [act]:
                if l.uv_name not in st.polys:
                    st.polys[l.uv_name] = close_poly(poly(l.uv_name), closed)
            st.path_world = close_poly(path_world(obj, co), closed)
            st.s = s.path_position if s.path_continue else 0.0
            st.prev_ref = None
            st.dir = None

        cfg = st.cfg
        # Shared source: every layer reads the active one, so it must be loaded
        # (it is part of `layers` unless the target set excludes it).
        keys = [l.key for l in layers]
        self.engine.begin_stroke(
            st.tool, keys, hardness=cfg.hardness, roundness=cfg.roundness, tip_falloff=cfg.tip_falloff,
            pad=cfg.pad, color=cfg.color, blend=cfg.blend, heal=cfg.heal)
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
        cfg = st.cfg
        t0 = time.perf_counter()
        queued = 0
        while st.queue:
            sp = self._prepare(s, st, cfg, st.queue.popleft())
            if sp is not None:
                queued += self._queue_dab(st, cfg, sp)
            if budget is not None and time.perf_counter() - t0 >= budget:
                break
        if queued:
            self.engine.process()
        return len(st.queue)

    @staticmethod
    def _config(s, st, has_tip):
        c = Stroke()
        c.tool = st.tool
        c.radius = s.radius
        c.strength = s.strength
        c.use_pressure_radius = s.use_pressure_radius
        c.use_pressure_strength = s.use_pressure_strength
        c.hardness = s.hardness
        c.roundness = s.roundness
        c.has_tip = has_tip
        c.tip_falloff = s.alpha_use_falloff
        c.color = tuple(s.color)
        c.blend = s.blend
        c.shared_source = s.clone_source == "ACTIVE" and st.tool in {"CLONE", "PATH_CLONE"}
        c.heal = s.use_heal and st.tool in {"CLONE", "PATH_CLONE"}
        c.pad = float(s.heal_border) if c.heal else 0.0
        c.path_speed = s.path_speed
        c.path_follow = s.path_follow
        return c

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
            self.ov.path_src_world = tuple(PathEval.point_on(st.path_world, sp.seg, sp.t))
        return sp

    def _queue_dab(self, st, cfg, sp):
        """Hand one dab to the engine for every target layer; returns the count."""
        sampler = self.sampler
        eng = self.engine
        layers = st.layers
        if cfg.shared_source and st.active in layers:
            # everyone reads the active layer: paint it after the others
            layers = [l for l in layers if l is not st.active] + [st.active]
        n = 0
        for l in layers:
            uv0, jpx = sampler.tex_jacobian(l.uv_name, sp.hit, l.W, l.H)
            u, v = float(uv0[0]), float(uv0[1])
            j = (float(jpx[0, 0]), float(jpx[0, 1]), float(jpx[1, 0]), float(jpx[1, 1]))
            if cfg.tool in {"PAINT", "INPAINT"}:
                ok = eng.dab(l.key, u, v, *j, sp.radius, sp.strength, sp.angle)
            else:
                src = st.active if cfg.shared_source else l
                if cfg.tool == "CLONE":
                    center = uv0 + st.offsets[l.key]
                else:
                    center = PathEval.point_on(st.polys[l.uv_name], sp.seg, sp.t)
                ok = eng.dab_clone(l.key, u, v, *j, sp.radius, sp.strength, sp.angle,
                                   src.key, float(center[0]), float(center[1]), sp.src_angle)
            n += bool(ok)
        return n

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
            if st.tool == "INPAINT":
                t0 = time.perf_counter()
                self.engine.finish_inpaint(
                    method=s.inpaint_method, shared=s.inpaint_correspondence == "SHARED",
                    patch_size=s.inpaint_patch, margin=s.inpaint_margin, quality=s.inpaint_quality,
                    ignore_transparent=s.inpaint_ignore_transparent)
                self.report("INFO", f"Inpainted {len(st.layers)} layer(s) in {time.perf_counter() - t0:.2f}s")
            elif st.tool == "PATH_CLONE":
                s.path_position = st.s
            elif st.tool == "CLONE":
                self.ov.path_src_world = None
        finally:
            self.stroke = None
            self.ov.brush_angle = None
            self.engine.end_stroke()

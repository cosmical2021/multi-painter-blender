# SPDX-License-Identifier: GPL-3.0-or-later
"""Viewport drawing: brush cursor, clone source marker and source path."""

import math

import bpy
import gpu
from bpy_extras import view3d_utils
from gpu_extras.batch import batch_for_shader

TOOL_COLORS = {
    "PAINT": (1.0, 1.0, 1.0, 0.9),
    "CLONE": (0.3, 0.8, 1.0, 0.9),
    "PATH_CLONE": (1.0, 0.75, 0.2, 0.9),
    "INPAINT": (1.0, 0.2, 0.7, 0.9),
}


class OverlayState:
    def __init__(self, region):
        self.region_ptr = region.as_pointer()
        self.mouse = None
        self.src_world = None
        self.path_world = []
        self.path_src_world = None
        self.drawing_path = []
        self.brush_angle = None
        self.error_reported = False


def _shader():
    return gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")


def _lines(coords, color, width=1.5, mode="LINE_STRIP"):
    if len(coords) < 2:
        return
    sh = _shader()
    coords = [(c[0], c[1], c[2] if len(c) > 2 else 0.0) for c in coords]
    batch = batch_for_shader(sh, mode, {"pos": coords})
    sh.bind()
    vp = gpu.state.viewport_get()
    sh.uniform_float("viewportSize", (vp[2], vp[3]))
    sh.uniform_float("lineWidth", width)
    sh.uniform_float("color", color)
    batch.draw(sh)


def _circle(cx, cy, r, segs=48):
    return [(cx + r * math.cos(2 * math.pi * i / segs), cy + r * math.sin(2 * math.pi * i / segs), 0.0)
            for i in range(segs + 1)]


def _cross(x, y, s):
    return [(x - s, y, 0), (x + s, y, 0), (x, y - s, 0), (x, y + s, 0)]


def _brush_outline(s, state, mx, my):
    """Cursor outline (ellipse or square for texture tips) and direction tick."""
    r = float(s.radius)
    angle = state.brush_angle if state.brush_angle is not None else s.tip_angle
    c, sn = math.cos(angle), math.sin(angle)
    ry = r * s.roundness
    tex = s.use_alpha_texture and s.alpha_texture is not None
    if tex and not s.alpha_use_falloff:
        local = [(-r, -ry), (r, -ry), (r, ry), (-r, ry), (-r, -ry)]
    else:
        local = [(r * math.cos(2 * math.pi * i / 48), ry * math.sin(2 * math.pi * i / 48)) for i in range(49)]
    pts = [(mx + c * x - sn * y, my + sn * x + c * y, 0.0) for x, y in local]
    tick = None
    if s.use_rake or tex or s.roundness < 1.0 or angle:
        tick = [(mx, my, 0.0), (mx + c * r, my + sn * r, 0.0)]
    return pts, tick


def draw_2d(state):
    try:
        ctx = bpy.context
        if ctx.region is None or ctx.region.as_pointer() != state.region_ptr:
            return
        s = ctx.scene.multi_paint
        if not s.show_overlay:
            return
        gpu.state.blend_set("ALPHA")
        col = TOOL_COLORS.get(s.tool, TOOL_COLORS["PAINT"])
        if state.mouse is not None:
            mx, my = state.mouse
            pts, tick = _brush_outline(s, state, mx, my)
            _lines(pts, (0, 0, 0, 0.5), 3.0)
            _lines(pts, col, 1.5)
            if tick is not None:
                _lines(tick, col, 1.5)
        rv3d = ctx.region_data
        for co in (state.src_world, state.path_src_world):
            if co is None:
                continue
            p = view3d_utils.location_3d_to_region_2d(ctx.region, rv3d, co)
            if p is None:
                continue
            _lines(_cross(p.x, p.y, 10), (0, 0, 0, 0.6), 3.0, "LINES")
            _lines(_cross(p.x, p.y, 10), col, 1.5, "LINES")
            _lines(_circle(p.x, p.y, 6), col, 1.5)
        gpu.state.blend_set("NONE")
    except Exception as ex:  # never spam the console every redraw
        if not state.error_reported:
            state.error_reported = True
            print("Multi-Paint overlay error:", ex)


def draw_3d(state):
    try:
        ctx = bpy.context
        if ctx.region is None or ctx.region.as_pointer() != state.region_ptr:
            return
        s = ctx.scene.multi_paint
        if not s.show_overlay:
            return
        gpu.state.blend_set("ALPHA")
        gpu.state.depth_test_set("NONE")
        if s.tool == "PATH_CLONE" and len(state.path_world) > 1:
            pts = list(state.path_world)
            if s.path_closed and len(pts) > 2:
                pts.append(pts[0])
            _lines(pts, (0, 0, 0, 0.6), 4.0)
            _lines(pts, TOOL_COLORS["PATH_CLONE"], 2.0)
        if len(state.drawing_path) > 1:
            _lines(state.drawing_path, (1.0, 1.0, 0.3, 1.0), 2.5)
        gpu.state.blend_set("NONE")
    except Exception as ex:
        if not state.error_reported:
            state.error_reported = True
            print("Multi-Paint overlay error:", ex)


class Handlers:
    def __init__(self, state):
        self.h2d = bpy.types.SpaceView3D.draw_handler_add(draw_2d, (state,), "WINDOW", "POST_PIXEL")
        self.h3d = bpy.types.SpaceView3D.draw_handler_add(draw_3d, (state,), "WINDOW", "POST_VIEW")

    def remove(self):
        if self.h2d is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self.h2d, "WINDOW")
            self.h2d = None
        if self.h3d is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self.h3d, "WINDOW")
            self.h3d = None

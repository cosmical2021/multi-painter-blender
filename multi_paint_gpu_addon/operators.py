# SPDX-License-Identifier: GPL-3.0-or-later
import time
import traceback

import bpy
import numpy as np
from bpy.props import EnumProperty, StringProperty
from bpy_extras import view3d_utils

from . import backend, overlay, session
from .painter import PATH_KEY, Painter, load_path  # noqa: F401  (load_path used by ui)

BLOCKING_REGIONS = {"UI", "TOOLS", "HEADER", "TOOL_HEADER", "ASSET_SHELF", "ASSET_SHELF_HEADER"}

# Shared state of the running painting session (only one at a time).
STATE = {"running": False, "painter": None, "op": None}

# Seconds of dab preparation (ray casts) per modal event; keeps the UI live.
FRAME_BUDGET = 0.02
# Seconds of image readback/upload per preview refresh (layers are rotated).
FLUSH_BUDGET = 0.02

STATUS = ("Multi-Paint GPU:  LMB paint  |  Ctrl+LMB clone source / Ctrl+Drag source path  |  "
          "[ ] radius  |  Ctrl+Z / Ctrl+Shift+Z undo/redo  |  Esc / Enter finish")


def _redraw_all():
    wm = bpy.context.window_manager
    for win in wm.windows:
        for area in win.screen.areas:
            if area.type in {"VIEW_3D", "IMAGE_EDITOR"}:
                area.tag_redraw()


class MULTIPAINT_OT_paint(bpy.types.Operator):
    """Start a Multi-Paint session in this 3D Viewport (Esc / Enter to finish)"""

    bl_idname = "multi_paint_gpu.paint"
    bl_label = "Multi-Paint GPU"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return (not STATE["running"] and context.area is not None and context.area.type == "VIEW_3D"
                and ob is not None and ob.type == "MESH")

    def invoke(self, context, event):
        obj = context.active_object
        if obj.mode == "EDIT":
            self.report({"ERROR"}, "Leave Edit Mode before painting")
            return {"CANCELLED"}
        self.area = context.area
        self.region = next((r for r in context.area.regions if r.type == "WINDOW"), None)
        self.rv3d = context.space_data.region_3d
        if self.region is None or self.rv3d is None:
            return {"CANCELLED"}
        self.state = overlay.OverlayState(self.region)
        try:
            self.painter = Painter(context, obj, self._ray, self.state, self._report)
        except backend.BackendError as ex:
            self.report({"ERROR"}, str(ex))
            return {"CANCELLED"}
        except Exception as ex:
            traceback.print_exc()
            self.report({"ERROR"}, f"Cannot start painting: {ex}")
            return {"CANCELLED"}
        if not self.painter.sampler.uv or self.painter.sampler.ntri == 0:
            self.painter.close()
            self.report({"ERROR"}, "The mesh needs faces and a UV map")
            return {"CANCELLED"}
        nodes, _active = session.gather_target_nodes(obj, context.scene.multi_paint)
        if not nodes:
            self.report({"WARNING"}, "No target layers yet: select Image Texture nodes in the active material")

        self.handlers = overlay.Handlers(self.state)
        self.last_flush = 0.0
        self.flush_cost = 0.0
        self.fast_timer = None
        wm = context.window_manager
        self.timer = wm.event_timer_add(1.0 / context.scene.multi_paint.update_rate, window=context.window)
        wm.modal_handler_add(self)
        STATE.update(running=True, painter=self.painter, op=self)
        self.painter.refresh_overlay(context)
        context.workspace.status_text_set(STATUS)
        context.window.cursor_modal_set("PAINT_BRUSH")
        self.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def _report(self, level, msg):
        self.report({level}, msg)

    def _finish(self, context):
        if self.painter.stroke is not None:
            try:
                self.painter.stroke_end(context)
            except Exception:
                traceback.print_exc()
        try:
            self.painter.session.flush()
        except Exception:
            traceback.print_exc()
        finally:
            self.painter.close()
            self.handlers.remove()
            self._stop_fast_timer(context)
            context.window_manager.event_timer_remove(self.timer)
            if context.workspace is not None:
                context.workspace.status_text_set(None)
            context.window.cursor_modal_restore()
            STATE.update(running=False, painter=None, op=None)
            _redraw_all()

    def _ray(self, x, y):
        co = (x, y)
        o = view3d_utils.region_2d_to_origin_3d(self.region, self.rv3d, co)
        d = view3d_utils.region_2d_to_vector_3d(self.region, self.rv3d, co)
        return np.array(o, dtype=np.float64), np.array(d, dtype=np.float64)

    def _mouse(self, event):
        r = self.region
        mx = event.mouse_x - r.x
        my = event.mouse_y - r.y
        inside = 0 <= mx < r.width and 0 <= my < r.height
        if inside:
            for o in self.area.regions:
                if o.type in BLOCKING_REGIONS and o.width > 1 and o.height > 1:
                    if o.x <= event.mouse_x < o.x + o.width and o.y <= event.mouse_y < o.y + o.height:
                        inside = False
                        break
        return mx, my, inside

    def _maybe_flush(self, context, force=False):
        """Read back painted pixels and upload them to Blender, adaptively rate
        limited so that uploads take at most about a third of the time."""
        now = time.perf_counter()
        s = context.scene.multi_paint
        if force or now - self.last_flush >= max(1.0 / s.update_rate, 2.0 * self.flush_cost):
            if self.painter.session.flush(None if force else FLUSH_BUDGET):
                end = time.perf_counter()
                self.flush_cost = end - now
                self.last_flush = end
                _redraw_all()
                return
        self.area.tag_redraw()

    def _start_fast_timer(self, context):
        if self.fast_timer is None:
            self.fast_timer = context.window_manager.event_timer_add(1.0 / 60.0, window=context.window)

    def _stop_fast_timer(self, context):
        if self.fast_timer is not None:
            context.window_manager.event_timer_remove(self.fast_timer)
            self.fast_timer = None

    def _paint_step(self, context):
        """Paint queued dabs for one frame, then refresh the preview."""
        self.painter.process(context, FRAME_BUDGET)
        self._maybe_flush(context)

    def _end_stroke(self, context):
        p = self.painter
        if p.stroke is not None and (p.stroke.tool == "INPAINT" or p.pending_dabs > 8):
            context.window.cursor_modal_set("WAIT")
        try:
            p.stroke_end(context)
        finally:
            self._stop_fast_timer(context)
            context.window.cursor_modal_set("PAINT_BRUSH")
            self._maybe_flush(context, force=True)

    def modal(self, context, event):
        try:
            return self._modal(context, event)
        except Exception as ex:
            traceback.print_exc()
            self.report({"ERROR"}, f"Multi-Paint stopped: {ex}")
            self._finish(context)
            return {"CANCELLED"}

    def _modal(self, context, event):
        s = context.scene.multi_paint
        p = self.painter
        if p.obj() is None:
            self._finish(context)
            return {"CANCELLED"}

        if event.type == "TIMER":
            if p.stroke is not None:
                self._paint_step(context)
            return {"PASS_THROUGH"}

        mx, my, inside = self._mouse(event)

        if p.stroke is not None:
            if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"}:
                self.state.mouse = (mx, my)
                p.stroke_to(context, mx, my, event.pressure)
                if event.type == "MOUSEMOVE":
                    self._paint_step(context)
            elif (event.type == "LEFTMOUSE" and event.value == "RELEASE") or event.type == "ESC":
                self._end_stroke(context)
            return {"RUNNING_MODAL"}

        if p.path_draw is not None:
            if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"}:
                self.state.mouse = (mx, my)
                p.path_add(mx, my)
                self.area.tag_redraw()
            elif (event.type == "LEFTMOUSE" and event.value == "RELEASE") or event.type == "ESC":
                p.path_end(context)
                self.area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.value == "PRESS" and (event.type == "ESC" or (event.type in {"RET", "NUMPAD_ENTER"} and inside)):
            self._finish(context)
            return {"FINISHED"}

        if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"}:
            self.state.mouse = (mx, my) if inside else None
            if inside:
                p.hover(context, mx, my)
            self.area.tag_redraw()
            return {"PASS_THROUGH"}

        if not inside:
            return {"PASS_THROUGH"}

        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            if event.ctrl:
                if s.tool == "CLONE":
                    p.set_clone_source(context, mx, my)
                elif s.tool == "PATH_CLONE":
                    p.path_begin(context, mx, my)
                self.area.tag_redraw()
                return {"RUNNING_MODAL"}
            if event.alt or event.shift:
                return {"PASS_THROUGH"}
            if p.stroke_begin(context, mx, my, event.pressure):
                self._start_fast_timer(context)
                self._maybe_flush(context, force=True)
            return {"RUNNING_MODAL"}

        if event.value == "PRESS" and event.type in {"LEFT_BRACKET", "RIGHT_BRACKET"}:
            grow = event.type == "RIGHT_BRACKET"
            r = s.radius * (1.15 if grow else 1.0 / 1.15)
            s.radius = max(1, min(2000, int(round(r)) + (1 if grow else -1)))
            self.area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.value == "PRESS" and (event.ctrl or event.oskey) and event.type in {"Z", "Y"}:
            p.undo(redo=event.shift or event.type == "Y")
            _redraw_all()
            return {"RUNNING_MODAL"}

        return {"PASS_THROUGH"}


# ---------------------------------------------------------------------------
# Utility operators
# ---------------------------------------------------------------------------

def _undo_redo(op, redo):
    painter = STATE["painter"]
    try:
        if painter is not None:
            ok = painter.session.undo(redo)
        else:
            sess = session.Session()
            try:
                ok = sess.undo(redo)
            finally:
                sess.close()
    except backend.BackendError as ex:
        op.report({"ERROR"}, str(ex))
        return {"CANCELLED"}
    if not ok:
        op.report({"INFO"}, "Nothing to redo" if redo else "Nothing to undo")
        return {"CANCELLED"}
    _redraw_all()
    return {"FINISHED"}


class MULTIPAINT_OT_undo(bpy.types.Operator):
    """Undo the last Multi-Paint stroke on all layers it touched"""

    bl_idname = "multi_paint_gpu.undo"
    bl_label = "Undo Stroke"

    @classmethod
    def poll(cls, context):
        return backend.undo_count() > 0

    def execute(self, context):
        return _undo_redo(self, False)


class MULTIPAINT_OT_redo(bpy.types.Operator):
    """Redo the last undone Multi-Paint stroke"""

    bl_idname = "multi_paint_gpu.redo"
    bl_label = "Redo Stroke"

    @classmethod
    def poll(cls, context):
        return backend.redo_count() > 0

    def execute(self, context):
        return _undo_redo(self, True)


class MULTIPAINT_OT_select_nodes(bpy.types.Operator):
    """Select or deselect all Image Texture nodes of the active material"""

    bl_idname = "multi_paint_gpu.select_nodes"
    bl_label = "Select Layers"
    bl_options = {"REGISTER", "UNDO"}

    action: EnumProperty(items=[("ALL", "All", ""), ("NONE", "None", "")])

    def execute(self, context):
        ob = context.active_object
        for n in session.image_nodes(ob.active_material if ob else None):
            n.select = self.action == "ALL"
        return {"FINISHED"}


class MULTIPAINT_OT_set_active_node(bpy.types.Operator):
    """Make this the active layer (used as the shared clone source)"""

    bl_idname = "multi_paint_gpu.set_active_node"
    bl_label = "Set Active Layer"
    bl_options = {"REGISTER", "UNDO"}

    node: StringProperty()

    def execute(self, context):
        ob = context.active_object
        mat = ob.active_material if ob else None
        if mat is None or mat.node_tree is None or self.node not in mat.node_tree.nodes:
            return {"CANCELLED"}
        n = mat.node_tree.nodes[self.node]
        mat.node_tree.nodes.active = n
        n.select = True
        return {"FINISHED"}


class MULTIPAINT_OT_clear_path(bpy.types.Operator):
    """Delete the stored source path of the active object"""

    bl_idname = "multi_paint_gpu.clear_path"
    bl_label = "Clear Path"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ob = context.active_object
        if ob is not None and PATH_KEY in ob:
            del ob[PATH_KEY]
        context.scene.multi_paint.path_position = 0.0
        if STATE["painter"] is not None:
            STATE["painter"].refresh_overlay(context)
        _redraw_all()
        return {"FINISHED"}


class MULTIPAINT_OT_reset_path(bpy.types.Operator):
    """Restart path cloning from the beginning of the source path"""

    bl_idname = "multi_paint_gpu.reset_path"
    bl_label = "Restart Path"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        context.scene.multi_paint.path_position = 0.0
        return {"FINISHED"}


class MULTIPAINT_OT_clear_clone_source(bpy.types.Operator):
    """Forget the clone source point"""

    bl_idname = "multi_paint_gpu.clear_clone_source"
    bl_label = "Clear Clone Source"

    def execute(self, context):
        s = context.scene.multi_paint
        s.clone_src_valid = False
        s.clone_anchor_valid = False
        if STATE["painter"] is not None:
            STATE["painter"].refresh_overlay(context)
        _redraw_all()
        return {"FINISHED"}


class MULTIPAINT_OT_reload_alpha(bpy.types.Operator):
    """Re-read the brush alpha image (after editing it)"""

    bl_idname = "multi_paint_gpu.reload_alpha"
    bl_label = "Refresh Alpha"

    def execute(self, context):
        if STATE["painter"] is not None:
            STATE["painter"].reload_tip()
        return {"FINISHED"}


class MULTIPAINT_OT_save_images(bpy.types.Operator):
    """Save (or pack, if they have no file) all modified images of the active material"""

    bl_idname = "multi_paint_gpu.save_images"
    bl_label = "Save Modified Layers"

    def execute(self, context):
        ob = context.active_object
        if STATE["painter"] is not None:
            STATE["painter"].session.flush()
        saved = packed = 0
        seen = set()
        for n in session.image_nodes(ob.active_material if ob else None):
            img = n.image
            if img.name_full in seen or not img.is_dirty:
                continue
            seen.add(img.name_full)
            try:
                if img.packed_file is not None or not img.filepath_raw:
                    img.pack()
                    packed += 1
                else:
                    img.save()
                    saved += 1
            except RuntimeError as ex:
                self.report({"WARNING"}, f"{img.name}: {ex}")
        self.report({"INFO"}, f"Saved {saved}, packed {packed} image(s)")
        return {"FINISHED"}


class MULTIPAINT_OT_gpu_info(bpy.types.Operator):
    """Initialise the GPU engine now and report the device in use"""

    bl_idname = "multi_paint_gpu.gpu_info"
    bl_label = "Check GPU"

    def execute(self, context):
        try:
            eng = backend.engine()
        except backend.BackendError as ex:
            self.report({"ERROR"}, str(ex))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Multi-Paint GPU: {eng.adapter_info()}  "
                              f"(max image {eng.max_image_bytes() // 2**20} MB)")
        return {"FINISHED"}


classes = (
    MULTIPAINT_OT_paint,
    MULTIPAINT_OT_undo,
    MULTIPAINT_OT_redo,
    MULTIPAINT_OT_select_nodes,
    MULTIPAINT_OT_set_active_node,
    MULTIPAINT_OT_clear_path,
    MULTIPAINT_OT_reset_path,
    MULTIPAINT_OT_clear_clone_source,
    MULTIPAINT_OT_reload_alpha,
    MULTIPAINT_OT_save_images,
    MULTIPAINT_OT_gpu_info,
)


def register():
    for c in classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(classes):
        bpy.utils.unregister_class(c)

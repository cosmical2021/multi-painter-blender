# SPDX-License-Identifier: GPL-3.0-or-later
import bpy

from . import backend, operators, session


class MULTIPAINT_PT_main(bpy.types.Panel):
    bl_label = "Multi-Paint GPU"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Multi-Paint"

    def draw(self, context):
        layout = self.layout
        s = context.scene.multi_paint

        col = layout.column()
        col.scale_y = 1.4
        if operators.STATE["running"]:
            col.label(text="Painting... (Esc / Enter to finish)", icon="REC")
        else:
            col.operator("multi_paint_gpu.paint", text="Start Painting", icon="BRUSH_DATA")

        ok, msg = backend.status()
        if not ok:
            box = layout.box()
            box.alert = True
            box.label(text="GPU engine unavailable", icon="ERROR")
            for line in _wrap(msg, 38):
                box.label(text=line)

        layout.row().prop(s, "tool", expand=True)

        row = layout.row(align=True)
        row.operator("multi_paint_gpu.undo", text="Undo", icon="LOOP_BACK")
        row.operator("multi_paint_gpu.redo", text="Redo", icon="LOOP_FORWARDS")
        row.label(text=f"{backend.undo_count()} step(s)")


def _wrap(text, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}" if cur else w
    if cur:
        lines.append(cur)
    return lines


class MULTIPAINT_PT_layers(bpy.types.Panel):
    bl_label = "Layers"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Multi-Paint"
    bl_parent_id = "MULTIPAINT_PT_main"

    def draw(self, context):
        layout = self.layout
        s = context.scene.multi_paint
        ob = context.active_object
        layout.prop(s, "target", text="")
        mat = ob.active_material if ob else None
        nodes = session.image_nodes(mat)
        if not nodes:
            layout.label(text="Active material has no Image Texture nodes", icon="INFO")
            return
        targets, active = session.gather_target_nodes(ob, s)
        box = layout.box()
        for n in nodes:
            row = box.row(align=True)
            if s.target == "SELECTED":
                row.prop(n, "select", text="")
            else:
                row.label(text="", icon="CHECKBOX_HLT")
            name = n.label or n.image.name
            if not session.image_usable(n.image):
                name += "  (unsupported)"
            row.label(text=name, icon="IMAGE_DATA")
            op = row.operator("multi_paint_gpu.set_active_node", text="",
                              icon="SOLO_ON" if n == active else "SOLO_OFF", emboss=False)
            op.node = n.name
        row = layout.row(align=True)
        row.operator("multi_paint_gpu.select_nodes", text="All").action = "ALL"
        row.operator("multi_paint_gpu.select_nodes", text="None").action = "NONE"
        layout.label(text=f"{len(targets)} target layer(s)  ·  star = active layer")
        layout.operator("multi_paint_gpu.save_images", icon="FILE_TICK")


class MULTIPAINT_PT_brush(bpy.types.Panel):
    bl_label = "Brush"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Multi-Paint"
    bl_parent_id = "MULTIPAINT_PT_main"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        s = context.scene.multi_paint
        if s.tool == "PAINT":
            layout.prop(s, "color")
            layout.prop(s, "blend")
        row = layout.row(align=True)
        row.prop(s, "radius")
        row.prop(s, "use_pressure_radius", text="", icon="STYLUS_PRESSURE")
        if s.tool != "INPAINT":
            row = layout.row(align=True)
            row.prop(s, "strength")
            row.prop(s, "use_pressure_strength", text="", icon="STYLUS_PRESSURE")
        layout.prop(s, "hardness")
        layout.prop(s, "spacing")


class MULTIPAINT_PT_tip(bpy.types.Panel):
    bl_label = "Tip: Rotation & Alpha"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Multi-Paint"
    bl_parent_id = "MULTIPAINT_PT_brush"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        s = context.scene.multi_paint
        layout.prop(s, "roundness")
        layout.prop(s, "tip_angle")
        layout.prop(s, "use_rake")
        sub = layout.column()
        sub.active = s.use_rake
        sub.prop(s, "rake_smoothing")

        layout.separator()
        layout.prop(s, "use_alpha_texture")
        col = layout.column()
        col.active = s.use_alpha_texture
        col.template_ID(s, "alpha_texture", open="image.open")
        col.prop(s, "alpha_channel")
        col.prop(s, "alpha_invert")
        col.prop(s, "alpha_use_falloff")
        img = s.alpha_texture
        if s.use_alpha_texture and img is not None and img.preview is not None:
            col.template_icon(icon_value=img.preview.icon_id, scale=5.0)
        col.operator("multi_paint_gpu.reload_alpha", icon="FILE_REFRESH")


class MULTIPAINT_PT_clone(bpy.types.Panel):
    bl_label = "Clone"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Multi-Paint"
    bl_parent_id = "MULTIPAINT_PT_main"

    @classmethod
    def poll(cls, context):
        return context.scene.multi_paint.tool in {"CLONE", "PATH_CLONE"}

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        s = context.scene.multi_paint
        layout.prop(s, "clone_source", text="Source")
        if s.tool == "CLONE":
            layout.prop(s, "clone_aligned")
            row = layout.row()
            row.label(text="Source: " + ("set" if s.clone_src_valid else "Ctrl+Click to set"),
                      icon="CHECKMARK" if s.clone_src_valid else "ERROR")
            row.operator("multi_paint_gpu.clear_clone_source", text="", icon="X")
        layout.prop(s, "use_heal")
        sub = layout.column()
        sub.active = s.use_heal
        sub.prop(s, "heal_border")


class MULTIPAINT_PT_path(bpy.types.Panel):
    bl_label = "Source Path"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Multi-Paint"
    bl_parent_id = "MULTIPAINT_PT_main"

    @classmethod
    def poll(cls, context):
        return context.scene.multi_paint.tool == "PATH_CLONE"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        s = context.scene.multi_paint
        ob = context.active_object
        p = operators.load_path(ob)
        layout.label(text=f"Path: {len(p[0])} points" if p else "No path: Ctrl+Drag to draw",
                     icon="CURVE_PATH" if p else "ERROR")
        layout.prop(s, "path_closed")
        sub = layout.column()
        sub.active = not s.path_closed
        sub.prop(s, "path_mode")
        layout.prop(s, "path_continue")
        layout.prop(s, "path_speed")
        layout.prop(s, "path_follow")
        row = layout.row(align=True)
        row.prop(s, "path_position", text="Position")
        row.operator("multi_paint_gpu.reset_path", text="", icon="REW")
        layout.operator("multi_paint_gpu.clear_path", icon="TRASH")


class MULTIPAINT_PT_inpaint(bpy.types.Panel):
    bl_label = "Inpaint"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Multi-Paint"
    bl_parent_id = "MULTIPAINT_PT_main"

    @classmethod
    def poll(cls, context):
        return context.scene.multi_paint.tool == "INPAINT"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        s = context.scene.multi_paint
        layout.prop(s, "inpaint_method")
        layout.prop(s, "inpaint_correspondence")
        col = layout.column()
        col.active = s.inpaint_method == "PATCH"
        col.prop(s, "inpaint_patch")
        col.prop(s, "inpaint_quality")
        layout.prop(s, "inpaint_margin")
        layout.prop(s, "inpaint_ignore_transparent")


class MULTIPAINT_PT_options(bpy.types.Panel):
    bl_label = "Options"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Multi-Paint"
    bl_parent_id = "MULTIPAINT_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        s = context.scene.multi_paint
        layout.prop(s, "update_rate")
        layout.prop(s, "show_overlay")
        layout.separator()
        ok, msg = backend.status()
        col = layout.column(align=True)
        col.use_property_split = False
        col.label(text="GPU: " + (msg if ok else "unavailable"), icon="SYSTEM" if ok else "ERROR")
        col.operator("multi_paint_gpu.gpu_info", icon="VIEWZOOM")


classes = (
    MULTIPAINT_PT_main,
    MULTIPAINT_PT_layers,
    MULTIPAINT_PT_brush,
    MULTIPAINT_PT_tip,
    MULTIPAINT_PT_clone,
    MULTIPAINT_PT_path,
    MULTIPAINT_PT_inpaint,
    MULTIPAINT_PT_options,
)


def register():
    for c in classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(classes):
        bpy.utils.unregister_class(c)

# SPDX-License-Identifier: GPL-3.0-or-later
import bpy
from bpy.props import (BoolProperty, EnumProperty, FloatProperty,
                       FloatVectorProperty, IntProperty, PointerProperty, StringProperty)


class MultiPaintSettings(bpy.types.PropertyGroup):
    tool: EnumProperty(
        name="Tool",
        items=[
            ("PAINT", "Paint", "Paint the same stroke on all target layers", "BRUSH_DATA", 0),
            ("CLONE", "Clone", "Clone from a source point (Ctrl+Click sets source)", "BRUSH_CLONE", 1),
            ("PATH_CLONE", "Path Clone", "Clone along a drawn source path (Ctrl+Drag draws path)", "CURVE_PATH", 2),
            ("INPAINT", "Inpaint", "Content-aware fill of the painted area on every layer", "SHADERFX", 3),
        ],
        default="PAINT",
    )
    target: EnumProperty(
        name="Targets",
        items=[
            ("SELECTED", "Selected Nodes", "Paint on the selected Image Texture nodes of the active material"),
            ("ALL", "All Image Nodes", "Paint on every Image Texture node of the active material"),
        ],
        default="SELECTED",
    )

    # Brush
    color: FloatVectorProperty(name="Color", subtype="COLOR_GAMMA", size=3, min=0.0, max=1.0,
                               default=(1.0, 1.0, 1.0))
    blend: EnumProperty(
        name="Blend",
        items=[
            ("MIX", "Mix", ""),
            ("ADD", "Add", ""),
            ("SUBTRACT", "Subtract", ""),
            ("MULTIPLY", "Multiply", ""),
            ("LIGHTEN", "Lighten", ""),
            ("DARKEN", "Darken", ""),
            ("ERASE_ALPHA", "Erase Alpha", ""),
            ("ADD_ALPHA", "Add Alpha", ""),
        ],
        default="MIX",
    )
    radius: IntProperty(name="Radius", subtype="PIXEL", default=40, min=1, max=2000,
                        description="Brush radius in screen pixels")
    strength: FloatProperty(name="Strength", default=1.0, min=0.0, max=1.0, subtype="FACTOR")
    hardness: FloatProperty(name="Hardness", default=0.5, min=0.0, max=1.0, subtype="FACTOR")
    spacing: FloatProperty(name="Spacing", default=10.0, min=1.0, max=200.0, subtype="PERCENTAGE",
                           description="Distance between dabs, in percent of the radius")
    use_pressure_radius: BoolProperty(name="Pressure Radius", default=False)
    use_pressure_strength: BoolProperty(name="Pressure Strength", default=True)

    # Brush tip: rotation, shape and alpha texture
    roundness: FloatProperty(name="Roundness", default=1.0, min=0.05, max=1.0, subtype="FACTOR",
                             description="Brush height relative to its width (1 = round, lower = flat brush)")
    tip_angle: FloatProperty(name="Angle", default=0.0, min=-6.283185, max=6.283185, subtype="ANGLE",
                             description="Brush rotation (added to the stroke direction when Rake is on)")
    use_rake: BoolProperty(name="Rake", default=False,
                           description="Rotate the brush to follow the stroke direction")
    rake_smoothing: FloatProperty(name="Rake Smoothing", default=0.5, min=0.0, max=0.95, subtype="FACTOR",
                                  description="How slowly the brush turns to a new stroke direction")
    use_alpha_texture: BoolProperty(name="Alpha Texture", default=False,
                                    description="Use an image as the brush alpha (brush tip shape)")
    alpha_texture: PointerProperty(name="Alpha Image", type=bpy.types.Image,
                                   description="Image used as the brush alpha")
    alpha_channel: EnumProperty(
        name="Channel",
        items=[
            ("AUTO", "Auto", "Alpha channel if the image has transparency, otherwise luminance"),
            ("ALPHA", "Alpha", "Use the image alpha channel"),
            ("LUMINANCE", "Luminance", "Use the image brightness"),
        ],
        default="AUTO",
    )
    alpha_invert: BoolProperty(name="Invert", default=False)
    alpha_use_falloff: BoolProperty(
        name="Use Falloff", default=False,
        description="Multiply the alpha texture with the round brush falloff (otherwise the whole square image is used)")

    # Clone
    clone_source: EnumProperty(
        name="Clone Source",
        items=[
            ("OWN", "Each Layer Own Source",
             "Layer 1 clones from layer 1, layer 2 from layer 2, ... (same stroke/path on all)"),
            ("ACTIVE", "Active Layer",
             "All layers clone from the active Image Texture node"),
        ],
        default="OWN",
    )
    clone_aligned: BoolProperty(
        name="Aligned", default=True,
        description="Keep the source offset between strokes (otherwise every stroke restarts at the source point)")
    use_heal: BoolProperty(
        name="Heal", default=False,
        description="Heal brush: match the cloned pixels to the surrounding color and lighting")
    heal_border: IntProperty(name="Heal Border", default=6, min=1, max=256, subtype="PIXEL",
                             description="Width (texture pixels) of the ring around the brush used for color matching")

    clone_src_valid: BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})
    clone_src_object: StringProperty(options={"HIDDEN"})
    clone_src_tri: IntProperty(options={"HIDDEN"})
    clone_src_bary: FloatVectorProperty(size=3, options={"HIDDEN"})
    clone_anchor_valid: BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})
    clone_anchor_tri: IntProperty(options={"HIDDEN"})
    clone_anchor_bary: FloatVectorProperty(size=3, options={"HIDDEN"})

    # Path clone
    path_closed: BoolProperty(name="Closed Path", default=False,
                              description="Treat the source path as a closed loop")
    path_mode: EnumProperty(
        name="Open Path Mode",
        items=[
            ("LOOP", "Loop", "Jump back to the beginning when the end of the path is reached"),
            ("PINGPONG", "Ping-Pong", "Walk back and forth along the path"),
        ],
        default="PINGPONG",
    )
    path_continue: BoolProperty(name="Continue From Last Point", default=True,
                                description="Each new stroke continues where the previous stroke left the source path")
    path_speed: FloatProperty(name="Speed", default=1.0, min=0.01, max=100.0,
                              description="Source path distance travelled per painted distance")
    path_follow: BoolProperty(name="Follow Direction", default=False,
                              description="Rotate the cloned pixels so the path direction follows the stroke direction")
    path_position: FloatProperty(name="Path Position", default=0.0, min=0.0,
                                 description="Current travelled distance along the source path (UV units)")

    # Inpaint
    inpaint_method: EnumProperty(
        name="Method",
        items=[
            ("PATCH", "Content-Aware (Patch)", "Patch-based synthesis (PatchMatch), keeps texture detail"),
            ("DIFFUSION", "Smooth (Diffusion)", "Fast smooth fill"),
        ],
        default="PATCH",
    )
    inpaint_correspondence: EnumProperty(
        name="Layers",
        items=[
            ("INDEPENDENT", "Independent (own source)",
             "Each layer is inpainted using only its own pixels as source"),
            ("SHARED", "Shared Match",
             "Each layer uses its own pixels, but patch locations are matched on all layers jointly so the maps stay aligned"),
        ],
        default="INDEPENDENT",
    )
    inpaint_patch: IntProperty(name="Patch Size", default=7, min=3, max=21, subtype="PIXEL")
    inpaint_margin: IntProperty(name="Search Margin", default=0, min=0, max=4096, subtype="PIXEL",
                                description="Source search area around the hole in texture pixels (0 = automatic)")
    inpaint_quality: IntProperty(name="Quality", default=3, min=1, max=10,
                                 description="Refinement iterations per scale")
    inpaint_ignore_transparent: BoolProperty(name="Ignore Transparent Source", default=True,
                                             description="Never copy from fully transparent pixels")

    # Misc
    update_rate: FloatProperty(name="Viewport Updates", default=30.0, min=1.0, max=60.0,
                               description="Maximum preview refreshes per second while painting "
                                           "(automatically lowered for very large images)")
    show_overlay: BoolProperty(name="Overlay", default=True)


class MultiPaintPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    high_performance_gpu: BoolProperty(
        name="Prefer Discrete GPU", default=True,
        description="Pick the high-performance adapter (discrete GPU) for the paint engine; "
                    "takes effect the next time the engine is created (restart Blender or re-enable the add-on)")
    undo_steps: IntProperty(name="Undo Steps", default=64, min=1, max=512,
                            update=lambda self, ctx: _apply_undo_limits())
    undo_memory_mb: IntProperty(name="Undo Memory (MB)", default=1024, min=64, max=65536,
                                description="Upper bound for the stroke undo history kept in system memory",
                                update=lambda self, ctx: _apply_undo_limits())

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.prop(self, "high_performance_gpu")
        layout.prop(self, "undo_steps")
        layout.prop(self, "undo_memory_mb")
        from . import backend
        ok, msg = backend.status()
        layout.label(text=msg, icon="SYSTEM" if ok else "ERROR")


def _apply_undo_limits():
    from . import backend
    backend.apply_undo_limits()


classes = (MultiPaintSettings, MultiPaintPreferences)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.multi_paint = bpy.props.PointerProperty(type=MultiPaintSettings)


def unregister():
    del bpy.types.Scene.multi_paint
    for c in reversed(classes):
        bpy.utils.unregister_class(c)

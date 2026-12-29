"""Headless Blender smoke test for the Multi-Paint GPU add-on.

    blender --background --python multi_paint_gpu/tests/blender_headless.py

Registers the add-on package directly (no extension install needed), builds a
plane with two Image Texture nodes and drives the Painter with a synthetic
top-down camera: screen pixel (mx, my) -> world (mx/100 - 1, my/100 - 1).
"""
import os
import sys
import time

import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import multi_paint_gpu_addon as addon  # noqa: E402

addon.register()
from multi_paint_gpu_addon import backend, painter as painter_mod, session  # noqa: E402

SIZE = 256


def ray(mx, my):
    return np.array([mx / 100.0 - 1.0, my / 100.0 - 1.0, 1.0]), np.array([0.0, 0.0, -1.0])


def pixels(img):
    buf, _ = session.read_image(img)
    return buf


def texel(img, u, v):
    buf = pixels(img)
    return buf[int(v * SIZE), int(u * SIZE)]


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.mesh.primitive_plane_add(size=2.0)
    obj = bpy.context.active_object
    mat = bpy.data.materials.new("mat")
    if mat.node_tree is None:
        mat.use_nodes = True
    obj.data.materials.append(mat)
    nodes = mat.node_tree.nodes
    imgs = []
    for i, col in enumerate([(0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 1.0, 1.0)]):
        img = bpy.data.images.new(f"tex{i}", SIZE, SIZE, alpha=True, float_buffer=False)
        img.generated_color = col
        n = nodes.new("ShaderNodeTexImage")
        n.image = img
        n.select = True
        imgs.append(img)
    nodes.active = nodes["Image Texture"]

    ctx = bpy.context
    s = ctx.scene.multi_paint
    s.target = "SELECTED"
    s.tool = "PAINT"
    s.radius = 20
    s.hardness = 0.8
    s.color = (1.0, 0.5, 0.0)

    p = painter_mod.Painter(ctx, obj, ray)
    print("GPU:", p.engine.adapter_info())
    assert p.stroke_begin(ctx, 60, 100)
    p.stroke_to(ctx, 140, 100)
    p.stroke_end(ctx)
    p.session.flush()
    for img in imgs:
        c = texel(img, 0.5, 0.5)
        assert abs(c[0] - 1.0) < 1e-2 and abs(c[1] - 0.5) < 1e-2, (img.name, c)  # 8-bit images
        far = texel(img, 0.5, 0.05)
        assert far[0] < 1e-6, (img.name, far)
    print("paint on 2 layers OK")

    assert p.undo()
    assert texel(imgs[0], 0.5, 0.5)[0] < 1e-6 and texel(imgs[1], 0.5, 0.5)[2] > 0.99
    assert p.undo(redo=True)
    assert texel(imgs[0], 0.5, 0.5)[0] > 0.99
    print("undo/redo OK")

    s.tool = "CLONE"
    s.clone_source = "OWN"
    assert p.set_clone_source(ctx, 100, 100)
    assert p.stroke_begin(ctx, 100, 40)
    p.stroke_to(ctx, 120, 40)
    p.stroke_end(ctx)
    p.session.flush()
    c = texel(imgs[0], 0.5, 0.2)
    assert c[0] > 0.9, c
    print("clone OK")

    # A small orange dot in a black area, then inpaint over it -> black again.
    s.tool = "PAINT"
    s.radius = 6
    assert p.stroke_begin(ctx, 40, 160)
    p.stroke_end(ctx)
    p.session.flush()
    assert texel(imgs[0], 0.2, 0.8)[0] > 0.9
    s.tool = "INPAINT"
    s.inpaint_method = "PATCH"
    s.inpaint_correspondence = "SHARED"
    s.radius = 14
    assert p.stroke_begin(ctx, 40, 160)
    t0 = time.perf_counter()
    p.stroke_end(ctx)
    p.session.flush()
    c = texel(imgs[0], 0.2, 0.8)
    assert c[0] < 0.1 and c[1] < 0.1, c
    c1 = texel(imgs[1], 0.2, 0.8)
    assert c1[0] < 0.1 and c1[2] > 0.9, c1
    print(f"inpaint OK ({time.perf_counter() - t0:.2f}s)")

    assert backend.undo_count() == 4
    p.close()
    # Undo without a session reloads the layers from Blender.
    sess = session.Session()
    assert sess.undo()
    sess.close()
    assert texel(imgs[0], 0.5, 0.5)[0] > 0.99
    print("standalone undo OK")
    print("ALL OK")


try:
    main()
finally:
    addon.unregister()

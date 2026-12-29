# SPDX-License-Identifier: GPL-3.0-or-later
"""Bridges Blender images/materials and the GPU engine.

Every painted image gets a GPU layer plus a numpy mirror; the mirror receives
the changed rows after each GPU readback and is uploaded to Blender with
`foreach_set`.
"""

import time

import bpy
import numpy as np

from . import backend

SUPPORTED_SOURCES = {"FILE", "GENERATED"}


def image_color_mode(img):
    cs = img.colorspace_settings.name.lower()
    if "non-color" in cs or cs in {"raw", "generic data", "data"}:
        return "RAW"
    return "LINEAR" if img.is_float else "RAW"


def image_usable(img):
    return (img is not None and img.source in SUPPORTED_SOURCES
            and img.size[0] > 0 and img.size[1] > 0)


def read_image(img):
    W, H = img.size
    ch = img.channels
    flat = np.empty(W * H * ch, dtype=np.float32)
    img.pixels.foreach_get(flat)
    a = flat.reshape(H, W, ch)
    if ch == 4:
        return np.ascontiguousarray(a), ch
    buf = np.ones((H, W, 4), dtype=np.float32)
    if ch >= 3:
        buf[..., :3] = a[..., :3]
    else:
        buf[..., :3] = a[..., :1]
        if ch == 2:
            buf[..., 3] = a[..., 1]
    return buf, ch


def write_image(img, buf, ch):
    if ch == 4:
        img.pixels.foreach_set(buf.reshape(-1))
    elif ch >= 3:
        img.pixels.foreach_set(np.ascontiguousarray(buf[..., :ch]).reshape(-1))
    elif ch == 2:
        out = np.stack([buf[..., :3].mean(-1), buf[..., 3]], axis=-1)
        img.pixels.foreach_set(np.ascontiguousarray(out).reshape(-1))
    else:
        img.pixels.foreach_set(np.ascontiguousarray(buf[..., :3].mean(-1)).reshape(-1))
    refresh_image(img)


def refresh_image(img):
    """Make every viewport show the new pixels.

    update() alone refreshes Object Mode / Material Preview, but Texture Paint
    mode (Solid shading) keeps drawing a cached copy until the image is
    tagged for a depsgraph update as well.
    """
    img.update()
    img.update_tag()


LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def tip_alpha(img, channel="AUTO", invert=False):
    """2D float32 alpha array for a brush alpha texture."""
    buf, ch = read_image(img)
    a = buf[..., 3]
    if channel == "LUMINANCE" or (channel == "AUTO" and (ch < 4 and ch != 2 or float(a.min()) > 0.999)):
        a = buf[..., :3] @ LUMA
    a = np.clip(a, 0.0, 1.0)
    return np.ascontiguousarray((1.0 - a if invert else a).astype(np.float32))


def image_nodes(mat):
    if mat is None or mat.node_tree is None:
        return []
    return [n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image is not None]


def node_uv_map(node):
    inp = node.inputs.get("Vector")
    if inp is not None and inp.is_linked:
        src = inp.links[0].from_node
        if src.type == "UVMAP" and src.uv_map:
            return src.uv_map
    return None


def gather_target_nodes(obj, settings):
    """Return (target nodes, active node) for the object's active material."""
    mat = obj.active_material if obj is not None else None
    nodes = image_nodes(mat)
    if not nodes:
        return [], None
    active = mat.node_tree.nodes.active
    if active not in nodes:
        active = None
    if settings.target == "ALL":
        targets = nodes
    else:
        targets = [n for n in nodes if n.select]
        if not targets and active is not None:
            targets = [active]
    seen = set()
    unique = []
    for n in targets:
        if image_usable(n.image) and n.image.name_full not in seen:
            seen.add(n.image.name_full)
            unique.append(n)
    if active is None and unique:
        active = unique[0]
    return unique, active


class Layer:
    """A Blender image uploaded to the GPU engine plus its CPU mirror."""

    __slots__ = ("key", "buf", "W", "H", "channels", "uv_name")

    def __init__(self, key, buf, channels, uv_name):
        self.key = key
        self.buf = buf
        self.H, self.W = buf.shape[:2]
        self.channels = channels
        self.uv_name = uv_name


class Session:
    """GPU copies of the images edited during one painting session."""

    def __init__(self):
        self.engine = backend.engine()
        # Images may have been edited with other tools since the last session.
        self.engine.clear_layers()
        self.layers = {}
        self.images = {}
        self._rr = 0

    def close(self):
        """Free the GPU copies (undo history stays in the engine)."""
        self.layers.clear()
        self.images.clear()
        try:
            self.engine.clear_layers()
        except Exception:
            pass

    def layer_for(self, img, uv_name=None):
        key = img.name_full
        lay = self.layers.get(key)
        if lay is None or (lay.W, lay.H) != tuple(img.size) or not self.engine.has_layer(key):
            buf, ch = read_image(img)
            self.engine.add_layer(key, buf, image_color_mode(img) == "LINEAR")
            lay = Layer(key, buf, ch, uv_name)
            self.layers[key] = lay
        self.images[key] = img
        if uv_name is not None:
            lay.uv_name = uv_name
        return lay

    def image(self, key):
        img = self.images.get(key)
        try:
            if img is not None:
                img.name
                return img
        except ReferenceError:
            pass
        return bpy.data.images.get(key)

    def flush(self, budget=None):
        """Read back modified layers and upload them to their Blender images.

        With a time budget (seconds), layers are handled round-robin until the
        budget is used up (at least one), so a frame never stalls on many
        large images at once. Returns the number of images updated.
        """
        t0 = time.perf_counter()
        n = 0
        keys = [k for k in self.engine.dirty_keys() if k in self.layers]
        if not keys:
            return 0
        start = self._rr % len(keys)
        for i in range(len(keys)):
            key = keys[(start + i) % len(keys)]
            lay = self.layers[key]
            box = self.engine.flush(key, lay.buf)
            img = self.image(key)
            if box is not None and img is not None and tuple(img.size) == (lay.W, lay.H):
                write_image(img, lay.buf, lay.channels)
                n += 1
            if budget is not None and time.perf_counter() - t0 >= budget:
                self._rr = start + i + 1
                break
        return n

    def undo(self, redo=False):
        """Undo/redo one stroke on the GPU and upload the changed images."""
        keys = self.engine.undo_peek(redo)
        if not keys:
            return False
        for key in keys:
            img = bpy.data.images.get(key)
            if img is not None:
                self.layer_for(img)
        changed = self.engine.undo(redo)
        self.flush()
        return bool(changed) or bool(keys)

# SPDX-License-Identifier: GPL-3.0-or-later
"""Mesh surface lookup: ray casting, barycentrics and UV projection."""

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


class Hit:
    __slots__ = ("tri", "bary", "jb", "co")

    def __init__(self, tri, bary, jb, co):
        self.tri = tri
        self.bary = bary
        # 3x2: change of barycentric coords per screen pixel (x, y)
        self.jb = jb
        self.co = co


def _read_uv(me, name, nl):
    d = np.empty(nl * 2, dtype=np.float32)
    attr = me.attributes.get(name)
    if attr is not None and attr.domain == "CORNER" and attr.data_type == "FLOAT2":
        attr.data.foreach_get("vector", d)
    else:
        me.uv_layers[name].uv.foreach_get("vector", d)
    return d.reshape(-1, 2).astype(np.float64)


class SurfaceSampler:
    def __init__(self, depsgraph, obj):
        self.obj_name = obj.name
        self.matrix = np.array(obj.matrix_world, dtype=np.float64)
        ob_eval = obj.evaluated_get(depsgraph)
        me = ob_eval.to_mesh()
        try:
            me.calc_loop_triangles()
            nv = len(me.vertices)
            co = np.empty(nv * 3, dtype=np.float32)
            me.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3).astype(np.float64)
            m = self.matrix
            cow = co @ m[:3, :3].T + m[:3, 3]
            nt = len(me.loop_triangles)
            tv = np.empty(nt * 3, dtype=np.int32)
            tl = np.empty(nt * 3, dtype=np.int32)
            me.loop_triangles.foreach_get("vertices", tv)
            me.loop_triangles.foreach_get("loops", tl)
            tv = tv.reshape(-1, 3)
            tl = tl.reshape(-1, 3)
            self.ntri = nt
            self.tri_co = cow[tv]
            self.uv = {}
            nl = len(me.loops)
            for uvl in me.uv_layers:
                self.uv[uvl.name] = _read_uv(me, uvl.name, nl)[tl]
            self.default_uv = None
            for uvl in me.uv_layers:
                if uvl.active_render:
                    self.default_uv = uvl.name
            if self.default_uv is None and me.uv_layers.active is not None:
                self.default_uv = me.uv_layers.active.name
            self.bvh = BVHTree.FromPolygons(cow.tolist(), tv.tolist(), all_triangles=True)
        finally:
            ob_eval.to_mesh_clear()

    def matches(self, obj):
        return obj.name == self.obj_name and np.allclose(
            np.array(obj.matrix_world, dtype=np.float64), self.matrix)

    def resolve_uv(self, name):
        if name in self.uv:
            return name
        return self.default_uv

    def valid_tri(self, tri):
        return 0 <= tri < self.ntri

    def barycentric(self, tri, p):
        a, b, c = self.tri_co[tri]
        v0 = b - a
        v1 = c - a
        v2 = np.asarray(p, dtype=np.float64) - a
        d00 = v0 @ v0
        d01 = v0 @ v1
        d11 = v1 @ v1
        d20 = v2 @ v0
        d21 = v2 @ v1
        den = d00 * d11 - d01 * d01
        if abs(den) < 1e-30:
            return np.array([1.0 / 3.0] * 3)
        v = (d11 * d20 - d01 * d21) / den
        w = (d00 * d21 - d01 * d20) / den
        return np.array([1.0 - v - w, v, w])

    def plane_intersect(self, tri, o, d):
        a, b, c = self.tri_co[tri]
        n = np.cross(b - a, c - a)
        den = n @ d
        nn = np.linalg.norm(n) * np.linalg.norm(d)
        if nn == 0.0 or abs(den) < 1e-9 * nn:
            return None
        t = (n @ (a - o)) / den
        return o + d * t

    def ray_cast(self, origin, direction):
        loc, _nor, idx, _dist = self.bvh.ray_cast(Vector(origin), Vector(direction))
        if idx is None:
            return None
        return idx, np.array(loc, dtype=np.float64)

    def hit(self, ray_fn, mx, my, h=2.0):
        """ray_fn(x, y) -> (origin, direction) numpy arrays in world space."""
        o, d = ray_fn(mx, my)
        r = self.ray_cast(o, d)
        if r is None:
            return None
        tri, loc = r
        b0 = self.barycentric(tri, loc)
        h = max(1.0, float(h))
        cols = []
        for ox, oy in ((h, 0.0), (0.0, h)):
            o2, d2 = ray_fn(mx + ox, my + oy)
            p = self.plane_intersect(tri, o2, d2)
            if p is None:
                return None
            cols.append((self.barycentric(tri, p) - b0) / h)
        return Hit(tri, b0, np.column_stack(cols), loc)

    def co_at(self, tri, bary):
        return np.asarray(bary) @ self.tri_co[tri]

    def uv_at(self, uv_name, tri, bary):
        return np.asarray(bary) @ self.uv[uv_name][tri]

    def uv_tri(self, uv_name, tri):
        return self.uv[uv_name][tri]

    def tex_jacobian(self, uv_name, hit, W, H):
        """Return (uv at hit, 2x2 screen-px -> texture-px Jacobian)."""
        uvt = self.uv[uv_name][hit.tri]
        uv0 = hit.bary @ uvt
        juv = uvt.T @ hit.jb
        return uv0, juv * np.array([[W], [H]], dtype=np.float64)

"""Smoke test of the multi_paint_gpu extension with Blender's Python (no bpy needed)."""
import os
import sys
import time

import numpy as np

# Import the engine that build_gpu_addon.ps1 placed inside the add-on.
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "multi_paint_gpu_addon"))
import multi_paint_gpu as mpg  # noqa: E402

e = mpg.Engine()
print("adapter:", e.adapter_info(), "| max image MB:", e.max_image_bytes() // 2**20, "| version", mpg.__version__)

H = W = 256
img = np.zeros((H, W, 4), np.float32)
img[..., 3] = 1.0
e.add_layer("a", img, False)
img2 = img.copy()
e.add_layer("b", img2, True)
assert e.layer_size("a") == (W, H)

e.begin_stroke("PAINT", ["a", "b"], hardness=0.5, color=(1.0, 0.5, 0.0))
for i in range(50):
    for k in ("a", "b"):
        e.dab(k, 0.2 + 0.6 * i / 49, 0.5, 1.0, 0.0, 0.0, 1.0, 20.0, 1.0, 0.0)
t = time.perf_counter()
n = e.process()
e.end_stroke()
print(f"processed {n} dabs in {1000 * (time.perf_counter() - t):.1f} ms")
assert sorted(e.dirty_keys()) == ["a", "b"]
box = e.flush("a", img)
print("dirty box", box)
assert img[128, 128, 0] > 0.99 and img[128, 128, 1] > 0.49, img[128, 128]
assert e.flush("a", img) is None
e.flush("b", img2)
lin = ((0.5 + 0.055) / 1.055) ** 2.4
assert abs(img2[128, 128, 1] - lin) < 1e-3, img2[128, 128]

e.begin_stroke("CLONE", ["a"], hardness=1.0)
e.dab_clone("a", 0.5, 0.2, 1.0, 0.0, 0.0, 1.0, 15.0, 1.0, 0.0, "a", 0.5, 0.5, 0.0)
e.end_stroke()
e.flush("a", img)
assert img[int(0.2 * H), 128, 0] > 0.9, img[int(0.2 * H), 128]
# Heal matches the cloned pixels to the (black) surroundings -> much darker.
e.begin_stroke("CLONE", ["a"], hardness=1.0, heal=True, pad=6.0)
e.dab_clone("a", 0.5, 0.8, 1.0, 0.0, 0.0, 1.0, 15.0, 1.0, 0.0, "a", 0.5, 0.5, 0.0)
e.end_stroke()
e.flush("a", img)
assert img[int(0.8 * H), 128, 0] < 0.5, img[int(0.8 * H), 128]

e.begin_stroke("INPAINT", ["a"])
e.dab("a", 0.5, 0.5, 1.0, 0.0, 0.0, 1.0, 12.0)
e.process()
e.finish_inpaint(method="DIFFUSION")
e.end_stroke()
assert e.undo_count() == 4
assert e.undo_peek() == ["a"]
assert e.undo() == ["a"]
assert e.undo() == ["a"]
assert e.undo(redo=True) == ["a"]
e.flush("a", img)

tip = np.ones((16, 16), np.float32)
e.set_tip(tip)
e.set_tip(None)
e.remove_layer("b")
assert not e.has_layer("b")
print("OK")

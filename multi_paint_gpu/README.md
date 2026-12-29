# Multi-Paint GPU

GPU version of the Multi-Paint Blender add-on: paint, clone, path-clone, heal
and content-aware inpaint on **many texture layers at once** - every selected
Image Texture node of the active material receives the same stroke.

All pixel work runs on the GPU through a Rust engine (`multi_paint_gpu/`,
[wgpu](https://wgpu.rs) compute shaders, Vulkan/DX12/Metal) exposed to Blender
as a Python extension module. The Blender extension (`multi_paint_gpu_addon/`)
only does input handling, mesh ray casting and the UI.

```
multi_paint_gpu/          Rust crate (cdylib + rlib)
  src/engine.rs           layers, stroke batching, readback, tile undo
  src/brush.rs            footprint geometry, dab uniform
  src/inpaint.rs          diffusion + PatchMatch/EM driver
  src/shaders/dab.wgsl    paint / clone / heal / mask dabs, tile backup
  src/shaders/inpaint.wgsl
  src/python.rs           PyO3 bindings (module `multi_paint_gpu`)
  tests/                  GPU tests (cargo), Python smoke test, Blender headless test
multi_paint_gpu_addon/    Blender extension (frontend)
  backend.py              loads the .pyd, owns the Engine singleton
  session.py              Blender images <-> GPU layers, flush, undo
  painter.py              stroke logic: spacing, rake, clone/path state, dab dispatch
  operators.py / ui.py / props.py / overlay.py / geometry.py
build_gpu_addon.ps1       build + package script
```

## Features

| Tool | What the GPU does |
|------|-------------------|
| Paint | Soft/hard round or alpha-textured, rotated/elliptic dabs with 8 blend modes; per-stroke coverage cap so overlapping dabs never exceed the strength |
| Clone | Bilinear, wrap-around sampling from each layer's own source (or the active layer for all), aligned or not |
| Path Clone | Clone along a drawn source path (loop / ping-pong, follow direction with source rotation) |
| Heal | Membrane-style colour/lighting match: low-frequency difference measured on the ring around the brush, smoothed on a coarse grid, added to the clone |
| Inpaint | Content-aware fill: multi-scale diffusion or PatchMatch + EM voting, independent per layer or with a correspondence shared by all layers (keeps maps aligned) |
| Undo | Tile-based (64x64) undo/redo for whole strokes across all layers, bounded by step count / memory |

Pixel data stays on the GPU during a stroke; only the dirty rows are read
back (rate limited) and uploaded to Blender for the viewport preview.

## Requirements

* Windows x64, a Vulkan or DX12 capable GPU (tested: RTX 5060, Vulkan).
* Blender 4.2+ (the module is built for the Python 3.11+ stable ABI; Blender
  5.x ships Python 3.13).
* To build: Rust (`winget install Rustlang.Rustup`) and Visual Studio Build Tools.

## Build and install

```powershell
# build the engine and copy multi_paint_gpu.pyd into multi_paint_gpu_addon/
.\build_gpu_addon.ps1

# also run the GPU tests, package the extension zip into dist\ and install it
.\build_gpu_addon.ps1 -Test -Package -Install -Blender "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
```

Without `-Install`, install `dist\multi_paint_gpu-<version>.zip` from
*Preferences > Get Extensions > Install from Disk*. The panel is in the 3D
Viewport sidebar (N) under **Multi-Paint**.

Add-on preferences: prefer discrete GPU, undo step / memory limits.

## Usage

1. Select the Image Texture nodes to paint on (or choose *All Image Nodes*).
2. *Start Painting*. LMB paints, `[`/`]` change the radius, Ctrl+Z / Ctrl+Shift+Z
   undo/redo, Esc/Enter finishes.
3. Clone: Ctrl+Click sets the source point. Path Clone: Ctrl+Drag draws the
   source path. Inpaint: paint the area to replace; it is filled when the
   stroke ends.
4. *Save Modified Layers* writes/packs the images.

## Tests

```powershell
cd multi_paint_gpu
cargo test --no-default-features -- --test-threads=1       # Rust engine on the GPU
# Python module with Blender's interpreter
& "C:\Program Files\Blender Foundation\Blender 5.2\5.2\python\bin\python.exe" tests\smoke_python.py
# add-on + engine inside Blender (headless)
& "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" --background --python tests\blender_headless.py
```

## Engine API (Python)

```python
import multi_paint_gpu as mpg
e = mpg.Engine(high_performance=True)
e.add_layer("key", pixels_hxwx4_float32, linear=False)
e.begin_stroke("PAINT", ["key"], hardness=0.5, color=(1, .5, 0), blend="MIX")
e.dab("key", u, v, j00, j01, j10, j11, radius, strength, angle)     # or dab_clone(...)
e.process(); e.end_stroke()
box = e.flush("key", pixels)        # copies changed rows back, returns (x0, y0, x1, y1)
e.undo(); e.undo(redo=True)
```

`j*` is the 2x2 screen-pixel to texture-pixel Jacobian at the dab centre (the
add-on derives it from the mesh hit), so brushes keep their screen-space size
and shape on any UV layout. For `INPAINT` strokes call `finish_inpaint(...)`
before `end_stroke()`.

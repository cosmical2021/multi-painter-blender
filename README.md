# multi-painter-blender
simultaneous multi layer painting for blender

Still very buggy and under development.
use at your own risk

## Versions

* `multi_paint_gpu/` + `multi_paint_gpu_addon/` - **Multi-Paint GPU**: Rust/wgpu
  compute engine (paint, clone, path clone, heal, inpaint, undo on the GPU) with
  a Blender extension frontend. See [multi_paint_gpu/README.md](multi_paint_gpu/README.md);
  build with `build_gpu_addon.ps1`.
* `multi_paint-2.1/` - previous pure Python/numpy version of the same add-on.
* Older zips / scripts - earlier experiments.

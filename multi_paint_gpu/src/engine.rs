//! Core paint engine: layers on the GPU, stroke/dab batching, readback and undo.

use std::collections::HashMap;

use crate::brush::{self, Bbox, DabUniform, Footprint, MODE_CLONE, MODE_MASK, MODE_PAINT};
use crate::gpu::{self, GpuError, Gpu, GrowBuffer, Result, TILE, UNIFORM_STRIDE};
use crate::tip::Tip;

const TILE2: u64 = (TILE * TILE) as u64;
const TILE_BYTES: u64 = TILE2 * 16;
/// Pools bigger than this are freed after a stroke (they are re-created on demand).
const POOL_KEEP_BYTES: u64 = 64 * 1024 * 1024;
pub const INPAINT_TINT: [f32; 4] = [1.0, 0.0, 0.6, 1.0];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tool {
    Paint,
    Clone,
    PathClone,
    Inpaint,
}

impl Tool {
    pub fn parse(s: &str) -> Result<Tool> {
        Ok(match s {
            "PAINT" => Tool::Paint,
            "CLONE" => Tool::Clone,
            "PATH_CLONE" => Tool::PathClone,
            "INPAINT" => Tool::Inpaint,
            _ => return Err(GpuError(format!("Unknown tool {s:?}"))),
        })
    }
}

/// Brush settings that stay constant during one stroke.
#[derive(Clone, Debug)]
pub struct Brush {
    pub hardness: f32,
    pub roundness: f32,
    /// Multiply the alpha texture with the round falloff (otherwise square tip).
    pub tip_falloff: bool,
    /// Extra texels around the brush (heal ring width).
    pub pad: f32,
    pub color: [f32; 3],
    pub blend: u32,
    pub heal: bool,
}

impl Default for Brush {
    fn default() -> Self {
        Brush { hardness: 0.5, roundness: 1.0, tip_falloff: true, pad: 0.0, color: [1.0; 3], blend: 0, heal: false }
    }
}

/// Per-dab geometry (differs per layer because of UV maps and image sizes).
#[derive(Clone, Copy, Debug)]
pub struct DabGeom {
    pub uv: [f64; 2],
    /// Row-major 2x2 screen-pixel -> texture-pixel Jacobian.
    pub jpx: [f64; 4],
    pub radius: f64,
    pub strength: f64,
    /// Brush rotation in screen space (radians).
    pub angle: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct CloneGeom {
    pub src_layer: usize,
    pub src_uv: [f64; 2],
    /// Rotation applied to the source offsets (path clone "follow direction").
    pub src_angle: f64,
}

pub struct Layer {
    pub key: String,
    pub w: u32,
    pub h: u32,
    pub linear: bool,
    pub pix: wgpu::Buffer,
    pub mask: wgpu::Buffer,
    pub orig: Option<wgpu::Buffer>,
    pub dirty: Option<Bbox>,
    // stroke state
    pub touched: HashMap<(u32, u32), u32>,
    pub pool: Option<wgpu::Buffer>,
    pub pool_slots: u32,
    pub pool_used: u32,
    pub stroke_bbox: Option<Bbox>,
}

impl Layer {
    pub fn tiles_x(&self) -> u32 {
        self.w.div_ceil(TILE)
    }
    pub fn tiles_y(&self) -> u32 {
        self.h.div_ceil(TILE)
    }
}

pub struct Stroke {
    pub tool: Tool,
    pub layers: Vec<usize>,
    pub brush: Brush,
}

struct DabOp {
    layer: usize,
    src: Option<usize>,
    uni: DabUniform,
    tiles: Vec<[u32; 4]>,
    heal_passes: bool,
}

pub struct UndoLayer {
    pub key: String,
    pub w: u32,
    pub h: u32,
    pub tiles: Vec<(u32, u32)>,
    /// `tiles.len() * TILE * TILE * 4` floats, tile-major.
    pub data: Vec<f32>,
}

pub struct UndoStep {
    pub layers: Vec<UndoLayer>,
}

impl UndoStep {
    fn bytes(&self) -> usize {
        self.layers.iter().map(|l| l.data.len() * 4).sum()
    }
}

pub struct UndoStack {
    pub undo: Vec<UndoStep>,
    pub redo: Vec<UndoStep>,
    pub max_steps: usize,
    pub max_bytes: usize,
}

impl UndoStack {
    fn push(&mut self, step: UndoStep) {
        if step.layers.is_empty() {
            return;
        }
        self.undo.push(step);
        self.redo.clear();
        let mut total: usize = self.undo.iter().map(|s| s.bytes()).sum();
        while !self.undo.is_empty() && (self.undo.len() > self.max_steps || total > self.max_bytes) {
            total -= self.undo.remove(0).bytes();
        }
    }
}

struct Pipelines {
    layout: wgpu::BindGroupLayout,
    heal_grid: wgpu::ComputePipeline,
    blur_rows: wgpu::ComputePipeline,
    blur_cols: wgpu::ComputePipeline,
    dab_main: wgpu::ComputePipeline,
    dab_apply: wgpu::ComputePipeline,
    backup_tiles: wgpu::ComputePipeline,
    restore_tiles: wgpu::ComputePipeline,
}

impl Pipelines {
    fn new(gpu: &Gpu) -> Result<Pipelines> {
        use gpu::{layout_entry, storage_ro, storage_rw, uniform_dynamic};
        let layout = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dab layout"),
            entries: &[
                layout_entry(0, uniform_dynamic()),
                layout_entry(1, storage_rw()),
                layout_entry(2, storage_rw()),
                layout_entry(3, storage_ro()),
                layout_entry(4, storage_ro()),
                layout_entry(5, storage_rw()),
                layout_entry(6, storage_rw()),
                layout_entry(7, storage_rw()),
                layout_entry(8, storage_ro()),
                layout_entry(9, storage_rw()),
                layout_entry(
                    10,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                layout_entry(11, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
            ],
        });
        let pl = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("dab pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = gpu.shader("dab.wgsl", include_str!("shaders/dab.wgsl"))?;
        let mk = |entry: &str| gpu.pipeline(entry, &pl, &module, entry);
        Ok(Pipelines {
            heal_grid: mk("heal_grid"),
            blur_rows: mk("blur_rows"),
            blur_cols: mk("blur_cols"),
            dab_main: mk("dab_main"),
            dab_apply: mk("dab_apply"),
            backup_tiles: mk("backup_tiles"),
            restore_tiles: mk("restore_tiles"),
            layout,
        })
    }
}

/// Per-frame scratch buffers shared by all dabs of one `process()` call.
struct Frame {
    uniforms: wgpu::Buffer,
    uniforms_cap: u64,
    tiles: GrowBuffer,
    out: GrowBuffer,
    grid_a: wgpu::Buffer,
    grid_b: wgpu::Buffer,
}

pub struct Engine {
    pub gpu: Gpu,
    pipes: Pipelines,
    pub(crate) inpaint: crate::inpaint::InpaintPipes,
    layers: Vec<Option<Layer>>,
    index: HashMap<String, usize>,
    tip: Tip,
    sampler: wgpu::Sampler,
    dummy: wgpu::Buffer,
    frame: Frame,
    bg_cache: HashMap<(usize, Option<usize>), wgpu::BindGroup>,
    stroke: Option<Stroke>,
    ops: Vec<DabOp>,
    staging: Option<(wgpu::Buffer, u64)>,
    pub undo: UndoStack,
}

impl Engine {
    pub fn new(high_performance: bool) -> Result<Engine> {
        let gpu = Gpu::new(high_performance)?;
        let pipes = Pipelines::new(&gpu)?;
        let inpaint = crate::inpaint::InpaintPipes::new(&gpu)?;
        let tip = Tip::default_tip(&gpu);
        let sampler = crate::tip::sampler(&gpu);
        let dummy = gpu.storage("dummy", 256);
        let frame = Frame {
            uniforms: gpu.uniform("dab uniforms", UNIFORM_STRIDE * 64),
            uniforms_cap: UNIFORM_STRIDE * 64,
            tiles: GrowBuffer::new(&gpu, "tile list", 16 * 1024),
            out: GrowBuffer::new(&gpu, "dab out", 1024 * 1024),
            grid_a: gpu.storage("heal grid a", (2 * brush::GRID_CAP * 16) as u64),
            grid_b: gpu.storage("heal grid b", (2 * brush::GRID_CAP * 16) as u64),
        };
        Ok(Engine {
            gpu,
            pipes,
            inpaint,
            layers: Vec::new(),
            index: HashMap::new(),
            tip,
            sampler,
            dummy,
            frame,
            bg_cache: HashMap::new(),
            stroke: None,
            ops: Vec::new(),
            staging: None,
            undo: UndoStack { undo: Vec::new(), redo: Vec::new(), max_steps: 64, max_bytes: 1024 * 1024 * 1024 },
        })
    }

    // -- layers ------------------------------------------------------------

    pub fn layer_id(&self, key: &str) -> Option<usize> {
        self.index.get(key).copied()
    }

    pub fn layer(&self, id: usize) -> Result<&Layer> {
        self.layers.get(id).and_then(|l| l.as_ref()).ok_or_else(|| GpuError(format!("Invalid layer id {id}")))
    }

    fn layer_mut(&mut self, id: usize) -> Result<&mut Layer> {
        self.layers.get_mut(id).and_then(|l| l.as_mut()).ok_or_else(|| GpuError(format!("Invalid layer id {id}")))
    }

    pub fn layer_size(&self, id: usize) -> Result<(u32, u32)> {
        let l = self.layer(id)?;
        Ok((l.w, l.h))
    }

    pub fn layer_keys(&self) -> Vec<String> {
        self.index.keys().cloned().collect()
    }

    /// Upload an RGBA float image (row-major, `w*h*4` values). Replaces a layer
    /// with the same key.
    pub fn add_layer(&mut self, key: &str, w: u32, h: u32, pixels: &[f32], linear: bool) -> Result<usize> {
        if self.stroke.is_some() {
            return Err("Cannot add layers during a stroke".into());
        }
        if w == 0 || h == 0 || pixels.len() != (w as usize) * (h as usize) * 4 {
            return Err(GpuError(format!("Pixel data does not match {w}x{h}x4")));
        }
        let bytes = (w as u64) * (h as u64) * 16;
        self.gpu.check_buffer_size(bytes, &format!("Image {key} ({w}x{h})"))?;
        if let Some(&id) = self.index.get(key) {
            self.remove_layer(id);
        }
        let pix = self.gpu.storage_init(&format!("pix {key}"), bytemuck::cast_slice(pixels));
        let mask = self.gpu.storage(&format!("mask {key}"), (w as u64) * (h as u64) * 4);
        let layer = Layer {
            key: key.to_string(),
            w,
            h,
            linear,
            pix,
            mask,
            orig: None,
            dirty: None,
            touched: HashMap::new(),
            pool: None,
            pool_slots: 0,
            pool_used: 0,
            stroke_bbox: None,
        };
        let id = match self.layers.iter().position(|l| l.is_none()) {
            Some(i) => {
                self.layers[i] = Some(layer);
                i
            }
            None => {
                self.layers.push(Some(layer));
                self.layers.len() - 1
            }
        };
        self.index.insert(key.to_string(), id);
        self.bg_cache.clear();
        Ok(id)
    }

    pub fn remove_layer(&mut self, id: usize) {
        if let Some(Some(l)) = self.layers.get(id) {
            self.index.remove(&l.key);
            self.layers[id] = None;
            self.bg_cache.clear();
        }
    }

    pub fn clear_layers(&mut self) {
        self.layers.clear();
        self.index.clear();
        self.bg_cache.clear();
    }

    pub fn dirty_layers(&self) -> Vec<usize> {
        self.layers
            .iter()
            .enumerate()
            .filter_map(|(i, l)| l.as_ref().filter(|l| l.dirty.is_some()).map(|_| i))
            .collect()
    }

    pub fn mark_dirty(&mut self, id: usize, b: Bbox) -> Result<()> {
        let l = self.layer_mut(id)?;
        l.dirty = Some(Bbox::union(l.dirty, b));
        Ok(())
    }

    fn staging(&mut self, bytes: u64) -> &wgpu::Buffer {
        let need = !matches!(&self.staging, Some((_, cap)) if *cap >= bytes);
        if need {
            let cap = bytes.max(1024 * 1024);
            self.staging = Some((self.gpu.staging(cap), cap));
        }
        &self.staging.as_ref().unwrap().0
    }

    /// Read the dirty rows of a layer into `out` (`w*h*4` floats) and clear
    /// the dirty flag. Returns the dirty box.
    pub fn flush(&mut self, id: usize, out: &mut [f32]) -> Result<Option<Bbox>> {
        let (w, h, dirty) = {
            let l = self.layer(id)?;
            (l.w, l.h, l.dirty)
        };
        if out.len() != (w as usize) * (h as usize) * 4 {
            return Err(GpuError(format!("Output buffer does not match {w}x{h}x4")));
        }
        let Some(b) = dirty else { return Ok(None) };
        let rows = (b.y1 - b.y0) as u64;
        let bytes = rows * w as u64 * 16;
        let staging = self.staging(bytes);
        // Borrow juggling: take the staging buffer out while reading.
        let staging = staging.clone();
        let l = self.layer(id)?;
        let data = self.gpu.read_f32(&l.pix, b.y0 as u64 * w as u64 * 16, (rows * w as u64 * 4) as usize, &staging)?;
        let start = b.y0 as usize * w as usize * 4;
        out[start..start + data.len()].copy_from_slice(&data);
        self.layer_mut(id)?.dirty = None;
        Ok(Some(b))
    }

    /// Read back a whole layer (tests / debugging).
    pub fn read_layer(&mut self, id: usize) -> Result<Vec<f32>> {
        let (w, h) = self.layer_size(id)?;
        let bytes = w as u64 * h as u64 * 16;
        let staging = self.staging(bytes).clone();
        let l = self.layer(id)?;
        self.gpu.read_f32(&l.pix, 0, (w * h * 4) as usize, &staging)
    }

    // -- brush tip ---------------------------------------------------------

    pub fn set_tip(&mut self, tip: Option<(u32, u32, &[f32])>) -> Result<()> {
        self.tip = match tip {
            None => Tip::default_tip(&self.gpu),
            Some((w, h, a)) => {
                if w == 0 || h == 0 || a.len() != (w * h) as usize {
                    return Err("Tip alpha does not match its size".into());
                }
                if w > self.gpu.limits.max_texture_dimension_2d || h > self.gpu.limits.max_texture_dimension_2d {
                    return Err("Tip alpha image is too large for this GPU".into());
                }
                Tip::new(&self.gpu, w, h, a)
            }
        };
        self.bg_cache.clear();
        Ok(())
    }

    // -- strokes -----------------------------------------------------------

    pub fn in_stroke(&self) -> bool {
        self.stroke.is_some()
    }

    pub fn stroke_layers(&self) -> Vec<usize> {
        self.stroke.as_ref().map(|s| s.layers.clone()).unwrap_or_default()
    }

    pub fn begin_stroke(&mut self, tool: Tool, layers: &[usize], brush: Brush) -> Result<()> {
        if self.stroke.is_some() {
            return Err("A stroke is already in progress".into());
        }
        let mut enc = self.gpu.encoder();
        for &id in layers {
            let keep_orig = tool == Tool::Inpaint;
            let (w, h) = self.layer_size(id)?;
            let bytes = w as u64 * h as u64 * 16;
            let orig = if keep_orig { Some(self.gpu.storage(&format!("orig {id}"), bytes)) } else { None };
            let l = self.layer_mut(id)?;
            l.touched.clear();
            l.pool_used = 0;
            l.stroke_bbox = None;
            enc.clear_buffer(&l.mask, 0, None);
            if let Some(o) = &orig {
                enc.copy_buffer_to_buffer(&l.pix, 0, o, 0, bytes);
            }
            l.orig = orig;
        }
        self.gpu.submit(enc);
        self.bg_cache.clear();
        self.stroke = Some(Stroke { tool, layers: layers.to_vec(), brush });
        Ok(())
    }

    /// Queue one dab on one layer. Returns false when the dab is degenerate.
    pub fn queue_dab(&mut self, id: usize, g: &DabGeom, clone: Option<&CloneGeom>) -> Result<bool> {
        let stroke = self.stroke.as_ref().ok_or_else(|| GpuError("No stroke in progress".into()))?;
        if !stroke.layers.contains(&id) {
            return Err("Layer is not part of the current stroke".into());
        }
        let brush = stroke.brush.clone();
        let tool = stroke.tool;
        let use_tip = !self.tip.is_default;
        let square = use_tip && !brush.tip_falloff;
        let (w, h, linear) = {
            let l = self.layer(id)?;
            (l.w, l.h, l.linear)
        };
        let pad = if brush.heal && matches!(tool, Tool::Clone | Tool::PathClone) { brush.pad as f64 } else { 0.0 };
        let Some(fp) = brush::compute_footprint(w, h, g.uv, g.jpx, g.radius, pad, square) else {
            return Ok(false);
        };
        let roundness = (brush.roundness as f64).clamp(0.01, 1.0);
        let mut uni = DabUniform {
            x0: fp.x0,
            y0: fp.y0,
            nx: fp.nx,
            ny: fp.ny,
            w,
            h,
            cx: fp.cx,
            cy: fp.cy,
            i00: fp.inv[0],
            i01: fp.inv[1],
            i10: fp.inv[2],
            i11: fp.inv[3],
            cos_a: g.angle.cos() as f32,
            sin_a: g.angle.sin() as f32,
            inv_rx: (1.0 / g.radius) as f32,
            inv_ry: (1.0 / (g.radius * roundness)) as f32,
            hardness: brush.hardness,
            strength: g.strength as f32,
            square: square as u32,
            use_tip: use_tip as u32,
            tip_lod: self.tip.lod(2.0 * fp.ext),
            blend: brush.blend,
            tint: INPAINT_TINT,
            ..Default::default()
        };
        let mut src = None;
        let mut heal_passes = false;
        match tool {
            Tool::Paint => {
                uni.mode = MODE_PAINT;
                let c = brush.color;
                let c = if linear { c.map(brush::srgb_to_linear) } else { c };
                uni.color = [c[0], c[1], c[2], 1.0];
            }
            Tool::Inpaint => {
                uni.mode = MODE_MASK;
            }
            Tool::Clone | Tool::PathClone => {
                let cg = clone.ok_or_else(|| GpuError("Clone dab needs a clone source".into()))?;
                let (sw, sh) = self.layer_size(cg.src_layer)?;
                uni.mode = MODE_CLONE;
                uni.src_w = sw;
                uni.src_h = sh;
                uni.src_sx = sw as f32 / w as f32;
                uni.src_sy = sh as f32 / h as f32;
                uni.src_cx = (cg.src_uv[0] * sw as f64 - 0.5) as f32;
                uni.src_cy = (cg.src_uv[1] * sh as f64 - 0.5) as f32;
                uni.src_cos = cg.src_angle.cos() as f32;
                uni.src_sin = cg.src_angle.sin() as f32;
                if cg.src_layer == id {
                    uni.src_self = 1;
                } else {
                    src = Some(cg.src_layer);
                }
                if brush.heal && let Some((f, gw, gh, r)) = brush::heal_grid(&fp) {
                    uni.heal = 1;
                    uni.grid_f = f;
                    uni.grid_w = gw;
                    uni.grid_h = gh;
                    uni.blur_r = r;
                    heal_passes = true;
                }
            }
        }
        let tiles = self.touch_tiles(id, &fp)?;
        uni.tile_count = tiles.len() as u32;
        self.ops.push(DabOp { layer: id, src, uni, tiles, heal_passes });
        Ok(true)
    }

    /// Register the tiles of a footprint for undo; returns the newly touched ones.
    fn touch_tiles(&mut self, id: usize, fp: &Footprint) -> Result<Vec<[u32; 4]>> {
        let l = self.layer_mut(id)?;
        let b = fp.clamped_bbox(l.w, l.h);
        l.stroke_bbox = Some(Bbox::union(l.stroke_bbox, b));
        l.dirty = Some(Bbox::union(l.dirty, b));
        let mut new = Vec::new();
        let tx0 = b.x0 as u32 / TILE;
        let tx1 = (b.x1 as u32 - 1) / TILE;
        let ty0 = b.y0 as u32 / TILE;
        let ty1 = (b.y1 as u32 - 1) / TILE;
        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                if !l.touched.contains_key(&(tx, ty)) {
                    let slot = l.pool_used;
                    l.pool_used += 1;
                    l.touched.insert((tx, ty), slot);
                    new.push([tx, ty, slot, 0]);
                }
            }
        }
        Ok(new)
    }

    pub fn pending(&self) -> usize {
        self.ops.len()
    }

    /// Execute all queued dabs in order.
    pub fn process(&mut self) -> Result<usize> {
        if self.ops.is_empty() {
            return Ok(0);
        }
        let ops = std::mem::take(&mut self.ops);
        let n = ops.len();

        // 1. Allocation phase (no encoding yet so bind groups see final buffers).
        let uni_bytes = n as u64 * UNIFORM_STRIDE;
        if uni_bytes > self.frame.uniforms_cap {
            let cap = uni_bytes.max(self.frame.uniforms_cap * 2);
            self.frame.uniforms = self.gpu.uniform("dab uniforms", cap);
            self.frame.uniforms_cap = cap;
            self.bg_cache.clear();
        }
        let tile_total: usize = ops.iter().map(|o| o.tiles.len()).sum();
        if self.frame.tiles.ensure(&self.gpu, (tile_total.max(1) * 16) as u64) {
            self.bg_cache.clear();
        }
        let out_max = ops.iter().map(|o| o.uni.nx as u64 * o.uni.ny as u64 * 16).max().unwrap_or(16);
        if self.frame.out.ensure(&self.gpu, out_max) {
            self.bg_cache.clear();
        }
        let mut pool_copies: Vec<(wgpu::Buffer, wgpu::Buffer, u64)> = Vec::new();
        let mut layer_ids: Vec<usize> = ops.iter().map(|o| o.layer).collect();
        layer_ids.sort_unstable();
        layer_ids.dedup();
        for &id in &layer_ids {
            let (used, old_slots) = {
                let l = self.layer(id)?;
                (l.pool_used, l.pool_slots)
            };
            if used > old_slots {
                let slots = used.max(old_slots * 2).max(16);
                let new = self.gpu.storage(&format!("undo pool {id}"), slots as u64 * TILE_BYTES);
                let l = self.layer_mut(id)?;
                if let Some(old) = l.pool.take() {
                    pool_copies.push((old, new.clone(), old_slots as u64 * TILE_BYTES));
                }
                l.pool = Some(new);
                l.pool_slots = slots;
                self.bg_cache.clear();
            }
        }

        // 2. Upload uniforms and the tile list.
        let mut uni_data = vec![0u8; uni_bytes as usize];
        let mut tile_data: Vec<[u32; 4]> = Vec::with_capacity(tile_total);
        for (i, op) in ops.iter().enumerate() {
            let mut u = op.uni;
            u.tile_base = tile_data.len() as u32;
            tile_data.extend_from_slice(&op.tiles);
            let off = i * UNIFORM_STRIDE as usize;
            uni_data[off..off + std::mem::size_of::<DabUniform>()].copy_from_slice(bytemuck::bytes_of(&u));
        }
        self.gpu.queue.write_buffer(&self.frame.uniforms, 0, &uni_data);
        if !tile_data.is_empty() {
            self.gpu.queue.write_buffer(&self.frame.tiles.buf, 0, bytemuck::cast_slice(&tile_data));
        }

        // 3. Encode.
        let mut enc = self.gpu.encoder();
        for (old, new, bytes) in &pool_copies {
            if *bytes > 0 {
                enc.copy_buffer_to_buffer(old, 0, new, 0, *bytes);
            }
        }
        for (i, op) in ops.iter().enumerate() {
            let bg = self.bind_group(op.layer, op.src)?;
            let offset = (i as u64 * UNIFORM_STRIDE) as u32;
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_bind_group(0, &bg, &[offset]);
            if !op.tiles.is_empty() {
                pass.set_pipeline(&self.pipes.backup_tiles);
                pass.dispatch_workgroups(gpu::groups_1d(op.tiles.len() as u32 * TILE * TILE, 256), 1, 1);
            }
            if op.heal_passes {
                let gx = gpu::groups_1d(op.uni.grid_w, 8);
                let gy = gpu::groups_1d(op.uni.grid_h, 8);
                pass.set_pipeline(&self.pipes.heal_grid);
                pass.dispatch_workgroups(gx, gy, 1);
                for _ in 0..2 {
                    pass.set_pipeline(&self.pipes.blur_rows);
                    pass.dispatch_workgroups(gx, gy, 2);
                    pass.set_pipeline(&self.pipes.blur_cols);
                    pass.dispatch_workgroups(gx, gy, 2);
                }
            }
            let dx = gpu::groups_1d(op.uni.nx, 16);
            let dy = gpu::groups_1d(op.uni.ny, 16);
            pass.set_pipeline(&self.pipes.dab_main);
            pass.dispatch_workgroups(dx, dy, 1);
            pass.set_pipeline(&self.pipes.dab_apply);
            pass.dispatch_workgroups(dx, dy, 1);
        }
        self.gpu.submit(enc);
        Ok(n)
    }

    fn bind_group(&mut self, id: usize, src: Option<usize>) -> Result<wgpu::BindGroup> {
        if let Some(bg) = self.bg_cache.get(&(id, src)) {
            return Ok(bg.clone());
        }
        let l = self.layer(id)?;
        let src_buf = match src {
            Some(s) => &self.layer(s)?.pix,
            None => &self.dummy,
        };
        let entries = [
            gpu::bind_uniform_range(0, &self.frame.uniforms, std::mem::size_of::<DabUniform>() as u64),
            gpu::bind_buf(1, &l.pix),
            gpu::bind_buf(2, &l.mask),
            gpu::bind_buf(3, l.orig.as_ref().unwrap_or(&self.dummy)),
            gpu::bind_buf(4, src_buf),
            gpu::bind_buf(5, &self.frame.out.buf),
            gpu::bind_buf(6, &self.frame.grid_a),
            gpu::bind_buf(7, &self.frame.grid_b),
            gpu::bind_buf(8, &self.frame.tiles.buf),
            gpu::bind_buf(9, l.pool.as_ref().unwrap_or(&self.dummy)),
            wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(&self.tip.view) },
            wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::Sampler(&self.sampler) },
        ];
        let bg = self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dab bind group"),
            layout: &self.pipes.layout,
            entries: &entries,
        });
        self.bg_cache.insert((id, src), bg.clone());
        Ok(bg)
    }

    /// Finish the stroke: flush pending dabs, store the undo step, free stroke state.
    pub fn end_stroke(&mut self) -> Result<()> {
        self.process()?;
        let Some(stroke) = self.stroke.take() else { return Ok(()) };
        let mut step = UndoStep { layers: Vec::new() };
        for &id in &stroke.layers {
            let (key, w, h, ntiles, tiles) = {
                let l = self.layer(id)?;
                let mut tiles: Vec<(u32, (u32, u32))> = l.touched.iter().map(|(&t, &s)| (s, t)).collect();
                tiles.sort_unstable();
                (l.key.clone(), l.w, l.h, l.pool_used, tiles.into_iter().map(|(_, t)| t).collect::<Vec<_>>())
            };
            if ntiles > 0 {
                let bytes = ntiles as u64 * TILE_BYTES;
                let staging = self.staging(bytes).clone();
                let l = self.layer(id)?;
                let pool = l.pool.as_ref().ok_or_else(|| GpuError("Undo pool missing".into()))?;
                let data = self.gpu.read_f32(pool, 0, (bytes / 4) as usize, &staging)?;
                step.layers.push(UndoLayer { key, w, h, tiles, data });
            }
            let l = self.layer_mut(id)?;
            l.touched.clear();
            l.pool_used = 0;
            l.orig = None;
            l.stroke_bbox = None;
            if l.pool_slots as u64 * TILE_BYTES > POOL_KEEP_BYTES {
                l.pool = None;
                l.pool_slots = 0;
            }
        }
        self.bg_cache.clear();
        self.undo.push(step);
        Ok(())
    }

    /// Abort the stroke without pushing an undo step (pixels stay as painted).
    pub fn cancel_stroke(&mut self) -> Result<()> {
        self.ops.clear();
        if let Some(stroke) = self.stroke.take() {
            for &id in &stroke.layers {
                if let Ok(l) = self.layer_mut(id) {
                    l.touched.clear();
                    l.pool_used = 0;
                    l.orig = None;
                    l.stroke_bbox = None;
                }
            }
            self.bg_cache.clear();
        }
        Ok(())
    }

    pub fn stroke_tool(&self) -> Option<Tool> {
        self.stroke.as_ref().map(|s| s.tool)
    }

    pub fn stroke_bbox(&self, id: usize) -> Result<Option<Bbox>> {
        Ok(self.layer(id)?.stroke_bbox)
    }

    // -- undo ------------------------------------------------------------------

    /// Keys of the layers an undo (or redo) would touch.
    pub fn undo_peek(&self, redo: bool) -> Vec<String> {
        let stack = if redo { &self.undo.redo } else { &self.undo.undo };
        stack.last().map(|s| s.layers.iter().map(|l| l.key.clone()).collect()).unwrap_or_default()
    }

    /// Swap the tiles of the last undo (or redo) step with the images. Layers
    /// of the step that are not loaded are skipped. Returns the ids of the
    /// changed layers.
    pub fn undo(&mut self, redo: bool) -> Result<Vec<usize>> {
        if self.stroke.is_some() {
            return Err("Cannot undo during a stroke".into());
        }
        let Some(mut step) = (if redo { self.undo.redo.pop() } else { self.undo.undo.pop() }) else {
            return Ok(Vec::new());
        };
        let mut changed = Vec::new();
        let mut failed = None;
        for ul in step.layers.iter_mut() {
            match self.swap_tiles(ul) {
                Ok(Some(id)) => changed.push(id),
                Ok(None) => {}
                Err(e) => {
                    failed = Some(e);
                    break;
                }
            }
        }
        if redo {
            self.undo.undo.push(step);
        } else {
            self.undo.redo.push(step);
        }
        match failed {
            Some(e) => Err(e),
            None => Ok(changed),
        }
    }

    fn swap_tiles(&mut self, ul: &mut UndoLayer) -> Result<Option<usize>> {
        // Layers whose image disappeared are skipped (like the numpy add-on did).
        let Some(id) = self.layer_id(&ul.key) else { return Ok(None) };
        let (w, h) = self.layer_size(id)?;
        if (w, h) != (ul.w, ul.h) || ul.tiles.is_empty() {
            return Ok(None);
        }
        let ntiles = ul.tiles.len() as u32;
        let bytes = ntiles as u64 * TILE_BYTES;
        // Make sure the pool and tile list are big enough.
        if self.layer(id)?.pool_slots < ntiles {
            let pool = self.gpu.storage(&format!("undo pool {id}"), bytes);
            let l = self.layer_mut(id)?;
            l.pool = Some(pool);
            l.pool_slots = ntiles;
            self.bg_cache.clear();
        }
        if self.frame.tiles.ensure(&self.gpu, ntiles as u64 * 16) {
            self.bg_cache.clear();
        }
        let tile_data: Vec<[u32; 4]> = ul.tiles.iter().enumerate().map(|(i, &(tx, ty))| [tx, ty, i as u32, 0]).collect();
        self.gpu.queue.write_buffer(&self.frame.tiles.buf, 0, bytemuck::cast_slice(&tile_data));
        let uni = DabUniform { w, h, tile_count: ntiles, ..Default::default() };
        self.gpu.queue.write_buffer(&self.frame.uniforms, 0, bytemuck::bytes_of(&uni));
        let bg = self.bind_group(id, None)?;
        let groups = gpu::groups_1d(ntiles * TILE * TILE, 256);

        // Current pixels -> pool, read them back.
        let mut enc = self.gpu.encoder();
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_bind_group(0, &bg, &[0]);
            pass.set_pipeline(&self.pipes.backup_tiles);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        self.gpu.submit(enc);
        let staging = self.staging(bytes).clone();
        let pool = self.layer(id)?.pool.as_ref().unwrap().clone();
        let current = self.gpu.read_f32(&pool, 0, (bytes / 4) as usize, &staging)?;

        // Stored pixels -> pool -> image.
        self.gpu.queue.write_buffer(&pool, 0, bytemuck::cast_slice(&ul.data));
        let mut enc = self.gpu.encoder();
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_bind_group(0, &bg, &[0]);
            pass.set_pipeline(&self.pipes.restore_tiles);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        self.gpu.submit(enc);
        ul.data = current;

        let mut bbox: Option<Bbox> = None;
        for &(tx, ty) in &ul.tiles {
            let b = Bbox {
                x0: (tx * TILE) as i32,
                y0: (ty * TILE) as i32,
                x1: ((tx + 1) * TILE).min(w) as i32,
                y1: ((ty + 1) * TILE).min(h) as i32,
            };
            bbox = Some(Bbox::union(bbox, b));
        }
        if let Some(b) = bbox {
            self.mark_dirty(id, b)?;
        }
        Ok(Some(id))
    }

    pub fn clear_undo(&mut self) {
        self.undo.undo.clear();
        self.undo.redo.clear();
    }
}

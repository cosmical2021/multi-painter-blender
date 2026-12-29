//! GPU content-aware fill driving `shaders/inpaint.wgsl`.
//!
//! Mirrors the numpy reference: multi-scale diffusion fill, and multi-scale
//! PatchMatch with expectation-maximisation voting. Several layers of the same
//! size can be stacked as planes so one correspondence is shared.

use bytemuck::{Pod, Zeroable};

use crate::brush::Bbox;
use crate::engine::{Engine, Layer};
use crate::gpu::{self, GpuError, Gpu, Result, UNIFORM_STRIDE};

pub const GAMMA: f32 = 1.3;
/// Maximum planes per shared group (accumulator size in `pm_vote`).
pub const MAX_PLANES: usize = 8;
const DIFFUSION_ITERS: u32 = 40;
const ARENA_ENTRIES: usize = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Patch,
    Diffusion,
}

#[derive(Clone, Debug)]
pub struct InpaintParams {
    pub method: Method,
    pub shared: bool,
    pub patch_size: u32,
    pub margin: u32,
    /// Refinement (EM) iterations per scale.
    pub quality: u32,
    pub pm_iters: u32,
    pub ignore_transparent: bool,
    pub seed: u32,
    pub sharpen: bool,
}

impl Default for InpaintParams {
    fn default() -> Self {
        InpaintParams {
            method: Method::Patch,
            shared: false,
            patch_size: 7,
            margin: 0,
            quality: 3,
            pm_iters: 3,
            ignore_transparent: true,
            seed: 0,
            sharpen: true,
        }
    }
}

const FLAG_IGNORE_TRANSPARENT: u32 = 1;
const FLAG_HAS_COARSE: u32 = 2;
const FLAG_UNIFORM_WEIGHTS: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct P {
    w: u32,
    h: u32,
    nl: u32,
    plane: u32,
    sw: u32,
    sh: u32,
    r: u32,
    step: u32,
    x0: i32,
    y0: i32,
    lw: u32,
    lh: u32,
    seed: u32,
    iter: u32,
    nvalid: u32,
    flags: u32,
    scale: f32,
    gamma: f32,
    dir: u32,
    pad: u32,
}

// Binding slots of inpaint.wgsl.
const V0: u32 = 1;
const V1: u32 = 2;
const V2: u32 = 3;
const U0: u32 = 5;
const U1: u32 = 6;
const U2: u32 = 7;
const U3: u32 = 8;
const F0: u32 = 9;
const F1: u32 = 10;
const F2: u32 = 11;
const I0: u32 = 12;
const I1: u32 = 13;
const VL: u32 = 14;
const NSLOTS: u32 = 15;

const ENTRIES: [&str; 15] = [
    "extract",
    "finalize_masks",
    "compose",
    "down",
    "diff_down",
    "diff_mean",
    "diff_up",
    "diff_jacobi",
    "pm_prepare",
    "pm_dist_iter",
    "pm_init",
    "pm_cost",
    "pm_propagate",
    "pm_random",
    "pm_vote",
];

pub struct InpaintPipes {
    layout: wgpu::BindGroupLayout,
    pipelines: Vec<(&'static str, wgpu::ComputePipeline)>,
    dummies: Vec<wgpu::Buffer>,
}

impl InpaintPipes {
    pub fn new(gpu: &Gpu) -> Result<InpaintPipes> {
        let mut entries = vec![gpu::layout_entry(0, gpu::uniform_dynamic())];
        for b in 1..NSLOTS {
            entries.push(gpu::layout_entry(b, if b == VL { gpu::storage_ro() } else { gpu::storage_rw() }));
        }
        let layout = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("inpaint layout"),
            entries: &entries,
        });
        let pl = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("inpaint pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = gpu.shader("inpaint.wgsl", include_str!("shaders/inpaint.wgsl"))?;
        let mut names: Vec<&'static str> = ENTRIES.to_vec();
        names.push("pm_sharpen");
        let pipelines = names.iter().map(|n| (*n, gpu.pipeline(n, &pl, &module, n))).collect();
        let dummies = (0..NSLOTS).map(|i| gpu.storage(&format!("inpaint dummy {i}"), 16)).collect();
        Ok(InpaintPipes { layout, pipelines, dummies })
    }

    fn pipeline(&self, name: &str) -> &wgpu::ComputePipeline {
        &self.pipelines.iter().find(|(n, _)| *n == name).expect("inpaint pipeline").1
    }
}

/// Records dispatches with per-dispatch uniforms into one submission.
struct Batch<'a> {
    gpu: &'a Gpu,
    pipes: &'a InpaintPipes,
    arena: wgpu::Buffer,
    data: Vec<u8>,
    cmds: Vec<(&'static str, wgpu::BindGroup, u32, [u32; 3])>,
}

impl<'a> Batch<'a> {
    fn new(gpu: &'a Gpu, pipes: &'a InpaintPipes) -> Self {
        Batch {
            gpu,
            pipes,
            arena: gpu.uniform("inpaint uniforms", UNIFORM_STRIDE * ARENA_ENTRIES as u64),
            data: Vec::new(),
            cmds: Vec::new(),
        }
    }

    fn run(&mut self, entry: &'static str, binds: &[(u32, &wgpu::Buffer)], p: P, groups: [u32; 3]) {
        if self.cmds.len() >= ARENA_ENTRIES {
            self.flush();
        }
        let mut entries: Vec<wgpu::BindGroupEntry> =
            vec![gpu::bind_uniform_range(0, &self.arena, std::mem::size_of::<P>() as u64)];
        for slot in 1..NSLOTS {
            let buf = binds.iter().find(|(s, _)| *s == slot).map(|(_, b)| *b).unwrap_or(&self.pipes.dummies[slot as usize]);
            entries.push(gpu::bind_buf(slot, buf));
        }
        let bg = self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(entry),
            layout: &self.pipes.layout,
            entries: &entries,
        });
        let offset = self.data.len() as u32;
        self.data.extend_from_slice(bytemuck::bytes_of(&p));
        self.data.resize(self.data.len() + (UNIFORM_STRIDE as usize - std::mem::size_of::<P>()), 0);
        self.cmds.push((entry, bg, offset, groups));
    }

    fn flush(&mut self) {
        if self.cmds.is_empty() {
            return;
        }
        self.gpu.queue.write_buffer(&self.arena, 0, &self.data);
        let mut enc = self.gpu.encoder();
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            for (entry, bg, offset, groups) in &self.cmds {
                pass.set_pipeline(self.pipes.pipeline(entry));
                pass.set_bind_group(0, bg, &[*offset]);
                pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
            }
        }
        self.gpu.submit(enc);
        self.cmds.clear();
        self.data.clear();
    }
}

fn groups2d(w: u32, h: u32) -> [u32; 3] {
    [gpu::groups_1d(w, 16), gpu::groups_1d(h, 16), 1]
}

/// One pyramid level of the crop.
struct Level {
    w: u32,
    h: u32,
    img: [wgpu::Buffer; 2],
    cur: usize,
    hole: wgpu::Buffer,
    ok: wgpu::Buffer,
    tgt: wgpu::Buffer,
    valid: wgpu::Buffer,
    dist: wgpu::Buffer,
    cost: [wgpu::Buffer; 2],
    nnf: [wgpu::Buffer; 2],
    ci: usize,
    vlist: Option<wgpu::Buffer>,
    nvalid: u32,
    hole_cpu: Vec<u32>,
}

impl Level {
    fn new(gpu: &Gpu, w: u32, h: u32, nl: u32) -> Level {
        let n = w as u64 * h as u64;
        let img = || gpu.storage("inpaint img", n * nl as u64 * 16);
        let u = || gpu.storage("inpaint mask", n * 4);
        Level {
            w,
            h,
            img: [img(), img()],
            cur: 0,
            hole: u(),
            ok: u(),
            tgt: u(),
            valid: u(),
            dist: u(),
            cost: [u(), u()],
            nnf: [gpu.storage("inpaint nnf", n * 8), gpu.storage("inpaint nnf", n * 8)],
            ci: 0,
            vlist: None,
            nvalid: 0,
            hole_cpu: Vec::new(),
        }
    }
    fn img(&self) -> &wgpu::Buffer {
        &self.img[self.cur]
    }
    fn img_out(&self) -> &wgpu::Buffer {
        &self.img[1 - self.cur]
    }
    fn swap_img(&mut self) {
        self.cur = 1 - self.cur;
    }
    fn nnf(&self) -> &wgpu::Buffer {
        &self.nnf[self.ci]
    }
    fn nnf_out(&self) -> &wgpu::Buffer {
        &self.nnf[1 - self.ci]
    }
    fn cost(&self) -> &wgpu::Buffer {
        &self.cost[self.ci]
    }
    fn cost_out(&self) -> &wgpu::Buffer {
        &self.cost[1 - self.ci]
    }
    fn swap_nnf(&mut self) {
        self.ci = 1 - self.ci;
    }
    fn groups(&self) -> [u32; 3] {
        groups2d(self.w, self.h)
    }
}

fn mask_bbox(mask: &[u32], w: u32) -> Option<Bbox> {
    let mut b: Option<Bbox> = None;
    for (i, &m) in mask.iter().enumerate() {
        if m != 0 {
            let x = (i as u32 % w) as i32;
            let y = (i as u32 / w) as i32;
            b = Some(Bbox::union(b, Bbox { x0: x, y0: y, x1: x + 1, y1: y + 1 }));
        }
    }
    b
}

struct Ctx<'a> {
    gpu: &'a Gpu,
    batch: Batch<'a>,
    staging: wgpu::Buffer,
    nl: u32,
    r: u32,
    seed: u32,
    iter: u32,
}

impl<'a> Ctx<'a> {
    fn p(&self, w: u32, h: u32) -> P {
        P { w, h, nl: self.nl, r: self.r, seed: self.seed, gamma: GAMMA, ..Default::default() }
    }

    fn read_u32(&mut self, buf: &wgpu::Buffer, count: usize) -> Result<Vec<u32>> {
        self.batch.flush();
        self.gpu.read_u32(buf, 0, count, &self.staging)
    }

    fn read_f32(&mut self, buf: &wgpu::Buffer, count: usize) -> Result<Vec<f32>> {
        self.batch.flush();
        self.gpu.read_f32(buf, 0, count, &self.staging)
    }

    /// Multi-scale smooth fill of the holes of `img` (in place).
    fn diffusion_fill(&mut self, w: u32, h: u32, img: &wgpu::Buffer, hole: &wgpu::Buffer) {
        let gpu = self.gpu;
        let mut subs: Vec<(u32, u32, wgpu::Buffer, wgpu::Buffer)> = Vec::new();
        let (mut cw, mut ch) = (w, h);
        let (mut cimg, mut chole) = (img.clone(), hole.clone());
        while cw.max(ch) > 4 {
            let (nw, nh) = (cw.div_ceil(2), ch.div_ceil(2));
            let nimg = gpu.storage("diff img", nw as u64 * nh as u64 * self.nl as u64 * 16);
            let nhole = gpu.storage("diff hole", nw as u64 * nh as u64 * 4);
            let p = P { sw: cw, sh: ch, ..self.p(nw, nh) };
            self.batch.run("diff_down", &[(V0, &cimg), (U0, &chole), (V1, &nimg), (U2, &nhole)], p, groups2d(nw, nh));
            subs.push((cw, ch, cimg, chole));
            cw = nw;
            ch = nh;
            cimg = nimg;
            chole = nhole;
        }
        self.batch.run("diff_mean", &[(V0, &cimg), (U0, &chole)], self.p(cw, ch), [1, 1, 1]);
        self.jacobi(cw, ch, &cimg, &chole);
        while let Some((fw, fh, fimg, fhole)) = subs.pop() {
            let p = P { sw: cw, sh: ch, ..self.p(fw, fh) };
            self.batch.run("diff_up", &[(V0, &cimg), (V1, &fimg), (U0, &fhole)], p, groups2d(fw, fh));
            self.jacobi(fw, fh, &fimg, &fhole);
            cw = fw;
            ch = fh;
            cimg = fimg;
        }
    }

    fn jacobi(&mut self, w: u32, h: u32, img: &wgpu::Buffer, hole: &wgpu::Buffer) {
        let tmp = self.gpu.storage("diff tmp", w as u64 * h as u64 * self.nl as u64 * 16);
        let p = self.p(w, h);
        for _ in 0..DIFFUSION_ITERS / 2 {
            self.batch.run("diff_jacobi", &[(V0, img), (V1, &tmp), (U0, hole)], p, groups2d(w, h));
            self.batch.run("diff_jacobi", &[(V0, &tmp), (V1, img), (U0, hole)], p, groups2d(w, h));
        }
    }

    /// Targets, valid sources and the distance field of a level. Returns the
    /// number of targets whose centre lies inside the hole.
    fn prepare_level(&mut self, lv: &mut Level) -> Result<(usize, Vec<u32>)> {
        let p = self.p(lv.w, lv.h);
        self.batch.run("pm_prepare", &[(U0, &lv.hole), (U1, &lv.ok), (U2, &lv.tgt), (U3, &lv.valid), (F0, &lv.dist)], p, lv.groups());
        let iters = lv.w.max(lv.h).min(4 * self.r + 4).max(2);
        for _ in 0..iters.div_ceil(2) {
            self.batch.run("pm_dist_iter", &[(F0, &lv.dist), (F1, &lv.cost[1])], p, lv.groups());
            self.batch.run("pm_dist_iter", &[(F0, &lv.cost[1]), (F1, &lv.dist)], p, lv.groups());
        }
        let n = (lv.w * lv.h) as usize;
        let valid = self.read_u32(&lv.valid, n)?;
        let tgt = self.read_u32(&lv.tgt, n)?;
        let list: Vec<[i32; 2]> = valid
            .iter()
            .enumerate()
            .filter(|(_, v)| **v != 0)
            .map(|(i, _)| [(i as u32 % lv.w) as i32, (i as u32 / lv.w) as i32])
            .collect();
        lv.nvalid = list.len() as u32;
        lv.vlist = Some(if list.is_empty() {
            self.gpu.storage("vlist", 16)
        } else {
            self.gpu.storage_init("vlist", bytemuck::cast_slice(&list))
        });
        let ntargets = tgt.iter().filter(|&&t| t != 0).count();
        Ok((ntargets, tgt))
    }

    fn vote(&mut self, lv: &mut Level, uniform: bool) -> Result<()> {
        let mut p = self.p(lv.w, lv.h);
        if uniform {
            p.flags |= FLAG_UNIFORM_WEIGHTS;
            p.scale = 1.0;
        } else {
            // Scale from the patches centred inside the hole: border patches
            // often match perfectly and would make all weights vanish.
            let n = (lv.w * lv.h) as usize;
            let cost = self.read_f32(lv.cost(), n)?;
            let mut inner: Vec<f32> = cost.iter().zip(&lv.hole_cpu).filter(|(_, h)| **h != 0).map(|(c, _)| *c).collect();
            let r#ref = if inner.is_empty() {
                cost.iter().sum::<f32>() / cost.len().max(1) as f32
            } else {
                inner.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let pos = (inner.len() - 1) as f32 * 0.75;
                let k = pos.floor() as usize;
                let t = pos - k as f32;
                let hi = inner[(k + 1).min(inner.len() - 1)];
                inner[k] + (hi - inner[k]) * t
            };
            p.scale = 2.0 * r#ref.max(1e-6 * 4.0 * self.nl as f32);
        }
        let binds = [(V0, lv.img()), (V1, lv.img_out()), (I0, lv.nnf()), (F1, lv.cost()), (F0, &lv.dist), (U0, &lv.hole)];
        self.batch.run("pm_vote", &binds, p, lv.groups());
        lv.swap_img();
        Ok(())
    }

    fn patchmatch_run(&mut self, lv: &mut Level, iters: u32) {
        let base = self.p(lv.w, lv.h);
        self.batch.run("pm_cost", &[(V0, lv.img()), (I0, lv.nnf()), (F0, &lv.dist), (F1, lv.cost())], base, lv.groups());
        for it in 0..iters {
            let steps: &[u32] = if it == 0 { &[8, 4, 2, 1] } else { &[2, 1] };
            for &step in steps {
                for dir in 0..4u32 {
                    self.iter += 1;
                    let p = P { step, dir, iter: self.iter, ..base };
                    let binds = [
                        (V0, lv.img()),
                        (I0, lv.nnf()),
                        (F1, lv.cost()),
                        (I1, lv.nnf_out()),
                        (F2, lv.cost_out()),
                        (F0, &lv.dist),
                        (U3, &lv.valid),
                    ];
                    self.batch.run("pm_propagate", &binds, p, lv.groups());
                    lv.swap_nnf();
                }
            }
            self.iter += 1;
            let p = P { iter: self.iter, nvalid: lv.nvalid, ..base };
            let vl = lv.vlist.as_ref().expect("vlist");
            let binds = [
                (V0, lv.img()),
                (I0, lv.nnf()),
                (F1, lv.cost()),
                (I1, lv.nnf_out()),
                (F2, lv.cost_out()),
                (F0, &lv.dist),
                (U3, &lv.valid),
                (VL, vl),
            ];
            self.batch.run("pm_random", &binds, p, lv.groups());
            lv.swap_nnf();
        }
    }
}

/// Inpaint one group of equally sized layers; returns the crop that changed.
fn inpaint_group(engine: &Engine, ids: &[usize], params: &InpaintParams) -> Result<Option<Bbox>> {
    let gpu = &engine.gpu;
    let layers: Vec<&Layer> = ids.iter().map(|&id| engine.layer(id)).collect::<Result<_>>()?;
    let (w, h) = (layers[0].w, layers[0].h);
    let mut bbox: Option<Bbox> = None;
    for l in &layers {
        if let Some(b) = l.stroke_bbox {
            bbox = Some(Bbox::union(bbox, b));
        }
    }
    let Some(hb) = bbox else { return Ok(None) };
    let nl = layers.len() as u32;
    let patch = (params.patch_size.max(3)) | 1;
    let r = patch / 2;
    let ext = ((hb.x1 - hb.x0).max(hb.y1 - hb.y0)) as u32;
    let m = if params.margin > 0 { params.margin } else { (24u32).max((0.75 * ext as f32) as u32 + 2 * patch) } as i32;
    let crop = Bbox {
        x0: (hb.x0 - m).max(0),
        y0: (hb.y0 - m).max(0),
        x1: (hb.x1 + m).min(w as i32),
        y1: (hb.y1 + m).min(h as i32),
    };
    let (cw, ch) = ((crop.x1 - crop.x0) as u32, (crop.y1 - crop.y0) as u32);
    if cw == 0 || ch == 0 {
        return Ok(None);
    }

    let staging = gpu.staging((cw as u64 * ch as u64 * 16).max(1024));
    let mut ctx = Ctx {
        gpu,
        batch: Batch::new(gpu, &engine.inpaint),
        staging,
        nl,
        r,
        seed: params.seed,
        iter: 0,
    };

    // Extract crop planes + hole / source masks from the stroke originals.
    let mut l0 = Level::new(gpu, cw, ch, nl);
    let flags = if params.ignore_transparent { FLAG_IGNORE_TRANSPARENT } else { 0 };
    for (k, l) in layers.iter().enumerate() {
        let orig = l.orig.as_ref().ok_or_else(|| GpuError("Inpaint stroke has no original image".into()))?;
        let p = P { plane: k as u32, x0: crop.x0, y0: crop.y0, lw: w, lh: h, flags, ..ctx.p(cw, ch) };
        ctx.batch.run("extract", &[(V0, orig), (F0, &l.mask), (V2, &l0.img[0]), (U0, &l0.hole), (U1, &l0.ok)], p, l0.groups());
    }
    ctx.batch.run("finalize_masks", &[(U0, &l0.hole), (U1, &l0.ok)], ctx.p(cw, ch), l0.groups());
    l0.hole_cpu = ctx.read_u32(&l0.hole, (cw * ch) as usize)?;
    if mask_bbox(&l0.hole_cpu, cw).is_none() {
        return Ok(None);
    }

    if params.method == Method::Diffusion {
        ctx.diffusion_fill(cw, ch, &l0.img[0], &l0.hole);
    } else {
        // Pyramid.
        let mut levels = vec![l0];
        loop {
            let last = levels.last().unwrap();
            let Some(hbx) = mask_bbox(&last.hole_cpu, last.w) else { break };
            let ext = (hbx.x1 - hbx.x0).max(hbx.y1 - hbx.y0) as u32;
            if last.w.min(last.h) < 4 * patch || ext <= 2 * patch {
                break;
            }
            let (nw, nh) = (last.w.div_ceil(2), last.h.div_ceil(2));
            let mut nl_ = Level::new(gpu, nw, nh, nl);
            let p = P { sw: last.w, sh: last.h, ..ctx.p(nw, nh) };
            let binds = [(V0, last.img()), (U0, &last.hole), (U1, &last.ok), (V1, &nl_.img[0]), (U2, &nl_.hole), (U3, &nl_.ok)];
            ctx.batch.run("down", &binds, p, nl_.groups());
            nl_.hole_cpu = ctx.read_u32(&nl_.hole, (nw * nh) as usize)?;
            levels.push(nl_);
        }
        let nlev = levels.len();
        {
            let lv = &levels[nlev - 1];
            let (lw, lh) = (lv.w, lv.h);
            let img = lv.img().clone();
            let hole = lv.hole.clone();
            ctx.diffusion_fill(lw, lh, &img, &hole);
        }
        let mut prev: Option<usize> = None;
        for lvl in (0..nlev).rev() {
            if lvl != nlev - 1 {
                let (coarse, fine) = {
                    let (a, b) = levels.split_at_mut(lvl + 1);
                    (&b[0], &mut a[lvl])
                };
                let p = P { sw: coarse.w, sh: coarse.h, ..ctx.p(fine.w, fine.h) };
                ctx.batch.run("diff_up", &[(V0, coarse.img()), (V1, fine.img()), (U0, &fine.hole)], p, fine.groups());
            }
            let (ntargets, _tgt) = {
                let lv = &mut levels[lvl];
                ctx.prepare_level(lv)?
            };
            if levels[lvl].nvalid == 0 || ntargets == 0 {
                let lv = &levels[lvl];
                let (lw, lh, img, hole) = (lv.w, lv.h, lv.img().clone(), lv.hole.clone());
                ctx.diffusion_fill(lw, lh, &img, &hole);
                prev = None;
                continue;
            }
            // Initial correspondence (upsampled from the coarser level when available).
            {
                let (coarse, fine) = if let Some(pl) = prev {
                    let (a, b) = levels.split_at_mut(pl);
                    (Some(&b[0]), &mut a[lvl])
                } else {
                    (None, &mut levels[lvl])
                };
                let mut p = P { nvalid: fine.nvalid, ..ctx.p(fine.w, fine.h) };
                let mut binds: Vec<(u32, &wgpu::Buffer)> = vec![
                    (V0, fine.img()),
                    (U2, &fine.tgt),
                    (U3, &fine.valid),
                    (F0, &fine.dist),
                    (I0, fine.nnf()),
                    (F1, fine.cost()),
                    (VL, fine.vlist.as_ref().unwrap()),
                ];
                if let Some(c) = coarse {
                    p.flags |= FLAG_HAS_COARSE;
                    p.sw = c.w;
                    p.sh = c.h;
                    binds.push((I1, c.nnf()));
                }
                ctx.iter += 1;
                p.iter = ctx.iter;
                ctx.batch.run("pm_init", &binds, p, fine.groups());
            }
            let lv = &mut levels[lvl];
            if prev.is_some() {
                // Rebuild the estimate from full-resolution source pixels via the
                // upsampled correspondence instead of the blurry upsample.
                ctx.vote(lv, true)?;
            }
            let em = params.quality.max(1);
            let iters = if lvl == nlev - 1 {
                em + 2
            } else if lvl == 0 {
                (em.saturating_sub(1)).max(1)
            } else {
                em
            };
            let pm_iters = if lvl > 0 { params.pm_iters.max(1) } else { params.pm_iters.saturating_sub(1).max(2) };
            for _ in 0..iters {
                ctx.patchmatch_run(lv, pm_iters);
                ctx.vote(lv, false)?;
            }
            prev = Some(lvl);
        }
        if prev == Some(0) && params.sharpen {
            let lv = &mut levels[0];
            let binds = [(V0, lv.img()), (V1, lv.img_out()), (I0, lv.nnf()), (U0, &lv.hole)];
            ctx.batch.run("pm_sharpen", &binds, ctx.p(lv.w, lv.h), lv.groups());
            lv.swap_img();
        }
        l0 = levels.swap_remove(0);
    }

    // Compose: restore the stroke box from the originals, then blend the fill in.
    let mut enc = gpu.encoder();
    for l in &layers {
        let orig = l.orig.as_ref().unwrap();
        let b = l.stroke_bbox.unwrap_or(crop);
        let off = b.y0 as u64 * w as u64 * 16;
        let bytes = (b.y1 - b.y0) as u64 * w as u64 * 16;
        enc.copy_buffer_to_buffer(orig, off, &l.pix, off, bytes);
    }
    ctx.batch.flush();
    gpu.submit(enc);
    for (k, l) in layers.iter().enumerate() {
        let orig = l.orig.as_ref().unwrap();
        let p = P { plane: k as u32, x0: crop.x0, y0: crop.y0, lw: w, lh: h, ..ctx.p(cw, ch) };
        ctx.batch.run("compose", &[(V0, orig), (V1, &l.pix), (F0, &l.mask), (V2, l0.img()), (U0, &l0.hole)], p, l0.groups());
    }
    ctx.batch.flush();
    gpu.wait()?;
    let mut out = crop;
    for l in &layers {
        if let Some(b) = l.stroke_bbox {
            out = Bbox::union(Some(out), b);
        }
    }
    Ok(Some(out))
}

impl Engine {
    /// Fill the masked area of the layers of the current inpaint stroke.
    /// Call after all dabs and before `end_stroke`.
    pub fn finish_inpaint(&mut self, params: &InpaintParams) -> Result<()> {
        if self.stroke_tool() != Some(crate::engine::Tool::Inpaint) {
            return Err("finish_inpaint needs an inpaint stroke in progress".into());
        }
        self.process()?;
        let ids = self.stroke_layers();
        let mut groups: Vec<Vec<usize>> = Vec::new();
        if params.shared {
            let mut sizes: Vec<((u32, u32), Vec<usize>)> = Vec::new();
            for &id in &ids {
                let sz = self.layer_size(id)?;
                match sizes.iter_mut().find(|(s, _)| *s == sz) {
                    Some((_, v)) => v.push(id),
                    None => sizes.push((sz, vec![id])),
                }
            }
            for (_, v) in sizes {
                for chunk in v.chunks(MAX_PLANES) {
                    groups.push(chunk.to_vec());
                }
            }
        } else {
            groups = ids.iter().map(|&id| vec![id]).collect();
        }
        let mut dirty = Vec::new();
        for g in &groups {
            if let Some(b) = inpaint_group(self, g, params)? {
                for &id in g {
                    dirty.push((id, b));
                }
            }
        }
        for (id, b) in dirty {
            self.mark_dirty(id, b)?;
        }
        Ok(())
    }
}

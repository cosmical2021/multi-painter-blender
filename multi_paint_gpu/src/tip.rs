//! Brush alpha texture (mip-mapped R8 texture sampled in brush space).

use crate::gpu::Gpu;

pub struct Tip {
    pub view: wgpu::TextureView,
    pub width: u32,
    pub height: u32,
    pub levels: u32,
    /// True for the 1x1 "no texture" placeholder.
    pub is_default: bool,
}

fn half(a: &[f32], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
    let (w2, h2) = (w / 2, h / 2);
    let mut out = vec![0.0f32; w2 * h2];
    for y in 0..h2 {
        for x in 0..w2 {
            let i = 2 * y * w + 2 * x;
            out[y * w2 + x] = 0.25 * (a[i] + a[i + 1] + a[i + w] + a[i + w + 1]);
        }
    }
    (out, w2, h2)
}

impl Tip {
    pub fn default_tip(gpu: &Gpu) -> Tip {
        Self::new(gpu, 1, 1, &[1.0]).with_default(true)
    }

    fn with_default(mut self, v: bool) -> Self {
        self.is_default = v;
        self
    }

    /// `alpha` is row-major (row 0 = bottom), values clamped to 0..1.
    pub fn new(gpu: &Gpu, width: u32, height: u32, alpha: &[f32]) -> Tip {
        let mut levels: Vec<(Vec<f32>, usize, usize)> = vec![(alpha.to_vec(), width as usize, height as usize)];
        loop {
            let (a, w, h) = levels.last().unwrap();
            let (w, h) = (*w, *h);
            if w.min(h) < 4 {
                break;
            }
            let next = half(a, w, h);
            levels.push(next);
        }
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("brush tip"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: levels.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        for (lvl, (a, w, h)) in levels.iter().enumerate() {
            let stride = (*w as u32).div_ceil(256) * 256;
            let mut bytes = vec![0u8; stride as usize * h];
            for y in 0..*h {
                for x in 0..*w {
                    bytes[y * stride as usize + x] = (a[y * w + x].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                }
            }
            gpu.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: lvl as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &bytes,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(stride), rows_per_image: Some(*h as u32) },
                wgpu::Extent3d { width: *w as u32, height: *h as u32, depth_or_array_layers: 1 },
            );
        }
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Tip { view, width, height, levels: levels.len() as u32, is_default: false }
    }

    /// Mip level for a brush covering `texels_across` texels.
    pub fn lod(&self, texels_across: f32) -> f32 {
        let ratio = self.width.max(self.height) as f32 / texels_across.max(1.0);
        if ratio <= 1.0 { 0.0 } else { ratio.log2().clamp(0.0, (self.levels - 1) as f32) }
    }
}

pub fn sampler(gpu: &Gpu) -> wgpu::Sampler {
    gpu.device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("tip sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        lod_min_clamp: 0.0,
        lod_max_clamp: 32.0,
        ..Default::default()
    })
}

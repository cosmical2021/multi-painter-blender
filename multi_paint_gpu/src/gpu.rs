//! wgpu device setup and small buffer helpers shared by the whole engine.

use std::sync::mpsc;

use wgpu::util::DeviceExt;

pub const TILE: u32 = 64;
/// Byte stride of one entry in the per-frame uniform arena (dynamic offsets).
pub const UNIFORM_STRIDE: u64 = 256;

#[derive(Debug)]
pub struct GpuError(pub String);

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for GpuError {}

impl From<String> for GpuError {
    fn from(s: String) -> Self {
        GpuError(s)
    }
}

impl From<&str> for GpuError {
    fn from(s: &str) -> Self {
        GpuError(s.to_string())
    }
}

pub type Result<T> = std::result::Result<T, GpuError>;

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_info: wgpu::AdapterInfo,
    pub limits: wgpu::Limits,
}

impl Gpu {
    pub fn new(high_performance: bool) -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let power = if high_performance {
            wgpu::PowerPreference::HighPerformance
        } else {
            wgpu::PowerPreference::LowPower
        };
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: power,
            ..Default::default()
        }))
        .map_err(|e| GpuError(format!("No compatible GPU adapter found: {e}")))?;
        let adapter_info = adapter.get_info();
        // Take everything the adapter offers so large (4K/8K) float textures fit
        // into a single storage buffer binding.
        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("multi_paint_gpu"),
            required_features: wgpu::Features::empty(),
            required_limits: limits.clone(),
            default_queue: Default::default(),
            experimental_features: Default::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|e| GpuError(format!("Cannot create GPU device: {e}")))?;
        Ok(Gpu { device, queue, adapter_info, limits })
    }

    pub fn describe(&self) -> String {
        format!(
            "{} ({:?}, {:?})",
            self.adapter_info.name, self.adapter_info.backend, self.adapter_info.device_type
        )
    }

    pub fn check_buffer_size(&self, bytes: u64, what: &str) -> Result<()> {
        let max = self.limits.max_storage_buffer_binding_size;
        if bytes > max || bytes > self.limits.max_buffer_size {
            return Err(GpuError(format!(
                "{what} needs {} MB but this GPU allows at most {} MB per buffer",
                bytes / (1024 * 1024),
                max.min(self.limits.max_buffer_size) / (1024 * 1024)
            )));
        }
        Ok(())
    }

    pub fn storage(&self, label: &str, bytes: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub fn storage_init(&self, label: &str, data: &[u8]) -> wgpu::Buffer {
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: data,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        })
    }

    pub fn uniform(&self, label: &str, bytes: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.max(UNIFORM_STRIDE),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub fn staging(&self, bytes: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"),
            size: bytes.max(16),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub fn encoder(&self) -> wgpu::CommandEncoder {
        self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None })
    }

    pub fn submit(&self, encoder: wgpu::CommandEncoder) {
        self.queue.submit(Some(encoder.finish()));
    }

    pub fn wait(&self) -> Result<()> {
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| GpuError(format!("GPU wait failed: {e}")))?;
        Ok(())
    }

    /// Copy `bytes` from `src` at `offset` into `staging` (which must be large
    /// enough), wait for the GPU and return the bytes.
    pub fn read_buffer(&self, src: &wgpu::Buffer, offset: u64, bytes: u64, staging: &wgpu::Buffer) -> Result<Vec<u8>> {
        if bytes == 0 {
            return Ok(Vec::new());
        }
        let mut enc = self.encoder();
        enc.copy_buffer_to_buffer(src, offset, staging, 0, bytes);
        self.submit(enc);
        let slice = staging.slice(0..bytes);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.wait()?;
        rx.recv()
            .map_err(|_| GpuError("GPU readback callback was dropped".into()))?
            .map_err(|e| GpuError(format!("GPU readback failed: {e}")))?;
        let data = {
            let view = slice.get_mapped_range().map_err(|e| GpuError(format!("GPU map failed: {e}")))?;
            view.to_vec()
        };
        staging.unmap();
        Ok(data)
    }

    pub fn read_f32(&self, src: &wgpu::Buffer, offset: u64, count: usize, staging: &wgpu::Buffer) -> Result<Vec<f32>> {
        let bytes = self.read_buffer(src, offset, (count * 4) as u64, staging)?;
        Ok(bytemuck::cast_slice(&bytes).to_vec())
    }

    pub fn read_u32(&self, src: &wgpu::Buffer, offset: u64, count: usize, staging: &wgpu::Buffer) -> Result<Vec<u32>> {
        let bytes = self.read_buffer(src, offset, (count * 4) as u64, staging)?;
        Ok(bytemuck::cast_slice(&bytes).to_vec())
    }

    pub fn shader(&self, label: &str, source: &str) -> Result<wgpu::ShaderModule> {
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        if let Some(err) = pollster::block_on(scope.pop()) {
            let info = pollster::block_on(module.get_compilation_info());
            let mut msg = format!("Shader {label} failed to compile: {err}");
            for m in &info.messages {
                let loc = m.location.map(|l| format!(" (line {}:{})", l.line_number, l.line_position)).unwrap_or_default();
                msg.push_str(&format!("\n  {:?}{loc}: {}", m.message_type, m.message));
            }
            return Err(GpuError(msg));
        }
        Ok(module)
    }

    pub fn pipeline(&self, label: &str, layout: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, entry: &str) -> wgpu::ComputePipeline {
        self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    }
}

/// A buffer that is re-created (bigger) on demand. Callers must drop any
/// bind groups referencing the old buffer when `grown` returns true.
pub struct GrowBuffer {
    pub buf: wgpu::Buffer,
    pub capacity: u64,
    label: &'static str,
}

impl GrowBuffer {
    pub fn new(gpu: &Gpu, label: &'static str, bytes: u64) -> Self {
        GrowBuffer { buf: gpu.storage(label, bytes), capacity: bytes.max(16), label }
    }

    /// Ensure capacity; returns true when a new buffer was allocated (contents lost).
    pub fn ensure(&mut self, gpu: &Gpu, bytes: u64) -> bool {
        if bytes <= self.capacity {
            return false;
        }
        let cap = bytes.max(self.capacity * 2).max(16);
        self.buf = gpu.storage(self.label, cap);
        self.capacity = cap;
        true
    }
}

pub fn layout_entry(binding: u32, ty: wgpu::BindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None }
}

pub fn storage_rw() -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only: false },
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

pub fn storage_ro() -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only: true },
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

pub fn uniform_dynamic() -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Uniform,
        has_dynamic_offset: true,
        min_binding_size: None,
    }
}

pub fn uniform_static() -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Uniform,
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

pub fn bind_buf(binding: u32, buf: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource: buf.as_entire_binding() }
}

pub fn bind_uniform_range(binding: u32, buf: &wgpu::Buffer, size: u64) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: buf,
            offset: 0,
            size: wgpu::BufferSize::new(size),
        }),
    }
}

pub fn groups_1d(n: u32, wg: u32) -> u32 {
    n.div_ceil(wg).max(1)
}

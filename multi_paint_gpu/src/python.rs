//! Python module `multi_paint_gpu` (PyO3, abi3) used by the Blender add-on.

use numpy::{PyReadonlyArray2, PyReadonlyArray3, PyReadwriteArray3, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::brush;
use crate::engine::{Brush, CloneGeom, DabGeom, Engine, Tool};
use crate::gpu::GpuError;
use crate::inpaint::{InpaintParams, Method};

fn err(e: GpuError) -> PyErr {
    PyRuntimeError::new_err(e.0)
}

/// GPU paint engine holding texture layers and the undo history.
#[pyclass(name = "Engine", module = "multi_paint_gpu")]
pub struct PyEngine {
    inner: Engine,
}

impl PyEngine {
    fn id(&self, key: &str) -> PyResult<usize> {
        self.inner.layer_id(key).ok_or_else(|| PyValueError::new_err(format!("Layer {key:?} is not loaded")))
    }

    fn geom(&self, u: f64, v: f64, j: [f64; 4], radius: f64, strength: f64, angle: f64) -> DabGeom {
        DabGeom { uv: [u, v], jpx: j, radius, strength, angle }
    }

    fn keys(&self, ids: &[usize]) -> Vec<String> {
        ids.iter().filter_map(|&i| self.inner.layer(i).ok().map(|l| l.key.clone())).collect()
    }
}

#[pymethods]
impl PyEngine {
    #[new]
    #[pyo3(signature = (high_performance = true))]
    fn new(high_performance: bool) -> PyResult<Self> {
        Ok(PyEngine { inner: Engine::new(high_performance).map_err(err)? })
    }

    /// Name, backend and type of the GPU in use.
    fn adapter_info(&self) -> String {
        self.inner.gpu.describe()
    }

    /// Largest image buffer (bytes) this GPU accepts.
    fn max_image_bytes(&self) -> u64 {
        let l = &self.inner.gpu.limits;
        l.max_storage_buffer_binding_size.min(l.max_buffer_size)
    }

    // -- layers ------------------------------------------------------------

    /// Upload an (H, W, 4) float32 image. `linear` marks images whose colours
    /// are stored linear (paint colours are converted from sRGB for them).
    #[pyo3(signature = (key, pixels, linear = false))]
    fn add_layer(&mut self, key: &str, pixels: PyReadonlyArray3<'_, f32>, linear: bool) -> PyResult<()> {
        let shape = pixels.shape();
        if shape[2] != 4 {
            return Err(PyValueError::new_err("pixels must have shape (H, W, 4)"));
        }
        let data = pixels.as_slice().map_err(|_| PyValueError::new_err("pixels must be C-contiguous float32"))?;
        self.inner.add_layer(key, shape[1] as u32, shape[0] as u32, data, linear).map_err(err)?;
        Ok(())
    }

    fn has_layer(&self, key: &str) -> bool {
        self.inner.layer_id(key).is_some()
    }

    fn layer_keys(&self) -> Vec<String> {
        self.inner.layer_keys()
    }

    /// (width, height) of a loaded layer.
    fn layer_size(&self, key: &str) -> PyResult<(u32, u32)> {
        self.inner.layer_size(self.id(key)?).map_err(err)
    }

    fn remove_layer(&mut self, key: &str) {
        if let Some(id) = self.inner.layer_id(key) {
            self.inner.remove_layer(id);
        }
    }

    fn clear_layers(&mut self) {
        self.inner.clear_layers();
    }

    // -- brush tip ---------------------------------------------------------

    /// Set the brush alpha texture from an (h, w) float32 array, or clear it with None.
    #[pyo3(signature = (alpha = None))]
    fn set_tip(&mut self, alpha: Option<PyReadonlyArray2<'_, f32>>) -> PyResult<()> {
        match alpha {
            None => self.inner.set_tip(None).map_err(err),
            Some(a) => {
                let shape = a.shape();
                let data = a.as_slice().map_err(|_| PyValueError::new_err("alpha must be C-contiguous float32"))?;
                self.inner.set_tip(Some((shape[1] as u32, shape[0] as u32, data))).map_err(err)
            }
        }
    }

    // -- strokes -----------------------------------------------------------

    /// Start a stroke on `keys` with tool PAINT, CLONE, PATH_CLONE or INPAINT.
    #[pyo3(signature = (tool, keys, hardness = 0.5, roundness = 1.0, tip_falloff = true, pad = 0.0,
                        color = (1.0, 1.0, 1.0), blend = "MIX", heal = false))]
    #[allow(clippy::too_many_arguments)]
    fn begin_stroke(
        &mut self,
        tool: &str,
        keys: Vec<String>,
        hardness: f32,
        roundness: f32,
        tip_falloff: bool,
        pad: f32,
        color: (f32, f32, f32),
        blend: &str,
        heal: bool,
    ) -> PyResult<()> {
        let tool = Tool::parse(tool).map_err(err)?;
        let ids: Vec<usize> = keys.iter().map(|k| self.id(k)).collect::<PyResult<_>>()?;
        let blend = brush::blend_index(blend).ok_or_else(|| PyValueError::new_err(format!("Unknown blend mode {blend:?}")))?;
        let b = Brush { hardness, roundness, tip_falloff, pad, color: [color.0, color.1, color.2], blend, heal };
        self.inner.begin_stroke(tool, &ids, b).map_err(err)
    }

    /// Queue a paint or inpaint-mask dab. (u, v) is the dab centre, j* the
    /// row-major screen-pixel -> texture-pixel Jacobian, angle the brush rotation.
    #[pyo3(signature = (key, u, v, j00, j01, j10, j11, radius, strength = 1.0, angle = 0.0))]
    #[allow(clippy::too_many_arguments)]
    fn dab(&mut self, key: &str, u: f64, v: f64, j00: f64, j01: f64, j10: f64, j11: f64, radius: f64, strength: f64, angle: f64) -> PyResult<bool> {
        let id = self.id(key)?;
        let g = self.geom(u, v, [j00, j01, j10, j11], radius, strength, angle);
        self.inner.queue_dab(id, &g, None).map_err(err)
    }

    /// Queue a clone dab reading from `src_key` around (su, sv), rotated by `src_angle`.
    #[pyo3(signature = (key, u, v, j00, j01, j10, j11, radius, strength, angle, src_key, su, sv, src_angle = 0.0))]
    #[allow(clippy::too_many_arguments)]
    fn dab_clone(
        &mut self,
        key: &str,
        u: f64,
        v: f64,
        j00: f64,
        j01: f64,
        j10: f64,
        j11: f64,
        radius: f64,
        strength: f64,
        angle: f64,
        src_key: &str,
        su: f64,
        sv: f64,
        src_angle: f64,
    ) -> PyResult<bool> {
        let id = self.id(key)?;
        let src = self.id(src_key)?;
        let g = self.geom(u, v, [j00, j01, j10, j11], radius, strength, angle);
        let c = CloneGeom { src_layer: src, src_uv: [su, sv], src_angle };
        self.inner.queue_dab(id, &g, Some(&c)).map_err(err)
    }

    /// Execute all queued dabs on the GPU; returns how many were run.
    fn process(&mut self) -> PyResult<usize> {
        self.inner.process().map_err(err)
    }

    fn pending(&self) -> usize {
        self.inner.pending()
    }

    fn in_stroke(&self) -> bool {
        self.inner.in_stroke()
    }

    /// Finish the stroke and record an undo step.
    fn end_stroke(&mut self) -> PyResult<()> {
        self.inner.end_stroke().map_err(err)
    }

    /// Drop the stroke state without recording undo (pixels stay as painted).
    fn cancel_stroke(&mut self) -> PyResult<()> {
        self.inner.cancel_stroke().map_err(err)
    }

    /// Content-aware fill of the current INPAINT stroke (call before end_stroke).
    #[pyo3(signature = (method = "PATCH", shared = false, patch_size = 7, margin = 0, quality = 3,
                        ignore_transparent = true, seed = 0))]
    #[allow(clippy::too_many_arguments)]
    fn finish_inpaint(&mut self, method: &str, shared: bool, patch_size: u32, margin: u32, quality: u32, ignore_transparent: bool, seed: u32) -> PyResult<()> {
        let method = match method {
            "PATCH" => Method::Patch,
            "DIFFUSION" => Method::Diffusion,
            _ => return Err(PyValueError::new_err(format!("Unknown inpaint method {method:?}"))),
        };
        let p = InpaintParams { method, shared, patch_size, margin, quality, ignore_transparent, seed, ..Default::default() };
        self.inner.finish_inpaint(&p).map_err(err)
    }

    // -- readback ----------------------------------------------------------

    /// Keys of layers with pixels not yet read back.
    fn dirty_keys(&self) -> Vec<String> {
        self.keys(&self.inner.dirty_layers())
    }

    /// Copy the changed rows of a layer into `out` (H, W, 4) float32 and clear
    /// its dirty state. Returns (x0, y0, x1, y1) or None when nothing changed.
    fn flush(&mut self, key: &str, mut out: PyReadwriteArray3<'_, f32>) -> PyResult<Option<(i32, i32, i32, i32)>> {
        let id = self.id(key)?;
        let data = out.as_slice_mut().map_err(|_| PyValueError::new_err("out must be a writable C-contiguous float32 array"))?;
        let b = self.inner.flush(id, data).map_err(err)?;
        Ok(b.map(|b| (b.x0, b.y0, b.x1, b.y1)))
    }

    // -- undo --------------------------------------------------------------

    fn undo_count(&self) -> usize {
        self.inner.undo.undo.len()
    }

    fn redo_count(&self) -> usize {
        self.inner.undo.redo.len()
    }

    /// Layer keys the next undo (or redo) needs loaded.
    #[pyo3(signature = (redo = false))]
    fn undo_peek(&self, redo: bool) -> Vec<String> {
        self.inner.undo_peek(redo)
    }

    /// Undo (or redo) the last stroke; returns the keys of the changed layers.
    #[pyo3(signature = (redo = false))]
    fn undo(&mut self, redo: bool) -> PyResult<Vec<String>> {
        let ids = self.inner.undo(redo).map_err(err)?;
        Ok(self.keys(&ids))
    }

    fn clear_undo(&mut self) {
        self.inner.clear_undo();
    }

    #[pyo3(signature = (max_steps = 64, max_bytes = 1 << 30))]
    fn set_undo_limits(&mut self, max_steps: usize, max_bytes: usize) {
        self.inner.undo.max_steps = max_steps;
        self.inner.undo.max_bytes = max_bytes;
    }
}

#[pymodule]
fn multi_paint_gpu(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEngine>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}

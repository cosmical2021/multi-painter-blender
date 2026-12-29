//! GPU paint engine for the Multi-Paint Blender add-on.
//!
//! The engine keeps texture layers as RGBA float storage buffers on the GPU and
//! applies brush dabs (paint, clone, heal, inpaint mask) with compute shaders.
//! The Python module (feature `python`) wraps [`engine::Engine`] for Blender.

pub mod brush;
pub mod engine;
pub mod gpu;
pub mod inpaint;
pub mod tip;

#[cfg(feature = "python")]
mod python;

pub use engine::{Brush, CloneGeom, DabGeom, Engine, Tool};
pub use inpaint::{InpaintParams, Method};

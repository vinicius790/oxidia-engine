//! RHI — SoftRhi (CPU) + NullRhi (log) + VulkanRhi/Dx12Rhi (stubs tipados).
mod framebuffer;
mod null_backend;
mod png_write;
mod soft;
mod stubs;
mod types;

pub use framebuffer::Framebuffer;
pub use null_backend::NullRhi;
pub use png_write::{decode_rgba_png, encode_rgba_png, read_rgba_png, write_rgba_png};
pub use soft::SoftRhi;
pub use stubs::{Dx12Rhi, VulkanRhi};
pub use types::{DrawMesh, DrawSprite, MeshVertex, RhiDevice, TextureId, Viewport};

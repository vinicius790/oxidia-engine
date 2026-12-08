//! Backends GPU como stubs tipados — create() falha honestamente.
use super::framebuffer::Framebuffer;
use super::types::{DrawMesh, DrawSprite, RhiDevice, TextureId};
use crate::math::{Color, Mat4};
use std::path::Path;

#[derive(Debug)]
pub struct VulkanRhi {
    dummy: Framebuffer,
}

impl VulkanRhi {
    pub fn create(_width: u32, _height: u32) -> Result<Self, &'static str> {
        let _ = Self {
            dummy: Framebuffer::new(0, 0),
        };
        Err("Vulkan backend nao implementado nesta versão (stub tipado — ver LIMITATIONS.md)")
    }
}

impl RhiDevice for VulkanRhi {
    fn width(&self) -> u32 {
        self.dummy.width
    }
    fn height(&self) -> u32 {
        self.dummy.height
    }
    fn framebuffer(&self) -> &Framebuffer {
        &self.dummy
    }
    fn begin_frame(&mut self) {}
    fn clear(&mut self, _: Color) {}
    fn set_view_proj(&mut self, _: Mat4) {}
    fn draw_sprite(&mut self, _: &DrawSprite) {}
    fn draw_mesh(&mut self, _: &DrawMesh) {}
    fn end_frame(&mut self) {}
    fn create_texture(&mut self, _: u32, _: u32, _: &[u8]) -> Option<TextureId> {
        None
    }
    fn dump_png(&self, _: &Path) -> std::io::Result<()> {
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "Vulkan stub",
        ))
    }
}

#[derive(Debug)]
pub struct Dx12Rhi {
    dummy: Framebuffer,
}

impl Dx12Rhi {
    pub fn create(_width: u32, _height: u32) -> Result<Self, &'static str> {
        let _ = Self {
            dummy: Framebuffer::new(0, 0),
        };
        Err("DX12 backend nao implementado nesta versão (stub tipado — ver LIMITATIONS.md)")
    }
}

impl RhiDevice for Dx12Rhi {
    fn width(&self) -> u32 {
        self.dummy.width
    }
    fn height(&self) -> u32 {
        self.dummy.height
    }
    fn framebuffer(&self) -> &Framebuffer {
        &self.dummy
    }
    fn begin_frame(&mut self) {}
    fn clear(&mut self, _: Color) {}
    fn set_view_proj(&mut self, _: Mat4) {}
    fn draw_sprite(&mut self, _: &DrawSprite) {}
    fn draw_mesh(&mut self, _: &DrawMesh) {}
    fn end_frame(&mut self) {}
    fn create_texture(&mut self, _: u32, _: u32, _: &[u8]) -> Option<TextureId> {
        None
    }
    fn dump_png(&self, _: &Path) -> std::io::Result<()> {
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "DX12 stub",
        ))
    }
}

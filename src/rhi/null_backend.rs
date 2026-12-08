//! Backend null: conta/registra draws sem rasterizar.
use super::framebuffer::Framebuffer;
use super::types::{DrawMesh, DrawSprite, RhiDevice, TextureId};
use crate::math::{Color, Mat4};
use std::path::Path;

pub struct NullRhi {
    width: u32,
    height: u32,
    dummy: Framebuffer,
    pub sprites: Vec<DrawSprite>,
    pub meshes: Vec<DrawMesh>,
    pub clears: u64,
    view_proj: Mat4,
}

impl NullRhi {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            dummy: Framebuffer::new(width, height),
            sprites: Vec::new(),
            meshes: Vec::new(),
            clears: 0,
            view_proj: Mat4::IDENTITY,
        }
    }
    pub fn draw_count(&self) -> usize {
        self.sprites.len() + self.meshes.len()
    }
}

impl RhiDevice for NullRhi {
    fn width(&self) -> u32 {
        self.width
    }
    fn height(&self) -> u32 {
        self.height
    }
    fn framebuffer(&self) -> &Framebuffer {
        &self.dummy
    }
    fn begin_frame(&mut self) {
        self.sprites.clear();
        self.meshes.clear();
    }
    fn clear(&mut self, _color: Color) {
        self.clears += 1;
    }
    fn set_view_proj(&mut self, view_proj: Mat4) {
        self.view_proj = view_proj;
    }
    fn draw_sprite(&mut self, sprite: &DrawSprite) {
        self.sprites.push(sprite.clone());
    }
    fn draw_mesh(&mut self, mesh: &DrawMesh) {
        self.meshes.push(mesh.clone());
    }
    fn end_frame(&mut self) {}
    fn create_texture(&mut self, _w: u32, _h: u32, _rgba: &[u8]) -> Option<TextureId> {
        None
    }
    fn dump_png(&self, _path: &Path) -> std::io::Result<()> {
        Ok(())
    }
}

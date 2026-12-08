use super::Framebuffer;
use crate::math::{Color, Mat4, Vec2, Vec3};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureId(pub u32);

#[derive(Clone, Copy, Debug)]
pub struct Viewport {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct MeshVertex {
    pub position: Vec3,
    pub color: Color,
}

#[derive(Clone, Debug)]
pub struct DrawSprite {
    pub center: Vec2,
    pub half_extents: Vec2,
    pub color: Color,
    pub texture: Option<TextureId>,
    pub rotation: f32,
}

#[derive(Clone, Debug)]
pub struct DrawMesh {
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u32>,
    pub transform: Mat4,
}

pub trait RhiDevice {
    fn width(&self) -> u32;
    fn height(&self) -> u32;
    fn framebuffer(&self) -> &Framebuffer;
    fn begin_frame(&mut self);
    fn clear(&mut self, color: Color);
    fn set_view_proj(&mut self, view_proj: Mat4);
    fn draw_sprite(&mut self, sprite: &DrawSprite);
    fn draw_mesh(&mut self, mesh: &DrawMesh);
    fn end_frame(&mut self);
    fn create_texture(&mut self, width: u32, height: u32, rgba: &[u8]) -> Option<TextureId>;
    fn dump_png(&self, path: &Path) -> std::io::Result<()>;
}

use crate::math::{Color, Vec2};
use crate::rhi::TextureId;

#[derive(Clone, Copy, Debug)]
pub struct Transform2D {
    pub position: Vec2,
    pub rotation: f32,
    pub scale: Vec2,
}
impl Default for Transform2D {
    fn default() -> Self {
        Self {
            position: Vec2::ZERO,
            rotation: 0.0,
            scale: Vec2::ONE,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Velocity {
    pub linear: Vec2,
    pub angular: f32,
}
impl Default for Velocity {
    fn default() -> Self {
        Self {
            linear: Vec2::ZERO,
            angular: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Sprite {
    pub half_extents: Vec2,
    pub color: Color,
    pub texture: Option<TextureId>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Player {
    pub speed: f32,
}

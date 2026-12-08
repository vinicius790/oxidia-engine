use crate::frustum::OrthoFrustum;
use crate::math::{Mat4, Vec2, Vec3};

#[derive(Clone, Debug)]
pub struct Camera2D {
    pub position: Vec2,
    pub zoom: f32,
    pub half_height: f32,
    pub aspect: f32,
    pub near: f32,
    pub far: f32,
}

impl Camera2D {
    pub fn new(aspect: f32, half_height: f32) -> Self {
        Self {
            position: Vec2::ZERO,
            zoom: 1.0,
            half_height,
            aspect,
            near: -100.0,
            far: 100.0,
        }
    }
    pub fn half_extents(&self) -> Vec2 {
        let hh = (self.half_height / self.zoom.max(1e-4)).abs();
        Vec2::new(hh * self.aspect, hh)
    }
    pub fn frustum(&self) -> OrthoFrustum {
        OrthoFrustum::from_center(self.position, self.half_extents())
    }
    pub fn view_matrix(&self) -> Mat4 {
        Mat4::translation(Vec3::new(-self.position.x, -self.position.y, 0.0))
    }
    pub fn projection_matrix(&self) -> Mat4 {
        let he = self.half_extents();
        Mat4::ortho(-he.x, he.x, -he.y, he.y, self.near, self.far)
    }
    pub fn view_proj(&self) -> Mat4 {
        self.projection_matrix().mul(self.view_matrix())
    }
    /// Converte coordenada de pixel (origem top-left) para posição no mundo 2D.
    pub fn screen_to_world(&self, px: Vec2, viewport: Vec2) -> Vec2 {
        let ndc_x = (px.x / viewport.x.max(1.0)) * 2.0 - 1.0;
        let ndc_y = 1.0 - (px.y / viewport.y.max(1.0)) * 2.0;
        let he = self.half_extents();
        Vec2::new(self.position.x + ndc_x * he.x, self.position.y + ndc_y * he.y)
    }
    /// Converte posição do mundo 2D para coordenada de pixel (origem top-left).
    pub fn world_to_screen(&self, world: Vec2, viewport: Vec2) -> Vec2 {
        let he = self.half_extents();
        let ndc_x = (world.x - self.position.x) / he.x.max(1e-6);
        let ndc_y = (world.y - self.position.y) / he.y.max(1e-6);
        Vec2::new((ndc_x * 0.5 + 0.5) * viewport.x, (1.0 - (ndc_y * 0.5 + 0.5)) * viewport.y)
    }
}

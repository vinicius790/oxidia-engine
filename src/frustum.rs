//! Frustum AABB test 2D (câmera ortográfica).

use crate::math::Vec2;

#[derive(Clone, Copy, Debug)]
pub struct Aabb2 {
    pub min: Vec2,
    pub max: Vec2,
}

impl Aabb2 {
    pub fn new(min: Vec2, max: Vec2) -> Self {
        Self { min, max }
    }

    pub fn intersects(self, other: Self) -> bool {
        self.min.x <= other.max.x
            && self.max.x >= other.min.x
            && self.min.y <= other.max.y
            && self.max.y >= other.min.y
    }
}

#[derive(Clone, Copy, Debug)]
pub struct OrthoFrustum {
    pub view: Aabb2,
}

impl OrthoFrustum {
    pub fn from_center(center: Vec2, half: Vec2) -> Self {
        Self {
            view: Aabb2::new(
                Vec2::new(center.x - half.x, center.y - half.y),
                Vec2::new(center.x + half.x, center.y + half.y),
            ),
        }
    }

    pub fn visible(&self, obj: Aabb2) -> bool {
        self.view.intersects(obj)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn culls_outside() {
        let f = OrthoFrustum::from_center(Vec2::new(0.0, 0.0), Vec2::new(1.0, 1.0));
        let inside = Aabb2::new(Vec2::new(0.0, 0.0), Vec2::new(0.5, 0.5));
        let outside = Aabb2::new(Vec2::new(10.0, 10.0), Vec2::new(11.0, 11.0));
        assert!(f.visible(inside));
        assert!(!f.visible(outside));
    }
}

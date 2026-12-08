pub fn aabb_on_screen(x: f32, y: f32, w: f32, h: f32, sw: f32, sh: f32) -> bool {
    x + w >= 0.0 && y + h >= 0.0 && x <= sw && y <= sh
}

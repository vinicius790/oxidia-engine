pub fn clamp_dt(dt: f32, max: f32) -> f32 {
    if dt > max {
        max
    } else if dt < 0.0 {
        0.0
    } else {
        dt
    }
}

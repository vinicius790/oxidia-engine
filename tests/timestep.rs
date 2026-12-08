use oxidia_engine::FixedTimestep;

#[test]
fn exact_multiple_produces_exact_steps() {
    let mut ts = FixedTimestep::new(60.0, 8);
    let mut n = 0u32;
    let r = ts.advance(1.0 / 60.0 * 3.0, |_| n += 1);
    assert_eq!(r.steps, 3);
    assert_eq!(n, 3);
    assert!(r.alpha < 1e-5);
}

#[test]
fn fractional_leaves_alpha() {
    let mut ts = FixedTimestep::new(10.0, 8);
    let mut n = 0u32;
    let r = ts.advance(0.25, |_| n += 1);
    assert_eq!(r.steps, 2);
    assert!((r.alpha - 0.5).abs() < 1e-5);
}

#[test]
fn spiral_of_death_clamped() {
    let mut ts = FixedTimestep::new(60.0, 4);
    let mut n = 0u32;
    let r = ts.advance(1.0, |_| n += 1);
    assert_eq!(r.steps, 4);
    assert_eq!(ts.stats().clamped_frames, 1);
}

#[test]
fn tick_n_counts_steps() {
    let mut ts = FixedTimestep::new(30.0, 8);
    let mut acc = 0.0f32;
    ts.tick_n(10, |dt| acc += dt);
    assert!((acc - 10.0 / 30.0).abs() < 1e-5);
    assert_eq!(ts.stats().total_steps, 10);
}

#[test]
fn zero_frame_dt_no_steps() {
    let mut ts = FixedTimestep::new(60.0, 8);
    assert_eq!(ts.advance(0.0, |_| panic!("no")).steps, 0);
}

use oxidia_engine::{Color, JobPool, Mat4, RhiDevice, SoftRhi, Vec2, World};
use oxidia_engine::rhi::DrawSprite;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

#[test]
fn job_panic_is_propagated_and_pool_survives() {
    let pool = JobPool::new(2);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.spawn(|| panic!("boom")).join();
    }));
    assert!(r.is_err());
    assert_eq!(pool.pending(), 0);
    let n = Arc::new(AtomicUsize::new(0));
    let n2 = Arc::clone(&n);
    pool.parallel_for(16, move |_| {
        n2.fetch_add(1, Ordering::SeqCst);
    });
    assert_eq!(n.load(Ordering::SeqCst), 16);
}

#[test]
fn concurrent_batches_do_not_interfere() {
    let pool = Arc::new(JobPool::new(4));
    let total = Arc::new(AtomicUsize::new(0));
    let hs: Vec<_> = (0..4)
        .map(|_| {
            let p = Arc::clone(&pool);
            let t = Arc::clone(&total);
            std::thread::spawn(move || {
                let t2 = Arc::clone(&t);
                p.parallel_for(50, move |_| {
                    t2.fetch_add(1, Ordering::SeqCst);
                });
            })
        })
        .collect();
    for h in hs {
        h.join().unwrap();
    }
    assert_eq!(total.load(Ordering::SeqCst), 200);
}

#[test]
fn resources_roundtrip() {
    let mut w = World::new();
    assert!(w.insert_resource(5u32).is_none());
    assert_eq!(w.insert_resource(7u32), Some(5));
    *w.resource_mut::<u32>().unwrap() += 1;
    assert_eq!(w.resource::<u32>(), Some(&8));
    assert_eq!(w.remove_resource::<u32>(), Some(8));
    assert!(w.resource::<u32>().is_none());
}

#[test]
fn alive_count_o1_tracks_spawn_despawn() {
    let mut w = World::new();
    let a = w.spawn();
    let _b = w.spawn();
    assert_eq!(w.alive_count(), 2);
    w.despawn(a);
    assert_eq!(w.alive_count(), 1);
    assert!(!w.despawn(a));
    assert_eq!(w.alive_count(), 1);
}

#[test]
fn coplanar_sprites_overlap_in_draw_order() {
    let mut r = SoftRhi::new(32, 32);
    r.clear(Color::BLACK);
    r.set_view_proj(Mat4::ortho(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0));
    for c in [Color::RED, Color::GREEN] {
        r.draw_sprite(&DrawSprite {
            center: Vec2::ZERO,
            half_extents: Vec2::new(0.5, 0.5),
            color: c,
            texture: None,
            rotation: 0.0,
        });
    }
    assert_eq!(r.framebuffer().get_pixel(16, 16), Color::GREEN);
}

#[test]
fn translucent_sprite_blends() {
    let mut r = SoftRhi::new(32, 32);
    r.clear(Color::rgb(0, 0, 200));
    r.set_view_proj(Mat4::ortho(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0));
    r.draw_sprite(&DrawSprite {
        center: Vec2::ZERO,
        half_extents: Vec2::new(0.5, 0.5),
        color: Color::rgba(200, 0, 0, 128),
        texture: None,
        rotation: 0.0,
    });
    let p = r.framebuffer().get_pixel(16, 16);
    assert!(p.r > 50 && p.b > 50, "{p:?}");
}

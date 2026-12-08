use oxidia_engine::math::{Color, Mat4, Vec2};
use oxidia_engine::rhi::{DrawSprite, Dx12Rhi, NullRhi, RhiDevice, VulkanRhi};

#[test]
fn vulkan_stub_create_fails_honestly() {
    let err = VulkanRhi::create(800, 600).unwrap_err();
    assert!(err.contains("nao implementado") || err.contains("stub") || err.contains("não"));
}

#[test]
fn dx12_stub_create_fails_honestly() {
    let err = Dx12Rhi::create(800, 600).unwrap_err();
    assert!(err.contains("nao implementado") || err.contains("stub") || err.contains("não"));
}

#[test]
fn null_rhi_logs_sprites() {
    let mut n = NullRhi::new(64, 64);
    n.begin_frame();
    n.clear(Color::BLACK);
    n.set_view_proj(Mat4::IDENTITY);
    n.draw_sprite(&DrawSprite {
        center: Vec2::new(0.0, 0.0),
        half_extents: Vec2::new(1.0, 1.0),
        color: Color::WHITE,
        texture: None,
        rotation: 0.0,
    });
    n.end_frame();
    assert_eq!(n.draw_count(), 1);
    assert_eq!(n.sprites.len(), 1);
    assert!(n.clears >= 1);
}

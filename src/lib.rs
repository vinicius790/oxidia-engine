//! oxidia_engine 10.0.0 — engine 2D/3D modular em Rust puro (`std`-only, zero dependências externas).
//! Suporta compilação seletiva por *Cargo feature collections* (`core`, `2d`, `3d`, `ui`,
//! `physics`, `audio`, `ai`, `net`, `script`, `editor`, `nextgen`, `full`).

// Núcleo base (`core` / sempre ativo)
pub mod assets;
pub mod camera;
pub mod cull2;
pub mod dt;
pub mod ecs;
pub mod events;
pub mod frustum;
pub mod game_loop;
pub mod hierarchy;
pub mod input;
pub mod jobs;
pub mod math;
pub mod math3d;
pub mod pak;
pub mod rhi;
pub mod scene;
pub mod sprite2d;

// Coleção `2d`
#[cfg(feature = "2d")]
pub mod input_actions;
#[cfg(feature = "2d")]
pub mod tilemap;

// Coleção `3d`
#[cfg(feature = "3d")]
pub mod gltf;
#[cfg(feature = "3d")]
pub mod pbr3d;
#[cfg(feature = "3d")]
pub mod render_graph;
#[cfg(feature = "3d")]
pub mod spatial3d;
#[cfg(feature = "3d")]
pub mod worldgen;

// Coleção `physics`
#[cfg(feature = "physics")]
pub mod anim_vfx;
#[cfg(feature = "physics")]
pub mod gjk_epa;
#[cfg(feature = "physics")]
pub mod physics2d;
#[cfg(feature = "physics")]
pub mod physics3d;

// Coleção `audio`
#[cfg(feature = "audio")]
pub mod audio_ai;
#[cfg(feature = "audio")]
pub mod audio_dsp;

// Coleção `ai`
#[cfg(feature = "ai")]
pub mod ai_nav;
#[cfg(feature = "ai")]
pub mod navigation;
#[cfg(feature = "ai")]
pub mod recast;

// Coleção `ui`
#[cfg(feature = "ui")]
pub mod ui;

// Coleção `script`
#[cfg(feature = "script")]
pub mod scripting;

// Coleção `net`
#[cfg(feature = "net")]
pub mod archetype;
#[cfg(feature = "net")]
pub mod net;

// Coleção `editor`
#[cfg(feature = "editor")]
pub mod app;
#[cfg(feature = "editor")]
pub mod editor;
#[cfg(feature = "editor")]
pub mod platform;

// Coleção `nextgen`
#[cfg(feature = "nextgen")]
pub mod nextgen;

#[cfg(feature = "editor")]
pub use app::{process_tiles_parallel, App, Plugin};
#[cfg(feature = "net")]
pub use archetype::ArchetypeWorld;
pub use camera::Camera2D;
pub use ecs::{CommandBuffer, Entity, ObserverEvent, Relations, Schedule, SparseSet, World};
pub use events::{Ease, Events, Pcg32, Tween};
pub use game_loop::{lerp_transform2d, FixedTimestep, FrameStats, TickResult};
pub use input::{InputState, Key, MouseButton};
pub use jobs::{JobHandle, JobPool, TaskGraph};
pub use math::{Color, Mat4, Vec2, Vec3, Vec4};
pub use math3d::{Aabb3, Mat3, Plane, Quat, Ray, Sphere, Transform3D};
pub use rhi::{
    decode_rgba_png, encode_rgba_png, DrawMesh, DrawSprite, Dx12Rhi, Framebuffer, MeshVertex,
    NullRhi, RhiDevice, SoftRhi, TextureId, VulkanRhi,
};
pub use scene::{DemoConfig, DemoScene, Player, Sprite, Transform2D, Velocity};

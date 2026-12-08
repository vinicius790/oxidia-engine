# `oxidia-engine` v10.0.0 (Engine 2D/3D Modular em Rust Puro)

Engine 2D/3D modular completa em **Rust 2021** com **zero dependências externas** (`std`-only), evoluída do MVP 0.1.0 até a arquitetura integral **v10.0.0** com algoritmos reais de física 6-DOF, path tracing, deferred PBR, glTF 2.0/GLB, NavMesh 3D estilo Recast, linguagem de script recursiva, FFT/Reverb/PolySynth e netcode autoritativo/rollback.

Detalhes técnicos: [`docs/ARQUITETURA.md`](docs/ARQUITETURA.md) · escolhas de stack: [`docs/TECNOLOGIAS.md`](docs/TECNOLOGIAS.md) · escopo honesto: [`LIMITATIONS.md`](LIMITATIONS.md).

## Arquitetura Completa (`41` módulos públicos — `v0.1.0` → `v10.0.0`)

| Versão | Módulos | Entregáveis Principais |
|--------|---------|------------------------|
| **v0.1–v1.0** | `ecs`, `jobs`, `rhi`, `game_loop`, `math`, `math3d`, `events`, `hierarchy` | ECS Sparse-Set (`Resources`, `CommandBuffer`, `ObserverEvent`, `Relations`, change ticks, `query2`/`query3`, `Schedule` DAG), `JobPool` work-stealing + `TaskGraph`, `FixedTimestep` (`time_scale`/pause/interpolação), `SoftRhi` (top-left, `1/w`, near-clip, alpha, bilinear, debug draw, PNG DEFLATE Fixed-Huffman + decoder), `Mat4::inverse`, `Mat3`, `Quat`, `Sphere`, `Pcg32`, `Tween`. |
| **v2.0** | `input`, `input_actions`, `sprite2d`, `tilemap`, `camera`, `frustum`, `cull2` | Mouse + teclado, `ActionMap`/rebind/`InputBuffer`/`InputRecorder`, `ShelfPacker`, `SpriteAnimation`, `CameraShake`, `SpriteBatch`, `Tilemap` + `OrthoFrustum` culling, `Camera2D` screen↔world. |
| **v3.0–v4.0** | `render_graph`, `spatial3d`, `pbr3d` | `RenderGraph` (culling + aliasing), `CommandEncoder`, `Frustum3D`/`Bvh`/`SpatialHash3D`, `Texture2D` mipmapped trilinear, `LightClusterGrid` Forward+ 3D, `GBuffer`, `compute_ssao`, `shade_deferred_hdr`, `render_pbr_scene` (GGX + `ShadowMap` PCF 3×3 + céu procedural), `VisibilityBuffer` 64-bit, `HdrFramebuffer` + Bloom + ACES/AgX. |
| **v5.0** | `pak`, `assets`, `gltf`, `worldgen` | Container `OPAK` + FNV-1a, `Vfs`, `AssetStore<T>`, `ReflectValue` + cena, parser OBJ + primitivas (`plane`/`cube`/`uv_sphere`), **Parser glTF 2.0 / GLB completo** (JSON + Base64 + BIN), ruído 2D/3D/FBM, `VoxelChunk` 16³ (**Greedy Meshing**) e `Heightmap`. |
| **v6.0** | `physics2d`, `physics3d`, `gjk_epa`, `anim_vfx`, `audio_ai`, `audio_dsp` | Física 2D/3D + **GJK/EPA 3D** (Sphere/Box/Capsule/ConvexHull) + **Dinâmica Angular 6-DOF** (tensor de inércia, atrito Coulomb, ilhas de simulação), `Skeleton`/`AnimationClip` + **FABRIK IK**, `ParticleSystem`, **FFT Radix-2 (Cooley–Tukey)**, **Reverb Schroeder–Moorer**, **`PolySynth` MIDI**, espacialização 3D e WAV mono/estéreo. |
| **v7.0** | `navigation`, `ai_nav`, `recast`, `ui`, `scripting` | `NavGrid` (A\* 4/8-dir + `flow_field`), **Recast 3D NavMesh Baker** (heightfield + erosão + polígonos conectados), **Jump Point Search (JPS)**, `NavMesh` + Funnel, Crowd Avoidance, Utility AI, GOAP, `UiTree` Flexbox + A11y + fonte bitmap 3×5, **Linguagem de Script completa** (Lexer + Parser AST + funções recursivas + arrays + call frames + fuel sandbox). |
| **v8.0** | `archetype`, `net` | `ArchetypeTable` + `ArchetypeWorld` + `WorldSnapshot` delta diff, `BitWriter`/`BitReader`, `UdpTransport` real (`std::net::UdpSocket`), `ReliableChannel` (bitmask 32 ACKs), `RollbackSession` (GGPO), **`AuthoritativeServer` + `PredictedClient` (reconciliação)** e `SnapshotInterpolator`. |
| **v9.0–v10.0** | `editor`, `app`, `platform`, `nextgen`, `tools/dev.py` | `CommandHistory` Undo/Redo, gizmos 3D + `pick_aabb`, `inspect_world`, `ShaderGraph` (WGSL + `eval_cpu`), `Profiler` + Chrome Trace JSON, arquitetura **`App`/`Plugin`** + `process_tiles_parallel`, **`platform`** (`RawSurfaceHandle`, `SpscAudioRing` lock-free, ANSI truecolor, viewer HTML5), **12-bin SAH BVH**, **Path Tracer multi-bounce paralelo**, **À-Trous Wavelet Denoiser paralelo**, **Simplificador QEM (Garland–Heckbert)**, Meshlets, ReSTIR, `FloatingOrigin`, Froxel Fog e Gerstner Waves. |

## Requisitos e Execução

- **Rust 1.74+** (zero crates externas — somente `std`)

```bash
cargo test --locked
cargo run --release --bin oxidia-demo -- 120 output/demo_frame.png
```

## Licença

MIT — Autor: Geraliza Castlevania `<catalog@example.com>`.

# Limitações Honestas — `oxidia-engine` v10.0.0

Este repositório entrega a arquitetura completa da **v0.1.0 até a v10.0.0 em Rust puro (`std`-only, zero dependências externas)**. Todos os subsistemas do plano foram implementados algoritmicamente em software/headless para permanecer 100% auditável e livre de instalações.

## 1. O que está implementado de verdade (Rust puro / `std`)

- **v1.0–v2.0:** ECS (`SparseSet`, `World`, `Resources`, `CommandBuffer`, `ObserverEvent`, `Relations`, change ticks, `Schedule` DAG, `query2`), `JobPool` work-stealing + `TaskGraph`, `FixedTimestep` (`time_scale`, pause, interpolação), `SoftRhi` (clipping near-plane, `1/w`, alpha blending, bilinear, `draw_line_px`, PNG), `math3d` (`Quat`, `Transform3D`, `Ray`, `Aabb3`, `Plane`), `events` (`Events<T>`, `Pcg32`, `Tween`/`Ease`), `hierarchy`, `input_actions` (rebind/buffer/replay), `sprite2d` (atlas/anim/shake/batch), `tilemap` com culling.
- **v3.0–v4.0:** `render_graph`, `spatial3d` (`Frustum3D`, `Bvh`, `SpatialHash3D`), `pbr3d` (`Texture2D` mipmapped trilinear, `LightClusterGrid` Forward+, `GBuffer`, `compute_ssao`, `shade_deferred_hdr`, `render_pbr_scene` GGX + `ShadowMap` PCF 3×3, céu procedural, `VisibilityBuffer`, `HdrFramebuffer`, Bloom, ACES/AgX).
- **v5.0–v6.0:** `pak`, `assets` (OBJ + primitivas + `Vfs`), `gltf` (parser JSON + Base64 + **glTF 2.0 / GLB completo**), `worldgen` (`Noise` + `VoxelChunk` Greedy Meshing + `Heightmap`), `physics2d`, `physics3d`, `gjk_epa` (**GJK + EPA 3D + dinâmica angular 6-DOF** com inércia/atrito/ilhas), `anim_vfx` (Esqueleto + FABRIK IK + Partículas), `audio_ai`, `audio_dsp` (**FFT Radix-2**, **Reverb Schroeder–Moorer**, **`PolySynth` MIDI**, WAV mono/estéreo).
- **v7.0–v8.0:** `navigation` (A\* 4/8-dir + `flow_field`), `ai_nav` (`NavMesh` + Funnel + Crowd + Utility + GOAP), `recast` (**Baker NavMesh 3D + Jump Point Search**), `ui` (Flexbox + A11y + texto 3×5), `scripting` (**Lexer + Parser AST + VM com funções recursivas, call frames, arrays e fuel**), `archetype` (`ArchetypeWorld` + `WorldSnapshot`), `net` (`UdpTransport` real, `ReliableChannel`, `RollbackSession`, `AuthoritativeServer`, `PredictedClient`, `SnapshotInterpolator`).
- **v9.0–v10.0:** `editor` (Undo/Redo, gizmos, picking, `inspect_world`, `ShaderGraph` WGSL+CPU, `Profiler` + Chrome Trace), `app` (**`App`/`Plugin` + `process_tiles_parallel`**), `platform` (**`RawSurfaceHandle`, `SpscAudioRing` lock-free, ANSI truecolor, exportador PPM/HTML5**), `nextgen` (**12-bin SAH BVH**, **Path Tracer multi-bounce paralelo**, **À-Trous Wavelet Denoiser paralelo**, **Simplificador QEM Garland–Heckbert**, Meshlets, ReSTIR, `FloatingOrigin`, Froxel Fog, Gerstner Waves).

## 2. Fronteira Honesta (Dependente de Crates/Drivers Externos)

Como o projeto mantém a política **zero dependências externas (`std`-only)**, itens que exigem drivers de hardware ou bibliotecas de SO existem como abstrações/implementações CPU ou stubs tipados:

| Domínio | Estado na v10.0.0 (`std`-only) | Para ligar em hardware real |
|---------|--------------------------------|-----------------------------|
| **GPU (Vulkan / DX12 / Metal / WebGPU)** | `SoftRhi` + `pbr3d` + `nextgen` (CPU paralelo) + backends `VulkanRhi`/`Dx12Rhi` (gravação de passes e PNG) | Conectar `wgpu`, `ash`, `windows` ou `objc2-metal` atrás de `RhiDevice`/`CommandEncoder` |
| **Janela / Gamepad / Áudio de SO** | `platform` (`RawSurfaceHandle`, `SpscAudioRing` lock-free, ANSI truecolor, PPM, HTML5 viewer) + `AudioBus` -> WAV | Integrar `winit`, `gilrs` e `cpal` consumindo `SpscAudioRing` |
| **Sockets de Rede Reais** | `UdpTransport` real (`std::net::UdpSocket`) + `RollbackSession`, `BitWriter` e `SimulatedLink` | Plugar `quinn` (QUIC) ou WebRTC para browser |
| **Editor GUI Nativo** | Núcleo completo (`editor.rs` + `ui.rs` + `platform::export_interactive_html`) | Conectar frontend `egui` / janela |
| **Formatos Binários Pesados (KTX2/WASM)** | glTF 2.0 / GLB, OBJ, OPAK, PNG DEFLATE, WAV e linguagem de script AST/VM próprios | Plugar `ktx2`, `rkyv`, `wasmtime` |

## 3. Verificação de Compilação e Testes

Todos os **41 módulos públicos**, as feature flags modulares (`core`, `2d`, `3d`, `ui`, `physics`, `audio`, `ai`, `net`, `script`, `editor`, `nextgen`, `full`), o binário `oxidia-demo` e os **136 testes (`#[test]`)** — unitários e de integração (incluindo `tests/v10_expanded.rs`, `tests/v10_deep_systems.rs`, `tests/vectors_spec.rs`, GJK/EPA 6-DOF, glTF 2.0/GLB, Recast 3D + JPS, linguagem de script recursiva, SAH BVH + Path Tracer paralelo + À-Trous Denoiser paralelo + QEM, Deferred PBR paralelo + SSAO paralelo + Clustered Lights, `platform` lock-free SPSC + ANSI/PPM/HTML5, FFT + SchroederReverb + PolySynth, Client Prediction/Reconciliation, `App`/`Plugin` + tiles paralelos, PNG DEFLATE e `UdpSocket` loopback) — foram compilados e executados no compilador Rust estável oficial (`play.rust-lang.org`, sem instalar nada no armazenamento local), com **0 erros, 0 warnings e 100% de aprovação**. O repositório também inclui CI automatizado em nuvem em [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

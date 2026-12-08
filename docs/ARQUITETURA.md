# Arquitetura — `oxidia-engine` v10.0.0 (41 módulos)

Engine 2D/3D pedagógica e modular em **Rust 2021 puro (`std`-only)**, estruturada em **41 módulos** desacoplados evoluídos da `v0.1.0` até a `v10.0.0`.

## Visão Geral em Camadas (41 Módulos)

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│ Runtime, Plataforma, Demo & Ferramentas (`src/bin/demo.rs`, `app`,          │
│   `platform`, `editor`, `ui`)                                               │
├─────────────────────────────────────────────────────────────────────────────┤
│ Gameplay, Física 6-DOF, IA 3D, Áudio, Script & Rede (`scene`, `physics2d`,  │
│   `physics3d`, `gjk_epa`, `anim_vfx`, `audio_ai`, `audio_dsp`, `navigation`,│
│   `ai_nav`, `recast`, `scripting`, `net`)                                   │
├─────────────────────────────────────────────────────────────────────────────┤
│ Render, Culling, PBR Multi-Thread & Next-Gen (`rhi`, `render_graph`,        │
│   `pbr3d`, `spatial3d`, `frustum`, `cull2`, `camera`, `sprite2d`,           │
│   `tilemap`, `worldgen`, `nextgen`)                                         │
├─────────────────────────────────────────────────────────────────────────────┤
│ Dados, Concorrência, Assets & Matemática (`ecs`, `archetype`, `jobs`,       │
│   `assets`, `pak`, `gltf`, `game_loop`, `dt`, `input`, `input_actions`,     │
│   `events`, `hierarchy`, `math`, `math3d`)                                  │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 1. Runtime Unificado, Plataforma, Núcleo de Dados & Concorrência (`v1.0` / `v8.0` / `v10.0`)

- **Runtime & Plugins (`src/app.rs`):**
  - `App` e trait `Plugin` (estilo Bevy) integrando `World`, `Schedule` DAG, `JobPool`, `FixedTimestep` e `Profiler`, além de `process_tiles_parallel` para composição/pós-processamento paralelo em tiles sobre `Framebuffer`.
- **Abstração de Plataforma & I/O Lock-Free (`src/platform.rs`):**
  - `RawSurfaceHandle` multiplataforma (Win32/X11/Wayland/Cocoa/Web/Headless), `SpscAudioRing` *lock-free* (single-producer/single-consumer com átomos `Acquire`/`Release` para callback de áudio sem alocação), apresentador terminal **ANSI truecolor** (half-block UTF-8 `▀`) e gerador **HTML5 Canvas viewer** standalone.
- **ECS Híbrido (`src/ecs/`, `src/archetype.rs`):**
  - `World` com `SparseSet<T>` type-erased sem duplo boxing (`ErasedStorage`), `EntityAllocator` O(1), `Resources`, `CommandBuffer` diferido, `ObserverEvent` (`OnAdd`/`OnRemove`), `Relations` tipadas com índice reverso, detecção de mudanças (`change_tick`) e `Schedule` DAG com detecção de conflitos leitura/escrita.
  - `ArchetypeWorld` / `ArchetypeTable` SoA para tabelas contíguas de alta densidade + `WorldSnapshot` com diff esparso para rollback/rede.
- **Job System (`src/jobs/`):**
  - `JobPool` com deques locais por worker e *work-stealing* (`pop_front` local / `pop_back` remoto), `JobHandle`, `Latch` isolado por batch, captura/propagação segura de `panic`, chunking automático em `parallel_for` e `TaskGraph` DAG por ondas.
- **Loop, Delta-Time, Input, Hierarquia & Matemática (`game_loop`, `dt`, `events`, `input`, `input_actions`, `hierarchy`, `math`, `math3d`):**
  - `FixedTimestep` com `time_scale`, `paused`, anti-spiral e `lerp_transform2d`; sanitização e clamp temporal em `dt`.
  - `InputState` (`Key`, `MouseButton`), `ActionMap`/rebind/`InputBuffer`/`InputRecorder`, `Events<T>` double-buffered, `Pcg32` determinístico, `Tween`/`Ease`, hierarquia `Parent`/`Children` sem ciclos e álgebra linear 2D/3D (`Vec2`/`Vec3`/`Vec4`/`Mat3`/`Mat4`/`Quat`/`Transform3D`/`Aabb3`/`Sphere`/`Plane`/`Ray`).

## 2. Gráficos, Render Graph, PBR Multi-Thread & Next-Gen (`v2.0`–`v4.0`, `v10.0`)

- **RHI & Pipeline 2D (`src/rhi/`, `camera`, `cull2`, `sprite2d`, `tilemap`):**
  - Trait `RhiDevice` + `SoftRhi` (clipping homogêneo near-plane, interpolação `1/w`, alpha blending, amostragem bilinear, Bresenham `draw_line_px`, codec PNG RGBA embutido `encode_rgba_png`/`decode_rgba_png`) + `NullRhi` + stubs tipados `VulkanRhi`/`Dx12Rhi`.
  - `Camera2D`, culling espacial 2D (`cull2`), batching/ordenação de sprites/atlas (`sprite2d`) e camadas de tiles com colisão (`tilemap`).
- **Render Graph & Comandos (`render_graph.rs`, `pbr3d.rs`):**
  - DAG de passes com culling de passes mortos, tempo de vida de recursos e aliasing de memória transiente; `CommandEncoder` e `PipelineDesc`.
- **Pipeline 3D & PBR Paralelo (`frustum.rs`, `spatial3d.rs`, `pbr3d.rs`):**
  - Culling de frustum (`frustum`, `Frustum3D` Gribb–Hartmann), `Bvh`, `Camera3D`, Cook-Torrance GGX PBR, luzes Direcional/Pontual/Spot, `ShadowMap` com PCF 3×3, céu atmosférico procedural, `VisibilityBuffer` 64-bit, `HdrFramebuffer`, Bloom, Tone Mapping (Reinhard, ACES Filmic, AgX) e rasterização/shading **3D PBR multi-thread** particionada via `JobPool`.
- **Next-Gen & Path Tracing Multi-Thread (`nextgen.rs`):**
  - Virtual Geometry (`Meshlet` ≤64v/≤124t com esfera e cone de normais para backface culling), **SAH BVH** (`SahBvh`) + Software Ray/Path Tracing Monte Carlo (importância cosseno + GGX) paralelizado em faixas/tiles pelo `JobPool`, **ReSTIR `Reservoir`** (WRS + merge espaço-temporal), `DVec3` + `FloatingOrigin`, `integrate_froxel_fog` e `gerstner_wave`.

## 3. Assets (OPAK/OBJ/glTF 2.0), Mundo Procedural, Física 6-DOF, Animação & Áudio (`v5.0`–`v6.0`, `v10.0`)

- **Assets & glTF 2.0 (`pak.rs`, `assets.rs`, `gltf.rs`):**
  - Arquivo binário `OPAK` com checksum FNV-1a, `Vfs` (overlay + paks), `AssetStore<T>` geracional, `ReflectValue` + serializador textual de cena, parser OBJ + `optimize_vertex_fetch`.
  - Parser **glTF 2.0 / GLB** completo em Rust puro (`gltf.rs`): parser recursivo `JsonValue`, decoder **Base64** (RFC 4648 para data URIs), container binário **GLB 2.0** (`0x46546C67`, chunks JSON + BIN) e extração de `bufferViews`/`accessors` para `StaticMesh` e `PbrMaterial`.
- **Procedural (`worldgen.rs`):** ruído 2D/3D + FBM determinístico, `VoxelChunk` 16³ com **Greedy Meshing** e `Heightmap`.
- **Física 2D, 3D & GJK+EPA 6-DOF (`physics2d.rs`, `physics3d.rs`, `gjk_epa.rs`):**
  - Solver 2D AABB (`physics2d`) e solver 3D (`physics3d`: Sphere/Box, BVH broadphase, impulsos, `DistanceJoint3D` XPBD, `CharacterController3D`, raycast).
  - Colisão convexa 3D exata e dinâmica **6-DOF** (`gjk_epa.rs`): **GJK** (Gilbert–Johnson–Keerthi) + **EPA** (Expanding Polytope Algorithm) para `Sphere`, `Box`, `Capsule` e `ConvexHull`, extraindo normal, profundidade e ponto de contato, combinados a corpos rígidos 6-DOF (`Quat`, tensor de inércia inverso, impulso angular, atrito de Coulomb e *sleeping islands* por Union-Find).
- **Cena, Animação & Áudio (`scene/`, `anim_vfx.rs`, `audio_ai.rs`, `audio_dsp.rs`):**
  - `DemoScene`/`DemoConfig` (`scene`), `Skeleton`, `AnimationClip`, blending SLERP/LERP, **FABRIK IK**, `ParticleSystem` determinístico, `Mixer`, `AudioBus` DSP (`Oscillator`, `BiquadFilter`, `DelayLine`), espacialização 3D e escrita WAV PCM-16.

## 4. IA (NavGrid, NavMesh, Recast 3D + JPS), UI, Scripting, Rede & Editor (`v7.0`–`v10.0`)

- **IA & Navegação 2D/3D (`navigation.rs`, `ai_nav.rs`, `recast.rs`, `audio_ai.rs`):**
  - `NavGrid` (A\* + `flow_field`), `NavMesh` poligonal + **Funnel string-pulling**, Crowd Avoidance, Behavior Tree, Utility AI e **GOAP**.
  - **Recast 3D NavMesh Baker + JPS (`recast.rs`):** voxelização de `StaticMesh` 3D em heightfield 2.5D, filtragem por inclinação máxima (`max_slope_deg`) e degrau (`max_step_height`), erosão pelo raio do agente via Distance Transform 2D, geração automática de `NavMesh` conectada por portais e **Jump Point Search (JPS)** para grids abertos.
- **UI (`ui.rs`):** `UiTree` com layout **Flexbox**, hit-testing, foco direcional, snapshot de acessibilidade (`A11yNode`) e render via `RhiDevice`.
- **Scripting (`scripting.rs`):** VM bytecode sandboxed (`ScriptVm`) com **fuel metering** anti-loop infinito, funções host e snapshot/restore de globais para hot-reload.
- **Networking (`net.rs`):** `BitWriter`/`BitReader`, `RollbackSession` (GGPO-style com snapshots/ressimulação) e `SimulatedLink` com latência e perda de pacotes.
- **Editor & Observabilidade (`editor.rs`, `tools/dev.py`):** `CommandHistory` Undo/Redo, matemática de gizmos 3D com snapping, `ShaderGraph` com codegen **WGSL**, `Profiler` CPU com percentis e exportação Chrome Trace JSON.

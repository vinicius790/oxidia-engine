# Tecnologias — `oxidia-engine` v10.0.0 (41 módulos)

| Escolha | Motivo |
|---------|--------|
| **Rust 2021 (`std`-only, 41 módulos)** | Zero crates externas — todos os algoritmos da `v0.1` à `v10.0` (41 módulos cobrindo runtime, ECS, física, render, áudio, IA, rede e ferramentas) são 100% legíveis, auditáveis e portáteis. |
| **Runtime `App`/`Plugin` + Tiles Paralelos (`app`)** | Composição modular estilo Bevy unindo `World`, `Schedule` DAG, `JobPool`, `FixedTimestep`, `Profiler` e `process_tiles_parallel` sobre `Framebuffer`. |
| **Plataforma & Áudio Lock-Free (`platform`)** | `RawSurfaceHandle` agnóstico de SO, buffer circular `SpscAudioRing` *lock-free* para callbacks de áudio em tempo real, saída terminal **ANSI truecolor** e visualizador **HTML5 Canvas** standalone. |
| **ECS Híbrido (Sparse-Set + Archetype)** | `SparseSet` com `Observers`, `Relations`, `CommandBuffer`, change ticks e `Schedule` DAG + `ArchetypeTable` SoA e `WorldSnapshot` esparso para rollback/rede. |
| **JobPool Work-Stealing + TaskGraph** | Deques locais por worker com roubo remoto, `Latch` por batch, propagação segura de `panic` e execução de grafos DAG em ondas. |
| **SoftRhi + PBR Multi-Thread + Path Tracing (`pbr3d`, `nextgen`)** | Rasterizador CPU (`1/w`, near-plane clip, alpha, bilinear), `RenderGraph` com aliasing, Cook-Torrance GGX PBR, HDR/Bloom/ACES/AgX, VisBuffer 64-bit, `Meshlet`, SAH BVH + Ray/Path Tracing Monte Carlo e ReSTIR paralelizados via `JobPool`. |
| **PNG + WAV + OPAK + OBJ + glTF 2.0 / GLB (`gltf`)** | Codecs próprios para PNG RGBA, WAV PCM-16, pacote `OPAK` (FNV-1a), OBJ e parser completo **glTF 2.0 / GLB** (JSON recursivo + Base64 RFC 4648 + chunks binários) sem dependências externas. |
| **Física 3D GJK + EPA & 6-DOF (`gjk_epa`, `physics3d`)** | Colisão convexa exata via GJK + EPA (`Sphere`, `Box`, `Capsule`, `ConvexHull`), dinâmica rígida 6-DOF (`Quat`, tensor de inércia, atrito de Coulomb, ilhas Union-Find) e juntas XPBD. |
| **IA 3D Recast NavMesh + JPS (`recast`, `ai_nav`)** | Voxelização 2.5D de malhas 3D, erosão por raio de agente e geração de `NavMesh` conectada compatível com Funnel, além de **Jump Point Search (JPS)**, GOAP, Utility AI e Behavior Trees. |
| **WGSL Codegen + VM Script + Rollback Netcode** | `ShaderGraph` gera WGSL válido pronto para `wgpu`; `ScriptVm` oferece sandbox determinística com *fuel metering*; `RollbackSession` implementa netcode determinístico estilo GGPO. |
| **Backends GPU nativos (stubs tipados)** | `VulkanRhi` e `Dx12Rhi` fixam a superfície de API sem obrigar drivers/SDKs externos; consulte [`LIMITATIONS.md`](../LIMITATIONS.md). |

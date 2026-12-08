//! Runtime unificado estilo Bevy (`App` + `Plugin`) e processamento paralelo em tiles sobre `Framebuffer`.
//! Puro `std`-only, integrando ECS (`World`/`Schedule`), `JobPool`, `FixedTimestep` e `Profiler`.

use crate::ecs::{Schedule, World};
use crate::editor::Profiler;
use crate::game_loop::{FixedTimestep, TickResult};
use crate::jobs::JobPool;
use crate::math::Color;
use crate::rhi::Framebuffer;
use std::any::TypeId;
use std::sync::{Arc, Mutex};

/// Trait de plugin modular (estilo Bevy) para registrar recursos, sistemas e sub-plugins no `App`.
pub trait Plugin {
    fn name(&self) -> &str;
    fn build(&self, app: &mut App);
}

/// Runtime principal da engine reunindo ECS, agendador DAG, pool de jobs, fixed timestep e profiler.
pub struct App {
    pub world: World,
    pub schedule: Schedule,
    pub jobs: JobPool,
    pub timestep: FixedTimestep,
    pub profiler: Profiler,
    plugins: Vec<String>,
}

impl Default for App {
    fn default() -> Self {
        Self::new()
    }
}

impl App {
    pub fn new() -> Self {
        Self {
            world: World::new(),
            schedule: Schedule::new(),
            jobs: JobPool::new(2),
            timestep: FixedTimestep::new(60.0, 8),
            profiler: Profiler::new(1024),
            plugins: Vec::new(),
        }
    }

    /// Configura a quantidade de threads worker no `JobPool` (`0` usa o paralelismo disponível).
    pub fn with_workers(mut self, workers: usize) -> Self {
        self.jobs = JobPool::new(workers);
        self
    }

    /// Configura a taxa fixa de simulação em Hz do `FixedTimestep`.
    pub fn with_hz(mut self, hz: f32) -> Self {
        self.timestep = FixedTimestep::new(hz, 8);
        self
    }

    /// Registra um `Plugin`, armazena seu nome e executa `Plugin::build(self)`.
    pub fn add_plugin<P: Plugin>(&mut self, plugin: P) -> &mut Self {
        self.plugins.push(plugin.name().to_string());
        plugin.build(self);
        self
    }

    /// Insere ou substitui um recurso global no `World`.
    pub fn insert_resource<T: Send + Sync + 'static>(&mut self, value: T) -> &mut Self {
        self.world.insert_resource(value);
        self
    }

    /// Registra um sistema no DAG `Schedule` com dependências explícitas de leitura/escrita e ordem.
    pub fn add_system<F: FnMut(&mut World) + Send + 'static>(
        &mut self,
        name: &str,
        reads: &[TypeId],
        writes: &[TypeId],
        after: &[&str],
        f: F,
    ) -> &mut Self {
        self.schedule.add_system(name, reads, writes, after, f);
        self
    }

    /// Avança o acumulador de tempo fixo por `frame_dt`, executando o `Schedule` a cada passo fixo
    /// sob medição do `Profiler`.
    pub fn step_fixed(&mut self, frame_dt: f32) -> Result<TickResult, &'static str> {
        let timestep = &mut self.timestep;
        let profiler = &mut self.profiler;
        let schedule = &mut self.schedule;
        let world = &mut self.world;
        let mut err: Option<&'static str> = None;
        let res = timestep.advance(frame_dt, |_fixed_dt| {
            if err.is_none() {
                if let Err(e) = profiler.scope("fixed_step", || schedule.run(world)) {
                    err = Some(e);
                }
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
        Ok(res)
    }

    /// Executa exatamente `ticks` passos fixos determinísticos, retornando o total de execuções de sistemas.
    pub fn run_ticks(&mut self, ticks: u32) -> Result<usize, &'static str> {
        let timestep = &mut self.timestep;
        let profiler = &mut self.profiler;
        let schedule = &mut self.schedule;
        let world = &mut self.world;
        let mut executed = 0usize;
        let mut err: Option<&'static str> = None;
        timestep.tick_n(ticks, |_fixed_dt| {
            if err.is_none() {
                match profiler.scope("fixed_step", || schedule.run(world)) {
                    Ok(n) => executed += n,
                    Err(e) => err = Some(e),
                }
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
        Ok(executed)
    }

    /// Retorna os nomes dos plugins registrados na ordem de instalação.
    pub fn plugin_names(&self) -> &[String] {
        &self.plugins
    }
}

/// Processa todos os pixels do `Framebuffer` em tiles `tile_size x tile_size` em paralelo sobre `pool`,
/// gravando o resultado de volta de forma 100% determinística e segura (sem `unsafe`).
pub fn process_tiles_parallel<F>(fb: &mut Framebuffer, pool: &JobPool, tile_size: u32, f: F)
where
    F: Fn(u32, u32, Color) -> Color + Send + Sync + 'static,
{
    let w = fb.width;
    let h = fb.height;
    let expected_len = (w as usize).saturating_mul(h as usize).saturating_mul(4);
    if w == 0 || h == 0 || fb.color.len() < expected_len {
        return;
    }

    let tile = tile_size.max(1).min(w.max(h));
    let tiles_x = (w + tile - 1) / tile;
    let tiles_y = (h + tile - 1) / tile;
    let total_tiles = (tiles_x as usize) * (tiles_y as usize);

    let src = Arc::new(std::mem::take(&mut fb.color));
    let f = Arc::new(f);
    let tile_outputs: Arc<Vec<Mutex<Vec<u8>>>> = Arc::new(
        (0..total_tiles)
            .map(|_| Mutex::new(Vec::new()))
            .collect(),
    );

    {
        let src = Arc::clone(&src);
        let f = Arc::clone(&f);
        let tile_outputs = Arc::clone(&tile_outputs);
        pool.parallel_for(total_tiles, move |tile_idx| {
            let tx = (tile_idx as u32) % tiles_x;
            let ty = (tile_idx as u32) / tiles_x;
            let x0 = tx * tile;
            let y0 = ty * tile;
            let x1 = (x0 + tile).min(w);
            let y1 = (y0 + tile).min(h);
            let tw = (x1 - x0) as usize;
            let th = (y1 - y0) as usize;
            let mut buf = Vec::with_capacity(tw * th * 4);
            for y in y0..y1 {
                let row_base = (y as usize) * (w as usize);
                for x in x0..x1 {
                    let i = (row_base + x as usize) * 4;
                    let c = Color::rgba(src[i], src[i + 1], src[i + 2], src[i + 3]);
                    let out = f(x, y, c);
                    buf.push(out.r);
                    buf.push(out.g);
                    buf.push(out.b);
                    buf.push(out.a);
                }
            }
            *tile_outputs[tile_idx].lock().unwrap() = buf;
        });
    }

    let mut dst = Arc::try_unwrap(src).unwrap_or_else(|arc| (*arc).clone());
    for tile_idx in 0..total_tiles {
        let tx = (tile_idx as u32) % tiles_x;
        let ty = (tile_idx as u32) / tiles_x;
        let x0 = tx * tile;
        let y0 = ty * tile;
        let x1 = (x0 + tile).min(w);
        let y1 = (y0 + tile).min(h);
        let tw = (x1 - x0) as usize;
        let buf = tile_outputs[tile_idx].lock().unwrap();
        for (row_off, y) in (y0..y1).enumerate() {
            let dst_start = ((y as usize) * (w as usize) + x0 as usize) * 4;
            let src_start = row_off * tw * 4;
            dst[dst_start..dst_start + tw * 4]
                .copy_from_slice(&buf[src_start..src_start + tw * 4]);
        }
    }
    fb.color = dst;
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Counter(u32);
    struct Log(Vec<&'static str>);

    struct SubPlugin;
    impl Plugin for SubPlugin {
        fn name(&self) -> &str {
            "sub_plugin"
        }
        fn build(&self, app: &mut App) {
            app.add_system(
                "second",
                &[TypeId::of::<Counter>()],
                &[TypeId::of::<Log>()],
                &["first"],
                |world| {
                    let c = world.resource::<Counter>().unwrap().0;
                    if c > 0 {
                        world.resource_mut::<Log>().unwrap().0.push("second");
                    }
                },
            );
        }
    }

    struct CorePlugin;
    impl Plugin for CorePlugin {
        fn name(&self) -> &str {
            "core_plugin"
        }
        fn build(&self, app: &mut App) {
            app.insert_resource(Counter(0))
                .insert_resource(Log(Vec::new()))
                .add_system(
                    "first",
                    &[],
                    &[TypeId::of::<Counter>(), TypeId::of::<Log>()],
                    &[],
                    |world| {
                        world.resource_mut::<Counter>().unwrap().0 += 1;
                        world.resource_mut::<Log>().unwrap().0.push("first");
                    },
                )
                .add_plugin(SubPlugin);
        }
    }

    #[test]
    fn app_plugins_fluent_builders_and_run_ticks() {
        let mut app = App::new().with_workers(3).with_hz(100.0);
        assert_eq!(app.jobs.worker_count(), 3);
        assert!((app.timestep.fixed_dt() - 0.01).abs() < 1e-6);

        app.add_plugin(CorePlugin);
        assert_eq!(app.plugin_names(), &["core_plugin", "sub_plugin"][..]);

        let executed = app.run_ticks(4).unwrap();
        assert_eq!(executed, 8);
        assert_eq!(app.world.resource::<Counter>().unwrap().0, 4);
        assert_eq!(app.world.tick(), 4);
        assert_eq!(app.timestep.stats().total_steps, 4);
        assert_eq!(
            app.world.resource::<Log>().unwrap().0,
            vec!["first", "second", "first", "second", "first", "second", "first", "second"]
        );
        let summary = app.profiler.summarize();
        assert_eq!(summary["fixed_step"].count, 4);
    }

    #[test]
    fn app_step_fixed_and_cycle_detection() {
        let mut app = App::new().with_workers(2).with_hz(64.0); // fixed_dt = 0.015625 (exato em f32)
        app.insert_resource(Counter(0)).add_system(
            "inc",
            &[],
            &[TypeId::of::<Counter>()],
            &[],
            |world| {
                world.resource_mut::<Counter>().unwrap().0 += 1;
            },
        );

        let tick1 = app.step_fixed(0.0390625).unwrap(); // 2.5 ticks -> 2 passos + alpha 0.5
        assert_eq!(tick1.steps, 2);
        assert!((tick1.alpha - 0.5).abs() < 1e-5);
        assert_eq!(app.world.resource::<Counter>().unwrap().0, 2);

        let tick2 = app.step_fixed(0.0078125).unwrap(); // +0.5 tick -> completa o 3o passo
        assert_eq!(tick2.steps, 1);
        assert_eq!(app.world.resource::<Counter>().unwrap().0, 3);

        // Ciclo no DAG deve propagar erro em step_fixed e run_ticks.
        let mut cyclic = App::new();
        cyclic
            .add_system("a", &[], &[], &["b"], |_| {})
            .add_system("b", &[], &[], &["a"], |_| {});
        assert!(cyclic.run_ticks(1).is_err());
        assert!(cyclic.step_fixed(0.05).is_err());
    }

    fn sequential_process(fb: &mut Framebuffer, f: impl Fn(u32, u32, Color) -> Color) {
        for y in 0..fb.height {
            for x in 0..fb.width {
                let c = fb.get_pixel(x, y);
                let out = f(x, y, c);
                let i = ((y * fb.width + x) * 4) as usize;
                fb.color[i] = out.r;
                fb.color[i + 1] = out.g;
                fb.color[i + 2] = out.b;
                fb.color[i + 3] = out.a;
            }
        }
    }

    #[test]
    fn process_tiles_parallel_matches_sequential_deterministically() {
        let shader = |x: u32, y: u32, c: Color| {
            Color::rgba(
                c.r.wrapping_add((x * 3) as u8),
                c.g.wrapping_add((y * 5) as u8),
                c.b ^ ((x ^ y) as u8),
                c.a,
            )
        };

        // Testa dimensões divisíveis, ímpares/não-divisíveis e tile_size extremos.
        let cases = [
            (64u32, 64u32, 16u32, 4usize),
            (53, 37, 13, 4),
            (17, 11, 256, 2),
            (19, 15, 0, 3), // tile_size=0 é clampado para 1
        ];
        for (w, h, tile_size, workers) in cases {
            let mut base = Framebuffer::new(w, h);
            for y in 0..h {
                for x in 0..w {
                    base.set_pixel_depth(
                        x as i32,
                        y as i32,
                        Color::rgba((x % 255) as u8, (y % 255) as u8, 42, 255),
                        0.25,
                    );
                }
            }
            let mut expected = base.clone();
            sequential_process(&mut expected, shader);

            let mut actual = base.clone();
            let pool = JobPool::new(workers);
            process_tiles_parallel(&mut actual, &pool, tile_size, shader);

            assert_eq!(actual.diff_pixels(&expected), 0);
            assert_eq!(actual.fnv1a64(), expected.fnv1a64());
            assert_eq!(actual.depth, base.depth);
        }

        // Framebuffer vazio não entra em panic.
        let mut empty = Framebuffer::new(0, 0);
        let pool = JobPool::new(2);
        process_tiles_parallel(&mut empty, &pool, 8, shader);
        assert!(empty.color.is_empty());
    }
}

//! Camada de plataforma e apresentação ao vivo (`std`-only, zero dependências externas, zero `unsafe`).
//! Conecta o `Framebuffer` e o áudio DSP da engine a handles nativos de janela/superfície,
//! callbacks de áudio em tempo real via ring buffer SPSC lock-free (`AtomicU32`),
//! renderização ANSI Truecolor no terminal (`▀`) e exportação PPM/HTML5 interativo.

use crate::rhi::Framebuffer;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

/// Handle tipado agnóstico de plataforma para superfícies de janela/canvas nativas (estilo `raw-window-handle`, 100% seguro).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RawSurfaceHandle {
    Headless,
    Win32 { hwnd: usize, hinstance: usize },
    Xlib { display: usize, window: u64 },
    Wayland { display: usize, surface: usize },
    WebCanvas { id: String },
}

impl Default for RawSurfaceHandle {
    fn default() -> Self {
        Self::Headless
    }
}

impl RawSurfaceHandle {
    /// Retorna `true` se o handle representar uma superfície headless (sem janela nativa).
    pub fn is_headless(&self) -> bool {
        matches!(self, Self::Headless)
    }

    /// Nome curto do backend de superfície.
    pub fn backend_name(&self) -> &'static str {
        match self {
            Self::Headless => "headless",
            Self::Win32 { .. } => "win32",
            Self::Xlib { .. } => "xlib",
            Self::Wayland { .. } => "wayland",
            Self::WebCanvas { .. } => "web-canvas",
        }
    }
}

/// Configuração descritiva de janela/superfície para inicialização do loop de apresentação.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowConfig {
    pub title: String,
    pub width: u32,
    pub height: u32,
    pub vsync: bool,
    pub resizable: bool,
}

impl Default for WindowConfig {
    fn default() -> Self {
        Self {
            title: String::from("oxidia-engine"),
            width: 1280,
            height: 720,
            vsync: true,
            resizable: true,
        }
    }
}

impl WindowConfig {
    pub fn new(title: impl Into<String>, width: u32, height: u32) -> Self {
        Self {
            title: title.into(),
            width: width.max(1),
            height: height.max(1),
            vsync: true,
            resizable: true,
        }
    }

    pub fn with_vsync(mut self, vsync: bool) -> Self {
        self.vsync = vsync;
        self
    }

    pub fn with_resizable(mut self, resizable: bool) -> Self {
        self.resizable = resizable;
        self
    }
}

/// Ring buffer Single-Producer Single-Consumer (SPSC) lock-free e sem alocação para áudio em tempo real.
///
/// Usa slots `AtomicU32` (`f32::to_bits` / `f32::from_bits`) e cursores monotônicos `AtomicUsize`
/// com semântica `Acquire`/`Release`, garantindo 100% Rust seguro (`#![forbid(unsafe_code)]`-friendly)
/// sem `Mutex` nem alocações durante callbacks de áudio do SO.
#[derive(Debug)]
pub struct SpscAudioRing {
    slots: Vec<AtomicU32>,
    capacity: usize,
    head: AtomicUsize,
    tail: AtomicUsize,
}

impl SpscAudioRing {
    /// Cria um ring buffer SPSC com capacidade para `capacity` amostras `f32` (mínimo `1`).
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        let mut slots = Vec::with_capacity(cap);
        for _ in 0..cap {
            slots.push(AtomicU32::new(0.0f32.to_bits()));
        }
        Self {
            slots,
            capacity: cap,
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
        }
    }

    /// Capacidade máxima de amostras armazenáveis simultaneamente.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Quantidade aproximada de amostras prontas para leitura.
    pub fn len(&self) -> usize {
        let head = self.head.load(Ordering::Acquire);
        let tail = self.tail.load(Ordering::Acquire);
        head.wrapping_sub(tail)
    }

    /// Retorna `true` se não houver amostras pendentes para leitura.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Espaço livre disponível para escrita pelo produtor.
    pub fn available_write(&self) -> usize {
        self.capacity.saturating_sub(self.len())
    }

    /// Enfileira uma única amostra `f32` sem bloqueio. Retorna `false` se o buffer estiver cheio.
    pub fn push(&self, sample: f32) -> bool {
        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        if head.wrapping_sub(tail) >= self.capacity {
            return false;
        }
        let idx = head % self.capacity;
        self.slots[idx].store(sample.to_bits(), Ordering::Relaxed);
        self.head.store(head.wrapping_add(1), Ordering::Release);
        true
    }

    /// Retira uma única amostra `f32` sem bloqueio. Retorna `None` se o buffer estiver vazio.
    pub fn pop(&self) -> Option<f32> {
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        if tail == head {
            return None;
        }
        let idx = tail % self.capacity;
        let bits = self.slots[idx].load(Ordering::Relaxed);
        self.tail.store(tail.wrapping_add(1), Ordering::Release);
        Some(f32::from_bits(bits))
    }

    /// Enfileira o máximo possível de amostras de `samples` em lote, retornando quantas foram escritas.
    pub fn push_slice(&self, samples: &[f32]) -> usize {
        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        let free = self.capacity.saturating_sub(head.wrapping_sub(tail));
        let count = samples.len().min(free);
        for (i, &s) in samples.iter().take(count).enumerate() {
            let idx = head.wrapping_add(i) % self.capacity;
            self.slots[idx].store(s.to_bits(), Ordering::Relaxed);
        }
        if count > 0 {
            self.head.store(head.wrapping_add(count), Ordering::Release);
        }
        count
    }

    /// Lê até `out.len()` amostras para `out`, retornando quantas foram lidas.
    /// Ideal para callbacks de áudio real-time: não aloca nem bloqueia.
    pub fn pop_slice(&self, out: &mut [f32]) -> usize {
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        let avail = head.wrapping_sub(tail);
        let count = out.len().min(avail);
        for (i, dst) in out.iter_mut().take(count).enumerate() {
            let idx = tail.wrapping_add(i) % self.capacity;
            *dst = f32::from_bits(self.slots[idx].load(Ordering::Relaxed));
        }
        if count > 0 {
            self.tail.store(tail.wrapping_add(count), Ordering::Release);
        }
        count
    }

    /// Preenche `out` inteiro para callback do SO, completando com silêncio (`0.0`) em caso de underrun;
    /// retorna quantas amostras reais vieram do ring buffer.
    pub fn fill_callback(&self, out: &mut [f32]) -> usize {
        let read = self.pop_slice(out);
        for sample in &mut out[read..] {
            *sample = 0.0;
        }
        read
    }

    /// Descarta todas as amostras pendentes (chamado pelo lado consumidor).
    pub fn clear(&self) {
        let head = self.head.load(Ordering::Acquire);
        self.tail.store(head, Ordering::Release);
    }
}

fn sample_box_rgb(fb: &Framebuffer, x0: u32, x1: u32, y0: u32, y1: u32) -> (u8, u8, u8) {
    let xa = x0.min(fb.width.saturating_sub(1));
    let xb = x1.max(xa + 1).min(fb.width);
    let ya = y0.min(fb.height.saturating_sub(1));
    let yb = y1.max(ya + 1).min(fb.height);

    let mut r = 0u32;
    let mut g = 0u32;
    let mut b = 0u32;
    let mut count = 0u32;

    for y in ya..yb {
        for x in xa..xb {
            let px = fb.get_pixel(x, y);
            r += px.r as u32;
            g += px.g as u32;
            b += px.b as u32;
            count += 1;
        }
    }

    if count == 0 {
        (0, 0, 0)
    } else {
        ((r / count) as u8, (g / count) as u8, (b / count) as u8)
    }
}

/// Renderiza um `Framebuffer` como string ANSI Truecolor (24-bit RGB) usando meio-bloco Unicode `▀`,
/// fazendo downsample proporcional para caber em até `max_cols` colunas de terminal (2 linhas verticais por célula).
pub fn render_ansi_truecolor(fb: &Framebuffer, max_cols: u32) -> String {
    let expected = (fb.width as usize)
        .saturating_mul(fb.height as usize)
        .saturating_mul(4);
    if fb.width == 0 || fb.height == 0 || max_cols == 0 || fb.color.len() < expected {
        return String::new();
    }

    let cols = fb.width.min(max_cols).max(1);
    // Cada caractere `▀` representa 2 subpixels verticais (topo = foreground, base = background).
    let sub_rows = (((fb.height as u64) * (cols as u64) + (fb.width as u64 / 2))
        / (fb.width as u64))
        .max(1) as u32;
    let char_rows = sub_rows.div_ceil(2);

    let mut out = String::with_capacity((cols as usize * 40 + 8) * char_rows as usize);

    for row in 0..char_rows {
        let sub_top = row * 2;
        let sub_bot = sub_top + 1;

        let top_y0 = ((sub_top as u64) * (fb.height as u64) / (sub_rows as u64)) as u32;
        let top_y1 = (((sub_top + 1) as u64) * (fb.height as u64) / (sub_rows as u64)) as u32;

        let (bot_y0, bot_y1) = if sub_bot < sub_rows {
            let by0 = ((sub_bot as u64) * (fb.height as u64) / (sub_rows as u64)) as u32;
            let by1 = (((sub_bot + 1) as u64) * (fb.height as u64) / (sub_rows as u64)) as u32;
            (by0, by1)
        } else {
            (top_y0, top_y1)
        };

        let mut prev_fg: Option<(u8, u8, u8)> = None;
        let mut prev_bg: Option<(u8, u8, u8)> = None;

        for col in 0..cols {
            let x0 = ((col as u64) * (fb.width as u64) / (cols as u64)) as u32;
            let x1 = (((col + 1) as u64) * (fb.width as u64) / (cols as u64)) as u32;

            let fg = sample_box_rgb(fb, x0, x1, top_y0, top_y1);
            let bg = sample_box_rgb(fb, x0, x1, bot_y0, bot_y1);

            if prev_fg != Some(fg) {
                let _ = write!(out, "\x1b[38;2;{};{};{}m", fg.0, fg.1, fg.2);
                prev_fg = Some(fg);
            }
            if prev_bg != Some(bg) {
                let _ = write!(out, "\x1b[48;2;{};{};{}m", bg.0, bg.1, bg.2);
                prev_bg = Some(bg);
            }
            out.push('▀');
        }
        out.push_str("\x1b[0m\n");
    }

    out
}

/// Exporta o `Framebuffer` no formato binário Netpbm PPM (`P6`, RGB 24-bit sem compressão).
pub fn export_ppm(fb: &Framebuffer) -> Vec<u8> {
    let header = format!("P6\n{} {}\n255\n", fb.width, fb.height);
    let pixel_count = (fb.width as usize).saturating_mul(fb.height as usize);
    let mut out = Vec::with_capacity(header.len() + pixel_count.saturating_mul(3));
    out.extend_from_slice(header.as_bytes());

    let expected = pixel_count.saturating_mul(4);
    if fb.color.len() >= expected {
        for px in fb.color[..expected].chunks_exact(4) {
            out.push(px[0]);
            out.push(px[1]);
            out.push(px[2]);
        }
    } else {
        out.resize(header.len() + pixel_count.saturating_mul(3), 0);
    }
    out
}

fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;

        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn escape_html(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

fn escape_script_json(json: &str) -> String {
    // Evita fechamento prematuro de `<script>` ou comentários HTML embutidos no JSON.
    json.replace("</", "<\\/").replace("<!--", "<\\!--")
}

/// Gera um visualizador HTML5 autocontido (arquivo único, zero dependências externas)
/// embutindo `png_bytes` em Base64 (`data:image/png;base64,...`) com zoom pixel-art,
/// inspetor de coordenadas/cor RGBA sob o cursor e HUD de telemetria JSON (`stats_json`).
pub fn export_interactive_html(title: &str, png_bytes: &[u8], stats_json: &str) -> String {
    let safe_title = escape_html(title);
    let b64_png = encode_base64(png_bytes);
    let safe_json_html = escape_html(stats_json);
    let safe_json_js = escape_script_json(stats_json);

    format!(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{safe_title}</title>
  <style>
    :root {{ color-scheme: dark; }}
    body {{
      margin: 0;
      font-family: system-ui, -apple-system, sans-serif;
      background: #0d1117;
      color: #e6edf3;
      display: grid;
      grid-template-columns: 1fr 320px;
      min-height: 100vh;
    }}
    main {{
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      padding: 24px;
      overflow: auto;
    }}
    #viewport {{
      image-rendering: pixelated;
      border: 1px solid #30363d;
      box-shadow: 0 12px 32px rgba(0, 0, 0, 0.6);
      max-width: 100%;
      cursor: crosshair;
      transform-origin: center center;
    }}
    aside {{
      background: #161b22;
      border-left: 1px solid #30363d;
      padding: 16px;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }}
    h1 {{ font-size: 16px; margin: 0; color: #58a6ff; }}
    .toolbar {{ display: flex; gap: 8px; align-items: center; }}
    button {{
      background: #21262d;
      color: #c9d1d9;
      border: 1px solid #30363d;
      border-radius: 6px;
      padding: 4px 10px;
      cursor: pointer;
    }}
    button:hover {{ background: #30363d; }}
    pre {{
      background: #0d1117;
      border: 1px solid #30363d;
      border-radius: 6px;
      padding: 10px;
      margin: 0;
      overflow: auto;
      font-size: 12px;
      line-height: 1.45;
    }}
    .swatch {{
      display: inline-block;
      width: 14px;
      height: 14px;
      vertical-align: middle;
      border: 1px solid #8b949e;
      margin-right: 6px;
    }}
  </style>
</head>
<body>
  <main>
    <img id="viewport" alt="{safe_title}" src="data:image/png;base64,{b64_png}">
  </main>
  <aside id="hud-inspector">
    <h1>{safe_title}</h1>
    <div class="toolbar">
      <button type="button" id="zoom-out">-</button>
      <span id="zoom-label">1.0x</span>
      <button type="button" id="zoom-in">+</button>
      <button type="button" id="zoom-reset">1:1</button>
    </div>
    <div id="pixel-readout"><span class="swatch" id="swatch"></span><span id="coords">Hover frame to inspect RGBA</span></div>
    <strong>Engine Stats HUD</strong>
    <pre id="stats-hud">{safe_json_html}</pre>
  </aside>
  <script>
    (() => {{
      const img = document.getElementById('viewport');
      const hud = document.getElementById('stats-hud');
      const coords = document.getElementById('coords');
      const swatch = document.getElementById('swatch');
      const zoomLabel = document.getElementById('zoom-label');
      const rawStats = {raw_json_literal};
      try {{
        hud.textContent = JSON.stringify(JSON.parse(rawStats), null, 2);
      }} catch (_) {{}}
      let zoom = 1;
      const applyZoom = (z) => {{
        zoom = Math.max(0.25, Math.min(16, z));
        img.style.transform = `scale(${{zoom}})`;
        zoomLabel.textContent = `${{zoom.toFixed(2)}}x`;
      }};
      document.getElementById('zoom-in').onclick = () => applyZoom(zoom * 1.5);
      document.getElementById('zoom-out').onclick = () => applyZoom(zoom / 1.5);
      document.getElementById('zoom-reset').onclick = () => applyZoom(1);
      const canvas = document.createElement('canvas');
      const ctx = canvas.getContext('2d');
      img.addEventListener('load', () => {{
        canvas.width = img.naturalWidth;
        canvas.height = img.naturalHeight;
        ctx.drawImage(img, 0, 0);
      }});
      img.addEventListener('mousemove', (ev) => {{
        if (!canvas.width || !canvas.height) return;
        const rect = img.getBoundingClientRect();
        const x = Math.min(canvas.width - 1, Math.max(0, Math.floor((ev.clientX - rect.left) * canvas.width / rect.width)));
        const y = Math.min(canvas.height - 1, Math.max(0, Math.floor((ev.clientY - rect.top) * canvas.height / rect.height)));
        const d = ctx.getImageData(x, y, 1, 1).data;
        swatch.style.background = `rgba(${{d[0]}},${{d[1]}},${{d[2]}},${{(d[3] / 255).toFixed(2)}})`;
        coords.textContent = `(${{x}}, ${{y}}) RGBA(${{d[0]}}, ${{d[1]}}, ${{d[2]}}, ${{d[3]}})`;
      }});
    }})();
  </script>
</body>
</html>
"#,
        raw_json_literal = format!("{:?}", safe_json_js)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Color;
    use crate::rhi::encode_rgba_png;

    #[test]
    fn surface_handle_and_window_config_defaults() {
        let handle = RawSurfaceHandle::default();
        assert!(handle.is_headless());
        assert_eq!(handle.backend_name(), "headless");

        let w32 = RawSurfaceHandle::Win32 {
            hwnd: 0x1234,
            hinstance: 0x5678,
        };
        assert!(!w32.is_headless());
        assert_eq!(w32.backend_name(), "win32");

        let xlib = RawSurfaceHandle::Xlib {
            display: 1,
            window: 42,
        };
        assert_eq!(xlib.backend_name(), "xlib");

        let wayland = RawSurfaceHandle::Wayland {
            display: 2,
            surface: 99,
        };
        assert_eq!(wayland.backend_name(), "wayland");

        let web = RawSurfaceHandle::WebCanvas {
            id: "game-canvas".to_string(),
        };
        assert_eq!(web.backend_name(), "web-canvas");

        let cfg = WindowConfig::new("Demo", 800, 600)
            .with_vsync(false)
            .with_resizable(false);
        assert_eq!(cfg.title, "Demo");
        assert_eq!(cfg.width, 800);
        assert_eq!(cfg.height, 600);
        assert!(!cfg.vsync);
        assert!(!cfg.resizable);
    }

    #[test]
    fn spsc_audio_ring_wrap_around_and_slices() {
        let ring = SpscAudioRing::new(4);
        assert_eq!(ring.capacity(), 4);
        assert!(ring.is_empty());

        // Preenche até a capacidade.
        assert!(ring.push(0.25));
        assert!(ring.push(-0.5));
        assert!(ring.push(0.75));
        assert!(ring.push(1.0));
        assert!(!ring.push(0.125)); // cheio
        assert_eq!(ring.len(), 4);
        assert_eq!(ring.available_write(), 0);

        // Consome 2 elementos para liberar espaço no início do array circular.
        assert_eq!(ring.pop(), Some(0.25));
        assert_eq!(ring.pop(), Some(-0.5));
        assert_eq!(ring.len(), 2);

        // Wrap-around usando push_slice (tenta 3, cabem 2).
        let written = ring.push_slice(&[-0.25, -1.0, 0.99]);
        assert_eq!(written, 2);
        assert_eq!(ring.len(), 4);

        // Lê em lote atravessando a fronteira circular + testa preenchimento de silêncio em underrun.
        let mut callback_buf = [9.0f32; 6];
        let read = ring.fill_callback(&mut callback_buf);
        assert_eq!(read, 4);
        assert_eq!(callback_buf, [0.75, 1.0, -0.25, -1.0, 0.0, 0.0]);
        assert!(ring.is_empty());
        assert_eq!(ring.pop(), None);
    }

    #[test]
    fn spsc_audio_ring_multithread_streaming() {
        use std::sync::Arc;
        use std::thread;

        let ring = Arc::new(SpscAudioRing::new(32));
        let prod = Arc::clone(&ring);
        let total = 2048usize;

        let handle = thread::spawn(move || {
            for i in 0..total {
                let sample = (i as f32) * 0.001 - 1.0;
                while !prod.push(sample) {
                    thread::yield_now();
                }
            }
        });

        let mut received = Vec::with_capacity(total);
        let mut chunk = [0.0f32; 7];
        while received.len() < total {
            let n = ring.pop_slice(&mut chunk);
            if n == 0 {
                thread::yield_now();
            } else {
                received.extend_from_slice(&chunk[..n]);
            }
        }
        handle.join().expect("producer thread panicked");

        for (i, &val) in received.iter().enumerate() {
            let expected = (i as f32) * 0.001 - 1.0;
            assert!((val - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn ansi_truecolor_renders_half_blocks_and_escape_codes() {
        let mut fb = Framebuffer::new(4, 4);
        for y in 0..2 {
            for x in 0..4 {
                fb.set_pixel_depth(x, y, Color::rgb(255, 10, 20), 0.0);
            }
        }
        for y in 2..4 {
            for x in 0..4 {
                fb.set_pixel_depth(x, y, Color::rgb(30, 40, 200), 0.0);
            }
        }

        let ansi = render_ansi_truecolor(&fb, 2);
        assert!(ansi.contains('▀'));
        assert!(ansi.contains("\x1b[38;2;255;10;20m"));
        assert!(ansi.contains("\x1b[48;2;30;40;200m"));
        assert!(ansi.ends_with("\x1b[0m\n"));
        assert_eq!(ansi.lines().count(), 1);
        assert_eq!(render_ansi_truecolor(&fb, 0), "");
    }

    #[test]
    fn export_ppm_writes_valid_p6_binary() {
        let mut fb = Framebuffer::new(2, 1);
        fb.set_pixel_depth(0, 0, Color::rgba(12, 34, 56, 255), 0.0);
        fb.set_pixel_depth(1, 0, Color::rgba(78, 90, 123, 128), 0.0);

        let ppm = export_ppm(&fb);
        let header = b"P6\n2 1\n255\n";
        assert!(ppm.starts_with(header));
        assert_eq!(ppm.len(), header.len() + 6);
        assert_eq!(&ppm[header.len()..header.len() + 3], &[12, 34, 56]);
    }

    #[test]
    fn export_interactive_html_embeds_base64_png_and_stats() {
        let mut fb = Framebuffer::new(2, 2);
        fb.clear(Color::rgb(64, 128, 255), 1.0);
        let png = encode_rgba_png(fb.width, fb.height, &fb.color).expect("encode png");

        let html = export_interactive_html(
            "Frame <01> & Inspector",
            &png,
            r#"{"fps":60,"draw_calls":12,"backend":"SoftRhi"}"#,
        );

        assert!(html.starts_with("<!DOCTYPE html>"));
        assert!(html.contains("Frame &lt;01&gt; &amp; Inspector"));
        assert!(html.contains("data:image/png;base64,iVBORw0KGgo"));
        assert!(html.contains(r#"&quot;fps&quot;:60"#));
        assert!(html.contains("hud-inspector"));
    }
}

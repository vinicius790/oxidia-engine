//! Áudio DSP DAG, Espacialização 3D e Encoder WAV PCM-16 (v6, pure std).
//! Inspirado em grafos modulares real-time (Firewheel/FunDSP).

use crate::math::Vec3;
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Waveform {
    Sine,
    Square,
    Saw,
}

/// Nó DSP genérico processando buffers mono em bloco (sem alocações por sample).
pub trait AudioNode: Send {
    fn process(&mut self, buf: &mut [f32], sample_rate: u32);
}

pub struct Oscillator {
    pub waveform: Waveform,
    pub freq_hz: f32,
    pub gain: f32,
    phase: f32,
}

impl Oscillator {
    pub fn new(waveform: Waveform, freq_hz: f32, gain: f32) -> Self {
        Self { waveform, freq_hz, gain, phase: 0.0 }
    }
}

impl AudioNode for Oscillator {
    fn process(&mut self, buf: &mut [f32], sample_rate: u32) {
        let step = self.freq_hz / sample_rate.max(1) as f32;
        for s in buf.iter_mut() {
            let v = match self.waveform {
                Waveform::Sine => (self.phase * std::f32::consts::TAU).sin(),
                Waveform::Square => if self.phase < 0.5 { 1.0 } else { -1.0 },
                Waveform::Saw => 2.0 * self.phase - 1.0,
            };
            *s += v * self.gain;
            self.phase = (self.phase + step).fract();
        }
    }
}

/// Filtro Biquad (LowPass ou HighPass) estilo RBJ Cookbook.
pub struct BiquadFilter {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

impl BiquadFilter {
    pub fn lowpass(cutoff_hz: f32, q: f32, sample_rate: u32) -> Self {
        let w0 = std::f32::consts::TAU * cutoff_hz / sample_rate.max(1) as f32;
        let (sin_w, cos_w) = w0.sin_cos();
        let alpha = sin_w / (2.0 * q.max(0.1));
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 - cos_w) * 0.5) / a0,
            b1: (1.0 - cos_w) / a0,
            b2: ((1.0 - cos_w) * 0.5) / a0,
            a1: (-2.0 * cos_w) / a0,
            a2: (1.0 - alpha) / a0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }
    pub fn highpass(cutoff_hz: f32, q: f32, sample_rate: u32) -> Self {
        let w0 = std::f32::consts::TAU * cutoff_hz / sample_rate.max(1) as f32;
        let (sin_w, cos_w) = w0.sin_cos();
        let alpha = sin_w / (2.0 * q.max(0.1));
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 + cos_w) * 0.5) / a0,
            b1: -(1.0 + cos_w) / a0,
            b2: ((1.0 + cos_w) * 0.5) / a0,
            a1: (-2.0 * cos_w) / a0,
            a2: (1.0 - alpha) / a0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }
}

/// Envelope ADSR (Attack, Decay, Sustain, Release) para síntese procedural de efeitos sonoros.
#[derive(Clone, Copy, Debug)]
pub struct AdsrEnvelope {
    pub attack_s: f32,
    pub decay_s: f32,
    pub sustain_level: f32,
    pub release_s: f32,
    pub hold_s: f32,
    elapsed: f32,
}

impl AdsrEnvelope {
    pub fn new(attack_s: f32, decay_s: f32, sustain_level: f32, hold_s: f32, release_s: f32) -> Self {
        Self {
            attack_s: attack_s.max(1e-4),
            decay_s: decay_s.max(1e-4),
            sustain_level: sustain_level.clamp(0.0, 1.0),
            release_s: release_s.max(1e-4),
            hold_s: hold_s.max(0.0),
            elapsed: 0.0,
        }
    }
    pub fn amplitude_at(&self, t: f32) -> f32 {
        if t < 0.0 {
            return 0.0;
        }
        if t < self.attack_s {
            return t / self.attack_s;
        }
        let t = t - self.attack_s;
        if t < self.decay_s {
            return 1.0 + (self.sustain_level - 1.0) * (t / self.decay_s);
        }
        let t = t - self.decay_s;
        if t < self.hold_s {
            return self.sustain_level;
        }
        let t = t - self.hold_s;
        if t < self.release_s {
            return self.sustain_level * (1.0 - t / self.release_s);
        }
        0.0
    }
}

impl AudioNode for AdsrEnvelope {
    fn process(&mut self, buf: &mut [f32], sample_rate: u32) {
        let dt = 1.0 / sample_rate.max(1) as f32;
        for s in buf.iter_mut() {
            *s *= self.amplitude_at(self.elapsed);
            self.elapsed += dt;
        }
    }
}

impl AudioNode for BiquadFilter {
    fn process(&mut self, buf: &mut [f32], _sample_rate: u32) {
        for s in buf.iter_mut() {
            let x0 = *s;
            let y0 = self.b0 * x0 + self.b1 * self.x1 + self.b2 * self.x2
                - self.a1 * self.y1
                - self.a2 * self.y2;
            self.x2 = self.x1;
            self.x1 = x0;
            self.y2 = self.y1;
            self.y1 = y0;
            *s = y0;
        }
    }
}

/// Linha de atraso com realimentação (reverb/eco simples).
pub struct DelayLine {
    ring: Vec<f32>,
    cursor: usize,
    pub feedback: f32,
    pub mix: f32,
}

impl DelayLine {
    pub fn new(delay_samples: usize, feedback: f32, mix: f32) -> Self {
        Self {
            ring: vec![0.0; delay_samples.max(1)],
            cursor: 0,
            feedback: feedback.clamp(0.0, 0.95),
            mix: mix.clamp(0.0, 1.0),
        }
    }
}

impl AudioNode for DelayLine {
    fn process(&mut self, buf: &mut [f32], _sample_rate: u32) {
        let len = self.ring.len();
        for s in buf.iter_mut() {
            let delayed = self.ring[self.cursor];
            self.ring[self.cursor] = *s + delayed * self.feedback;
            self.cursor = (self.cursor + 1) % len;
            *s = *s * (1.0 - self.mix) + delayed * self.mix;
        }
    }
}

/// Cadeia/bus DSP de áudio processando nós em sequência.
pub struct AudioBus {
    pub sample_rate: u32,
    pub gain: f32,
    nodes: Vec<Box<dyn AudioNode>>,
}

impl AudioBus {
    pub fn new(sample_rate: u32) -> Self {
        Self { sample_rate, gain: 1.0, nodes: Vec::new() }
    }
    pub fn add_node<N: AudioNode + 'static>(&mut self, node: N) {
        self.nodes.push(Box::new(node));
    }
    pub fn render(&mut self, frames: usize) -> Vec<f32> {
        let mut buf = vec![0.0f32; frames];
        for n in &mut self.nodes {
            n.process(&mut buf, self.sample_rate);
        }
        for s in &mut buf {
            *s = (*s * self.gain).clamp(-1.0, 1.0);
        }
        buf
    }
}

/// Espacialização 3D: calcula ganhos estéreo `(left, right)` com atenuação inversa e pan.
pub fn spatialize_stereo(
    listener_pos: Vec3,
    listener_right: Vec3,
    source_pos: Vec3,
    min_dist: f32,
    max_dist: f32,
) -> (f32, f32) {
    let delta = source_pos - listener_pos;
    let dist = delta.length();
    let att = if dist <= min_dist {
        1.0
    } else if dist >= max_dist {
        0.0
    } else {
        let r = (dist - min_dist) / (max_dist - min_dist).max(1e-4);
        (1.0 - r) * (1.0 - r)
    };
    let pan = if dist > 1e-6 {
        (delta * (1.0 / dist)).dot(listener_right.normalized()).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    // Constant-power panning
    let angle = (pan + 1.0) * std::f32::consts::FRAC_PI_4;
    (angle.cos() * att, angle.sin() * att)
}

/// Codifica buffer mono `[-1.0, 1.0]` em bytes WAV PCM 16-bit padrão.
pub fn encode_wav_mono(sample_rate: u32, samples: &[f32]) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    out
}

/// Decodifica bytes WAV PCM 16-bit mono -> `(sample_rate, samples)`.
pub fn decode_wav_mono(bytes: &[u8]) -> io::Result<(u32, Vec<f32>)> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad wav header"));
    }
    let sr = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
    let data_len = u32::from_le_bytes(bytes[40..44].try_into().unwrap()) as usize;
    let payload = bytes
        .get(44..44 + data_len)
        .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "wav truncated"))?;
    let mut out = Vec::with_capacity(payload.len() / 2);
    for ch in payload.chunks_exact(2) {
        let q = i16::from_le_bytes([ch[0], ch[1]]);
        out.push(q as f32 / 32767.0);
    }
    Ok((sr, out))
}

/// Grava buffer mono `[-1.0, 1.0]` em formato WAV PCM 16-bit padrão (zero crates externas).
pub fn write_wav_mono(path: &Path, sample_rate: u32, samples: &[f32]) -> io::Result<()> {
    let mut f = File::create(path)?;
    f.write_all(&encode_wav_mono(sample_rate, samples))
}

pub fn read_wav_mono(path: &Path) -> io::Result<(u32, Vec<f32>)> {
    let mut f = File::open(path)?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf)?;
    decode_wav_mono(&buf)
}

/// Codifica buffer estéreo `[L, R]` em `[-1.0, 1.0]` para bytes WAV PCM 16-bit padrão.
pub fn encode_wav_stereo(sample_rate: u32, stereo: &[[f32; 2]]) -> Vec<u8> {
    let data_bytes = (stereo.len() * 4) as u32;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 4).to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &[l, r] in stereo {
        let ql = (l.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        let qr = (r.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&ql.to_le_bytes());
        out.extend_from_slice(&qr.to_le_bytes());
    }
    out
}

/// Número complexo em ponto flutuante `f32` para análise espectral / FFT.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Complex {
    pub re: f32,
    pub im: f32,
}

impl Complex {
    pub fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }

    pub fn magnitude(self) -> f32 {
        self.re.hypot(self.im)
    }
}

impl std::ops::Add for Complex {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self { re: self.re + rhs.re, im: self.im + rhs.im }
    }
}

impl std::ops::Sub for Complex {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self { re: self.re - rhs.re, im: self.im - rhs.im }
    }
}

impl std::ops::Mul for Complex {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

/// FFT Radix-2 Cooley–Tukey iterativa in-place com permutação bit-reversal (para comprimentos potência de 2).
pub fn fft_radix2(buf: &mut [Complex]) {
    let n = buf.len();
    if n <= 1 {
        return;
    }
    assert!(n.is_power_of_two(), "fft_radix2 requires power-of-2 length, got {n}");

    // Permutação bit-reversal
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    // Estágios borboleta Cooley–Tukey
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle_step = -std::f64::consts::TAU / len as f64;
        let (w_step_im, w_step_re) = angle_step.sin_cos();
        for start in (0..n).step_by(len) {
            let mut w_re = 1.0f64;
            let mut w_im = 0.0f64;
            for k in 0..half {
                let w = Complex::new(w_re as f32, w_im as f32);
                let u = buf[start + k];
                let t = w * buf[start + k + half];
                buf[start + k] = u + t;
                buf[start + k + half] = u - t;
                let next_re = w_re * w_step_re - w_im * w_step_im;
                let next_im = w_re * w_step_im + w_im * w_step_re;
                w_re = next_re;
                w_im = next_im;
            }
        }
        len <<= 1;
    }
}

/// Calcula o espectro de magnitude (primeiros `N/2` bins) com janela de Hann e ajuste para potência de 2.
pub fn magnitude_spectrum(samples: &[f32]) -> Vec<f32> {
    if samples.len() < 2 {
        return Vec::new();
    }
    let n = samples
        .len()
        .checked_next_power_of_two()
        .unwrap_or(1usize << (usize::BITS - 1));
    let m = samples.len().min(n);
    let mut buf = vec![Complex::new(0.0, 0.0); n];
    let denom = (m - 1).max(1) as f32;
    for (i, &s) in samples.iter().take(m).enumerate() {
        let w = 0.5 * (1.0 - (std::f32::consts::TAU * i as f32 / denom).cos());
        buf[i] = Complex::new(s * w, 0.0);
    }
    fft_radix2(&mut buf);
    buf[..n / 2].iter().map(|c| c.magnitude()).collect()
}

/// Estima a frequência dominante (em Hz) de um sinal mono via espectro de magnitude e interpolação parabólica.
pub fn dominant_frequency_hz(samples: &[f32], sample_rate: u32) -> f32 {
    let spec = magnitude_spectrum(samples);
    if spec.len() < 2 || sample_rate == 0 {
        return 0.0;
    }
    let mut best_bin = 1usize;
    let mut best_mag = spec[1];
    for (k, &mag) in spec.iter().enumerate().skip(2) {
        if mag > best_mag {
            best_mag = mag;
            best_bin = k;
        }
    }
    if best_mag <= 1e-9 {
        return 0.0;
    }
    let refined_bin = if best_bin > 1 && best_bin + 1 < spec.len() {
        let a = spec[best_bin - 1];
        let b = spec[best_bin];
        let c = spec[best_bin + 1];
        let denom = a - 2.0 * b + c;
        if denom.abs() > 1e-12 {
            best_bin as f32 + (0.5 * (a - c) / denom).clamp(-0.5, 0.5)
        } else {
            best_bin as f32
        }
    } else {
        best_bin as f32
    };
    let n = (spec.len() * 2) as f32;
    refined_bin * (sample_rate as f32) / n
}

struct CombFilter {
    buf: Vec<f32>,
    idx: usize,
    filter_store: f32,
}

impl CombFilter {
    fn new(len: usize) -> Self {
        Self { buf: vec![0.0; len.max(1)], idx: 0, filter_store: 0.0 }
    }

    fn process_sample(&mut self, input: f32, feedback: f32, damp: f32) -> f32 {
        let output = self.buf[self.idx];
        self.filter_store = output * (1.0 - damp) + self.filter_store * damp;
        self.buf[self.idx] = input + self.filter_store * feedback;
        self.idx += 1;
        if self.idx >= self.buf.len() {
            self.idx = 0;
        }
        output
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.idx = 0;
        self.filter_store = 0.0;
    }
}

struct AllPassFilter {
    buf: Vec<f32>,
    idx: usize,
    gain: f32,
}

impl AllPassFilter {
    fn new(len: usize, gain: f32) -> Self {
        Self { buf: vec![0.0; len.max(1)], idx: 0, gain: gain.clamp(-0.95, 0.95) }
    }

    fn process_sample(&mut self, input: f32) -> f32 {
        let delayed = self.buf[self.idx];
        let v = input + delayed * self.gain;
        self.buf[self.idx] = v;
        self.idx += 1;
        if self.idx >= self.buf.len() {
            self.idx = 0;
        }
        delayed - self.gain * v
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.idx = 0;
    }
}

/// Reverb algorítmico Schroeder–Moorer: 4 comb filters amortecidos em paralelo + 2 all-pass em série.
pub struct SchroederReverb {
    combs: [CombFilter; 4],
    allpasses: [AllPassFilter; 2],
    pub room_size: f32,
    pub damping: f32,
    pub wet: f32,
}

impl SchroederReverb {
    pub fn new(sample_rate: u32, room_size: f32, damping: f32, wet: f32) -> Self {
        let sr = sample_rate.max(1) as f64;
        let scale = |base_44k: usize| -> usize {
            ((base_44k as f64 * sr) / 44100.0).round().max(1.0) as usize
        };
        Self {
            combs: [
                CombFilter::new(scale(1116)),
                CombFilter::new(scale(1356)),
                CombFilter::new(scale(1491)),
                CombFilter::new(scale(1617)),
            ],
            allpasses: [
                AllPassFilter::new(scale(556), 0.5),
                AllPassFilter::new(scale(225), 0.5),
            ],
            room_size: room_size.clamp(0.0, 1.0),
            damping: damping.clamp(0.0, 0.95),
            wet: wet.clamp(0.0, 1.0),
        }
    }

    pub fn reset(&mut self) {
        for c in &mut self.combs {
            c.reset();
        }
        for ap in &mut self.allpasses {
            ap.reset();
        }
    }
}

impl AudioNode for SchroederReverb {
    fn process(&mut self, buf: &mut [f32], _sample_rate: u32) {
        let feedback = 0.50 + self.room_size.clamp(0.0, 1.0) * 0.45;
        let damp = self.damping.clamp(0.0, 0.95);
        let wet = self.wet.clamp(0.0, 1.0);
        let dry = 1.0 - wet;

        for s in buf.iter_mut() {
            let x = *s;
            let mut sum = 0.0f32;
            for c in &mut self.combs {
                sum += c.process_sample(x, feedback, damp);
            }
            let mut y = sum * 0.25;
            for ap in &mut self.allpasses {
                y = ap.process_sample(y);
            }
            *s = x * dry + y * wet;
        }
    }
}

/// Converte nota MIDI (`0..=127`, A4 = 69 -> 440 Hz) para frequência em Hz (12-TET).
pub fn midi_to_hz(note: u8) -> f32 {
    440.0 * 2.0f32.powf((note as f32 - 69.0) / 12.0)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EnvStage {
    Attack,
    Decay,
    Sustain,
    Release,
    Off,
}

struct SynthVoice {
    note: u8,
    waveform: Waveform,
    base_freq_hz: f32,
    velocity: f32,
    gain_l: f32,
    gain_r: f32,
    phase: f32,
    lfo_phase: f32,
    stage: EnvStage,
    env: f32,
    release_start: f32,
    birth_order: u64,
}

/// Sintetizador polifônico MIDI estéreo com ADSR por voz, vibrato LFO, pan de potência constante e voice stealing.
pub struct PolySynth {
    sample_rate: u32,
    max_voices: usize,
    pub master_gain: f32,
    attack_s: f32,
    decay_s: f32,
    sustain_level: f32,
    release_s: f32,
    vibrato_rate_hz: f32,
    vibrato_depth_semitones: f32,
    next_birth: u64,
    voices: Vec<SynthVoice>,
}

impl PolySynth {
    pub fn new(sample_rate: u32, max_voices: usize) -> Self {
        let max_v = max_voices.max(1);
        Self {
            sample_rate: sample_rate.max(1),
            max_voices: max_v,
            master_gain: 1.0 / (max_v.min(8) as f32).sqrt(),
            attack_s: 0.01,
            decay_s: 0.08,
            sustain_level: 0.7,
            release_s: 0.15,
            vibrato_rate_hz: 5.5,
            vibrato_depth_semitones: 0.08,
            next_birth: 0,
            voices: Vec::with_capacity(max_v),
        }
    }

    pub fn set_adsr(&mut self, attack_s: f32, decay_s: f32, sustain_level: f32, release_s: f32) {
        self.attack_s = attack_s.max(1e-4);
        self.decay_s = decay_s.max(1e-4);
        self.sustain_level = sustain_level.clamp(0.0, 1.0);
        self.release_s = release_s.max(1e-4);
    }

    pub fn set_vibrato(&mut self, rate_hz: f32, depth_semitones: f32) {
        self.vibrato_rate_hz = rate_hz.max(0.0);
        self.vibrato_depth_semitones = depth_semitones.max(0.0);
    }

    pub fn active_voices(&self) -> usize {
        self.voices.iter().filter(|v| v.stage != EnvStage::Off).count()
    }

    pub fn note_on(&mut self, note: u8, velocity: f32, waveform: Waveform, pan: f32) {
        let p = pan.clamp(-1.0, 1.0);
        let angle = (p + 1.0) * std::f32::consts::FRAC_PI_4;
        self.next_birth += 1;
        let voice = SynthVoice {
            note,
            waveform,
            base_freq_hz: midi_to_hz(note),
            velocity: velocity.clamp(0.0, 1.0),
            gain_l: angle.cos(),
            gain_r: angle.sin(),
            phase: 0.0,
            lfo_phase: 0.0,
            stage: EnvStage::Attack,
            env: 0.0,
            release_start: 0.0,
            birth_order: self.next_birth,
        };

        if let Some(slot) = self.voices.iter_mut().find(|v| v.stage == EnvStage::Off) {
            *slot = voice;
            return;
        }
        if self.voices.len() < self.max_voices {
            self.voices.push(voice);
            return;
        }

        // Voice stealing: prefere a voz mais antiga em Release; caso contrário, a mais antiga ativa.
        let steal_idx = self
            .voices
            .iter()
            .enumerate()
            .filter(|(_, v)| v.stage == EnvStage::Release)
            .min_by_key(|(_, v)| v.birth_order)
            .or_else(|| self.voices.iter().enumerate().min_by_key(|(_, v)| v.birth_order))
            .map(|(idx, _)| idx)
            .unwrap_or(0);
        self.voices[steal_idx] = voice;
    }

    pub fn note_off(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.note == note && v.stage != EnvStage::Off && v.stage != EnvStage::Release {
                v.release_start = v.env.max(1e-4);
                v.stage = EnvStage::Release;
            }
        }
    }

    pub fn render_stereo(&mut self, frames: usize) -> Vec<[f32; 2]> {
        let sr = self.sample_rate as f32;
        let dt = 1.0 / sr;
        let lfo_step = self.vibrato_rate_hz * dt;
        let mut out = vec![[0.0f32; 2]; frames];

        for frame in &mut out {
            let mut sum_l = 0.0f32;
            let mut sum_r = 0.0f32;

            for v in &mut self.voices {
                if v.stage == EnvStage::Off {
                    continue;
                }
                match v.stage {
                    EnvStage::Attack => {
                        v.env += dt / self.attack_s;
                        if v.env >= 1.0 {
                            v.env = 1.0;
                            v.stage = EnvStage::Decay;
                        }
                    }
                    EnvStage::Decay => {
                        v.env -= (1.0 - self.sustain_level) * (dt / self.decay_s);
                        if v.env <= self.sustain_level {
                            v.env = self.sustain_level;
                            v.stage = EnvStage::Sustain;
                        }
                    }
                    EnvStage::Sustain => {
                        v.env = self.sustain_level;
                    }
                    EnvStage::Release => {
                        v.env -= v.release_start * (dt / self.release_s);
                        if v.env <= 0.0 {
                            v.env = 0.0;
                            v.stage = EnvStage::Off;
                            continue;
                        }
                    }
                    EnvStage::Off => continue,
                }

                let lfo = (v.lfo_phase * std::f32::consts::TAU).sin();
                let vib_ratio = 2.0f32.powf((lfo * self.vibrato_depth_semitones) / 12.0);
                let inst_freq = v.base_freq_hz * vib_ratio;

                let sample = match v.waveform {
                    Waveform::Sine => (v.phase * std::f32::consts::TAU).sin(),
                    Waveform::Square => if v.phase < 0.5 { 1.0 } else { -1.0 },
                    Waveform::Saw => 2.0 * v.phase - 1.0,
                };

                v.phase = (v.phase + inst_freq * dt).fract();
                v.lfo_phase = (v.lfo_phase + lfo_step).fract();

                let amp = sample * v.env * v.velocity;
                sum_l += amp * v.gain_l;
                sum_r += amp * v.gain_r;
            }

            frame[0] = (sum_l * self.master_gain).clamp(-1.0, 1.0);
            frame[1] = (sum_r * self.master_gain).clamp(-1.0, 1.0);
        }

        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dsp_bus_renders_and_spatial_pans() {
        let mut bus = AudioBus::new(44100);
        bus.add_node(Oscillator::new(Waveform::Sine, 440.0, 0.8));
        bus.add_node(BiquadFilter::lowpass(1200.0, 0.707, 44100));
        bus.add_node(DelayLine::new(64, 0.3, 0.2));
        let pcm = bus.render(512);
        assert!(pcm.iter().any(|&v| v.abs() > 0.05));

        let (l, r) = spatialize_stereo(Vec3::ZERO, Vec3::X, Vec3::new(3.0, 0.0, 0.0), 1.0, 10.0);
        assert!(r > l && r > 0.0);
    }

    #[test]
    fn fft_detects_440hz_sine_within_one_bin() {
        // Verificação direta da FFT radix-2 em impulso unitário
        let mut impulse = [
            Complex::new(1.0, 0.0),
            Complex::new(0.0, 0.0),
            Complex::new(0.0, 0.0),
            Complex::new(0.0, 0.0),
        ];
        fft_radix2(&mut impulse);
        for c in &impulse {
            assert!((c.re - 1.0).abs() < 1e-5 && c.im.abs() < 1e-5);
        }

        let sample_rate = 44100u32;
        let n = 4096usize;
        let freq = 440.0f32;
        let samples: Vec<f32> = (0..n)
            .map(|i| (std::f32::consts::TAU * freq * i as f32 / sample_rate as f32).sin())
            .collect();

        let spec = magnitude_spectrum(&samples);
        assert_eq!(spec.len(), n / 2);

        let (peak_bin, _) = spec
            .iter()
            .enumerate()
            .skip(1)
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        let expected_bin = freq * n as f32 / sample_rate as f32;
        assert!(
            (peak_bin as f32 - expected_bin).abs() <= 1.0,
            "peak_bin={peak_bin}, expected_bin={expected_bin}"
        );

        let bin_hz = sample_rate as f32 / n as f32;
        let detected = dominant_frequency_hz(&samples, sample_rate);
        assert!(
            (detected - freq).abs() <= bin_hz,
            "detected={detected} Hz, expected={freq} Hz (bin_hz={bin_hz})"
        );

        // Zero-padding automático para comprimento não potência de 2
        let detected_padded = dominant_frequency_hz(&samples[..3000], sample_rate);
        assert!(
            (detected_padded - freq).abs() <= bin_hz,
            "detected_padded={detected_padded} Hz, expected={freq} Hz"
        );
    }

    #[test]
    fn schroeder_reverb_produces_decaying_tail_after_impulse() {
        let sr = 44100u32;
        let mut reverb = SchroederReverb::new(sr, 0.8, 0.25, 0.6);
        let mut buf = vec![0.0f32; sr as usize * 2];
        buf[0] = 1.0;

        reverb.process(&mut buf, sr);

        assert!(buf.iter().all(|v| v.is_finite()));
        assert!((buf[0] - 0.4).abs() < 1e-4, "dry impulse expected 0.4, got {}", buf[0]);

        let rms = |slice: &[f32]| -> f32 {
            let sum_sq: f32 = slice.iter().map(|&x| x * x).sum();
            (sum_sq / slice.len() as f32).sqrt()
        };

        let early = rms(&buf[1000..15000]);
        let mid = rms(&buf[20000..44100]);
        let late = rms(&buf[55000..88200]);

        assert!(early > 0.002, "expected audible early reverb tail, got rms={early}");
        assert!(mid < early, "expected decay from early ({early}) to mid ({mid})");
        assert!(late < mid, "expected decay from mid ({mid}) to late ({late})");

        // Compatibilidade com AudioBus
        let mut bus = AudioBus::new(sr);
        bus.add_node(Oscillator::new(Waveform::Sine, 330.0, 0.5));
        bus.add_node(SchroederReverb::new(sr, 0.7, 0.3, 0.4));
        let rendered = bus.render(2048);
        assert!(rendered.iter().any(|&v| v.abs() > 0.05));
    }

    #[test]
    fn poly_synth_renders_chord_and_encodes_stereo_wav() {
        assert!((midi_to_hz(69) - 440.0).abs() < 1e-4);
        assert!((midi_to_hz(60) - 261.6256).abs() < 1e-2);
        assert!((midi_to_hz(81) - 880.0).abs() < 1e-3);

        let sr = 44100u32;
        let mut synth = PolySynth::new(sr, 3);
        synth.note_on(60, 0.85, Waveform::Sine, -0.75);
        synth.note_on(64, 0.80, Waveform::Saw, 0.0);
        synth.note_on(67, 0.85, Waveform::Square, 0.75);
        assert_eq!(synth.active_voices(), 3);

        let chord = synth.render_stereo(4096);
        assert_eq!(chord.len(), 4096);
        assert!(chord.iter().any(|&[l, r]| l.abs() > 0.05 && r.abs() > 0.05));
        assert!(
            chord.iter().any(|&[l, r]| (l - r).abs() > 0.05),
            "expected distinct stereo L/R image from panned voices"
        );

        // Voice stealing ao exceder max_voices = 3
        synth.note_on(72, 0.9, Waveform::Sine, 0.25);
        assert_eq!(synth.active_voices(), 3);
        let after_steal = synth.render_stereo(512);
        assert!(after_steal.iter().any(|&[l, r]| l.abs() > 0.02 || r.abs() > 0.02));

        // Release completo após note_off
        for note in [60, 64, 67, 72] {
            synth.note_off(note);
        }
        let release_tail = synth.render_stereo(sr as usize / 2);
        assert_eq!(synth.active_voices(), 0);
        assert!(release_tail.last().unwrap()[0].abs() < 1e-5);
        assert!(release_tail.last().unwrap()[1].abs() < 1e-5);

        // Verificação completa do cabeçalho WAV PCM-16 estéreo
        let wav = encode_wav_stereo(sr, &chord);
        let expected_data_bytes = (chord.len() * 4) as u32;
        assert_eq!(wav.len(), 44 + expected_data_bytes as usize);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(wav[4..8].try_into().unwrap()), 36 + expected_data_bytes);
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[12..16], b"fmt ");
        assert_eq!(u32::from_le_bytes(wav[16..20].try_into().unwrap()), 16);
        assert_eq!(u16::from_le_bytes(wav[20..22].try_into().unwrap()), 1); // PCM
        assert_eq!(u16::from_le_bytes(wav[22..24].try_into().unwrap()), 2); // Stereo
        assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), sr);
        assert_eq!(u32::from_le_bytes(wav[28..32].try_into().unwrap()), sr * 4);
        assert_eq!(u16::from_le_bytes(wav[32..34].try_into().unwrap()), 4); // BlockAlign
        assert_eq!(u16::from_le_bytes(wav[34..36].try_into().unwrap()), 16); // BitsPerSample
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(u32::from_le_bytes(wav[40..44].try_into().unwrap()), expected_data_bytes);
        assert!(wav[44..].iter().any(|&b| b != 0));
    }
}

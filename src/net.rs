//! Networking (v8, pure std):
//! - BitWriter / BitReader para empacotamento compacto de estado
//! - Sessão Rollback Determinística (estilo GGPO/GGRS) com snapshots, predição e ressimulação
//! - Transporte Simulado (latência, perda de pacotes) + Protocolo de Sequência/ACK
//! - Client Prediction & Server Reconciliation (`SimState`, `AuthoritativeServer`, `PredictedClient`)
//! - Interpolação de Snapshots para entidades remotas (`SnapshotInterpolator`).

use crate::events::Pcg32;
use std::collections::{BTreeMap, VecDeque};
use std::io;
use std::net::{SocketAddr, UdpSocket};

// ---------- Bit Packing ----------

#[derive(Default, Clone, Debug)]
pub struct BitWriter {
    bytes: Vec<u8>,
    bit_pos: u8,
}

impl BitWriter {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn write_bits(&mut self, value: u64, count: u8) {
        for i in 0..count {
            let bit = ((value >> i) & 1) as u8;
            if self.bit_pos == 0 {
                self.bytes.push(0);
            }
            let last = self.bytes.last_mut().unwrap();
            *last |= bit << self.bit_pos;
            self.bit_pos = (self.bit_pos + 1) % 8;
        }
    }
    pub fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

pub struct BitReader<'a> {
    bytes: &'a [u8],
    byte_idx: usize,
    bit_pos: u8,
}

impl<'a> BitReader<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, byte_idx: 0, bit_pos: 0 }
    }
    pub fn read_bits(&mut self, count: u8) -> Option<u64> {
        let mut out = 0u64;
        for i in 0..count {
            let b = *self.bytes.get(self.byte_idx)?;
            let bit = ((b >> self.bit_pos) & 1) as u64;
            out |= bit << i;
            self.bit_pos += 1;
            if self.bit_pos == 8 {
                self.bit_pos = 0;
                self.byte_idx += 1;
            }
        }
        Some(out)
    }
}

// ---------- Rollback Determinístico (estilo GGPO) ----------

pub trait RollbackState: Clone {
    type Input: Copy + PartialEq + Default;
    fn step(&mut self, inputs: &[Self::Input]);
    fn checksum(&self) -> u64;
}

pub struct RollbackSession<S: RollbackState> {
    pub state: S,
    pub frame: u64,
    max_rollback: usize,
    players: usize,
    snapshots: BTreeMap<u64, S>,
    confirmed: BTreeMap<u64, Vec<Option<S::Input>>>,
    predicted: BTreeMap<u64, Vec<S::Input>>,
    pub rollbacks: u64,
}

impl<S: RollbackState> RollbackSession<S> {
    pub fn new(initial: S, players: usize, max_rollback: usize) -> Self {
        let mut snapshots = BTreeMap::new();
        snapshots.insert(0, initial.clone());
        Self {
            state: initial,
            frame: 0,
            max_rollback: max_rollback.max(1),
            players: players.max(1),
            snapshots,
            confirmed: BTreeMap::new(),
            predicted: BTreeMap::new(),
            rollbacks: 0,
        }
    }
    /// Avança 1 frame com o input local de `local_player` e predição (repetição do último input) para os demais.
    pub fn advance_local(&mut self, local_player: usize, local_input: S::Input) {
        let f = self.frame;
        let entry = self
            .confirmed
            .entry(f)
            .or_insert_with(|| vec![None; self.players]);
        entry[local_player] = Some(local_input);

        let mut frame_inputs = vec![S::Input::default(); self.players];
        for p in 0..self.players {
            frame_inputs[p] = if let Some(inp) = entry[p] {
                inp
            } else if f > 0 {
                self.predicted
                    .get(&(f - 1))
                    .map(|v| v[p])
                    .unwrap_or_default()
            } else {
                S::Input::default()
            };
        }
        self.predicted.insert(f, frame_inputs.clone());
        self.state.step(&frame_inputs);
        self.frame += 1;
        self.snapshots.insert(self.frame, self.state.clone());

        // Limpa histórico fora da janela de rollback.
        let keep_from = self.frame.saturating_sub(self.max_rollback as u64);
        self.snapshots.retain(|&k, _| k >= keep_from);
        self.predicted.retain(|&k, _| k >= keep_from);
        self.confirmed.retain(|&k, _| k >= keep_from);
    }

    /// Recebe input remoto atrasado; se divergir do predito, restaura snapshot e ressimula até `self.frame`.
    pub fn receive_remote(&mut self, frame: u64, player: usize, input: S::Input) -> bool {
        let entry = self
            .confirmed
            .entry(frame)
            .or_insert_with(|| vec![None; self.players]);
        entry[player] = Some(input);

        let mispredicted = self
            .predicted
            .get(&frame)
            .map_or(false, |pred| pred[player] != input);
        if !mispredicted || frame >= self.frame {
            return false;
        }
        let Some(base) = self.snapshots.get(&frame).cloned() else {
            return false;
        };
        self.state = base;
        self.rollbacks += 1;
        for f in frame..self.frame {
            let mut inputs = vec![S::Input::default(); self.players];
            for p in 0..self.players {
                inputs[p] = self
                    .confirmed
                    .get(&f)
                    .and_then(|v| v[p])
                    .or_else(|| {
                        if f > 0 {
                            self.predicted.get(&(f - 1)).map(|v| v[p])
                        } else {
                            None
                        }
                    })
                    .unwrap_or_default();
            }
            self.predicted.insert(f, inputs.clone());
            self.state.step(&inputs);
            self.snapshots.insert(f + 1, self.state.clone());
        }
        true
    }
}

// ---------- Transporte Simulado (Latência, Perda & Seq/ACK) ----------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NetPacket {
    pub seq: u32,
    pub ack: u32,
    pub ack_bits: u32,
    pub payload: Vec<u8>,
}

impl NetPacket {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + self.payload.len());
        out.extend_from_slice(&self.seq.to_le_bytes());
        out.extend_from_slice(&self.ack.to_le_bytes());
        out.extend_from_slice(&self.ack_bits.to_le_bytes());
        out.extend_from_slice(&self.payload);
        out
    }
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 12 {
            return None;
        }
        Some(Self {
            seq: u32::from_le_bytes(bytes[0..4].try_into().ok()?),
            ack: u32::from_le_bytes(bytes[4..8].try_into().ok()?),
            ack_bits: u32::from_le_bytes(bytes[8..12].try_into().ok()?),
            payload: bytes[12..].to_vec(),
        })
    }
}

/// Transporte UDP real não-bloqueante via `std::net::UdpSocket` (zero crates externas).
pub struct UdpTransport {
    socket: UdpSocket,
    buf: [u8; 2048],
}

impl UdpTransport {
    pub fn bind(addr: &str) -> io::Result<Self> {
        let socket = UdpSocket::bind(addr)?;
        socket.set_nonblocking(true)?;
        Ok(Self { socket, buf: [0u8; 2048] })
    }
    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.socket.local_addr()
    }
    pub fn send_to(&self, pkt: &NetPacket, target: SocketAddr) -> io::Result<usize> {
        self.socket.send_to(&pkt.to_bytes(), target)
    }
    pub fn try_recv(&mut self) -> io::Result<Option<(NetPacket, SocketAddr)>> {
        match self.socket.recv_from(&mut self.buf) {
            Ok((n, from)) => Ok(NetPacket::from_bytes(&self.buf[..n]).map(|p| (p, from))),
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => Ok(None),
            Err(e) => Err(e),
        }
    }
}

pub struct SimulatedLink {
    pub latency_ticks: u64,
    pub loss_rate: f32,
    in_flight: VecDeque<(u64, NetPacket)>,
    rng: Pcg32,
    pub dropped: u64,
}

impl SimulatedLink {
    pub fn new(latency_ticks: u64, loss_rate: f32, seed: u64) -> Self {
        Self {
            latency_ticks,
            loss_rate: loss_rate.clamp(0.0, 1.0),
            in_flight: VecDeque::new(),
            rng: Pcg32::new(seed, 31),
            dropped: 0,
        }
    }
    pub fn send(&mut self, now_tick: u64, pkt: NetPacket) {
        if self.rng.next_f32() < self.loss_rate {
            self.dropped += 1;
            return;
        }
        self.in_flight.push_back((now_tick + self.latency_ticks, pkt));
    }
    pub fn recv_ready(&mut self, now_tick: u64) -> Vec<NetPacket> {
        let mut out = Vec::new();
        while let Some((deliver_at, _)) = self.in_flight.front() {
            if *deliver_at <= now_tick {
                out.push(self.in_flight.pop_front().unwrap().1);
            } else {
                break;
            }
        }
        out
    }
}

/// Canal confiável sobre UDP com sequência, bitmask de 32 ACKs e fila de retransmissão.
#[derive(Default)]
pub struct ReliableChannel {
    next_seq: u32,
    remote_ack: u32,
    remote_ack_bits: u32,
    has_remote: bool,
    unacked: BTreeMap<u32, (u64, Vec<u8>)>,
}

impl ReliableChannel {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn next_packet(&mut self, now_tick: u64, payload: Vec<u8>) -> NetPacket {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        self.unacked.insert(seq, (now_tick, payload.clone()));
        NetPacket {
            seq,
            ack: self.remote_ack,
            ack_bits: self.remote_ack_bits,
            payload,
        }
    }
    pub fn on_receive(&mut self, pkt: &NetPacket) {
        if !self.has_remote {
            self.has_remote = true;
            self.remote_ack = pkt.seq;
            self.remote_ack_bits = 0;
        } else if pkt.seq > self.remote_ack {
            let diff = pkt.seq - self.remote_ack;
            self.remote_ack_bits = if diff < 32 {
                (self.remote_ack_bits << diff) | (1 << (diff - 1))
            } else {
                0
            };
            self.remote_ack = pkt.seq;
        } else if pkt.seq < self.remote_ack {
            let diff = self.remote_ack - pkt.seq;
            if diff <= 32 {
                self.remote_ack_bits |= 1 << (diff - 1);
            }
        }
        // Remove da fila de retransmissão o pacote confirmado por `ack` e `ack_bits`.
        self.unacked.remove(&pkt.ack);
        for bit in 0..32u32 {
            if (pkt.ack_bits >> bit) & 1 != 0 {
                if let Some(seq) = pkt.ack.checked_sub(bit + 1) {
                    self.unacked.remove(&seq);
                }
            }
        }
    }
    /// Retorna pacotes ainda não confirmados cuja idade atingiu `rto_ticks`.
    pub fn due_retransmits(&mut self, now_tick: u64, rto_ticks: u64) -> Vec<NetPacket> {
        let mut out = Vec::new();
        for (&seq, (sent_at, payload)) in &mut self.unacked {
            if now_tick.saturating_sub(*sent_at) >= rto_ticks {
                *sent_at = now_tick;
                out.push(NetPacket {
                    seq,
                    ack: self.remote_ack,
                    ack_bits: self.remote_ack_bits,
                    payload: payload.clone(),
                });
            }
        }
        out
    }
    pub fn unacked_count(&self) -> usize {
        self.unacked.len()
    }
}

/// Interest Management espacial: filtra quais entidades devem ser replicadas para um cliente.
pub fn filter_relevant_entities(
    observer: crate::math::Vec3,
    radius: f32,
    entities: &[(u32, crate::math::Vec3)],
) -> Vec<u32> {
    let r2 = radius * radius;
    entities
        .iter()
        .filter(|(_, p)| {
            let d = *p - observer;
            d.dot(d) <= r2
        })
        .map(|(id, _)| *id)
        .collect()
}

// ---------- Client Prediction, Server Reconciliation & Snapshot Interpolation ----------

/// Estado simulável determinístico para predição no cliente e reconciliação autoritativa no servidor.
pub trait SimState: Clone {
    type Input: Copy + Default;
    fn apply(&mut self, input: Self::Input);
}

/// Servidor autoritativo que processa inputs sequenciados por tick e emite snapshots `(tick, state)`.
pub struct AuthoritativeServer<S: SimState> {
    pub state: S,
    pub tick: u64,
    pending_inputs: BTreeMap<u64, S::Input>,
}

impl<S: SimState> AuthoritativeServer<S> {
    pub fn new(initial: S) -> Self {
        Self {
            state: initial,
            tick: 0,
            pending_inputs: BTreeMap::new(),
        }
    }

    /// Recebe um input sequenciado para `input_tick`.
    /// Ignora ticks antigos/duplicados (`<= self.tick`), bufferiza inputs fora de ordem
    /// e avança continuamente todos os ticks contíguos prontos, retornando o snapshot `(tick, state)`.
    pub fn receive_input(&mut self, input_tick: u64, input: S::Input) -> (u64, S) {
        if input_tick > self.tick {
            self.pending_inputs.insert(input_tick, input);
            while let Some(next_input) = self.pending_inputs.remove(&(self.tick + 1)) {
                self.tick += 1;
                self.state.apply(next_input);
            }
        }
        self.snapshot()
    }

    /// Avança exatamente 1 tick autoritativo consumindo o input agendado (ou `Default` em caso de perda)
    /// e emite o snapshot `(tick, state)`.
    pub fn step(&mut self) -> (u64, S) {
        self.tick += 1;
        let input = self.pending_inputs.remove(&self.tick).unwrap_or_default();
        self.state.apply(input);
        self.snapshot()
    }

    /// Emite o snapshot autoritativo atual `(tick, state)`.
    pub fn snapshot(&self) -> (u64, S) {
        (self.tick, self.state.clone())
    }

    pub fn pending_count(&self) -> usize {
        self.pending_inputs.len()
    }
}

/// Cliente com predição local imediata (latência zero) e reconciliação via rewind + replay de inputs não confirmados.
pub struct PredictedClient<S: SimState> {
    pub state: S,
    pub tick: u64,
    pub last_acked_tick: u64,
    pub reconciliations: u64,
    max_unacked: usize,
    unacked: VecDeque<(u64, S::Input)>,
}

impl<S: SimState> PredictedClient<S> {
    pub fn new(initial: S, max_unacked: usize) -> Self {
        Self {
            state: initial,
            tick: 0,
            last_acked_tick: 0,
            reconciliations: 0,
            max_unacked: max_unacked.max(1),
            unacked: VecDeque::new(),
        }
    }

    /// Aplica `input` localmente de imediato, registra `(tick, input)` no anel de não confirmados e retorna o `tick`.
    pub fn predict(&mut self, input: S::Input) -> u64 {
        self.tick += 1;
        self.state.apply(input);
        if self.unacked.len() >= self.max_unacked {
            self.unacked.pop_front();
        }
        self.unacked.push_back((self.tick, input));
        self.tick
    }

    /// Reconcilia contra um snapshot autoritativo `(server_tick, server_state)`:
    /// descarta inputs `<= server_tick`, restaura o estado autoritativo, reaplica todos os inputs
    /// ainda pendentes em ordem e incrementa `reconciliations`. Retorna quantos inputs foram reaplicados.
    pub fn reconcile(&mut self, server_tick: u64, server_state: S) -> usize {
        if server_tick < self.last_acked_tick {
            return 0;
        }
        self.last_acked_tick = server_tick;
        while let Some(&(t, _)) = self.unacked.front() {
            if t <= server_tick {
                self.unacked.pop_front();
            } else {
                break;
            }
        }
        self.state = server_state;
        if server_tick > self.tick {
            self.tick = server_tick;
        }
        let replayed = self.unacked.len();
        for &(_, input) in &self.unacked {
            self.state.apply(input);
        }
        self.reconciliations += 1;
        replayed
    }

    pub fn unacked_count(&self) -> usize {
        self.unacked.len()
    }

    pub fn unacked_inputs(&self) -> &VecDeque<(u64, S::Input)> {
        &self.unacked
    }
}

/// Interpolador de snapshots timestamped `(tick, pos)` para suavizar movimento de entidades remotas.
#[derive(Clone, Debug)]
pub struct SnapshotInterpolator {
    snapshots: VecDeque<(f32, crate::math::Vec3)>,
    max_snapshots: usize,
}

impl Default for SnapshotInterpolator {
    fn default() -> Self {
        Self::new(32)
    }
}

impl SnapshotInterpolator {
    pub fn new(max_snapshots: usize) -> Self {
        Self {
            snapshots: VecDeque::new(),
            max_snapshots: max_snapshots.max(2),
        }
    }

    /// Insere um snapshot `(tick, pos)` mantendo ordenação crescente por `tick` e capacidade limitada.
    pub fn push(&mut self, tick: f32, pos: crate::math::Vec3) {
        if let Some(&(last_tick, _)) = self.snapshots.back() {
            if tick > last_tick {
                self.snapshots.push_back((tick, pos));
            } else if (tick - last_tick).abs() <= f32::EPSILON {
                if let Some(back) = self.snapshots.back_mut() {
                    back.1 = pos;
                }
            } else {
                let mut pos_idx = self.snapshots.len();
                let mut replaced = false;
                for (i, entry) in self.snapshots.iter_mut().enumerate() {
                    if (tick - entry.0).abs() <= f32::EPSILON {
                        entry.1 = pos;
                        replaced = true;
                        break;
                    }
                    if tick < entry.0 {
                        pos_idx = i;
                        break;
                    }
                }
                if !replaced {
                    self.snapshots.insert(pos_idx, (tick, pos));
                }
            }
        } else {
            self.snapshots.push_back((tick, pos));
        }
        while self.snapshots.len() > self.max_snapshots {
            self.snapshots.pop_front();
        }
    }

    /// Amostra a posição interpolada em `render_tick` (com clamp nos extremos do buffer).
    pub fn sample(&self, render_tick: f32) -> Option<crate::math::Vec3> {
        let len = self.snapshots.len();
        if len == 0 {
            return None;
        }
        if len == 1 || render_tick <= self.snapshots[0].0 {
            return Some(self.snapshots[0].1);
        }
        if render_tick >= self.snapshots[len - 1].0 {
            return Some(self.snapshots[len - 1].1);
        }
        for i in 0..(len - 1) {
            let (t0, p0) = self.snapshots[i];
            let (t1, p1) = self.snapshots[i + 1];
            if render_tick >= t0 && render_tick <= t1 {
                let span = t1 - t0;
                if span.abs() <= 1e-6 {
                    return Some(p1);
                }
                let alpha = ((render_tick - t0) / span).clamp(0.0, 1.0);
                return Some(p0.lerp(p1, alpha));
            }
        }
        Some(self.snapshots[len - 1].1)
    }

    pub fn len(&self) -> usize {
        self.snapshots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.snapshots.is_empty()
    }

    pub fn clear(&mut self) {
        self.snapshots.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug, PartialEq)]
    struct MiniSim {
        x: [i32; 2],
    }
    impl RollbackState for MiniSim {
        type Input = i32;
        fn step(&mut self, inputs: &[i32]) {
            self.x[0] += inputs[0];
            self.x[1] += inputs[1];
        }
        fn checksum(&self) -> u64 {
            ((self.x[0] as u64) << 32) ^ (self.x[1] as u32 as u64)
        }
    }

    #[derive(Clone, Debug, PartialEq)]
    struct MoverState {
        pos: f32,
        vel: f32,
        wall_x: f32,
    }

    impl SimState for MoverState {
        type Input = f32;
        fn apply(&mut self, accel: f32) {
            self.vel += accel;
            self.pos += self.vel;
            if self.pos > self.wall_x {
                self.pos = self.wall_x;
                self.vel = 0.0;
            }
        }
    }

    #[test]
    fn bit_packer_roundtrip_and_rollback_converges() {
        let mut w = BitWriter::new();
        w.write_bits(5, 3);
        w.write_bits(1023, 10);
        let bytes = w.finish();
        let mut r = BitReader::new(&bytes);
        assert_eq!(r.read_bits(3), Some(5));
        assert_eq!(r.read_bits(10), Some(1023));

        let mut s = RollbackSession::new(MiniSim { x: [0, 0] }, 2, 16);
        s.advance_local(0, 1);
        s.advance_local(0, 1);
        s.advance_local(0, 1);
        assert_eq!(s.state.x, [3, 0]);
        // Input remoto do player 1 chega atrasado no frame 0 (+2 em diante)
        assert!(s.receive_remote(0, 1, 2));
        assert_eq!(s.rollbacks, 1);
        assert_eq!(s.state.x, [3, 6]);
    }

    #[test]
    fn udp_transport_loopback_roundtrip() {
        let a = UdpTransport::bind("127.0.0.1:0").unwrap();
        let mut b = UdpTransport::bind("127.0.0.1:0").unwrap();
        let pkt = NetPacket { seq: 7, ack: 3, ack_bits: 0b101, payload: b"own10".to_vec() };
        a.send_to(&pkt, b.local_addr().unwrap()).unwrap();
        let mut got = None;
        for _ in 0..50 {
            if let Some((p, _)) = b.try_recv().unwrap() {
                got = Some(p);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(got, Some(pkt));
    }

    #[test]
    fn authoritative_server_sequencing_out_of_order_and_step() {
        let init = MoverState { pos: 0.0, vel: 0.0, wall_x: 100.0 };
        let mut server = AuthoritativeServer::new(init);

        // Input 2 chega antes do 1: fica em buffer sem avançar o tick.
        let (t, s) = server.receive_input(2, 1.0);
        assert_eq!(t, 0);
        assert_eq!(s.pos, 0.0);
        assert_eq!(server.pending_count(), 1);

        // Input 1 chega e drena ticks 1 e 2 em sequência:
        // tick 1: vel=2, pos=2; tick 2: vel=3, pos=5.
        let (t, s) = server.receive_input(1, 2.0);
        assert_eq!(t, 2);
        assert_eq!(s.vel, 3.0);
        assert_eq!(s.pos, 5.0);
        assert_eq!(server.pending_count(), 0);

        // Input duplicado/antigo é ignorado.
        let (t_dup, s_dup) = server.receive_input(1, 99.0);
        assert_eq!(t_dup, 2);
        assert_eq!(s_dup.pos, 5.0);

        // Tick sem input usa Default (0.0): vel mantém 3, pos vai para 8.
        let (t_step, s_step) = server.step();
        assert_eq!(t_step, 3);
        assert_eq!(s_step.pos, 8.0);
    }

    #[test]
    fn client_prediction_and_reconciliation_rewinds_and_replays() {
        // Cliente não sabe da parede em x=2.5; servidor aplica colisão autoritativa.
        let client_init = MoverState { pos: 0.0, vel: 0.0, wall_x: 100.0 };
        let server_init = MoverState { pos: 0.0, vel: 0.0, wall_x: 2.5 };
        let mut client = PredictedClient::new(client_init, 16);
        let mut server = AuthoritativeServer::new(server_init);

        // Cliente prediz 4 ticks imediatamente (latência zero).
        let t1 = client.predict(1.0); // vel=1, pos=1
        let t2 = client.predict(1.0); // vel=2, pos=3
        let t3 = client.predict(0.0); // vel=2, pos=5
        let t4 = client.predict(-1.0); // vel=1, pos=6
        assert_eq!((t1, t2, t3, t4), (1, 2, 3, 4));
        assert_eq!(client.state.pos, 6.0);
        assert_eq!(client.unacked_count(), 4);

        // Servidor processa apenas ticks 1 e 2:
        // tick 1: vel=1, pos=1; tick 2: vel=2, pos=3 -> clamp wall 2.5, vel=0.
        server.receive_input(t1, 1.0);
        let (srv_tick, srv_state) = server.receive_input(t2, 1.0);
        assert_eq!(srv_tick, 2);
        assert_eq!(srv_state.pos, 2.5);
        assert_eq!(srv_state.vel, 0.0);

        // Cliente reconcilia contra tick 2: descarta 1 e 2, restaura (pos=2.5, vel=0)
        // e reaplica ticks 3 (accel 0 -> pos=2.5, vel=0) e 4 (accel -1 -> vel=-1, pos=1.5).
        let replayed = client.reconcile(srv_tick, srv_state);
        assert_eq!(replayed, 2);
        assert_eq!(client.reconciliations, 1);
        assert_eq!(client.last_acked_tick, 2);
        assert_eq!(client.unacked_count(), 2);
        assert!((client.state.pos - 1.5).abs() < 1e-5);
        assert!((client.state.vel - (-1.0)).abs() < 1e-5);

        // Snapshot antigo (tick 1 < last_acked_tick 2) é ignorado.
        let stale_replayed = client.reconcile(1, MoverState { pos: 99.0, vel: 9.0, wall_x: 2.5 });
        assert_eq!(stale_replayed, 0);
        assert_eq!(client.reconciliations, 1);
        assert!((client.state.pos - 1.5).abs() < 1e-5);

        // Servidor recebe ticks 3 e 4 e cliente converge exatamente sem resíduo.
        server.receive_input(t3, 0.0);
        let (srv_tick4, srv_state4) = server.receive_input(t4, -1.0);
        assert_eq!(client.reconcile(srv_tick4, srv_state4.clone()), 0);
        assert_eq!(client.reconciliations, 2);
        assert_eq!(client.unacked_count(), 0);
        assert_eq!(client.state, srv_state4);
    }

    #[test]
    fn predicted_client_ring_caps_unacked_inputs() {
        let mut client = PredictedClient::new(MoverState { pos: 0.0, vel: 0.0, wall_x: 100.0 }, 3);
        for _ in 0..5 {
            client.predict(1.0);
        }
        assert_eq!(client.tick, 5);
        assert_eq!(client.unacked_count(), 3);
        let ticks: Vec<u64> = client.unacked_inputs().iter().map(|&(t, _)| t).collect();
        assert_eq!(ticks, vec![3, 4, 5]);
    }

    #[test]
    fn snapshot_interpolator_samples_smoothly_and_handles_edge_cases() {
        use crate::math::Vec3;
        let mut interp = SnapshotInterpolator::new(4);
        assert_eq!(interp.sample(0.0), None);
        assert!(interp.is_empty());

        // Único snapshot retorna sempre sua posição.
        interp.push(10.0, Vec3::new(0.0, 0.0, 0.0));
        assert_eq!(interp.sample(5.0), Some(Vec3::new(0.0, 0.0, 0.0)));
        assert_eq!(interp.sample(15.0), Some(Vec3::new(0.0, 0.0, 0.0)));

        // Inserção fora de ordem é ordenada corretamente por tick.
        interp.push(30.0, Vec3::new(20.0, 10.0, 0.0));
        interp.push(20.0, Vec3::new(10.0, 0.0, 0.0));
        assert_eq!(interp.len(), 3);

        // Interpolação linear no meio de [10, 20] e [20, 30].
        let mid1 = interp.sample(15.0).unwrap();
        assert!((mid1.x - 5.0).abs() < 1e-5 && mid1.y.abs() < 1e-5);
        let qtr2 = interp.sample(22.5).unwrap();
        assert!((qtr2.x - 12.5).abs() < 1e-5 && (qtr2.y - 2.5).abs() < 1e-5);

        // Clamp antes do primeiro e após o último snapshot.
        assert_eq!(interp.sample(0.0), Some(Vec3::new(0.0, 0.0, 0.0)));
        assert_eq!(interp.sample(99.0), Some(Vec3::new(20.0, 10.0, 0.0)));

        // Capacidade máxima (4) descarta os mais antigos.
        interp.push(40.0, Vec3::new(30.0, 20.0, 0.0));
        interp.push(50.0, Vec3::new(40.0, 30.0, 0.0));
        assert_eq!(interp.len(), 4);
        assert_eq!(interp.sample(0.0), Some(Vec3::new(10.0, 0.0, 0.0)));
    }
}

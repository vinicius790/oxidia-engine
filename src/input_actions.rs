//! Input Actions (v2): bindings, rebind em runtime, input buffering e gravação/replay determinístico.
use crate::input::{InputState, Key};
use std::collections::BTreeMap;

#[derive(Default, Clone, Debug)]
pub struct ActionMap {
    bindings: BTreeMap<String, Vec<Key>>,
}
impl ActionMap {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn bind(&mut self, action: &str, key: Key) {
        let v = self.bindings.entry(action.to_string()).or_default();
        if !v.contains(&key) {
            v.push(key);
        }
    }
    /// Substitui todas as teclas da ação (rebind em runtime).
    pub fn rebind(&mut self, action: &str, keys: &[Key]) {
        self.bindings.insert(action.to_string(), keys.to_vec());
    }
    pub fn is_down(&self, input: &InputState, action: &str) -> bool {
        self.bindings.get(action).map_or(false, |ks| ks.iter().any(|k| input.is_down(*k)))
    }
    pub fn just_pressed(&self, input: &InputState, action: &str) -> bool {
        self.bindings.get(action).map_or(false, |ks| ks.iter().any(|k| input.just_pressed(*k)))
    }
}

/// Guarda pressionamentos por `window` ticks (ex.: pulo logo antes de tocar o chão).
#[derive(Default, Debug)]
pub struct InputBuffer {
    presses: Vec<(String, u64)>,
}
impl InputBuffer {
    pub fn record(&mut self, action: &str, tick: u64) {
        self.presses.push((action.to_string(), tick));
    }
    pub fn consume(&mut self, action: &str, now: u64, window: u64) -> bool {
        match self.presses.iter().position(|(a, t)| a == action && now.saturating_sub(*t) <= window) {
            Some(i) => {
                self.presses.remove(i);
                true
            }
            None => false,
        }
    }
    pub fn prune(&mut self, now: u64, window: u64) {
        self.presses.retain(|(_, t)| now.saturating_sub(*t) <= window);
    }
}

/// Grava eventos de tecla por tick e os reaplica na mesma ordem.
#[derive(Default, Debug)]
pub struct InputRecorder {
    events: Vec<(u64, Key, bool)>,
    cursor: usize,
}
impl InputRecorder {
    pub fn record(&mut self, tick: u64, key: Key, down: bool) {
        self.events.push((tick, key, down));
    }
    pub fn len(&self) -> usize {
        self.events.len()
    }
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }
    pub fn rewind(&mut self) {
        self.cursor = 0;
    }
    /// Aplica em `input` todos os eventos com tick <= `tick` ainda não reproduzidos.
    pub fn apply_until(&mut self, tick: u64, input: &mut InputState) {
        while let Some(&(t, k, d)) = self.events.get(self.cursor) {
            if t > tick {
                break;
            }
            input.set_key(k, d);
            self.cursor += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bind_and_rebind() {
        let mut m = ActionMap::new();
        m.bind("jump", Key::Space);
        let mut i = InputState::new();
        i.set_key(Key::Space, true);
        assert!(m.is_down(&i, "jump") && m.just_pressed(&i, "jump"));
        m.rebind("jump", &[Key::W]);
        assert!(!m.is_down(&i, "jump"));
    }
    #[test]
    fn buffer_window() {
        let mut b = InputBuffer::default();
        b.record("jump", 10);
        assert!(!b.consume("jump", 20, 5));
        b.record("jump", 18);
        assert!(b.consume("jump", 20, 5));
        assert!(!b.consume("jump", 20, 5));
    }
    #[test]
    fn replay_reproduces_state() {
        let mut r = InputRecorder::default();
        r.record(2, Key::Right, true);
        r.record(5, Key::Right, false);
        let mut i = InputState::new();
        r.apply_until(1, &mut i);
        assert!(!i.is_down(Key::Right));
        r.apply_until(3, &mut i);
        assert!(i.is_down(Key::Right));
        r.apply_until(9, &mut i);
        assert!(!i.is_down(Key::Right));
    }
}

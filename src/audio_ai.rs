//! Mixer de áudio headless (v6) e Behavior Tree (v7), ambos só std.
use std::sync::Arc;

pub struct Voice {
    pub samples: Arc<Vec<f32>>,
    pub pos: usize,
    pub gain: f32,
    pub looped: bool,
}
#[derive(Default)]
pub struct Mixer {
    voices: Vec<Voice>,
}
impl Mixer {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn play(&mut self, samples: Arc<Vec<f32>>, gain: f32, looped: bool) {
        self.voices.push(Voice { samples, pos: 0, gain, looped });
    }
    pub fn active(&self) -> usize {
        self.voices.len()
    }
    /// Mistura todas as vozes em `out` (mono), com clamp [-1,1].
    pub fn mix(&mut self, out: &mut [f32]) {
        out.fill(0.0);
        for v in &mut self.voices {
            for o in out.iter_mut() {
                if v.pos >= v.samples.len() {
                    if v.looped && !v.samples.is_empty() {
                        v.pos = 0;
                    } else {
                        break;
                    }
                }
                *o += v.samples[v.pos] * v.gain;
                v.pos += 1;
            }
        }
        self.voices.retain(|v| v.looped || v.pos < v.samples.len());
        for o in out.iter_mut() {
            *o = o.clamp(-1.0, 1.0);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Success,
    Failure,
    Running,
}
pub enum Node<C> {
    Action(fn(&mut C) -> Status),
    Condition(fn(&C) -> bool),
    Sequence(Vec<Node<C>>),
    Selector(Vec<Node<C>>),
    Inverter(Box<Node<C>>),
}
impl<C> Node<C> {
    pub fn tick(&self, ctx: &mut C) -> Status {
        match self {
            Node::Action(f) => f(ctx),
            Node::Condition(f) => {
                if f(ctx) {
                    Status::Success
                } else {
                    Status::Failure
                }
            }
            Node::Sequence(ch) => {
                for n in ch {
                    match n.tick(ctx) {
                        Status::Success => {}
                        s => return s,
                    }
                }
                Status::Success
            }
            Node::Selector(ch) => {
                for n in ch {
                    match n.tick(ctx) {
                        Status::Failure => {}
                        s => return s,
                    }
                }
                Status::Failure
            }
            Node::Inverter(n) => match n.tick(ctx) {
                Status::Success => Status::Failure,
                Status::Failure => Status::Success,
                s => s,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mixer_sums_and_expires() {
        let mut m = Mixer::new();
        let s = Arc::new(vec![0.25; 4]);
        m.play(s.clone(), 1.0, false);
        m.play(s, 1.0, false);
        let mut out = [0.0; 8];
        m.mix(&mut out);
        assert_eq!(out[0], 0.5);
        assert_eq!(out[5], 0.0);
        assert_eq!(m.active(), 0);
    }
    #[test]
    fn bt_selector_falls_back() {
        let t: Node<i32> = Node::Selector(vec![
            Node::Sequence(vec![Node::Condition(|c| *c > 10), Node::Action(|c| { *c = 0; Status::Success })]),
            Node::Action(|c| { *c += 1; Status::Success }),
        ]);
        let mut c = 1;
        assert_eq!(t.tick(&mut c), Status::Success);
        assert_eq!(c, 2);
    }
}

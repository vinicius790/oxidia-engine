use crate::math::Vec2;
use std::collections::HashSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Key {
    Left,
    Right,
    Up,
    Down,
    Space,
    Escape,
    A,
    D,
    W,
    S,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MouseButton {
    Left,
    Right,
    Middle,
}

#[derive(Clone, Debug)]
pub struct InputState {
    down: HashSet<Key>,
    pressed: HashSet<Key>,
    released: HashSet<Key>,
    mouse_down: HashSet<MouseButton>,
    mouse_pressed: HashSet<MouseButton>,
    mouse_released: HashSet<MouseButton>,
    mouse_pos: Vec2,
    mouse_delta: Vec2,
    scroll_delta: f32,
}

impl Default for InputState {
    fn default() -> Self {
        Self {
            down: HashSet::new(),
            pressed: HashSet::new(),
            released: HashSet::new(),
            mouse_down: HashSet::new(),
            mouse_pressed: HashSet::new(),
            mouse_released: HashSet::new(),
            mouse_pos: Vec2::ZERO,
            mouse_delta: Vec2::ZERO,
            scroll_delta: 0.0,
        }
    }
}

impl InputState {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn begin_frame(&mut self) {
        self.pressed.clear();
        self.released.clear();
        self.mouse_pressed.clear();
        self.mouse_released.clear();
        self.mouse_delta = Vec2::ZERO;
        self.scroll_delta = 0.0;
    }
    pub fn set_key(&mut self, key: Key, is_down: bool) {
        if is_down {
            if self.down.insert(key) {
                self.pressed.insert(key);
            }
        } else if self.down.remove(&key) {
            self.released.insert(key);
        }
    }
    pub fn set_mouse_button(&mut self, btn: MouseButton, is_down: bool) {
        if is_down {
            if self.mouse_down.insert(btn) {
                self.mouse_pressed.insert(btn);
            }
        } else if self.mouse_down.remove(&btn) {
            self.mouse_released.insert(btn);
        }
    }
    pub fn set_mouse_pos(&mut self, pos: Vec2) {
        self.mouse_delta = pos - self.mouse_pos;
        self.mouse_pos = pos;
    }
    pub fn add_scroll(&mut self, delta: f32) {
        self.scroll_delta += delta;
    }
    pub fn mouse_pos(&self) -> Vec2 {
        self.mouse_pos
    }
    pub fn mouse_delta(&self) -> Vec2 {
        self.mouse_delta
    }
    pub fn scroll_delta(&self) -> f32 {
        self.scroll_delta
    }
    pub fn is_mouse_down(&self, btn: MouseButton) -> bool {
        self.mouse_down.contains(&btn)
    }
    pub fn just_pressed_mouse(&self, btn: MouseButton) -> bool {
        self.mouse_pressed.contains(&btn)
    }
    pub fn just_released_mouse(&self, btn: MouseButton) -> bool {
        self.mouse_released.contains(&btn)
    }
    pub fn is_down(&self, key: Key) -> bool {
        self.down.contains(&key)
    }
    pub fn just_pressed(&self, key: Key) -> bool {
        self.pressed.contains(&key)
    }
    pub fn just_released(&self, key: Key) -> bool {
        self.released.contains(&key)
    }
    pub fn axis_horizontal(&self) -> f32 {
        let mut v = 0.0;
        if self.is_down(Key::Left) || self.is_down(Key::A) {
            v -= 1.0;
        }
        if self.is_down(Key::Right) || self.is_down(Key::D) {
            v += 1.0;
        }
        v
    }
    pub fn axis_vertical(&self) -> f32 {
        let mut v = 0.0;
        if self.is_down(Key::Down) || self.is_down(Key::S) {
            v -= 1.0;
        }
        if self.is_down(Key::Up) || self.is_down(Key::W) {
            v += 1.0;
        }
        v
    }
}

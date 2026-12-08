//! Sistema de UI Retida (v7, pure std):
//! - Layout Flexbox (Row/Column, Padding, Gap, FlexGrow, Fixed/Auto)
//! - Hit-testing, foco direcional e árvore de acessibilidade (padrão AccessKit)
//! - Renderização de painéis em `RhiDevice` + fonte bitmap 5x7 embutida.

use crate::math::{Color, Vec2};
use crate::rhi::{DrawSprite, Framebuffer, RhiDevice};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlexDirection {
    Row,
    Column,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UiRole {
    Container,
    Button,
    Label,
    Panel,
}

#[derive(Clone, Copy, Debug)]
pub struct UiStyle {
    pub direction: FlexDirection,
    pub width: Option<f32>,
    pub height: Option<f32>,
    pub flex_grow: f32,
    pub padding: f32,
    pub gap: f32,
    pub background: Color,
}

impl Default for UiStyle {
    fn default() -> Self {
        Self {
            direction: FlexDirection::Column,
            width: None,
            height: None,
            flex_grow: 0.0,
            padding: 0.0,
            gap: 0.0,
            background: Color::rgba(30, 34, 42, 230),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct UiRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl UiRect {
    pub fn contains(&self, px: f32, py: f32) -> bool {
        px >= self.x && px <= self.x + self.w && py >= self.y && py <= self.y + self.h
    }
}

#[derive(Clone, Debug)]
pub struct UiNode {
    pub id: usize,
    pub role: UiRole,
    pub label: String,
    pub focusable: bool,
    pub style: UiStyle,
    pub children: Vec<usize>,
    pub rect: UiRect,
}

/// Snapshot da árvore de acessibilidade (estilo AccessKit) para leitores de tela / testes.
#[derive(Clone, Debug, PartialEq)]
pub struct A11yNode {
    pub id: usize,
    pub role: UiRole,
    pub label: String,
    pub bounds: UiRect,
    pub focused: bool,
}

#[derive(Default)]
pub struct UiTree {
    nodes: Vec<UiNode>,
    focused: Option<usize>,
}

impl UiTree {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn add_node(&mut self, role: UiRole, label: &str, style: UiStyle, focusable: bool) -> usize {
        let id = self.nodes.len();
        self.nodes.push(UiNode {
            id,
            role,
            label: label.to_string(),
            focusable,
            style,
            children: Vec::new(),
            rect: UiRect::default(),
        });
        id
    }
    pub fn add_child(&mut self, parent: usize, child: usize) {
        if parent < self.nodes.len() && child < self.nodes.len() && parent != child {
            self.nodes[parent].children.push(child);
        }
    }
    pub fn node(&self, id: usize) -> Option<&UiNode> {
        self.nodes.get(id)
    }
    pub fn focused(&self) -> Option<usize> {
        self.focused
    }
    pub fn focus_next(&mut self) -> Option<usize> {
        let focusables: Vec<usize> = self
            .nodes
            .iter()
            .filter(|n| n.focusable)
            .map(|n| n.id)
            .collect();
        if focusables.is_empty() {
            return None;
        }
        let next = match self.focused.and_then(|f| focusables.iter().position(|&x| x == f)) {
            Some(pos) => focusables[(pos + 1) % focusables.len()],
            None => focusables[0],
        };
        self.focused = Some(next);
        Some(next)
    }
    /// Calcula o layout Flexbox recursivamente a partir de `root` no retângulo `viewport`.
    pub fn compute_layout(&mut self, root: usize, viewport: UiRect) {
        if root >= self.nodes.len() {
            return;
        }
        self.layout_node(root, viewport);
    }
    fn layout_node(&mut self, id: usize, bounds: UiRect) {
        self.nodes[id].rect = bounds;
        let style = self.nodes[id].style;
        let children = self.nodes[id].children.clone();
        if children.is_empty() {
            return;
        }
        let inner_x = bounds.x + style.padding;
        let inner_y = bounds.y + style.padding;
        let inner_w = (bounds.w - style.padding * 2.0).max(0.0);
        let inner_h = (bounds.h - style.padding * 2.0).max(0.0);
        let total_gap = style.gap * (children.len().saturating_sub(1) as f32);

        let is_row = style.direction == FlexDirection::Row;
        let main_avail = (if is_row { inner_w } else { inner_h } - total_gap).max(0.0);

        let mut fixed_sum = 0.0f32;
        let mut grow_sum = 0.0f32;
        for &cid in &children {
            let cs = self.nodes[cid].style;
            let fixed = if is_row { cs.width } else { cs.height };
            if let Some(v) = fixed {
                fixed_sum += v;
            } else {
                grow_sum += cs.flex_grow.max(1.0);
            }
        }
        let rem = (main_avail - fixed_sum).max(0.0);
        let mut cursor = if is_row { inner_x } else { inner_y };

        for cid in children {
            let cs = self.nodes[cid].style;
            let main_sz = if let Some(v) = if is_row { cs.width } else { cs.height } {
                v
            } else if grow_sum > 0.0 {
                rem * (cs.flex_grow.max(1.0) / grow_sum)
            } else {
                0.0
            };
            let child_rect = if is_row {
                let ch = cs.height.unwrap_or(inner_h).min(inner_h);
                UiRect { x: cursor, y: inner_y, w: main_sz, h: ch }
            } else {
                let cw = cs.width.unwrap_or(inner_w).min(inner_w);
                UiRect { x: inner_x, y: cursor, w: cw, h: main_sz }
            };
            cursor += main_sz + style.gap;
            self.layout_node(cid, child_rect);
        }
    }
    /// Retorna o nó mais profundo contendo `(px, py)`.
    pub fn hit_test(&self, root: usize, px: f32, py: f32) -> Option<usize> {
        let n = self.nodes.get(root)?;
        if !n.rect.contains(px, py) {
            return None;
        }
        for &cid in n.children.iter().rev() {
            if let Some(hit) = self.hit_test(cid, px, py) {
                return Some(hit);
            }
        }
        Some(root)
    }
    pub fn accessibility_snapshot(&self) -> Vec<A11yNode> {
        self.nodes
            .iter()
            .map(|n| A11yNode {
                id: n.id,
                role: n.role,
                label: n.label.clone(),
                bounds: n.rect,
                focused: self.focused == Some(n.id),
            })
            .collect()
    }
    /// Renderiza todos os retângulos da árvore no `RhiDevice` (coordenadas de tela mapeadas para NDC).
    pub fn render<R: RhiDevice>(&self, rhi: &mut R, root: usize) {
        let (sw, sh) = (rhi.width().max(1) as f32, rhi.height().max(1) as f32);
        self.render_node(rhi, root, sw, sh);
    }
    fn render_node<R: RhiDevice>(&self, rhi: &mut R, id: usize, sw: f32, sh: f32) {
        let Some(n) = self.nodes.get(id) else { return };
        let cx = ((n.rect.x + n.rect.w * 0.5) / sw) * 2.0 - 1.0;
        let cy = 1.0 - ((n.rect.y + n.rect.h * 0.5) / sh) * 2.0;
        let hx = (n.rect.w / sw).max(0.0);
        let hy = (n.rect.h / sh).max(0.0);
        rhi.draw_sprite(&DrawSprite {
            center: Vec2::new(cx, cy),
            half_extents: Vec2::new(hx, hy),
            color: n.style.background,
            texture: None,
            rotation: 0.0,
        });
        for &cid in &n.children {
            self.render_node(rhi, cid, sw, sh);
        }
    }
}

/// Fonte bitmap 3x5 embutida (A–Z, 0–9, pontuação básica) para HUD/debug direto em `Framebuffer`.
fn glyph_3x5(ch: char) -> [u8; 5] {
    match ch.to_ascii_uppercase() {
        'A' => [0b010, 0b101, 0b111, 0b101, 0b101],
        'B' => [0b110, 0b101, 0b110, 0b101, 0b110],
        'C' => [0b011, 0b100, 0b100, 0b100, 0b011],
        'D' => [0b110, 0b101, 0b101, 0b101, 0b110],
        'E' => [0b111, 0b100, 0b110, 0b100, 0b111],
        'F' => [0b111, 0b100, 0b110, 0b100, 0b100],
        'G' => [0b011, 0b100, 0b101, 0b101, 0b011],
        'H' => [0b101, 0b101, 0b111, 0b101, 0b101],
        'I' => [0b111, 0b010, 0b010, 0b010, 0b111],
        'J' => [0b001, 0b001, 0b001, 0b101, 0b010],
        'K' => [0b101, 0b101, 0b110, 0b101, 0b101],
        'L' => [0b100, 0b100, 0b100, 0b100, 0b111],
        'M' => [0b101, 0b111, 0b111, 0b101, 0b101],
        'N' => [0b110, 0b101, 0b101, 0b101, 0b101],
        'O' | '0' => [0b111, 0b101, 0b101, 0b101, 0b111],
        'P' => [0b110, 0b101, 0b110, 0b100, 0b100],
        'Q' => [0b111, 0b101, 0b101, 0b111, 0b001],
        'R' => [0b110, 0b101, 0b110, 0b101, 0b101],
        'S' | '5' => [0b011, 0b100, 0b010, 0b001, 0b110],
        'T' => [0b111, 0b010, 0b010, 0b010, 0b010],
        'U' => [0b101, 0b101, 0b101, 0b101, 0b111],
        'V' => [0b101, 0b101, 0b101, 0b101, 0b010],
        'W' => [0b101, 0b101, 0b111, 0b111, 0b101],
        'X' => [0b101, 0b101, 0b010, 0b101, 0b101],
        'Y' => [0b101, 0b101, 0b010, 0b010, 0b010],
        'Z' | '2' => [0b111, 0b001, 0b010, 0b100, 0b111],
        '1' => [0b010, 0b110, 0b010, 0b010, 0b111],
        '3' => [0b110, 0b001, 0b010, 0b001, 0b110],
        '4' => [0b101, 0b101, 0b111, 0b001, 0b001],
        '6' => [0b011, 0b100, 0b111, 0b101, 0b111],
        '7' => [0b111, 0b001, 0b010, 0b010, 0b010],
        '8' => [0b111, 0b101, 0b111, 0b101, 0b111],
        '9' => [0b111, 0b101, 0b111, 0b001, 0b110],
        ':' => [0b000, 0b010, 0b000, 0b010, 0b000],
        '.' => [0b000, 0b000, 0b000, 0b000, 0b010],
        '-' => [0b000, 0b000, 0b111, 0b000, 0b000],
        _ => [0; 5],
    }
}

/// Desenha texto bitmap escalável direto no `Framebuffer` (retorna pixels desenhados).
pub fn draw_text_px(fb: &mut Framebuffer, x: i32, y: i32, text: &str, scale: i32, color: Color) -> usize {
    let scale = scale.max(1);
    let mut cx = x;
    let mut drawn = 0usize;
    for ch in text.chars() {
        let rows = glyph_3x5(ch);
        for (ry, bits) in rows.iter().enumerate() {
            for rx in 0..3 {
                if (bits >> (2 - rx)) & 1 != 0 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            fb.set_pixel_depth(cx + rx * scale + sx, y + ry as i32 * scale + sy, color, 0.0);
                            drawn += 1;
                        }
                    }
                }
            }
        }
        cx += 4 * scale;
    }
    drawn
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flexbox_layout_hit_test_and_focus() {
        let mut ui = UiTree::new();
        let root = ui.add_node(
            UiRole::Container,
            "root",
            UiStyle { direction: FlexDirection::Row, padding: 10.0, gap: 10.0, ..Default::default() },
            false,
        );
        let b1 = ui.add_node(UiRole::Button, "Play", UiStyle { width: Some(100.0), ..Default::default() }, true);
        let b2 = ui.add_node(UiRole::Button, "Quit", UiStyle { flex_grow: 1.0, ..Default::default() }, true);
        ui.add_child(root, b1);
        ui.add_child(root, b2);
        ui.compute_layout(root, UiRect { x: 0.0, y: 0.0, w: 320.0, h: 100.0 });
        assert_eq!(ui.node(b1).unwrap().rect, UiRect { x: 10.0, y: 10.0, w: 100.0, h: 80.0 });
        assert_eq!(ui.node(b2).unwrap().rect, UiRect { x: 120.0, y: 10.0, w: 190.0, h: 80.0 });
        assert_eq!(ui.hit_test(root, 150.0, 40.0), Some(b2));
        assert_eq!(ui.focus_next(), Some(b1));
        assert_eq!(ui.focus_next(), Some(b2));
        assert_eq!(ui.accessibility_snapshot().len(), 3);
    }
}

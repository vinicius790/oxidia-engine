//! Weighted four-neighbor A* navigation for tile-based games.
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// A grid with positive movement costs; zero marks a blocked tile.
#[derive(Clone, Debug)]
pub struct NavGrid {
    width: usize,
    height: usize,
    costs: Vec<u16>,
}
impl NavGrid {
    /// Create a walkable grid, rejecting dimensions that cannot be allocated safely.
    pub fn new(width: usize, height: usize) -> Result<Self, &'static str> {
        let size = width.checked_mul(height).ok_or("grid overflow")?;
        if size == 0 || size > 16_000_000 {
            return Err("grid must contain 1..16000000 tiles");
        }
        Ok(Self {
            width,
            height,
            costs: vec![1; size],
        })
    }
    fn index(&self, p: (usize, usize)) -> Option<usize> {
        (p.0 < self.width && p.1 < self.height).then(|| p.1 * self.width + p.0)
    }
    /// Set tile cost; zero makes the tile impassable.
    pub fn set_cost(&mut self, p: (usize, usize), cost: u16) -> Result<(), &'static str> {
        let i = self.index(p).ok_or("tile outside grid")?;
        self.costs[i] = cost;
        Ok(())
    }
    /// Find a minimum-cost path, including start and goal. Unreachable returns None.
    pub fn path(&self, start: (usize, usize), goal: (usize, usize)) -> Option<Vec<(usize, usize)>> {
        let s = self.index(start)?;
        let g = self.index(goal)?;
        if self.costs[s] == 0 || self.costs[g] == 0 {
            return None;
        }
        let h = |i: usize| -> u64 {
            (i % self.width).abs_diff(goal.0) as u64 + (i / self.width).abs_diff(goal.1) as u64
        };
        let mut distance = vec![u64::MAX; self.costs.len()];
        let mut parent = vec![usize::MAX; self.costs.len()];
        let mut open = BinaryHeap::new();
        distance[s] = 0;
        open.push(Reverse((h(s), 0, s)));
        while let Some(Reverse((_, cost, i))) = open.pop() {
            if cost != distance[i] {
                continue;
            }
            if i == g {
                let mut path = vec![];
                let mut p = g;
                loop {
                    path.push((p % self.width, p / self.width));
                    if p == s {
                        break;
                    }
                    p = parent[p];
                }
                path.reverse();
                return Some(path);
            }
            let x = i % self.width;
            let y = i / self.width;
            for next in [
                x.checked_sub(1).map(|nx| y * self.width + nx),
                (x + 1 < self.width).then_some(i + 1),
                y.checked_sub(1).map(|ny| ny * self.width + x),
                (y + 1 < self.height).then_some(i + self.width),
            ]
            .into_iter()
            .flatten()
            {
                if self.costs[next] == 0 {
                    continue;
                }
                let candidate = cost + u64::from(self.costs[next]);
                if candidate < distance[next] {
                    distance[next] = candidate;
                    parent[next] = i;
                    open.push(Reverse((candidate + h(next), candidate, next)));
                }
            }
        }
        None
    }
}
impl NavGrid {
    /// A* 8-direções (diagonais com custo 14 vs ortogonal 10, sem cortar quinas bloqueadas).
    pub fn path_8dir(
        &self,
        start: (usize, usize),
        goal: (usize, usize),
    ) -> Option<Vec<(usize, usize)>> {
        let s = self.index(start)?;
        let g = self.index(goal)?;
        if self.costs[s] == 0 || self.costs[g] == 0 {
            return None;
        }
        let h = |i: usize| -> u64 {
            let dx = (i % self.width).abs_diff(goal.0) as u64;
            let dy = (i / self.width).abs_diff(goal.1) as u64;
            10 * (dx + dy) - 6 * dx.min(dy)
        };
        let mut dist = vec![u64::MAX; self.costs.len()];
        let mut parent = vec![usize::MAX; self.costs.len()];
        let mut open = BinaryHeap::new();
        dist[s] = 0;
        open.push(Reverse((h(s), 0u64, s)));
        const DIRS: [(isize, isize, u64); 8] = [
            (-1, 0, 10), (1, 0, 10), (0, -1, 10), (0, 1, 10),
            (-1, -1, 14), (1, -1, 14), (-1, 1, 14), (1, 1, 14),
        ];
        while let Some(Reverse((_, cost, i))) = open.pop() {
            if cost != dist[i] {
                continue;
            }
            if i == g {
                let mut path = Vec::new();
                let mut p = g;
                loop {
                    path.push((p % self.width, p / self.width));
                    if p == s {
                        break;
                    }
                    p = parent[p];
                }
                path.reverse();
                return Some(path);
            }
            let (x, y) = ((i % self.width) as isize, (i / self.width) as isize);
            for (dx, dy, mult) in DIRS {
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || ny < 0 || nx >= self.width as isize || ny >= self.height as isize {
                    continue;
                }
                let next = (ny as usize) * self.width + (nx as usize);
                if self.costs[next] == 0 {
                    continue;
                }
                if dx != 0 && dy != 0 {
                    // Evita cortar quinas entre dois obstáculos ortogonais.
                    let c1 = (y as usize) * self.width + (nx as usize);
                    let c2 = (ny as usize) * self.width + (x as usize);
                    if self.costs[c1] == 0 || self.costs[c2] == 0 {
                        continue;
                    }
                }
                let cand = cost + u64::from(self.costs[next]) * mult;
                if cand < dist[next] {
                    dist[next] = cand;
                    parent[next] = i;
                    open.push(Reverse((cand + h(next), cand, next)));
                }
            }
        }
        None
    }
    /// Campo de custos a partir de `goal` (Dijkstra reverso). `u64::MAX` = inalcançável.
    pub fn flow_field(&self, goal: (usize, usize)) -> Option<Vec<u64>> {
        let g = self.index(goal)?;
        if self.costs[g] == 0 {
            return None;
        }
        let mut dist = vec![u64::MAX; self.costs.len()];
        let mut open = BinaryHeap::new();
        dist[g] = 0;
        open.push(Reverse((0u64, g)));
        while let Some(Reverse((d, i))) = open.pop() {
            if d != dist[i] {
                continue;
            }
            let (x, y) = (i % self.width, i / self.width);
            for n in [
                x.checked_sub(1).map(|nx| y * self.width + nx),
                (x + 1 < self.width).then_some(i + 1),
                y.checked_sub(1).map(|ny| ny * self.width + x),
                (y + 1 < self.height).then_some(i + self.width),
            ]
            .into_iter()
            .flatten()
            {
                if self.costs[n] == 0 {
                    continue;
                }
                // custo de entrar em `i` a partir de `n` (caminho n -> i -> ... -> goal)
                let nd = d + u64::from(self.costs[i]);
                if nd < dist[n] {
                    dist[n] = nd;
                    open.push(Reverse((nd, n)));
                }
            }
        }
        Some(dist)
    }
    /// Próximo tile rumo ao objetivo segundo o campo de custos.
    pub fn flow_step(&self, field: &[u64], from: (usize, usize)) -> Option<(usize, usize)> {
        let i = self.index(from)?;
        let (x, y) = (i % self.width, i / self.width);
        [
            x.checked_sub(1).map(|nx| y * self.width + nx),
            (x + 1 < self.width).then_some(i + 1),
            y.checked_sub(1).map(|ny| ny * self.width + x),
            (y + 1 < self.height).then_some(i + self.width),
        ]
        .into_iter()
        .flatten()
        .filter(|&n| field[n] < field[i])
        .min_by_key(|&n| field[n])
        .map(|n| (n % self.width, n / self.width))
    }
}
#[cfg(test)]
mod flow_tests {
    use super::*;
    #[test]
    fn flow_field_leads_to_goal() {
        let mut g = NavGrid::new(5, 5).unwrap();
        g.set_cost((2, 2), 0).unwrap();
        let f = g.flow_field((4, 4)).unwrap();
        let mut p = (0, 0);
        for _ in 0..20 {
            if p == (4, 4) {
                break;
            }
            p = g.flow_step(&f, p).unwrap();
        }
        assert_eq!(p, (4, 4));
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn routes_around_walls_and_expensive_tiles() {
        let mut g = NavGrid::new(5, 3).unwrap();
        g.set_cost((2, 1), 0).unwrap();
        let p = g.path((0, 1), (4, 1)).unwrap();
        assert_eq!(p.len(), 7);
        assert!(!p.contains(&(2, 1)));
        g.set_cost((1, 1), 100).unwrap();
        assert!(!g.path((0, 1), (4, 1)).unwrap().contains(&(1, 1)));
    }
    #[test]
    fn unreachable_and_invalid() {
        let mut g = NavGrid::new(3, 1).unwrap();
        g.set_cost((1, 0), 0).unwrap();
        assert!(g.path((0, 0), (2, 0)).is_none());
        assert!(g.path((3, 0), (2, 0)).is_none());
        assert!(NavGrid::new(usize::MAX, 2).is_err());
    }
}

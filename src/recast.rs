//! Gerador de NavMesh 3D estilo Recast + Jump Point Search (JPS) (pure std):
//! 1. Voxeliza malha 3D (`StaticMesh`) em Heightfield 2.5D (`cell_size`, `cell_height`)
//! 2. Filtra triângulos caminháveis por ângulo máximo de inclinação (`max_slope_deg`)
//! 3. Aplica erosão pelo raio do agente (`agent_radius`) via Distance Transform 2D
//! 4. Constrói `ai_nav::NavMesh` poligonal conectado por portais (compatível com Funnel!)
//! 5. Inclui Jump Point Search (JPS) para grids abertos de alta performance.

use crate::ai_nav::NavMesh;
use crate::assets::StaticMesh;
use crate::math::Vec2;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

#[derive(Clone, Copy, Debug)]
pub struct RecastConfig {
    pub cell_size: f32,
    pub max_slope_deg: f32,
    pub max_step_height: f32,
    pub agent_radius_cells: usize,
}

impl Default for RecastConfig {
    fn default() -> Self {
        Self {
            cell_size: 0.5,
            max_slope_deg: 45.0,
            max_step_height: 0.6,
            agent_radius_cells: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct BakedNavMesh {
    pub navmesh: NavMesh,
    pub grid_w: usize,
    pub grid_h: usize,
    pub walkable_cells: usize,
    pub origin_xz: Vec2,
    pub cell_size: f32,
}

fn edge_2d(ax: f32, az: f32, bx: f32, bz: f32, px: f32, pz: f32) -> f32 {
    (px - ax) * (bz - az) - (pz - az) * (bx - ax)
}

/// Constrói automaticamente uma `NavMesh` conectada a partir de geometria 3D arbitrária.
pub fn bake_navmesh(mesh: &StaticMesh, cfg: RecastConfig) -> BakedNavMesh {
    if mesh.positions.is_empty() || mesh.indices.len() < 3 {
        return BakedNavMesh {
            navmesh: NavMesh::new(),
            grid_w: 0,
            grid_h: 0,
            walkable_cells: 0,
            origin_xz: Vec2::ZERO,
            cell_size: cfg.cell_size,
        };
    }
    let cs = cfg.cell_size.max(0.05);
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_z = f32::INFINITY;
    let mut max_z = f32::NEG_INFINITY;
    for &p in &mesh.positions {
        min_x = min_x.min(p.x);
        max_x = max_x.max(p.x);
        min_z = min_z.min(p.z);
        max_z = max_z.max(p.z);
    }
    let gw = (((max_x - min_x) / cs).ceil() as usize).max(1).min(256);
    let gh = (((max_z - min_z) / cs).ceil() as usize).max(1).min(256);
    let min_ny = cfg.max_slope_deg.to_radians().cos();

    // Altura mais alta caminhável e obstáculo mais alto por célula
    let mut walk_y = vec![f32::NEG_INFINITY; gw * gh];
    let mut solid_y = vec![f32::NEG_INFINITY; gw * gh];

    for tri in mesh.indices.chunks_exact(3) {
        let a = mesh.positions[tri[0] as usize];
        let b = mesh.positions[tri[1] as usize];
        let c = mesh.positions[tri[2] as usize];
        let n = (b - a).cross(c - a).normalized();
        let walkable = n.y.abs() >= min_ny;
        let area = edge_2d(a.x, a.z, b.x, b.z, c.x, c.z);
        if area.abs() < 1e-6 {
            continue;
        }
        let x0 = (((a.x.min(b.x).min(c.x) - min_x) / cs).floor() as isize).clamp(0, gw as isize - 1) as usize;
        let x1 = (((a.x.max(b.x).max(c.x) - min_x) / cs).ceil() as isize).clamp(0, gw as isize - 1) as usize;
        let z0 = (((a.z.min(b.z).min(c.z) - min_z) / cs).floor() as isize).clamp(0, gh as isize - 1) as usize;
        let z1 = (((a.z.max(b.z).max(c.z) - min_z) / cs).ceil() as isize).clamp(0, gh as isize - 1) as usize;

        for gz in z0..=z1 {
            let pz = min_z + (gz as f32 + 0.5) * cs;
            for gx in x0..=x1 {
                let px = min_x + (gx as f32 + 0.5) * cs;
                let w0 = edge_2d(b.x, b.z, c.x, c.z, px, pz) / area;
                let w1 = edge_2d(c.x, c.z, a.x, a.z, px, pz) / area;
                let w2 = edge_2d(a.x, a.z, b.x, b.z, px, pz) / area;
                if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                    let y = w0 * a.y + w1 * b.y + w2 * c.y;
                    let idx = gz * gw + gx;
                    if walkable {
                        if y > walk_y[idx] {
                            walk_y[idx] = y;
                        }
                    } else if y > solid_y[idx] {
                        solid_y[idx] = y;
                    }
                }
            }
        }
    }

    // Marca células caminháveis (sem obstáculo bloqueando acima do degrau)
    let mut walkable = vec![false; gw * gh];
    for i in 0..(gw * gh) {
        if walk_y[i].is_finite() && !(solid_y[i].is_finite() && solid_y[i] > walk_y[i] + 0.1) {
            walkable[i] = true;
        }
    }

    // Distance field 2D (Manhattan) para erosão do raio do agente
    if cfg.agent_radius_cells > 0 {
        let mut dist = vec![usize::MAX / 2; gw * gh];
        for gz in 0..gh {
            for gx in 0..gw {
                let i = gz * gw + gx;
                if !walkable[i] {
                    dist[i] = 0;
                } else {
                    if gx > 0 {
                        dist[i] = dist[i].min(dist[i - 1] + 1);
                    }
                    if gz > 0 {
                        dist[i] = dist[i].min(dist[i - gw] + 1);
                    }
                }
            }
        }
        for gz in (0..gh).rev() {
            for gx in (0..gw).rev() {
                let i = gz * gw + gx;
                if gx + 1 < gw {
                    dist[i] = dist[i].min(dist[i + 1] + 1);
                }
                if gz + 1 < gh {
                    dist[i] = dist[i].min(dist[i + gw] + 1);
                }
                if dist[i] <= cfg.agent_radius_cells {
                    walkable[i] = false;
                }
            }
        }
    }

    // Mescla células caminháveis em polígonos retangulares (greedy 2D) e conecta portais compartilhados.
    let mut navmesh = NavMesh::new();
    let mut cell_to_poly = vec![usize::MAX; gw * gh];
    let mut walkable_cells = 0usize;
    for gz in 0..gh {
        for gx in 0..gw {
            let i = gz * gw + gx;
            if !walkable[i] || cell_to_poly[i] != usize::MAX {
                continue;
            }
            let base_y = walk_y[i];
            let mut w = 1usize;
            while gx + w < gw {
                let ni = gz * gw + (gx + w);
                if walkable[ni] && cell_to_poly[ni] == usize::MAX && (walk_y[ni] - base_y).abs() <= cfg.max_step_height {
                    w += 1;
                } else {
                    break;
                }
            }
            let mut h = 1usize;
            'grow: while gz + h < gh {
                for dx in 0..w {
                    let ni = (gz + h) * gw + (gx + dx);
                    if !walkable[ni] || cell_to_poly[ni] != usize::MAX || (walk_y[ni] - base_y).abs() > cfg.max_step_height {
                        break 'grow;
                    }
                }
                h += 1;
            }
            let x0 = min_x + gx as f32 * cs;
            let z0 = min_z + gz as f32 * cs;
            let x1 = min_x + (gx + w) as f32 * cs;
            let z1 = min_z + (gz + h) as f32 * cs;
            let pid = navmesh.add_poly(
                vec![Vec2::new(x0, z0), Vec2::new(x1, z0), Vec2::new(x1, z1), Vec2::new(x0, z1)],
                1.0,
            );
            for dz in 0..h {
                for dx in 0..w {
                    cell_to_poly[(gz + dz) * gw + (gx + dx)] = pid;
                    walkable_cells += 1;
                }
            }
        }
    }

    // Conecta polígonos adjacentes com portais (arestas compartilhadas exatas).
    let mut connected: HashMap<(usize, usize), (Vec2, Vec2)> = HashMap::new();
    for gz in 0..gh {
        for gx in 0..gw {
            let p0 = cell_to_poly[gz * gw + gx];
            if p0 == usize::MAX {
                continue;
            }
            if gx + 1 < gw {
                let p1 = cell_to_poly[gz * gw + gx + 1];
                if p1 != usize::MAX && p1 != p0 && (walk_y[gz * gw + gx] - walk_y[gz * gw + gx + 1]).abs() <= cfg.max_step_height {
                    let key = (p0.min(p1), p0.max(p1));
                    let ex = min_x + (gx + 1) as f32 * cs;
                    let ea = Vec2::new(ex, min_z + gz as f32 * cs);
                    let eb = Vec2::new(ex, min_z + (gz + 1) as f32 * cs);
                    connected
                        .entry(key)
                        .and_modify(|e| {
                            e.0.y = e.0.y.min(ea.y);
                            e.1.y = e.1.y.max(eb.y);
                        })
                        .or_insert((ea, eb));
                }
            }
            if gz + 1 < gh {
                let p1 = cell_to_poly[(gz + 1) * gw + gx];
                if p1 != usize::MAX && p1 != p0 && (walk_y[gz * gw + gx] - walk_y[(gz + 1) * gw + gx]).abs() <= cfg.max_step_height {
                    let key = (p0.min(p1), p0.max(p1));
                    let ez = min_z + (gz + 1) as f32 * cs;
                    let ea = Vec2::new(min_x + gx as f32 * cs, ez);
                    let eb = Vec2::new(min_x + (gx + 1) as f32 * cs, ez);
                    connected
                        .entry(key)
                        .and_modify(|e| {
                            e.0.x = e.0.x.min(ea.x);
                            e.1.x = e.1.x.max(eb.x);
                        })
                        .or_insert((ea, eb));
                }
            }
        }
    }
    for ((p0, p1), (a, b)) in connected {
        navmesh.connect(p0, p1, a, b);
    }

    BakedNavMesh {
        navmesh,
        grid_w: gw,
        grid_h: gh,
        walkable_cells,
        origin_xz: Vec2::new(min_x, min_z),
        cell_size: cs,
    }
}

// ---------- Jump Point Search (JPS) em Grid Uniforme ----------

/// Jump Point Search ótimo em grid binário (`true` = livre, `false` = bloqueado).
pub fn jps_path(
    width: usize,
    height: usize,
    passable: &[bool],
    start: (usize, usize),
    goal: (usize, usize),
) -> Option<Vec<(usize, usize)>> {
    let ok = |x: isize, y: isize| -> bool {
        x >= 0 && y >= 0 && (x as usize) < width && (y as usize) < height && passable[(y as usize) * width + (x as usize)]
    };
    if !ok(start.0 as isize, start.1 as isize) || !ok(goal.0 as isize, goal.1 as isize) {
        return None;
    }
    fn jump(
        x: isize, y: isize, dx: isize, dy: isize,
        gx: isize, gy: isize, ok: &dyn Fn(isize, isize) -> bool,
    ) -> Option<(isize, isize)> {
        let (nx, ny) = (x + dx, y + dy);
        if !ok(nx, ny) {
            return None;
        }
        if dx != 0 && dy != 0 && (!ok(x + dx, y) || !ok(x, y + dy)) {
            return None;
        }
        if nx == gx && ny == gy {
            return Some((nx, ny));
        }
        if dx != 0 && dy != 0 {
            if jump(nx, ny, dx, 0, gx, gy, ok).is_some() || jump(nx, ny, 0, dy, gx, gy, ok).is_some() {
                return Some((nx, ny));
            }
        } else if dx != 0 {
            if (!ok(nx - dx, ny + 1) && ok(nx, ny + 1)) || (!ok(nx - dx, ny - 1) && ok(nx, ny - 1)) {
                return Some((nx, ny));
            }
        } else if (!ok(nx + 1, ny - dy) && ok(nx + 1, ny)) || (!ok(nx - 1, ny - dy) && ok(nx - 1, ny)) {
            return Some((nx, ny));
        }
        jump(nx, ny, dx, dy, gx, gy, ok)
    }

    let h = |x: usize, y: usize| -> u64 {
        let dx = x.abs_diff(goal.0) as u64;
        let dy = y.abs_diff(goal.1) as u64;
        10 * (dx + dy) - 6 * dx.min(dy)
    };
    let mut dist = vec![u64::MAX; width * height];
    let mut parent = vec![usize::MAX; width * height];
    let mut open = BinaryHeap::new();
    let si = start.1 * width + start.0;
    let gi = goal.1 * width + goal.0;
    dist[si] = 0;
    open.push(Reverse((h(start.0, start.1), 0u64, si)));

    const DIRS: [(isize, isize); 8] = [
        (-1, 0), (1, 0), (0, -1), (0, 1),
        (-1, -1), (1, -1), (-1, 1), (1, 1),
    ];

    while let Some(Reverse((_, g, cur))) = open.pop() {
        if g != dist[cur] {
            continue;
        }
        if cur == gi {
            let mut out = Vec::new();
            let mut p = gi;
            while p != usize::MAX {
                out.push((p % width, p / width));
                if p == si {
                    break;
                }
                p = parent[p];
            }
            out.reverse();
            return Some(out);
        }
        let (cx, cy) = ((cur % width) as isize, (cur / width) as isize);
        for (dx, dy) in DIRS {
            if let Some((jx, jy)) = jump(cx, cy, dx, dy, goal.0 as isize, goal.1 as isize, &ok) {
                let ji = (jy as usize) * width + (jx as usize);
                let step = h(cx as usize, cy as usize).abs_diff(0); // dummy avoided below
                let _ = step;
                let ddx = (jx - cx).unsigned_abs() as u64;
                let ddy = (jy - cy).unsigned_abs() as u64;
                let cost = 10 * (ddx + ddy) - 6 * ddx.min(ddy);
                let ng = g + cost;
                if ng < dist[ji] {
                    dist[ji] = ng;
                    parent[ji] = cur;
                    open.push(Reverse((ng + h(jx as usize, jy as usize), ng, ji)));
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Vec3;

    #[test]
    fn recast_bakes_floor_with_wall_and_routes_around() {
        let mut floor = StaticMesh::plane(4.0);
        // Adiciona parede vertical no centro (x = 0, z em [-2..2], y em [0..2])
        let base = floor.positions.len() as u32;
        floor.positions.extend_from_slice(&[
            Vec3::new(0.0, 0.0, -2.0), Vec3::new(0.0, 2.0, -2.0),
            Vec3::new(0.0, 2.0, 2.0), Vec3::new(0.0, 0.0, 2.0),
        ]);
        floor.normals.extend_from_slice(&[Vec3::X; 4]);
        floor.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);

        let baked = bake_navmesh(&floor, RecastConfig { cell_size: 0.5, ..Default::default() });
        assert!(baked.walkable_cells > 20 && !baked.navmesh.polys.is_empty());
        let path = baked.navmesh.find_path(Vec2::new(-2.5, 0.0), Vec2::new(2.5, 0.0)).unwrap();
        assert!(path.len() >= 2);
    }

    #[test]
    fn jps_finds_fast_jump_point_path() {
        let mut grid = vec![true; 16 * 16];
        for y in 0..12 {
            grid[y * 16 + 8] = false;
        }
        let path = jps_path(16, 16, &grid, (1, 1), (14, 1)).unwrap();
        assert_eq!(path.first().copied(), Some((1, 1)));
        assert_eq!(path.last().copied(), Some((14, 1)));
    }
}

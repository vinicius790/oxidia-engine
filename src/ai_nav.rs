//! IA & Navegação Avançada (v7, pure std):
//! - NavMesh poligonal 2D com portais + A* em polígonos + Funnel string-pulling (any-angle)
//! - Crowd Avoidance / Steering local (separação + evasão de velocidade estilo RVO)
//! - Utility AI & GOAP (Goal-Oriented Action Planning via A*).

use crate::math::Vec2;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};

// ---------- NavMesh Poligonal + Funnel String Pulling ----------

#[derive(Clone, Debug)]
pub struct NavPortal {
    pub neighbor: usize,
    pub left: Vec2,
    pub right: Vec2,
}

#[derive(Clone, Debug)]
pub struct NavPoly {
    pub vertices: Vec<Vec2>,
    pub center: Vec2,
    pub portals: Vec<NavPortal>,
    pub cost_multiplier: f32,
}

#[derive(Default, Clone, Debug)]
pub struct NavMesh {
    pub polys: Vec<NavPoly>,
}

fn cross2(a: Vec2, b: Vec2, c: Vec2) -> f32 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

fn point_in_convex_poly(p: Vec2, verts: &[Vec2]) -> bool {
    if verts.len() < 3 {
        return false;
    }
    let mut sign = 0.0f32;
    for i in 0..verts.len() {
        let c = cross2(verts[i], verts[(i + 1) % verts.len()], p);
        if c.abs() > 1e-6 {
            if sign == 0.0 {
                sign = c.signum();
            } else if c.signum() != sign {
                return false;
            }
        }
    }
    true
}

impl NavMesh {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn add_poly(&mut self, vertices: Vec<Vec2>, cost_multiplier: f32) -> usize {
        let mut c = Vec2::ZERO;
        for &v in &vertices {
            c += v;
        }
        if !vertices.is_empty() {
            c = c * (1.0 / vertices.len() as f32);
        }
        let id = self.polys.len();
        self.polys.push(NavPoly {
            vertices,
            center: c,
            portals: Vec::new(),
            cost_multiplier: cost_multiplier.max(0.01),
        });
        id
    }
    /// Conecta dois polígonos bidirecionalmente através da aresta compartilhada `(a, b)`.
    pub fn connect(&mut self, p0: usize, p1: usize, edge_a: Vec2, edge_b: Vec2) {
        let c0 = self.polys[p0].center;
        let (l0, r0) = if cross2(c0, edge_a, edge_b) >= 0.0 {
            (edge_b, edge_a)
        } else {
            (edge_a, edge_b)
        };
        self.polys[p0].portals.push(NavPortal { neighbor: p1, left: l0, right: r0 });
        self.polys[p1].portals.push(NavPortal { neighbor: p0, left: r0, right: l0 });
    }
    pub fn find_poly(&self, p: Vec2) -> Option<usize> {
        self.polys.iter().position(|poly| point_in_convex_poly(p, &poly.vertices))
    }
    /// Calcula caminho suave (any-angle) entre `start` e `goal` via A* de polígonos + Funnel.
    pub fn find_path(&self, start: Vec2, goal: Vec2) -> Option<Vec<Vec2>> {
        let s_poly = self.find_poly(start)?;
        let g_poly = self.find_poly(goal)?;
        if s_poly == g_poly {
            return Some(vec![start, goal]);
        }
        let n = self.polys.len();
        let mut g_score = vec![f32::INFINITY; n];
        let mut parent = vec![usize::MAX; n];
        let mut open = BinaryHeap::new();
        g_score[s_poly] = 0.0;
        let h = |id: usize| ((self.polys[id].center - goal).length() * 1000.0) as u64;
        open.push(Reverse((h(s_poly), 0u64, s_poly)));

        let mut found = false;
        while let Some(Reverse((_, _, cur))) = open.pop() {
            if cur == g_poly {
                found = true;
                break;
            }
            for portal in &self.polys[cur].portals {
                let nxt = portal.neighbor;
                let step = (self.polys[nxt].center - self.polys[cur].center).length()
                    * self.polys[nxt].cost_multiplier;
                let cand = g_score[cur] + step;
                if cand < g_score[nxt] {
                    g_score[nxt] = cand;
                    parent[nxt] = cur;
                    let f = ((cand * 1000.0) as u64) + h(nxt);
                    open.push(Reverse((f, (cand * 1000.0) as u64, nxt)));
                }
            }
        }
        if !found {
            return None;
        }
        let mut corridor = Vec::new();
        let mut cur = g_poly;
        while cur != usize::MAX {
            corridor.push(cur);
            if cur == s_poly {
                break;
            }
            cur = parent[cur];
        }
        corridor.reverse();

        // Monta lista de portais para o Simple Stupid Funnel Algorithm.
        let mut portals: Vec<(Vec2, Vec2)> = Vec::with_capacity(corridor.len() + 1);
        portals.push((start, start));
        for w in corridor.windows(2) {
            let p = self.polys[w[0]]
                .portals
                .iter()
                .find(|pt| pt.neighbor == w[1])?;
            portals.push((p.left, p.right));
        }
        portals.push((goal, goal));
        Some(funnel_string_pull(&portals))
    }
}

fn funnel_string_pull(portals: &[(Vec2, Vec2)]) -> Vec<Vec2> {
    let mut path = Vec::new();
    let mut apex = portals[0].0;
    let mut left = portals[0].0;
    let mut right = portals[0].1;
    let (mut left_i, mut right_i) = (0usize, 0usize);
    path.push(apex);

    let mut i = 1usize;
    while i < portals.len() {
        let (p_left, p_right) = portals[i];
        // Atualiza borda direita
        if cross2(apex, right, p_right) <= 0.0 {
            if apex == right || cross2(apex, left, p_right) > 0.0 {
                right = p_right;
                right_i = i;
            } else {
                path.push(left);
                apex = left;
                let apex_i = left_i;
                left = apex;
                right = apex;
                left_i = apex_i;
                right_i = apex_i;
                i = apex_i + 1;
                continue;
            }
        }
        // Atualiza borda esquerda
        if cross2(apex, left, p_left) >= 0.0 {
            if apex == left || cross2(apex, right, p_left) < 0.0 {
                left = p_left;
                left_i = i;
            } else {
                path.push(right);
                apex = right;
                let apex_i = right_i;
                left = apex;
                right = apex;
                left_i = apex_i;
                right_i = apex_i;
                i = apex_i + 1;
                continue;
            }
        }
        i += 1;
    }
    let goal = portals.last().unwrap().0;
    if *path.last().unwrap() != goal {
        path.push(goal);
    }
    path
}

// ---------- Crowd Steering / Local Avoidance (RVO-inspired) ----------

#[derive(Clone, Copy, Debug)]
pub struct CrowdAgent {
    pub pos: Vec2,
    pub vel: Vec2,
    pub preferred_vel: Vec2,
    pub radius: f32,
    pub max_speed: f32,
}

/// Calcula velocidades ajustadas para evitar colisões entre agentes da multidão.
pub fn step_crowd_avoidance(agents: &mut [CrowdAgent], dt: f32) {
    let snapshot: Vec<CrowdAgent> = agents.to_vec();
    for (i, a) in agents.iter_mut().enumerate() {
        let mut steer = a.preferred_vel;
        for (j, b) in snapshot.iter().enumerate() {
            if i == j {
                continue;
            }
            let delta = a.pos - b.pos;
            let dist = delta.length();
            let min_sep = a.radius + b.radius + 0.25;
            if dist < min_sep && dist > 1e-5 {
                let push = (min_sep - dist) / min_sep;
                steer += delta * (push * a.max_speed * 2.0 / dist);
            }
        }
        let spd = steer.length();
        if spd > a.max_speed {
            steer = steer * (a.max_speed / spd);
        }
        a.vel = steer;
        a.pos += a.vel * dt;
    }
}

// ---------- Utility AI ----------

pub struct UtilityOption<C> {
    pub name: &'static str,
    pub score: fn(&C) -> f32,
}

pub fn select_best_utility<'a, C>(ctx: &C, options: &'a [UtilityOption<C>]) -> Option<&'static str> {
    options
        .iter()
        .max_by(|a, b| (a.score)(ctx).total_cmp(&(b.score)(ctx)))
        .map(|o| o.name)
}

// ---------- GOAP (Goal-Oriented Action Planning) ----------

pub type WorldFacts = BTreeMap<String, bool>;

#[derive(Clone, Debug)]
pub struct GoapAction {
    pub name: String,
    pub cost: u32,
    pub preconditions: WorldFacts,
    pub effects: WorldFacts,
}

fn satisfies(state: &WorldFacts, req: &WorldFacts) -> bool {
    req.iter().all(|(k, &v)| state.get(k).copied().unwrap_or(false) == v)
}

/// Planejador GOAP por A* que encontra sequência de ações de menor custo para atingir `goal`.
pub fn plan_goap(
    start: &WorldFacts,
    goal: &WorldFacts,
    actions: &[GoapAction],
    max_expansions: usize,
) -> Option<Vec<String>> {
    let h = |s: &WorldFacts| -> u32 {
        goal.iter()
            .filter(|(k, &v)| s.get(*k).copied().unwrap_or(false) != v)
            .count() as u32
    };
    let mut open: BinaryHeap<Reverse<(u32, u32, usize)>> = BinaryHeap::new();
    let mut states: Vec<(WorldFacts, Vec<String>)> = vec![(start.clone(), Vec::new())];
    let mut best_cost: BTreeMap<WorldFacts, u32> = BTreeMap::new();
    best_cost.insert(start.clone(), 0);
    open.push(Reverse((h(start), 0, 0)));

    let mut expansions = 0;
    while let Some(Reverse((_, g, idx))) = open.pop() {
        let (state, plan) = states[idx].clone();
        if satisfies(&state, goal) {
            return Some(plan);
        }
        expansions += 1;
        if expansions > max_expansions {
            break;
        }
        for act in actions {
            if !satisfies(&state, &act.preconditions) {
                continue;
            }
            let mut next = state.clone();
            for (k, &v) in &act.effects {
                next.insert(k.clone(), v);
            }
            let ng = g + act.cost;
            if ng < *best_cost.get(&next).unwrap_or(&u32::MAX) {
                best_cost.insert(next.clone(), ng);
                let mut nplan = plan.clone();
                nplan.push(act.name.clone());
                let nid = states.len();
                states.push((next.clone(), nplan));
                open.push(Reverse((ng + h(&next), ng, nid)));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn navmesh_funnel_finds_path_across_corridor() {
        let mut nm = NavMesh::new();
        let p0 = nm.add_poly(vec![Vec2::new(0.0, 0.0), Vec2::new(2.0, 0.0), Vec2::new(2.0, 2.0), Vec2::new(0.0, 2.0)], 1.0);
        let p1 = nm.add_poly(vec![Vec2::new(2.0, 0.0), Vec2::new(4.0, 0.0), Vec2::new(4.0, 2.0), Vec2::new(2.0, 2.0)], 1.0);
        nm.connect(p0, p1, Vec2::new(2.0, 0.0), Vec2::new(2.0, 2.0));
        let path = nm.find_path(Vec2::new(0.5, 0.5), Vec2::new(3.5, 1.5)).unwrap();
        assert_eq!(path.first().copied(), Some(Vec2::new(0.5, 0.5)));
        assert_eq!(path.last().copied(), Some(Vec2::new(3.5, 1.5)));
    }

    #[test]
    fn goap_plans_multi_step_sequence() {
        let mut start = WorldFacts::new();
        start.insert("has_wood".into(), false);
        start.insert("has_fire".into(), false);
        let mut goal = WorldFacts::new();
        goal.insert("has_fire".into(), true);
        let actions = vec![
            GoapAction {
                name: "chop".into(),
                cost: 2,
                preconditions: WorldFacts::new(),
                effects: BTreeMap::from([("has_wood".into(), true)]),
            },
            GoapAction {
                name: "ignite".into(),
                cost: 1,
                preconditions: BTreeMap::from([("has_wood".into(), true)]),
                effects: BTreeMap::from([("has_fire".into(), true)]),
            },
        ];
        assert_eq!(
            plan_goap(&start, &goal, &actions, 64),
            Some(vec!["chop".to_string(), "ignite".to_string()])
        );
    }
}

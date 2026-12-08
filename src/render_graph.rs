//! Render Graph (v3, sem GPU): ordem de passes, culling de passes mortos,
//! tempo de vida de recursos e aliasing de memória transiente.
use std::collections::{BTreeMap, BTreeSet};

pub type ResourceId = usize;

#[derive(Clone, Debug)]
pub struct Pass {
    pub name: String,
    pub reads: Vec<ResourceId>,
    pub writes: Vec<ResourceId>,
    /// Passes com efeito externo (ex.: apresentar na tela) nunca são removidos.
    pub side_effect: bool,
}

#[derive(Clone, Debug)]
pub struct AliasSlot {
    pub size: u64,
    pub resources: Vec<ResourceId>,
    pub last_use: usize,
}

#[derive(Clone, Debug)]
pub struct CompiledGraph {
    /// Índices de passes vivos, em ordem de execução válida.
    pub order: Vec<usize>,
    /// Passes removidos por não contribuírem para nenhum efeito externo.
    pub culled: Vec<usize>,
    /// Recurso -> (primeiro, último) uso, em posições dentro de `order`.
    pub lifetimes: BTreeMap<ResourceId, (usize, usize)>,
    pub slots: Vec<AliasSlot>,
    pub slot_of: BTreeMap<ResourceId, usize>,
    pub unaliased_bytes: u64,
    pub aliased_bytes: u64,
}

#[derive(Default)]
pub struct RenderGraph {
    passes: Vec<Pass>,
    resources: Vec<(String, u64)>,
}

impl RenderGraph {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn add_resource(&mut self, name: &str, size_bytes: u64) -> ResourceId {
        self.resources.push((name.to_string(), size_bytes));
        self.resources.len() - 1
    }
    pub fn resource_name(&self, id: ResourceId) -> Option<&str> {
        self.resources.get(id).map(|r| r.0.as_str())
    }
    /// Passes são declarados na ordem desejada; dependências vêm de leituras/escritas.
    pub fn add_pass(
        &mut self,
        name: &str,
        reads: &[ResourceId],
        writes: &[ResourceId],
        side_effect: bool,
    ) -> usize {
        for &r in reads.iter().chain(writes.iter()) {
            assert!(r < self.resources.len(), "recurso inexistente: {r}");
        }
        self.passes.push(Pass {
            name: name.to_string(),
            reads: reads.to_vec(),
            writes: writes.to_vec(),
            side_effect,
        });
        self.passes.len() - 1
    }
    pub fn pass_name(&self, idx: usize) -> Option<&str> {
        self.passes.get(idx).map(|p| p.name.as_str())
    }

    pub fn compile(&self) -> CompiledGraph {
        let n = self.passes.len();
        let nres = self.resources.len();
        // Arestas só apontam de passes anteriores para posteriores: nunca há ciclo.
        let mut preds: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
        let mut last_writer: Vec<Option<usize>> = vec![None; nres];
        let mut readers: Vec<Vec<usize>> = vec![Vec::new(); nres];
        for (p, pass) in self.passes.iter().enumerate() {
            for &r in &pass.reads {
                if let Some(w) = last_writer[r] {
                    if w != p {
                        preds[p].insert(w);
                    }
                }
                readers[r].push(p);
            }
            for &r in &pass.writes {
                if let Some(w) = last_writer[r] {
                    if w != p {
                        preds[p].insert(w);
                    }
                }
                let rs = std::mem::take(&mut readers[r]);
                for rd in rs {
                    if rd != p {
                        preds[p].insert(rd);
                    }
                }
                last_writer[r] = Some(p);
            }
        }

        let mut live = vec![false; n];
        let mut stack: Vec<usize> = (0..n).filter(|&i| self.passes[i].side_effect).collect();
        for &i in &stack {
            live[i] = true;
        }
        while let Some(p) = stack.pop() {
            for &q in &preds[p] {
                if !live[q] {
                    live[q] = true;
                    stack.push(q);
                }
            }
        }
        let order: Vec<usize> = (0..n).filter(|&i| live[i]).collect();
        let culled: Vec<usize> = (0..n).filter(|&i| !live[i]).collect();

        let mut pos = vec![usize::MAX; n];
        for (k, &p) in order.iter().enumerate() {
            pos[p] = k;
        }
        let mut lifetimes: BTreeMap<ResourceId, (usize, usize)> = BTreeMap::new();
        for &p in &order {
            let k = pos[p];
            let pass = &self.passes[p];
            for &r in pass.reads.iter().chain(pass.writes.iter()) {
                lifetimes
                    .entry(r)
                    .and_modify(|e| {
                        e.0 = e.0.min(k);
                        e.1 = e.1.max(k);
                    })
                    .or_insert((k, k));
            }
        }

        let mut items: Vec<(ResourceId, (usize, usize))> =
            lifetimes.iter().map(|(&r, &lt)| (r, lt)).collect();
        items.sort_by_key(|&(id, (first, _))| (first, id));
        let mut slots: Vec<AliasSlot> = Vec::new();
        let mut slot_of = BTreeMap::new();
        let mut unaliased = 0u64;
        for (id, (first, last)) in items {
            let size = self.resources[id].1;
            unaliased += size;
            let found = slots.iter().position(|s| s.last_use < first);
            let si = match found {
                Some(i) => i,
                None => {
                    slots.push(AliasSlot { size: 0, resources: Vec::new(), last_use: 0 });
                    slots.len() - 1
                }
            };
            let slot = &mut slots[si];
            slot.size = slot.size.max(size);
            slot.last_use = last;
            slot.resources.push(id);
            slot_of.insert(id, si);
        }
        let aliased = slots.iter().map(|s| s.size).sum();
        CompiledGraph {
            order,
            culled,
            lifetimes,
            slots,
            slot_of,
            unaliased_bytes: unaliased,
            aliased_bytes: aliased,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn deferred() -> (RenderGraph, [ResourceId; 5]) {
        let mut g = RenderGraph::new();
        let shadow = g.add_resource("shadow", 80);
        let gbuf = g.add_resource("gbuf", 100);
        let depth = g.add_resource("depth", 50);
        let light = g.add_resource("light", 100);
        let bloom = g.add_resource("bloom", 100);
        g.add_pass("shadow", &[], &[shadow], false);
        g.add_pass("gbuffer", &[], &[gbuf, depth], false);
        g.add_pass("lighting", &[gbuf, depth], &[light], false);
        g.add_pass("bloom", &[light], &[bloom], false);
        g.add_pass("present", &[bloom], &[], true);
        (g, [shadow, gbuf, depth, light, bloom])
    }

    #[test]
    fn dead_pass_is_culled_and_order_is_valid() {
        let (g, _) = deferred();
        let c = g.compile();
        assert_eq!(c.culled, vec![0]);
        assert_eq!(c.order, vec![1, 2, 3, 4]);
        assert_eq!(g.pass_name(c.order[0]), Some("gbuffer"));
    }

    #[test]
    fn transient_resources_alias() {
        let (g, [shadow, gbuf, _depth, _light, bloom]) = deferred();
        let c = g.compile();
        assert!(!c.lifetimes.contains_key(&shadow));
        assert_eq!(c.lifetimes[&gbuf], (0, 1));
        assert_eq!(c.slot_of[&bloom], c.slot_of[&gbuf]);
        assert_eq!(c.slots.len(), 3);
        assert_eq!(c.unaliased_bytes, 350);
        assert_eq!(c.aliased_bytes, 250);
    }

    #[test]
    fn write_after_read_keeps_reader_before_writer() {
        let mut g = RenderGraph::new();
        let r = g.add_resource("r", 1);
        let a = g.add_pass("read", &[r], &[], true);
        let b = g.add_pass("write", &[], &[r], true);
        let c = g.compile();
        let pa = c.order.iter().position(|&x| x == a).unwrap();
        let pb = c.order.iter().position(|&x| x == b).unwrap();
        assert!(pa < pb);
    }
}

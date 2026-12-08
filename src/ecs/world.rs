use super::{Entity, EntityAllocator, SparseSet};
use std::any::{Any, TypeId};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Trait interna para evitar duplo type-erasure nos storages do World.
trait ErasedStorage: Any + Send + Sync {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn remove_entity(&mut self, entity: Entity) -> bool;
    fn contains_entity(&self, entity: Entity) -> bool;
    fn changed_tick(&self, entity: Entity) -> Option<u64>;
}

struct TrackedSparse<T> {
    set: SparseSet<T>,
    ticks: HashMap<Entity, u64>,
}

impl<T: Send + Sync + 'static> TrackedSparse<T> {
    fn new() -> Self {
        Self {
            set: SparseSet::new(),
            ticks: HashMap::new(),
        }
    }
}

impl<T: Send + Sync + 'static> ErasedStorage for TrackedSparse<T> {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
    fn remove_entity(&mut self, entity: Entity) -> bool {
        self.ticks.remove(&entity);
        self.set.remove(entity).is_some()
    }
    fn contains_entity(&self, entity: Entity) -> bool {
        self.set.contains(entity)
    }
    fn changed_tick(&self, entity: Entity) -> Option<u64> {
        self.ticks.get(&entity).copied()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ObserverEvent {
    OnAdd,
    OnRemove,
}

type ObserverFn = Box<dyn Fn(Entity) + Send + Sync>;

/// Armazena relações tipadas `(origem -> destino)` com índice reverso (padrão ECS Relationships).
#[derive(Default)]
pub struct Relations {
    forward: HashMap<(TypeId, Entity), Vec<Entity>>,
    reverse: HashMap<(TypeId, Entity), Vec<Entity>>,
}

impl Relations {
    pub fn add<R: 'static>(&mut self, source: Entity, target: Entity) {
        let tid = TypeId::of::<R>();
        let f = self.forward.entry((tid, source)).or_default();
        if !f.contains(&target) {
            f.push(target);
        }
        let r = self.reverse.entry((tid, target)).or_default();
        if !r.contains(&source) {
            r.push(source);
        }
    }
    pub fn remove<R: 'static>(&mut self, source: Entity, target: Entity) {
        let tid = TypeId::of::<R>();
        if let Some(f) = self.forward.get_mut(&(tid, source)) {
            f.retain(|&e| e != target);
        }
        if let Some(r) = self.reverse.get_mut(&(tid, target)) {
            r.retain(|&e| e != source);
        }
    }
    pub fn targets<R: 'static>(&self, source: Entity) -> &[Entity] {
        self.forward
            .get(&(TypeId::of::<R>(), source))
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }
    pub fn sources<R: 'static>(&self, target: Entity) -> &[Entity] {
        self.reverse
            .get(&(TypeId::of::<R>(), target))
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }
    pub fn clear_entity(&mut self, entity: Entity) {
        self.forward.retain(|&(_, src), targets| {
            if src == entity {
                false
            } else {
                targets.retain(|&t| t != entity);
                true
            }
        });
        self.reverse.retain(|&(_, dst), sources| {
            if dst == entity {
                false
            } else {
                sources.retain(|&s| s != entity);
                true
            }
        });
    }
}

/// Comandos estruturais diferidos (padrão Commands ECS).
#[derive(Default)]
pub struct CommandBuffer {
    ops: Vec<Box<dyn FnOnce(&mut World) + Send>>,
}

impl CommandBuffer {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn push<F: FnOnce(&mut World) + Send + 'static>(&mut self, f: F) {
        self.ops.push(Box::new(f));
    }
    pub fn despawn(&mut self, entity: Entity) {
        self.push(move |w| {
            w.despawn(entity);
        });
    }
    pub fn insert<T: Send + Sync + 'static>(&mut self, entity: Entity, value: T) {
        self.push(move |w| {
            if w.is_alive(entity) {
                w.insert(entity, value);
            }
        });
    }
    pub fn remove<T: Send + Sync + 'static>(&mut self, entity: Entity) {
        self.push(move |w| {
            let _ = w.remove::<T>(entity);
        });
    }
    pub fn len(&self) -> usize {
        self.ops.len()
    }
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }
    pub fn apply(&mut self, world: &mut World) {
        for op in self.ops.drain(..) {
            op(world);
        }
    }
}

/// Descritor de sistema para o scheduler DAG.
pub struct SystemNode {
    pub name: String,
    pub reads: HashSet<TypeId>,
    pub writes: HashSet<TypeId>,
    pub after: Vec<String>,
    pub run: Box<dyn FnMut(&mut World) + Send>,
}

/// Scheduler DAG de sistemas com ordenação topológica e detecção de conflitos de acesso.
#[derive(Default)]
pub struct Schedule {
    systems: Vec<SystemNode>,
}

impl Schedule {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn add_system<F: FnMut(&mut World) + Send + 'static>(
        &mut self,
        name: &str,
        reads: &[TypeId],
        writes: &[TypeId],
        after: &[&str],
        f: F,
    ) {
        self.systems.push(SystemNode {
            name: name.to_string(),
            reads: reads.iter().copied().collect(),
            writes: writes.iter().copied().collect(),
            after: after.iter().map(|s| s.to_string()).collect(),
            run: Box::new(f),
        });
    }

    /// Calcula camadas paralelizáveis (batches de sistemas sem conflito de leitura/escrita nem dependência).
    pub fn parallel_batches(&self) -> Result<Vec<Vec<usize>>, &'static str> {
        let n = self.systems.len();
        let name_to_idx: HashMap<&str, usize> = self
            .systems
            .iter()
            .enumerate()
            .map(|(i, s)| (s.name.as_str(), i))
            .collect();
        let mut indegree = vec![0usize; n];
        let mut edges: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (i, sys) in self.systems.iter().enumerate() {
            for dep in &sys.after {
                if let Some(&d) = name_to_idx.get(dep.as_str()) {
                    edges[d].push(i);
                    indegree[i] += 1;
                }
            }
        }
        let mut remaining: Vec<bool> = vec![true; n];
        let mut batches = Vec::new();
        let mut done = 0usize;
        while done < n {
            let ready: Vec<usize> = (0..n)
                .filter(|&i| remaining[i] && indegree[i] == 0)
                .collect();
            if ready.is_empty() {
                return Err("ciclo detectado no DAG de sistemas");
            }
            let mut batch = Vec::new();
            let mut batch_reads: HashSet<TypeId> = HashSet::new();
            let mut batch_writes: HashSet<TypeId> = HashSet::new();
            for i in ready {
                let s = &self.systems[i];
                let conflict = s.writes.iter().any(|t| batch_reads.contains(t) || batch_writes.contains(t))
                    || s.reads.iter().any(|t| batch_writes.contains(t));
                if !conflict {
                    batch_reads.extend(&s.reads);
                    batch_writes.extend(&s.writes);
                    batch.push(i);
                }
            }
            for &i in &batch {
                remaining[i] = false;
                done += 1;
                for &nxt in &edges[i] {
                    indegree[nxt] -= 1;
                }
            }
            batches.push(batch);
        }
        Ok(batches)
    }

    /// Executa todos os sistemas em ordem topológica válida e avança o tick de detecção de mudanças.
    pub fn run(&mut self, world: &mut World) -> Result<usize, &'static str> {
        let batches = self.parallel_batches()?;
        let mut executed = 0usize;
        for batch in batches {
            for idx in batch {
                (self.systems[idx].run)(world);
                executed += 1;
            }
        }
        world.advance_tick();
        Ok(executed)
    }
}

#[derive(Default)]
pub struct World {
    entities: EntityAllocator,
    storages: BTreeMap<TypeId, Box<dyn ErasedStorage>>,
    resources: BTreeMap<TypeId, Box<dyn Any + Send + Sync>>,
    observers: HashMap<(TypeId, ObserverEvent), Vec<ObserverFn>>,
    relations: Relations,
    change_tick: u64,
}

impl World {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn tick(&self) -> u64 {
        self.change_tick
    }
    pub fn advance_tick(&mut self) -> u64 {
        self.change_tick = self.change_tick.wrapping_add(1);
        self.change_tick
    }
    pub fn relations(&self) -> &Relations {
        &self.relations
    }
    pub fn relations_mut(&mut self) -> &mut Relations {
        &mut self.relations
    }
    pub fn observe<T: 'static, F: Fn(Entity) + Send + Sync + 'static>(
        &mut self,
        event: ObserverEvent,
        f: F,
    ) {
        self.observers
            .entry((TypeId::of::<T>(), event))
            .or_default()
            .push(Box::new(f));
    }
    fn trigger_observers(&self, tid: TypeId, event: ObserverEvent, entity: Entity) {
        if let Some(list) = self.observers.get(&(tid, event)) {
            for cb in list {
                cb(entity);
            }
        }
    }
    /// Insere/substitui um recurso global (singleton) do tipo `T`.
    pub fn insert_resource<T: Send + Sync + 'static>(&mut self, value: T) -> Option<T> {
        self.resources
            .insert(TypeId::of::<T>(), Box::new(value))
            .and_then(|b| b.downcast::<T>().ok().map(|b| *b))
    }
    pub fn resource<T: Send + Sync + 'static>(&self) -> Option<&T> {
        self.resources.get(&TypeId::of::<T>())?.downcast_ref::<T>()
    }
    pub fn resource_mut<T: Send + Sync + 'static>(&mut self) -> Option<&mut T> {
        self.resources
            .get_mut(&TypeId::of::<T>())?
            .downcast_mut::<T>()
    }
    pub fn remove_resource<T: Send + Sync + 'static>(&mut self) -> Option<T> {
        self.resources
            .remove(&TypeId::of::<T>())
            .and_then(|b| b.downcast::<T>().ok().map(|b| *b))
    }
    pub fn spawn(&mut self) -> Entity {
        self.entities.spawn()
    }
    pub fn despawn(&mut self, entity: Entity) -> bool {
        if !self.entities.despawn(entity) {
            return false;
        }
        let mut removed_tids = Vec::new();
        for (&tid, storage) in &mut self.storages {
            if storage.remove_entity(entity) {
                removed_tids.push(tid);
            }
        }
        self.relations.clear_entity(entity);
        for tid in removed_tids {
            self.trigger_observers(tid, ObserverEvent::OnRemove, entity);
        }
        true
    }
    pub fn is_alive(&self, entity: Entity) -> bool {
        self.entities.is_alive(entity)
    }
    pub fn alive_count(&self) -> usize {
        self.entities.alive_count()
    }
    fn ensure_storage<T: Send + Sync + 'static>(&mut self) {
        let tid = TypeId::of::<T>();
        self.storages
            .entry(tid)
            .or_insert_with(|| Box::new(TrackedSparse::<T>::new()));
    }
    pub fn insert<T: Send + Sync + 'static>(&mut self, entity: Entity, value: T) -> Option<T> {
        assert!(self.is_alive(entity));
        let tick = self.change_tick;
        let tid = TypeId::of::<T>();
        self.ensure_storage::<T>();
        let storage = self
            .storages
            .get_mut(&tid)
            .unwrap()
            .as_any_mut()
            .downcast_mut::<TrackedSparse<T>>()
            .unwrap();
        let prev = storage.set.insert(entity, value);
        storage.ticks.insert(entity, tick);
        if prev.is_none() {
            self.trigger_observers(tid, ObserverEvent::OnAdd, entity);
        }
        prev
    }
    pub fn remove<T: Send + Sync + 'static>(&mut self, entity: Entity) -> Option<T> {
        let tid = TypeId::of::<T>();
        let storage = self
            .storages
            .get_mut(&tid)?
            .as_any_mut()
            .downcast_mut::<TrackedSparse<T>>()?;
        let removed = storage.set.remove(entity);
        if removed.is_some() {
            storage.ticks.remove(&entity);
            self.trigger_observers(tid, ObserverEvent::OnRemove, entity);
        }
        removed
    }
    pub fn get<T: Send + Sync + 'static>(&self, entity: Entity) -> Option<&T> {
        self.storages
            .get(&TypeId::of::<T>())?
            .as_any()
            .downcast_ref::<TrackedSparse<T>>()?
            .set
            .get(entity)
    }
    pub fn get_mut<T: Send + Sync + 'static>(&mut self, entity: Entity) -> Option<&mut T> {
        let tick = self.change_tick;
        let storage = self
            .storages
            .get_mut(&TypeId::of::<T>())?
            .as_any_mut()
            .downcast_mut::<TrackedSparse<T>>()?;
        if storage.set.contains(entity) {
            storage.ticks.insert(entity, tick);
        }
        storage.set.get_mut(entity)
    }
    pub fn changed_since<T: Send + Sync + 'static>(&self, entity: Entity, since_tick: u64) -> bool {
        self.storages
            .get(&TypeId::of::<T>())
            .and_then(|s| s.changed_tick(entity))
            .map_or(false, |t| t >= since_tick)
    }
    pub fn query<T: Send + Sync + 'static>(&self) -> Vec<(Entity, &T)> {
        let Some(storage) = self.storages.get(&TypeId::of::<T>()) else {
            return Vec::new();
        };
        storage
            .as_any()
            .downcast_ref::<TrackedSparse<T>>()
            .unwrap()
            .set
            .iter()
            .collect()
    }
    /// Query zero-copy por referência sobre dois componentes distintos `(A, B)`.
    pub fn query2<A: Send + Sync + 'static, B: Send + Sync + 'static>(
        &self,
    ) -> Vec<(Entity, &A, &B)> {
        let (Some(sa), Some(sb)) = (self.storage::<A>(), self.storage::<B>()) else {
            return Vec::new();
        };
        if sa.len() <= sb.len() {
            sa.iter()
                .filter_map(|(e, a)| sb.get(e).map(|b| (e, a, b)))
                .collect()
        } else {
            sb.iter()
                .filter_map(|(e, b)| sa.get(e).map(|a| (e, a, b)))
                .collect()
        }
    }
    /// Query zero-copy por referência sobre três componentes distintos `(A, B, C)`.
    pub fn query3<
        A: Send + Sync + 'static,
        B: Send + Sync + 'static,
        C: Send + Sync + 'static,
    >(
        &self,
    ) -> Vec<(Entity, &A, &B, &C)> {
        let (Some(sa), Some(sb), Some(sc)) =
            (self.storage::<A>(), self.storage::<B>(), self.storage::<C>())
        else {
            return Vec::new();
        };
        sa.iter()
            .filter_map(|(e, a)| Some((e, a, sb.get(e)?, sc.get(e)?)))
            .collect()
    }
    pub fn for_each_mut<T: Send + Sync + 'static>(&mut self, mut f: impl FnMut(Entity, &mut T)) {
        let tick = self.change_tick;
        let Some(storage) = self.storages.get_mut(&TypeId::of::<T>()) else {
            return;
        };
        let tracked = storage
            .as_any_mut()
            .downcast_mut::<TrackedSparse<T>>()
            .unwrap();
        for (e, c) in tracked.set.iter_mut() {
            f(e, c);
            tracked.ticks.insert(e, tick);
        }
    }
    pub fn storage<T: Send + Sync + 'static>(&self) -> Option<&SparseSet<T>> {
        Some(
            &self
                .storages
                .get(&TypeId::of::<T>())?
                .as_any()
                .downcast_ref::<TrackedSparse<T>>()?
                .set,
        )
    }
    pub fn query2_cloned<A, B>(&self) -> Vec<(Entity, A, B)>
    where
        A: Clone + Send + Sync + 'static,
        B: Clone + Send + Sync + 'static,
    {
        self.query2::<A, B>()
            .into_iter()
            .map(|(e, a, b)| (e, a.clone(), b.clone()))
            .collect()
    }
    pub fn component_count<T: Send + Sync + 'static>(&self) -> usize {
        self.storage::<T>().map(|s| s.len()).unwrap_or(0)
    }
    /// Retorna quantos tipos de componente distintos uma entidade possui.
    pub fn entity_component_count(&self, entity: Entity) -> usize {
        self.storages
            .values()
            .filter(|s| s.contains_entity(entity))
            .count()
    }
}

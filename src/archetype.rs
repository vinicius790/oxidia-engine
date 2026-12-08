//! Armazenamento ECS por Archetype/Table (v8, pure std) + Snapshot & Delta Diff.
//! Complementa o `SparseSet` para componentes densos em tabelas contíguas SoA.

use crate::ecs::Entity;
use crate::pak::fnv1a64;
use std::any::{Any, TypeId};
use std::collections::BTreeMap;

trait Column: Any + Send + Sync {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn swap_remove_drop(&mut self, row: usize);
    fn len(&self) -> usize;
}

struct TypedColumn<T>(Vec<T>);

impl<T: Send + Sync + 'static> Column for TypedColumn<T> {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
    fn swap_remove_drop(&mut self, row: usize) {
        self.0.swap_remove(row);
    }
    fn len(&self) -> usize {
        self.0.len()
    }
}

/// Tabela contígua SoA para entidades com exatamente a mesma assinatura de tipos.
pub struct ArchetypeTable {
    pub signature: Vec<TypeId>,
    pub entities: Vec<Entity>,
    columns: BTreeMap<TypeId, Box<dyn Column>>,
}

impl ArchetypeTable {
    pub fn new() -> Self {
        Self {
            signature: Vec::new(),
            entities: Vec::new(),
            columns: BTreeMap::new(),
        }
    }
    pub fn register_column<T: Send + Sync + 'static>(&mut self) {
        let tid = TypeId::of::<T>();
        if !self.columns.contains_key(&tid) {
            self.columns.insert(tid, Box::new(TypedColumn::<T>(Vec::new())));
            self.signature.push(tid);
            self.signature.sort();
        }
    }
    pub fn push_entity(&mut self, entity: Entity) -> usize {
        let row = self.entities.len();
        self.entities.push(entity);
        row
    }
    pub fn push_value<T: Send + Sync + 'static>(&mut self, value: T) {
        let col = self
            .columns
            .get_mut(&TypeId::of::<T>())
            .expect("coluna nao registrada")
            .as_any_mut()
            .downcast_mut::<TypedColumn<T>>()
            .unwrap();
        col.0.push(value);
    }
    pub fn column<T: Send + Sync + 'static>(&self) -> Option<&[T]> {
        Some(
            &self
                .columns
                .get(&TypeId::of::<T>())?
                .as_any()
                .downcast_ref::<TypedColumn<T>>()?
                .0,
        )
    }
    pub fn column_mut<T: Send + Sync + 'static>(&mut self) -> Option<&mut [T]> {
        Some(
            &mut self
                .columns
                .get_mut(&TypeId::of::<T>())?
                .as_any_mut()
                .downcast_mut::<TypedColumn<T>>()?
                .0,
        )
    }
    /// Remove uma linha em O(1) via `swap_remove` em todas as colunas.
    pub fn swap_remove(&mut self, row: usize) -> Option<Entity> {
        if row >= self.entities.len() {
            return None;
        }
        let removed = self.entities.swap_remove(row);
        for col in self.columns.values_mut() {
            if row < col.len() {
                col.swap_remove_drop(row);
            }
        }
        Some(removed)
    }
    pub fn len(&self) -> usize {
        self.entities.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entities.is_empty()
    }
}

impl Default for ArchetypeTable {
    fn default() -> Self {
        Self::new()
    }
}

/// Gerenciador multi-archetype: indexa múltiplas `ArchetypeTable` por assinatura de `TypeId`
/// e rastreia `Entity -> (archetype_id, row)` em O(1).
#[derive(Default)]
pub struct ArchetypeWorld {
    tables: Vec<ArchetypeTable>,
    by_signature: BTreeMap<Vec<TypeId>, usize>,
    locations: BTreeMap<Entity, (usize, usize)>,
}

impl ArchetypeWorld {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn ensure_archetype(&mut self, mut table: ArchetypeTable) -> usize {
        table.signature.sort();
        if let Some(&id) = self.by_signature.get(&table.signature) {
            return id;
        }
        let id = self.tables.len();
        self.by_signature.insert(table.signature.clone(), id);
        self.tables.push(table);
        id
    }
    pub fn table(&self, id: usize) -> Option<&ArchetypeTable> {
        self.tables.get(id)
    }
    pub fn table_mut(&mut self, id: usize) -> Option<&mut ArchetypeTable> {
        self.tables.get_mut(id)
    }
    pub fn record_entity(&mut self, entity: Entity, archetype_id: usize, row: usize) {
        self.locations.insert(entity, (archetype_id, row));
    }
    pub fn location(&self, entity: Entity) -> Option<(usize, usize)> {
        self.locations.get(&entity).copied()
    }
    pub fn remove_entity(&mut self, entity: Entity) -> bool {
        let Some((aid, row)) = self.locations.remove(&entity) else { return false };
        let tbl = &mut self.tables[aid];
        let _ = tbl.swap_remove(row);
        if row < tbl.entities.len() {
            let moved = tbl.entities[row];
            self.locations.insert(moved, (aid, row));
        }
        true
    }
    pub fn archetype_count(&self) -> usize {
        self.tables.len()
    }
    pub fn entity_count(&self) -> usize {
        self.locations.len()
    }
}

// ---------- World Snapshot & Delta Diff ----------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorldSnapshot {
    pub tick: u64,
    pub payload: Vec<u8>,
    pub checksum: u64,
}

impl WorldSnapshot {
    pub fn from_bytes(tick: u64, payload: Vec<u8>) -> Self {
        let checksum = fnv1a64(&payload);
        Self { tick, payload, checksum }
    }
    /// Calcula diff XOR esparso `(offset, novo_byte)` em relação a um snapshot base.
    pub fn diff_from(&self, base: &WorldSnapshot) -> Vec<(u32, u8)> {
        let mut patches = Vec::new();
        for (i, &b) in self.payload.iter().enumerate() {
            let prev = base.payload.get(i).copied().unwrap_or(0);
            if b != prev {
                patches.push((i as u32, b));
            }
        }
        patches
    }
    pub fn apply_diff(base: &WorldSnapshot, new_tick: u64, new_len: usize, patches: &[(u32, u8)]) -> Self {
        let mut out = base.payload.clone();
        out.resize(new_len, 0);
        for &(idx, val) in patches {
            if (idx as usize) < out.len() {
                out[idx as usize] = val;
            }
        }
        Self::from_bytes(new_tick, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn archetype_soa_columns_and_swap_remove() {
        let mut table = ArchetypeTable::new();
        table.register_column::<f32>();
        table.register_column::<u32>();
        table.push_entity(Entity::new(0, 0));
        table.push_value(1.5f32);
        table.push_value(10u32);
        table.push_entity(Entity::new(1, 0));
        table.push_value(2.5f32);
        table.push_value(20u32);
        assert_eq!(table.column::<f32>(), Some(&[1.5, 2.5][..]));
        table.swap_remove(0);
        assert_eq!(table.len(), 1);
        assert_eq!(table.column::<u32>(), Some(&[20][..]));
    }

    #[test]
    fn snapshot_delta_roundtrip() {
        let s0 = WorldSnapshot::from_bytes(1, vec![1, 2, 3, 4, 5]);
        let s1 = WorldSnapshot::from_bytes(2, vec![1, 9, 3, 4, 7]);
        let diff = s1.diff_from(&s0);
        assert_eq!(diff.len(), 2);
        let rebuilt = WorldSnapshot::apply_diff(&s0, 2, s1.payload.len(), &diff);
        assert_eq!(rebuilt, s1);
    }
}

use super::Entity;
const INVALID: u32 = u32::MAX;

#[derive(Debug)]
pub struct SparseSet<T> {
    sparse: Vec<u32>,
    dense_entities: Vec<Entity>,
    dense_data: Vec<T>,
}
impl<T> Default for SparseSet<T> {
    fn default() -> Self {
        Self::new()
    }
}
impl<T> SparseSet<T> {
    pub fn new() -> Self {
        Self {
            sparse: Vec::new(),
            dense_entities: Vec::new(),
            dense_data: Vec::new(),
        }
    }
    pub fn len(&self) -> usize {
        self.dense_data.len()
    }
    pub fn is_empty(&self) -> bool {
        self.dense_data.is_empty()
    }
    fn ensure_sparse(&mut self, index: u32) {
        let need = index as usize + 1;
        if self.sparse.len() < need {
            self.sparse.resize(need, INVALID);
        }
    }
    pub fn contains(&self, entity: Entity) -> bool {
        let i = entity.index as usize;
        if i >= self.sparse.len() {
            return false;
        }
        let dense = self.sparse[i];
        if dense == INVALID || dense as usize >= self.dense_entities.len() {
            return false;
        }
        self.dense_entities[dense as usize] == entity
    }
    pub fn insert(&mut self, entity: Entity, value: T) -> Option<T> {
        self.ensure_sparse(entity.index);
        let i = entity.index as usize;
        let dense = self.sparse[i];
        if dense != INVALID && (dense as usize) < self.dense_entities.len() {
            if self.dense_entities[dense as usize] == entity {
                return Some(std::mem::replace(
                    &mut self.dense_data[dense as usize],
                    value,
                ));
            }
            // Índice reutilizado com nova geração sem remoção prévia: limpa entrada antiga sem deixar órfão.
            let stale = self.dense_entities[dense as usize];
            let _ = self.remove(stale);
        }
        let dense_idx = self.dense_data.len() as u32;
        self.sparse[i] = dense_idx;
        self.dense_entities.push(entity);
        self.dense_data.push(value);
        None
    }
    pub fn remove(&mut self, entity: Entity) -> Option<T> {
        if !self.contains(entity) {
            return None;
        }
        let i = entity.index as usize;
        let dense = self.sparse[i] as usize;
        let removed = self.dense_data.swap_remove(dense);
        self.dense_entities.swap_remove(dense);
        self.sparse[i] = INVALID;
        if dense < self.dense_entities.len() {
            let swapped = self.dense_entities[dense];
            self.sparse[swapped.index as usize] = dense as u32;
        }
        Some(removed)
    }
    pub fn get(&self, entity: Entity) -> Option<&T> {
        if !self.contains(entity) {
            return None;
        }
        Some(&self.dense_data[self.sparse[entity.index as usize] as usize])
    }
    pub fn get_mut(&mut self, entity: Entity) -> Option<&mut T> {
        if !self.contains(entity) {
            return None;
        }
        let dense = self.sparse[entity.index as usize] as usize;
        Some(&mut self.dense_data[dense])
    }
    pub fn iter(&self) -> impl Iterator<Item = (Entity, &T)> {
        self.dense_entities
            .iter()
            .copied()
            .zip(self.dense_data.iter())
    }
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (Entity, &mut T)> {
        self.dense_entities
            .iter()
            .copied()
            .zip(self.dense_data.iter_mut())
    }
    pub fn entities(&self) -> &[Entity] {
        &self.dense_entities
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Entity {
    pub index: u32,
    pub generation: u32,
}
impl Entity {
    pub const fn new(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }
    pub const fn index(self) -> u32 {
        self.index
    }
    pub const fn generation(self) -> u32 {
        self.generation
    }
}

#[derive(Debug, Default)]
pub struct EntityAllocator {
    generations: Vec<u32>,
    free: Vec<u32>,
    alive: Vec<bool>,
    alive_len: usize,
}
impl EntityAllocator {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn spawn(&mut self) -> Entity {
        self.alive_len += 1;
        if let Some(index) = self.free.pop() {
            let generation = self.generations[index as usize];
            self.alive[index as usize] = true;
            Entity { index, generation }
        } else {
            let index = self.generations.len() as u32;
            self.generations.push(0);
            self.alive.push(true);
            Entity {
                index,
                generation: 0,
            }
        }
    }
    pub fn despawn(&mut self, entity: Entity) -> bool {
        let i = entity.index as usize;
        if i >= self.generations.len() {
            return false;
        }
        if !self.alive[i] || self.generations[i] != entity.generation {
            return false;
        }
        self.alive[i] = false;
        self.alive_len -= 1;
        self.generations[i] = self.generations[i].wrapping_add(1);
        self.free.push(entity.index);
        true
    }
    pub fn is_alive(&self, entity: Entity) -> bool {
        let i = entity.index as usize;
        i < self.alive.len() && self.alive[i] && self.generations[i] == entity.generation
    }
    pub fn alive_count(&self) -> usize {
        self.alive_len
    }
}

//! ECS sparse set + change detection, commands, observers, relationships e DAG schedule.
mod entity;
mod sparse_set;
mod world;
pub use entity::{Entity, EntityAllocator};
pub use sparse_set::SparseSet;
pub use world::{CommandBuffer, ObserverEvent, Relations, Schedule, SystemNode, World};

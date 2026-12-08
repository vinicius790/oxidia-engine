//! Job system: thread pool work-stealing + TaskGraph DAG.
mod pool;
pub use pool::{JobHandle, JobPool, TaskGraph};

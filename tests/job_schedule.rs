use oxidia_engine::JobPool;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

#[test]
fn parallel_for_runs_all_indices() {
    let pool = JobPool::new(4);
    let hits = Arc::new(AtomicUsize::new(0));
    let h = Arc::clone(&hits);
    pool.parallel_for(64, move |_| {
        h.fetch_add(1, Ordering::SeqCst);
    });
    assert_eq!(hits.load(Ordering::SeqCst), 64);
    assert_eq!(pool.pending(), 0);
}

#[test]
fn parallel_chunks_cover_range() {
    let pool = JobPool::new(3);
    let sum = Arc::new(AtomicUsize::new(0));
    let s = Arc::clone(&sum);
    let len = 100usize;
    pool.parallel_chunks(len, 7, move |start, end| {
        let mut local = 0;
        for i in start..end {
            local += i;
        }
        s.fetch_add(local, Ordering::SeqCst);
    });
    assert_eq!(sum.load(Ordering::SeqCst), (0..len).sum::<usize>());
}

#[test]
fn spawn_and_join_single() {
    let pool = JobPool::new(2);
    let flag = Arc::new(AtomicUsize::new(0));
    let f = Arc::clone(&flag);
    pool.spawn(move || {
        f.store(42, Ordering::SeqCst);
    })
    .join();
    assert_eq!(flag.load(Ordering::SeqCst), 42);
}

#[test]
fn empty_parallel_is_noop() {
    let pool = JobPool::new(2);
    pool.parallel_for(0, |_| panic!("no"));
    pool.parallel_chunks(0, 4, |_, _| panic!("no"));
}

#[test]
fn worker_count_respected() {
    assert_eq!(JobPool::new(5).worker_count(), 5);
}

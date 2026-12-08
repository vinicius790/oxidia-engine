//! Thread pool com deques locais work-stealing, latch por batch, propagação de panic e TaskGraph DAG.
use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

type Job = Box<dyn FnOnce() + Send + 'static>;

/// Contador de conclusão: um batch espera exatamente os seus próprios jobs.
struct Latch {
    remaining: Mutex<usize>,
    cvar: Condvar,
    panicked: AtomicBool,
}

impl Latch {
    fn new(n: usize) -> Arc<Self> {
        Arc::new(Self {
            remaining: Mutex::new(n),
            cvar: Condvar::new(),
            panicked: AtomicBool::new(false),
        })
    }
    fn done(&self) {
        let mut r = self.remaining.lock().unwrap();
        *r -= 1;
        if *r == 0 {
            self.cvar.notify_all();
        }
    }
    fn wait(&self) {
        let mut r = self.remaining.lock().unwrap();
        while *r > 0 {
            r = self.cvar.wait(r).unwrap();
        }
        drop(r);
        if self.panicked.load(Ordering::SeqCst) {
            panic!("um job do JobPool entrou em panic");
        }
    }
}

struct Shared {
    /// Uma deque por worker (push/pop local na frente; steal pelos outros workers no fundo).
    queues: Vec<Mutex<VecDeque<Job>>>,
    next_queue: AtomicUsize,
    wake_mu: Mutex<()>,
    cvar: Condvar,
    shutdown: AtomicBool,
    pending: AtomicUsize,
    steals: AtomicUsize,
}

pub struct JobPool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

pub struct JobHandle {
    latch: Arc<Latch>,
}

impl JobPool {
    pub fn new(n: usize) -> Self {
        let n = if n == 0 {
            thread::available_parallelism()
                .map(|p| p.get())
                .unwrap_or(2)
        } else {
            n
        };
        let mut queues = Vec::with_capacity(n);
        for _ in 0..n {
            queues.push(Mutex::new(VecDeque::new()));
        }
        let shared = Arc::new(Shared {
            queues,
            next_queue: AtomicUsize::new(0),
            wake_mu: Mutex::new(()),
            cvar: Condvar::new(),
            shutdown: AtomicBool::new(false),
            pending: AtomicUsize::new(0),
            steals: AtomicUsize::new(0),
        });
        let mut workers = Vec::with_capacity(n);
        for id in 0..n {
            let shared = Arc::clone(&shared);
            workers.push(
                thread::Builder::new()
                    .name(format!("oxidia-job-{id}"))
                    .spawn(move || worker_loop(id, shared))
                    .expect("spawn worker"),
            );
        }
        Self { shared, workers }
    }
    pub fn worker_count(&self) -> usize {
        self.workers.len()
    }
    pub fn steal_count(&self) -> usize {
        self.shared.steals.load(Ordering::Relaxed)
    }
    fn push(&self, latch: &Arc<Latch>, f: impl FnOnce() + Send + 'static) {
        self.shared.pending.fetch_add(1, Ordering::SeqCst);
        let latch = Arc::clone(latch);
        let shared = Arc::clone(&self.shared);
        let job: Job = Box::new(move || {
            if catch_unwind(AssertUnwindSafe(f)).is_err() {
                latch.panicked.store(true, Ordering::SeqCst);
            }
            shared.pending.fetch_sub(1, Ordering::SeqCst);
            latch.done();
        });
        let target = self.shared.next_queue.fetch_add(1, Ordering::Relaxed) % self.shared.queues.len();
        self.shared.queues[target].lock().unwrap().push_back(job);
        let _g = self.shared.wake_mu.lock().unwrap();
        self.shared.cvar.notify_one();
    }
    pub fn spawn<F: FnOnce() + Send + 'static>(&self, f: F) -> JobHandle {
        let latch = Latch::new(1);
        self.push(&latch, f);
        JobHandle { latch }
    }
    pub fn parallel_for<F: Fn(usize) + Send + Sync + 'static>(&self, count: usize, f: F) {
        if count == 0 {
            return;
        }
        // Chunking automático reduz alocações por índice em domínios grandes.
        let chunks = (self.worker_count() * 4).min(count).max(1);
        self.parallel_chunks(count, chunks, move |start, end| {
            for i in start..end {
                f(i);
            }
        });
    }
    pub fn parallel_chunks<F: Fn(usize, usize) + Send + Sync + 'static>(
        &self,
        len: usize,
        chunks: usize,
        f: F,
    ) {
        if len == 0 {
            return;
        }
        let chunks = chunks.max(1).min(len);
        let f = Arc::new(f);
        let latch = Latch::new(chunks);
        for c in 0..chunks {
            let start = c * len / chunks;
            let end = (c + 1) * len / chunks;
            let f = Arc::clone(&f);
            self.push(&latch, move || f(start, end));
        }
        latch.wait();
    }
    pub fn pending(&self) -> usize {
        self.shared.pending.load(Ordering::SeqCst)
    }
}

impl JobHandle {
    /// Espera somente este job. Propaga panic do job.
    pub fn join(self) {
        self.latch.wait();
    }
}

impl Drop for JobPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        {
            let _g = self.shared.wake_mu.lock().unwrap();
            self.shared.cvar.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

fn pop_or_steal(id: usize, shared: &Shared) -> Option<Job> {
    if let Some(job) = shared.queues[id].lock().unwrap().pop_front() {
        return Some(job);
    }
    let n = shared.queues.len();
    for step in 1..n {
        let victim = (id + step) % n;
        if let Ok(mut q) = shared.queues[victim].try_lock() {
            if let Some(job) = q.pop_back() {
                shared.steals.fetch_add(1, Ordering::Relaxed);
                return Some(job);
            }
        }
    }
    None
}

fn worker_loop(id: usize, shared: Arc<Shared>) {
    loop {
        if let Some(job) = pop_or_steal(id, &shared) {
            job();
            continue;
        }
        if shared.shutdown.load(Ordering::SeqCst) {
            // Drena qualquer trabalho pendente antes de encerrar.
            if let Some(job) = pop_or_steal(id, &shared) {
                job();
                continue;
            }
            break;
        }
        let guard = shared.wake_mu.lock().unwrap();
        if shared.pending.load(Ordering::SeqCst) == 0 && !shared.shutdown.load(Ordering::SeqCst) {
            drop(shared.cvar.wait(guard).unwrap());
        }
    }
}

/// Grafo acíclico dirigido (DAG) de tarefas paralelas executadas em ondas sobre `JobPool`.
#[derive(Default)]
pub struct TaskGraph {
    tasks: Vec<Option<Job>>,
    deps: Vec<Vec<usize>>,
}

impl TaskGraph {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn add_task<F: FnOnce() + Send + 'static>(&mut self, f: F) -> usize {
        let id = self.tasks.len();
        self.tasks.push(Some(Box::new(f)));
        self.deps.push(Vec::new());
        id
    }
    /// Garante que `before` conclui antes de `after` iniciar.
    pub fn add_dependency(&mut self, before: usize, after: usize) {
        assert!(before < self.tasks.len() && after < self.tasks.len());
        if before != after && !self.deps[after].contains(&before) {
            self.deps[after].push(before);
        }
    }
    pub fn execute(&mut self, pool: &JobPool) -> Result<usize, &'static str> {
        let n = self.tasks.len();
        let mut indeg = vec![0usize; n];
        let mut adj = vec![Vec::new(); n];
        for (after, ds) in self.deps.iter().enumerate() {
            indeg[after] = ds.len();
            for &b in ds {
                adj[b].push(after);
            }
        }
        let mut done = 0usize;
        let mut visited = vec![false; n];
        while done < n {
            let wave: Vec<usize> = (0..n).filter(|&i| !visited[i] && indeg[i] == 0).collect();
            if wave.is_empty() {
                return Err("ciclo no TaskGraph");
            }
            let latch = Latch::new(wave.len());
            for &id in &wave {
                visited[id] = true;
                if let Some(job) = self.tasks[id].take() {
                    pool.push(&latch, job);
                } else {
                    latch.done();
                }
            }
            latch.wait();
            done += wave.len();
            for &id in &wave {
                for &nxt in &adj[id] {
                    indeg[nxt] -= 1;
                }
            }
        }
        Ok(done)
    }
}

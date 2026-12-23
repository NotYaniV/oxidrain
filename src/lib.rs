//! oxidrain._core: PyO3 binding over the vendored `drain3` crate.
//!
//! Per-line training and matching, cluster reads, LRU touch/reset.
//! The Python facade (`oxidrain.drain`, `oxidrain.template_miner`) builds Drain3's
//! public API on top of this. Masking is done outside the crate (`masking = []`).

mod ascii;
mod mask;
mod miner;

use std::borrow::Cow;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};

use drain3::{Change, Cluster, ClusterId, Config, Guess, Search};
use miner::{Export, TreeNodes};
use pyo3::exceptions::{PyAssertionError, PyRuntimeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};
use rustc_hash::{FxHashMap, FxHashSet};

/// (size, template) of a cluster.
type ClusterInfo = (u64, String);

/// Miner state behind the lock: the crate miner plus binding-side caches.
struct State {
    d: drain3::Drain,
    /// By cluster slot: `add_dict`'s result for an unchanged line, and its cluster count. The
    /// next line of the cluster gets a copy with the numbers updated.
    results: Vec<Option<(Py<PyDict>, usize)>>,
    /// Ids that have a live Python LogCluster proxy; their (size, template) is kept on eviction.
    watched: FxHashSet<u64>,
    grave: FxHashMap<u64, ClusterInfo>,
}

fn info(c: &Cluster) -> ClusterInfo {
    (c.size(), c.template().to_string())
}

impl State {
    fn new(d: drain3::Drain) -> Self {
        Self { d, results: Vec::new(), watched: FxHashSet::default(), grave: FxHashMap::default() }
    }

    fn cluster(&self, id: u64) -> Option<&Cluster> {
        self.d.cluster(ClusterId::new(id)?)
    }

    /// Train and keep the caches right: (cluster slot, change). An evicted cluster's slot goes to
    /// the new cluster, so clearing the trained slot covers both.
    #[inline]
    fn train(&mut self, masked: &str) -> (u32, Change) {
        let (slot, change) = self.d.train_slot(masked);
        if !matches!(change, Change::Unchanged) {
            if let Some(r) = self.results.get_mut(slot as usize) {
                *r = None;
            }
            if let Some(e) = self.d.evicted() {
                let id = e.id().get();
                if self.watched.contains(&id) {
                    self.grave.insert(id, info(e));
                }
            }
        }
        (slot, change)
    }

    /// Drain3's `add_log_message` result for a line just trained.
    fn result<'py>(&mut self, py: Python<'py>, slot: u32, change: Change) -> PyResult<Bound<'py, PyDict>> {
        let at = slot as usize;
        let (c, count) = (self.d.cluster_at(slot), self.d.len());
        if self.results.len() <= at {
            self.results.resize_with(at + 1, || None);
        }
        let unchanged = matches!(change, Change::Unchanged);
        if let Some((last, last_count)) = self.results[at].as_ref().filter(|_| unchanged) {
            let d = last.bind(py).copy()?;
            d.set_item(intern!(py, "cluster_size"), c.size())?;
            if *last_count != count {
                d.set_item(intern!(py, "cluster_count"), count)?;
            }
            return Ok(d);
        }
        let d = PyDict::new(py);
        d.set_item(intern!(py, "change_type"), change_pystr(py, change))?;
        d.set_item(intern!(py, "cluster_id"), c.id().get())?;
        d.set_item(intern!(py, "cluster_size"), c.size())?;
        d.set_item(intern!(py, "template_mined"), c.template())?;
        d.set_item(intern!(py, "cluster_count"), count)?;
        if unchanged {
            self.results[at] = Some((d.copy()?.unbind(), count));
        }
        Ok(d)
    }

    /// Train masked lines in order; cluster id per line. Same result as calling `train` in a
    /// loop, but most lines only pay for `commit`: `guesses` holds, per block of `texts`, what
    /// other threads worked out against an earlier state.
    fn train_guessed(&mut self, texts: &[&[Cow<'_, str>]], mut guesses: Vec<Vec<Option<Guess>>>, threads: usize) -> Vec<u64> {
        let total: usize = texts.iter().map(|t| t.len()).sum();
        let mut out = Vec::with_capacity(total);
        // Guess again once enough lines went the slow way, for twice as many lines as the last
        // guesses were of use. If those saved too few lines, be slower to do it: some logs never settle.
        let (mut slow, mut fast, mut limit) = (0, 0, BLOCK);
        for (b, block) in texts.iter().enumerate() {
            for (j, text) in block.iter().enumerate() {
                if slow >= limit && total - out.len() >= 2 * BLOCK {
                    let window = (2 * (slow + fast) / BLOCK).max(8);
                    if fast < slow {
                        limit *= 2;
                    }
                    (slow, fast) = (0, 0);
                    self.d.begin_guesses();
                    let next = &texts[b..texts.len().min(b + window)];
                    guesses.resize(texts.len(), Vec::new());
                    for (old, new) in guesses[b..].iter_mut().zip(guess_all(&self.d, next, threads)) {
                        *old = new;
                    }
                }
                let slot = match guesses.get(b).and_then(|g| g.get(j)).copied().flatten() {
                    Some(g) if self.d.commit(g) => {
                        fast += 1;
                        g.slot()
                    }
                    _ => {
                        slow += 1;
                        self.train(text).0
                    }
                };
                out.push(self.d.cluster_at(slot).id().get());
            }
        }
        out
    }
}

/// Lines per unit of work in `add_many`.
const BLOCK: usize = 1024;

/// `f(scratch, i)` for i in 0..n on up to `threads` threads, each with its own `scratch`.
/// Scoped threads, no pool: fork-safe.
fn parallel<T: Send + Sync, S>(n: usize, threads: usize, scratch: impl Fn() -> S + Sync, f: impl Fn(&mut S, usize) -> T + Sync) -> Vec<T> {
    let out: Vec<OnceLock<T>> = (0..n).map(|_| OnceLock::new()).collect();
    let next = AtomicUsize::new(0);
    let work = || {
        let mut s = scratch();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some(cell) = out.get(i) else { break };
            let _ = cell.set(f(&mut s, i));
        }
    };
    std::thread::scope(|sc| {
        for _ in 1..threads.min(n) {
            sc.spawn(work);
        }
        work();
    });
    out.into_iter().map(|c| c.into_inner().expect("every item done")).collect()
}

fn guess_all(d: &drain3::Drain, texts: &[&[Cow<'_, str>]], threads: usize) -> Vec<Vec<Option<Guess>>> {
    parallel(texts.len(), threads, Vec::new, |hints, b| texts[b].iter().map(|t| d.guess(t, hints)).collect())
}

fn change_str(change: Change) -> &'static str {
    match change {
        Change::Created => "cluster_created",
        Change::TemplateChanged => "cluster_template_changed",
        Change::Unchanged => "none",
    }
}

fn change_pystr(py: Python<'_>, change: Change) -> &Bound<'_, PyString> {
    match change {
        Change::Created => intern!(py, "cluster_created"),
        Change::TemplateChanged => intern!(py, "cluster_template_changed"),
        Change::Unchanged => intern!(py, "none"),
    }
}

/// How `add_dict`/`add_many` mask raw lines. Set once by TemplateMiner.
struct Masking {
    /// Rust masker; None with `py_only` false means no masking instructions.
    rust: Option<Py<mask::Masker>>,
    /// Every line goes through `fallback` (some instruction has no exact Rust translation).
    py_only: bool,
    /// Python: raw line -> masked line, surrogates scrubbed. Used when Rust cannot be exact.
    fallback: Py<PyAny>,
}

#[pyclass(frozen, module = "oxidrain._core")]
struct Drain {
    core: RwLock<State>,
    masking: OnceLock<Masking>,
}

impl Drain {
    /// `f` on the masked text of one raw line: Rust when it is exact, else the Python fallback.
    #[inline]
    fn with_masked<T>(&self, line: &Bound<'_, PyString>, f: impl Fn(&str) -> T) -> PyResult<T> {
        if let Ok(s) = line.to_str() {
            match self.masking.get() {
                Some(m) if m.py_only => {}
                Some(Masking { rust: Some(r), .. }) => {
                    if let Some(x) = r.get().apply(s, &f) {
                        return Ok(x);
                    }
                }
                _ => return Ok(f(s)),
            }
        }
        Ok(f(&self.mask_one_fallback(line)?))
    }

    /// Python masking for a line Rust could not do exactly (or every line when `py_only`).
    fn mask_one_fallback(&self, line: &Bound<'_, PyString>) -> PyResult<Cow<'static, str>> {
        match self.masking.get() {
            Some(m) => Ok(Cow::Owned(m.fallback.bind(line.py()).call1((line,))?.extract::<String>()?)),
            None => Err(line.to_str().unwrap_err()),
        }
    }

    // one RwLock for the whole miner; Drain3 has no locking at all.
    fn read(&self) -> PyResult<RwLockReadGuard<'_, State>> {
        self.core
            .read()
            .map_err(|_| PyRuntimeError::new_err("oxidrain core lock poisoned"))
    }

    fn write(&self) -> PyResult<RwLockWriteGuard<'_, State>> {
        self.core
            .write()
            .map_err(|_| PyRuntimeError::new_err("oxidrain core lock poisoned"))
    }
}

fn search(strategy: &str) -> PyResult<Search> {
    // Drain3 asserts here; we always raise the same type.
    match strategy {
        "never" => Ok(Search::Never),
        "fallback" => Ok(Search::Fallback),
        "always" => Ok(Search::Always),
        other => Err(PyAssertionError::new_err(format!(
            "unknown full_search_strategy {other:?}"
        ))),
    }
}

#[pymethods]
impl Drain {
    #[new]
    #[pyo3(signature = (
        depth = 4,
        sim_th = 0.4,
        max_children = 100,
        max_clusters = None,
        extra_delimiters = Vec::new(),
        param_str = "<*>".to_string(),
        parametrize_numeric_tokens = true,
    ))]
    fn new(
        depth: usize,
        sim_th: f64,
        max_children: usize,
        max_clusters: Option<usize>,
        extra_delimiters: Vec<String>,
        param_str: String,
        parametrize_numeric_tokens: bool,
    ) -> PyResult<Self> {
        let max_clusters = match max_clusters {
            None => None,
            Some(n) => Some(
                NonZeroUsize::new(n)
                    .ok_or_else(|| PyValueError::new_err("max_clusters must be None or >= 1"))?,
            ),
        };
        let cfg = Config {
            depth,
            sim_threshold: sim_th,
            max_children,
            max_clusters,
            extra_delimiters,
            param_str,
            parametrize_numeric_tokens,
            masking: Vec::new(),
        };
        let core = drain3::Drain::new(cfg).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            core: RwLock::new(State::new(core)),
            masking: OnceLock::new(),
        })
    }

    /// Attach masking for `add_dict`/`add_many` (once). `fallback(raw) -> masked` must be exact
    /// (vendored LogMasker) and scrub lone surrogates.
    fn set_masker(&self, rust: Option<Py<mask::Masker>>, py_only: bool, fallback: Py<PyAny>) -> PyResult<()> {
        self.masking
            .set(Masking { rust, py_only, fallback })
            .map_err(|_| PyRuntimeError::new_err("masker already set"))
    }

    /// Drain3's `TemplateMiner.add_log_message` result dict for a raw line, in one call:
    /// mask (no lock held), train, build {change_type, cluster_id, cluster_size,
    /// template_mined, cluster_count}.
    fn add_dict<'py>(&self, py: Python<'py>, line: &Bound<'py, PyString>) -> PyResult<Bound<'py, PyDict>> {
        self.with_masked(line, |masked| {
            let mut st = self.write()?;
            let (slot, change) = st.train(masked);
            st.result(py, slot, change)
        })?
    }

    /// Train raw lines in order; cluster id per line. Same result as a loop of `add_dict`
    /// (if the Python fallback raises, the lines before the failing one are trained).
    /// Threads mask every line and guess its cluster against the current state; this thread then
    /// commits the guesses in order, retraining lines whose guess an earlier line made stale.
    // stays attached (the Python fallback needs it); on GIL builds other Python
    // threads wait for the chunk. Detach around the Rust stages if that matters.
    fn add_many(&self, lines: Vec<Bound<'_, PyString>>) -> PyResult<Vec<u64>> {
        let m = self.masking.get();
        let py_only = m.is_some_and(|m| m.py_only);
        let strs: Vec<Option<&str>> = lines.iter().map(|l| l.to_str().ok().filter(|_| !py_only)).collect();
        let rust = m.and_then(|m| m.rust.as_ref()).map(|r| r.get());
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let blocks: Vec<&[Option<&str>]> = strs.chunks(BLOCK).collect();

        let mut st = self.write()?;
        st.d.begin_guesses();
        let d = &st.d;
        #[allow(clippy::type_complexity)]
        let done: Vec<(Vec<Option<Cow<'_, str>>>, Vec<Option<Guess>>)> = parallel(
            blocks.len(),
            threads,
            || (rust.map(|r| r.caches()), Vec::new()),
            |(caches, hints), b| {
                blocks[b]
                    .iter()
                    .map(|s| {
                        let masked = match (s, rust, caches.as_mut()) {
                            (Some(s), Some(r), Some(c)) => r.apply_with(s, c).map(|m| {
                                // Same bytes: keep the caller's line, no copy.
                                if std::ptr::eq(m.as_ptr(), s.as_ptr()) { Cow::Borrowed(*s) } else { Cow::Owned(m.to_string()) }
                            }),
                            (Some(s), _, _) => Some(Cow::Borrowed(*s)),
                            (None, _, _) => None,
                        };
                        let guess = masked.as_ref().and_then(|t| d.guess(t, hints));
                        (masked, guess)
                    })
                    .unzip()
            },
        );
        let (texts, mut guesses): (Vec<_>, Vec<_>) = done.into_iter().unzip();
        // Python fallback, in input order; stop at the first error. It can run any code, so not
        // under the lock; the state may change meanwhile, which voids the guesses.
        let mut err = None;
        if texts.iter().flatten().any(|t| t.is_none()) {
            drop(st);
            guesses.clear();
            let mut full: Vec<Vec<Cow<'_, str>>> = Vec::with_capacity(texts.len());
            'outer: for (b, block) in texts.into_iter().enumerate() {
                full.push(Vec::with_capacity(block.len()));
                for (j, t) in block.into_iter().enumerate() {
                    let t = match t {
                        Some(t) => t,
                        None => match self.mask_one_fallback(&lines[b * BLOCK + j]) {
                            Ok(t) => t,
                            Err(e) => {
                                err = Some(e);
                                break 'outer;
                            }
                        },
                    };
                    full[b].push(t);
                }
            }
            let full: Vec<&[Cow<'_, str>]> = full.iter().map(|b| &b[..]).collect();
            let ids = self.write()?.train_guessed(&full, guesses, threads);
            return err.map_or(Ok(ids), Err);
        }
        let full: Vec<Vec<Cow<'_, str>>> = texts.into_iter().map(|b| b.into_iter().flatten().collect()).collect();
        let full: Vec<&[Cow<'_, str>]> = full.iter().map(|b| &b[..]).collect();
        Ok(st.train_guessed(&full, guesses, threads))
    }

    /// A proxy for `id` exists: keep its values if it is evicted.
    fn watch(&self, id: u64) -> PyResult<()> {
        self.write()?.watched.insert(id);
        Ok(())
    }

    fn unwatch(&self, id: u64) -> PyResult<()> {
        let mut st = self.write()?;
        st.watched.remove(&id);
        st.grave.remove(&id);
        Ok(())
    }

    /// (size, template) a watched cluster had when it was evicted.
    fn grave(&self, id: u64) -> PyResult<Option<(u64, String)>> {
        Ok(self.read()?.grave.get(&id).cloned())
    }

    /// Train on an already-masked line.
    /// Returns (cluster_id, change_type, size, template, evicted) where `evicted`
    /// is (id, size, template) of a cluster evicted by this call, or None.
    fn add(&self, masked: &str) -> PyResult<(u64, &'static str, u64, String, Option<(u64, u64, String)>)> {
        let mut st = self.write()?;
        let (slot, change) = st.train(masked);
        let c = st.d.cluster_at(slot);
        let (size, template) = info(c);
        let evicted = st.d.evicted().map(|e| (e.id().get(), e.size(), e.template().to_string()));
        Ok((c.id().get(), change_str(change), size, template, evicted))
    }

    /// Match an already-masked line without training. Never touches the LRU.
    #[pyo3(name = "match", signature = (masked, full_search_strategy = "never"))]
    fn match_(&self, masked: &str, full_search_strategy: &str) -> PyResult<Option<u64>> {
        let s = search(full_search_strategy)?;
        Ok(self.read()?.d.find_with(masked, s).map(ClusterId::get))
    }

    /// (size, template) for a live cluster, else None. Never touches the LRU.
    fn cluster(&self, id: u64) -> PyResult<Option<ClusterInfo>> {
        Ok(self.read()?.cluster(id).map(info))
    }

    /// Live cluster ids in ascending order (Drain3's `id_to_cluster` insertion order).
    fn ids(&self) -> PyResult<Vec<u64>> {
        let mut ids: Vec<u64> = self.read()?.d.clusters().map(|c| c.id().get()).collect();
        ids.sort_unstable();
        Ok(ids)
    }

    /// Mark `id` most recently used (a Drain3 `cache[id]` read).
    fn touch(&self, id: u64) -> PyResult<()> {
        if let Some(id) = ClusterId::new(id) {
            self.write()?.d.touch(id);
        }
        Ok(())
    }

    /// Drain3's LRU after iterating `id_to_cluster.values()`: ascending id order.
    fn reset_lru(&self) -> PyResult<()> {
        self.write()?.d.reset_lru_to_id_order();
        Ok(())
    }

    /// Tokens exactly as training splits them (no masking).
    fn tokenize(&self, line: &str) -> PyResult<Vec<String>> {
        Ok(self.read()?.d.tokenize(line))
    }

    /// Drain3's `clusters_counter`: clusters ever created (eviction does not decrement).
    #[getter]
    fn counter(&self) -> PyResult<u64> {
        Ok(self.read()?.d.counter())
    }

    /// Prefix tree in Drain3's dict insertion order: (roots, nodes), see `tree_of`.
    fn tree(&self) -> PyResult<(Vec<(usize, u32)>, TreeNodes)> {
        let (_, roots, nodes, _, _) = miner::export(&self.read()?.d);
        Ok((roots, nodes))
    }

    /// Sum of cluster sizes (Drain3's `get_total_cluster_size`, without its LRU touches).
    fn total_size(&self) -> PyResult<u64> {
        Ok(self.read()?.d.clusters().map(Cluster::size).sum())
    }

    /// Full state for the snapshot writer, taken under one read lock.
    fn export(&self) -> PyResult<Export> {
        Ok(miner::export(&self.read()?.d))
    }

    /// Replace the whole state (snapshot reader). Keeps this miner's config: config wins
    /// over the snapshot. Nodes must be in Drain3 insertion order
    /// (preorder), so node index = creation order. The LRU is left in id order, which is
    /// what Drain3's load_state leaves.
    #[allow(clippy::type_complexity)]
    fn load(
        &self,
        py: Python<'_>,
        counter: u64,
        roots: Vec<(usize, u32)>,
        nodes: TreeNodes,
        clusters: Vec<(u64, u64, String)>,
    ) -> PyResult<()> {
        let cfg = self.read()?.d.config().clone();
        let built = py.detach(move || miner::load(cfg, counter, roots, nodes, clusters));
        let new = built.map_err(PyValueError::new_err)?;
        *self.write()? = State::new(new);
        Ok(())
    }

    fn __len__(&self) -> PyResult<usize> {
        Ok(self.read()?.d.len())
    }
}

#[pymodule(gil_used = false)]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Drain>()?;
    m.add_class::<mask::Masker>()?;
    Ok(())
}

// Multithreaded add_many allocates per masked line; macOS malloc contends across threads.
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

//! oxidrain._core: PyO3 binding over the vendored `drain3` crate.
//!
//! Per-line training and matching, cluster reads, LRU touch/reset.
//! The Python facade (`oxidrain.drain`, `oxidrain.template_miner`) builds Drain3's
//! public API on top of this. Masking is done outside the crate (`masking = []`).

mod mask;
mod miner;

use std::borrow::Cow;
use std::num::NonZeroUsize;
use std::ops::Deref;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};

use drain3::{Change, Config, Search};
use miner::{Miner, TreeNodes};
use pyo3::exceptions::{PyAssertionError, PyRuntimeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};
use rustc_hash::{FxHashMap, FxHashSet};

/// (size, template) of a cluster.
type ClusterInfo = (u64, String);
/// Full state for the snapshot codec: (counter, roots [(token_count, node)], nodes,
/// clusters [(id, size, template)] by ascending id, LRU-first ids or None if unbounded).
type Export = (u64, Vec<(usize, u32)>, TreeNodes, Vec<(u64, u64, String)>, Option<Vec<u64>>);

/// Miner state behind the lock: the crate miner plus binding-side caches.
struct State {
    d: Miner,
    /// Template str per live cluster id, so unchanged lines return a shared str (no copy).
    tcache: FxHashMap<u64, Py<PyString>>,
    /// Ids that have a live Python LogCluster proxy; their (size, template) is kept on eviction.
    watched: FxHashSet<u64>,
    grave: FxHashMap<u64, (u64, String)>,
}

impl Deref for State {
    type Target = Miner;
    fn deref(&self) -> &Miner {
        &self.d
    }
}

impl State {
    fn new(d: Miner) -> Self {
        Self { d, tcache: FxHashMap::default(), watched: FxHashSet::default(), grave: FxHashMap::default() }
    }

    /// Train and keep the caches right. Every training path goes through here or `train_split`.
    fn train(&mut self, masked: &str) -> (u64, Change) {
        let t = self.d.train(masked);
        self.after(t)
    }

    /// Tokenized lines, shards trained in parallel. No evictions happen on the parallel path;
    /// on the sequential fallback each line goes through `after`.
    fn train_batch(&mut self, items: &[(&str, &[(u32, u32)])], threads: usize) -> Vec<u64> {
        let mut out = Vec::with_capacity(items.len());
        let (res, evicted) = self.d.train_batch(items, threads);
        for (eid, e) in evicted {
            self.tcache.remove(&eid);
            if self.watched.contains(&eid) {
                self.grave.insert(eid, (e.size(), e.template().to_string()));
            }
        }
        for (id, change) in res {
            if !matches!(change, Change::Unchanged) {
                self.tcache.remove(&id);
            }
            out.push(id);
        }
        out
    }

    fn after(&mut self, t: (u64, Change)) -> (u64, Change) {
        let (id, change) = t;
        if !matches!(change, Change::Unchanged) {
            self.tcache.remove(&id);
        }
        if let Some((eid, e)) = self.d.evicted() {
            self.tcache.remove(&eid);
            if self.watched.contains(&eid) {
                self.grave.insert(eid, (e.size(), e.template().to_string()));
            }
        }
        (id, change)
    }

    fn template<'py>(&mut self, py: Python<'py>, id: u64) -> Bound<'py, PyString> {
        if let Some(t) = self.tcache.get(&id) {
            return t.bind(py).clone();
        }
        let c = self.d.cluster(id).expect("live cluster");
        let t = PyString::new(py, c.template());
        self.tcache.insert(id, t.clone().unbind());
        t
    }
}

fn change_str(change: Change) -> &'static str {
    match change {
        Change::Created => "cluster_created",
        Change::TemplateChanged => "cluster_template_changed",
        Change::Unchanged => "none",
    }
}

/// One block of `add_many` input, masked and tokenized by a worker. `texts[j]` is None when the
/// line needs the Python fallback; its tokens are `ranges[starts[j]..starts[j + 1]]`.
struct Block<'a> {
    texts: Vec<Option<Cow<'a, str>>>,
    starts: Vec<u32>,
    ranges: Vec<(u32, u32)>,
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
    /// Masked text for one raw line: Rust when it is exact, else the Python fallback.
    fn mask_one<'a>(&self, line: &'a Bound<'_, PyString>) -> PyResult<Cow<'a, str>> {
        let m = self.masking.get();
        if let Ok(s) = line.to_str() {
            match m {
                None => return Ok(Cow::Borrowed(s)),
                Some(m) if !m.py_only => match &m.rust {
                    None => return Ok(Cow::Borrowed(s)),
                    Some(r) => {
                        if let Some(x) = r.get().apply(s) {
                            return Ok(x);
                        }
                    }
                },
                _ => {}
            }
        }
        self.mask_one_fallback(line)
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
        let core = Miner::new(cfg).map_err(PyValueError::new_err)?;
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
        let masked = self.mask_one(line)?;
        let mut st = self.write()?;
        let (id, change) = st.train(&masked);
        let size = st.d.cluster(id).expect("live").size();
        let template = st.template(py, id);
        let count = st.d.len();
        drop(st);
        let d = PyDict::new(py);
        d.set_item(intern!(py, "change_type"), PyString::intern(py, change_str(change)))?;
        d.set_item(intern!(py, "cluster_id"), id)?;
        d.set_item(intern!(py, "cluster_size"), size)?;
        d.set_item(intern!(py, "template_mined"), template)?;
        d.set_item(intern!(py, "cluster_count"), count)?;
        Ok(d)
    }

    /// Train raw lines in order; cluster id per line. Same result as a loop of `add_dict`
    /// (if the Python fallback raises, the lines before the failing one are trained).
    /// Threads mask and tokenize all lines, the Python fallback runs here for lines Rust could
    /// not mask exactly, then shards train in parallel (`Miner::train_batch`). Scoped threads,
    /// no pool: fork-safe.
    // stays attached (the Python fallback needs it); on GIL builds other Python
    // threads wait for the chunk. Detach around the Rust stages if that matters.
    fn add_many(&self, lines: Vec<Bound<'_, PyString>>) -> PyResult<Vec<u64>> {
        let m = self.masking.get();
        let py_only = m.is_some_and(|m| m.py_only);
        let strs: Vec<Option<&str>> = lines.iter().map(|l| l.to_str().ok().filter(|_| !py_only)).collect();
        let rust = m.and_then(|m| m.rust.as_ref()).map(|r| r.get());
        let sp = self.read()?.splitter().clone();
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        const BLK: usize = 1024;
        let nblk = strs.len().div_ceil(BLK);
        let blocks: Vec<OnceLock<Block<'_>>> = (0..nblk).map(|_| OnceLock::new()).collect();
        let next = AtomicUsize::new(0);
        let work = || {
            let mut caches = None;
            loop {
                let b = next.fetch_add(1, Ordering::Relaxed);
                if b >= nblk {
                    break;
                }
                let part = &strs[b * BLK..(b * BLK + BLK).min(strs.len())];
                let mut blk = Block { texts: Vec::with_capacity(part.len()), starts: vec![0], ranges: Vec::new() };
                for s in part {
                    let masked = match (s, rust) {
                        (Some(s), Some(r)) => r.apply_with(s, caches.get_or_insert_with(|| r.caches())),
                        (Some(s), None) => Some(Cow::Borrowed(*s)),
                        (None, _) => None,
                    };
                    blk.texts.push(masked.map(|t| sp.split(t, &mut blk.ranges)));
                    blk.starts.push(blk.ranges.len() as u32);
                }
                let _ = blocks[b].set(blk);
            }
        };
        std::thread::scope(|sc| {
            for _ in 1..threads.min(nblk) {
                sc.spawn(work);
            }
            work();
        });
        let blocks: Vec<Block<'_>> = blocks.into_iter().map(|c| c.into_inner().expect("every block done")).collect();
        // Python fallback, in input order; stop at the first error.
        let mut fb: Vec<(Cow<'static, str>, Vec<(u32, u32)>)> = Vec::new();
        let mut err = None;
        'outer: for (b, blk) in blocks.iter().enumerate() {
            for (j, t) in blk.texts.iter().enumerate() {
                if t.is_none() {
                    match self.mask_one_fallback(&lines[b * BLK + j]) {
                        Ok(masked) => {
                            let mut r = Vec::new();
                            let text = sp.split(masked, &mut r);
                            fb.push((text, r));
                        }
                        Err(e) => {
                            err = Some((b * BLK + j, e));
                            break 'outer;
                        }
                    }
                }
            }
        }
        let n = err.as_ref().map_or(strs.len(), |e| e.0);
        let mut fbi = fb.iter();
        let mut items: Vec<(&str, &[(u32, u32)])> = Vec::with_capacity(n);
        for blk in &blocks {
            for (j, t) in blk.texts.iter().enumerate() {
                if items.len() == n {
                    break;
                }
                items.push(match t {
                    Some(t) => (t.as_ref(), &blk.ranges[blk.starts[j] as usize..blk.starts[j + 1] as usize]),
                    None => {
                        let (t, r) = fbi.next().expect("one per fallback line");
                        (t.as_ref(), r.as_slice())
                    }
                });
            }
        }
        let ids = self.write()?.train_batch(&items, threads);
        match err {
            Some((_, e)) => Err(e),
            None => Ok(ids),
        }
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
        let (id, change) = st.train(masked);
        let c = st.d.cluster(id).expect("trained cluster is live");
        let (size, template) = (c.size(), c.template().to_string());
        let evicted = st.d.evicted().map(|(eid, e)| (eid, e.size(), e.template().to_string()));
        Ok((id, change_str(change), size, template, evicted))
    }

    /// Match an already-masked line without training. Never touches the LRU.
    #[pyo3(name = "match", signature = (masked, full_search_strategy = "never"))]
    fn match_(&self, masked: &str, full_search_strategy: &str) -> PyResult<Option<u64>> {
        let s = search(full_search_strategy)?;
        Ok(self.read()?.find(masked, s))
    }

    /// (size, template) for a live cluster, else None. Never touches the LRU.
    fn cluster(&self, id: u64) -> PyResult<Option<ClusterInfo>> {
        Ok(self.read()?.cluster(id).map(|c| (c.size(), c.template().to_string())))
    }

    /// Live cluster ids in ascending order (Drain3's `id_to_cluster` insertion order).
    fn ids(&self) -> PyResult<Vec<u64>> {
        Ok(self.read()?.ids())
    }

    /// Mark `id` most recently used (a Drain3 `cache[id]` read).
    fn touch(&self, id: u64) -> PyResult<()> {
        self.write()?.d.touch(id);
        Ok(())
    }

    /// Drain3's LRU after iterating `id_to_cluster.values()`: ascending id order.
    fn reset_lru(&self) -> PyResult<()> {
        self.write()?.d.reset_lru();
        Ok(())
    }

    /// Tokens exactly as training splits them (no masking).
    fn tokenize(&self, line: &str) -> PyResult<Vec<String>> {
        Ok(self.read()?.tokenize(line))
    }

    /// Drain3's `clusters_counter`: clusters ever created (eviction does not decrement).
    #[getter]
    fn counter(&self) -> PyResult<u64> {
        Ok(self.read()?.counter())
    }

    /// Prefix tree in Drain3's dict insertion order: (roots, nodes), see `tree_of`.
    fn tree(&self) -> PyResult<(Vec<(usize, u32)>, TreeNodes)> {
        let (roots, nodes, _, _) = self.read()?.export();
        Ok((roots, nodes))
    }

    /// Sum of cluster sizes (Drain3's `get_total_cluster_size`, without its LRU touches).
    fn total_size(&self) -> PyResult<u64> {
        Ok(self.read()?.total_size())
    }

    /// Full state for the snapshot writer, taken under one read lock.
    fn export(&self) -> PyResult<Export> {
        let d = self.read()?;
        let (roots, nodes, clusters, lru_first) = d.export();
        Ok((d.counter(), roots, nodes, clusters, lru_first))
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
        let cfg = self.read()?.config().clone();
        let built = py.detach(move || Miner::load(cfg, counter, roots, nodes, clusters));
        let new = built.map_err(PyValueError::new_err)?;
        *self.write()? = State::new(new);
        Ok(())
    }

    fn __len__(&self) -> PyResult<usize> {
        Ok(self.read()?.len())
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

use std::fmt;
use std::num::NonZeroU64;

use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::config::{Config, Error, Search};
use crate::intern::{Interner, LineIds};
use crate::mask::Masker;
use crate::tokenize::{has_numbers, Prep, Separators, Tokens};

pub(crate) const NONE: u32 = u32::MAX;

/// Identifier of a cluster. Ids start at 1 and are never reused, matching
/// `logpai/Drain3`'s `cluster_id`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ClusterId(NonZeroU64);

impl ClusterId {
    /// Wrap a raw id. Returns `None` for 0.
    pub fn new(id: u64) -> Option<Self> {
        NonZeroU64::new(id).map(Self)
    }
    /// The raw id.
    pub fn get(self) -> u64 {
        self.0.get()
    }
}

impl fmt::Display for ClusterId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// A constant template token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Fixed {
    pub(crate) pos: u32,
    /// Byte length, checked before the id (no hashing for most mismatches).
    pub(crate) len: u32,
    pub(crate) id: u32,
    /// oxidrain: byte offset in the template text.
    pub(crate) off: u32,
}

/// Per-cluster summary kept inline in tree leaves so most candidates are
/// rejected without touching the cluster. Leaves are sorted by `nfixed`
/// descending, then `seq` ascending; `seq` is the insertion order Drain3
/// uses to break ties.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Entry {
    pub(crate) slot: u32,
    params: u32,
    nfixed: u32,
    /// Last constant token, compared first.
    probe: Fixed,
    pub(crate) seq: u64,
}

impl Entry {
    pub(crate) fn of(slot: u32, c: &Cluster) -> Self {
        Self {
            slot,
            params: c.param_count() as u32,
            nfixed: c.fixed.len() as u32,
            probe: c.fixed.last().copied().unwrap_or(Fixed {
                pos: 0,
                len: 0,
                id: 0,
                off: 0,
            }),
            seq: c.seq,
        }
    }
}

/// oxidrain: leaves at least this long get an [`Index`].
const INDEX_MIN: usize = 24;

/// oxidrain: slots of a leaf's clusters by constant token, keyed by `(position, token id)`.
pub(crate) type Index = FxHashMap<u64, SmallVec<[u32; 2]>>;

#[inline]
fn index_key(pos: u32, id: u32) -> u64 {
    u64::from(pos) << 32 | u64::from(id)
}

fn index_add(index: &mut Index, slot: u32, c: &Cluster) {
    for f in c.fixed.iter() {
        index.entry(index_key(f.pos, f.id)).or_default().push(slot);
    }
}

/// Insert keeping (nfixed desc, seq asc) order.
pub(crate) fn leaf_insert(leaf: &mut Vec<Entry>, e: Entry) {
    let at =
        leaf.partition_point(|x| x.nfixed > e.nfixed || (x.nfixed == e.nfixed && x.seq < e.seq));
    leaf.insert(at, e);
}

/// A log template and the number of lines trained into it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cluster {
    pub(crate) id: ClusterId,
    pub(crate) size: u64,
    /// Template tokens joined by single spaces.
    pub(crate) text: String,
    /// End offset of each token in `text`.
    pub(crate) ends: Box<[u32]>,
    /// Non-wildcard tokens (position and interned id), ascending position.
    pub(crate) fixed: Box<[Fixed]>,
    /// Tree leaf holding this cluster.
    pub(crate) leaf: u32,
    /// oxidrain: `Entry::seq` of its leaf entry.
    pub(crate) seq: u64,
    /// oxidrain: `Drain::epoch` when it was created, and when its template last changed.
    born: u64,
    changed: u64,
}

impl Cluster {
    pub(crate) fn build(
        id: ClusterId,
        size: u64,
        toks: impl IntoIterator<Item = impl AsRef<str>>,
        param: &str,
    ) -> Self {
        let mut text = String::new();
        let mut ends = Vec::new();
        let mut fixed = Vec::new();
        for (i, t) in toks.into_iter().enumerate() {
            let t = t.as_ref();
            if i > 0 {
                text.push(' ');
            }
            text.push_str(t);
            ends.push(text.len() as u32);
            if t != param {
                fixed.push(Fixed {
                    pos: i as u32,
                    len: t.len() as u32,
                    id: crate::intern::UNKNOWN,
                    off: (text.len() - t.len()) as u32,
                });
            }
        }
        Self {
            id,
            size,
            text,
            ends: ends.into_boxed_slice(),
            fixed: fixed.into_boxed_slice(),
            leaf: NONE,
            seq: 0,
            born: 0,
            changed: 0,
        }
    }

    /// Cluster id.
    pub fn id(&self) -> ClusterId {
        self.id
    }
    /// Number of lines trained into this cluster.
    pub fn size(&self) -> u64 {
        self.size
    }
    /// The template: tokens joined by single spaces, wildcards as `param_str`.
    pub fn template(&self) -> &str {
        &self.text
    }
    /// Number of tokens in the template.
    pub fn len(&self) -> usize {
        self.ends.len()
    }
    /// `true` for the template of an empty line.
    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }
    /// Token at position `i`.
    ///
    /// # Panics
    /// If `i >= self.len()`.
    #[inline]
    pub fn token(&self, i: usize) -> &str {
        let s = if i == 0 {
            0
        } else {
            self.ends[i - 1] as usize + 1
        };
        &self.text[s..self.ends[i] as usize]
    }
    /// Template tokens in order.
    pub fn tokens(&self) -> impl ExactSizeIterator<Item = &str> + '_ {
        (0..self.len()).map(move |i| self.token(i))
    }
    /// Whether position `i` is a wildcard.
    pub fn is_param(&self, i: usize) -> bool {
        i < self.len()
            && self
                .fixed
                .binary_search_by_key(&(i as u32), |f| f.pos)
                .is_err()
    }
    /// Number of wildcard positions.
    pub fn param_count(&self) -> usize {
        self.len() - self.fixed.len()
    }
}

impl fmt::Display for Cluster {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text)
    }
}

/// oxidrain: see [`Drain::guess`].
#[derive(Debug, Clone, Copy)]
pub struct Guess {
    slot: u32,
    leaf: u32,
    /// The node on the path where the line took the wildcard child for want of its own, or NONE,
    /// or MANY.
    missed: u32,
    epoch: u64,
}

const MANY: u32 = NONE - 1;

impl Guess {
    /// Slot of the cluster the line would join.
    pub fn slot(self) -> u32 {
        self.slot
    }
}

/// What training a line did to its cluster.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Change {
    /// A new cluster was created for the line.
    Created,
    /// The line joined a cluster and turned some of its tokens into wildcards.
    TemplateChanged,
    /// The line joined a cluster without changing its template.
    Unchanged,
}

/// Result of [`Drain::train`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Trained {
    /// The cluster the line was assigned to.
    pub cluster_id: ClusterId,
    /// What happened to that cluster.
    pub change: Change,
}

/// A variable part of a line, borrowed from the original (unmasked) line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Param<'a> {
    /// Original text.
    pub value: &'a str,
    /// Index into [`Config::masking`] when the value was replaced by a mask;
    /// `None` for a plain wildcard token.
    pub mask: Option<usize>,
}

/// Result of [`Drain::parse`]: the matching cluster and the line's parameters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Parsed<'a> {
    /// Matching cluster.
    pub cluster_id: ClusterId,
    /// Parameters in line order: every wildcard token, plus every masked value
    /// inside a constant token.
    pub params: Vec<Param<'a>>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct Node {
    /// oxidrain: by interned token id, so a line token is hashed once for tree and templates.
    pub(crate) children: FxHashMap<u32, u32>,
    pub(crate) wildcard: u32,
    pub(crate) clusters: Vec<Entry>,
    /// Slot of the last training match, tried first. Only a pruning hint: any
    /// slot (or a stale one) gives the same result.
    pub(crate) hint: u32,
    /// oxidrain: evicted cluster ids still listed in this leaf, as (seq, id).
    /// Drain3 keeps them until a new cluster is added to the same leaf.
    pub(crate) stale: Vec<(u64, u64)>,
    /// oxidrain: only for long leaves.
    pub(crate) index: Option<Box<Index>>,
    /// oxidrain: `Drain::epoch` when `clusters` last changed, and in which epoch before that.
    pub(crate) dirty: u64,
    pub(crate) dirty_before: u64,
    /// oxidrain: most constant tokens of a cluster added in epoch `dirty`.
    pub(crate) peak: u32,
    /// oxidrain: `Drain::epoch` when it last got a child.
    pub(crate) grown: u64,
}

impl Node {
    pub(crate) fn new() -> Self {
        Self {
            children: FxHashMap::default(),
            wildcard: NONE,
            clusters: Vec::new(),
            hint: NONE,
            stale: Vec::new(),
            index: None,
            dirty: 0,
            dirty_before: 0,
            peak: 0,
            grown: 0,
        }
    }
    /// oxidrain: note a change of `clusters`: one with `nfixed` constant tokens added, or one removed (0).
    fn touch(&mut self, epoch: u64, nfixed: usize) {
        if self.dirty != epoch {
            self.dirty_before = self.dirty;
            self.dirty = epoch;
            self.peak = 0;
        }
        self.peak = self.peak.max(nfixed as u32);
    }
    fn child_count(&self) -> usize {
        self.children.len() + usize::from(self.wildcard != NONE)
    }
}

/// oxidrain: root node by token count. A table for common counts; a map for the rest, so one
/// very long line does not allocate a slot per token count.
#[derive(Debug, Clone, Default)]
pub(crate) struct Roots {
    short: Vec<u32>,
    long: FxHashMap<usize, u32>,
}

impl Roots {
    const SHORT: usize = 256;

    #[inline]
    pub(crate) fn get(&self, tc: usize) -> Option<u32> {
        if tc < Self::SHORT {
            self.short.get(tc).copied().filter(|&n| n != NONE)
        } else {
            self.long.get(&tc).copied()
        }
    }

    /// Returns the previous root.
    pub(crate) fn insert(&mut self, tc: usize, node: u32) -> Option<u32> {
        if tc >= Self::SHORT {
            return self.long.insert(tc, node);
        }
        if self.short.len() <= tc {
            self.short.resize(tc + 1, NONE);
        }
        let old = std::mem::replace(&mut self.short[tc], node);
        (old != NONE).then_some(old)
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (usize, u32)> + '_ {
        let short = self.short.iter().copied().enumerate().filter(|&(_, n)| n != NONE);
        short.chain(self.long.iter().map(|(&tc, &n)| (tc, n)))
    }
}

/// Doubly linked recency list over cluster slots.
#[derive(Debug, Clone)]
pub(crate) struct Lru {
    pub(crate) prev: Vec<u32>,
    pub(crate) next: Vec<u32>,
    /// Most recently used.
    pub(crate) head: u32,
    /// Least recently used.
    pub(crate) tail: u32,
}

impl Lru {
    fn new() -> Self {
        Self {
            prev: Vec::new(),
            next: Vec::new(),
            head: NONE,
            tail: NONE,
        }
    }
    fn ensure(&mut self, slot: u32) {
        let need = slot as usize + 1;
        if self.prev.len() < need {
            self.prev.resize(need, NONE);
            self.next.resize(need, NONE);
        }
    }
    fn unlink(&mut self, s: u32) {
        let (p, n) = (self.prev[s as usize], self.next[s as usize]);
        if p != NONE {
            self.next[p as usize] = n;
        } else {
            self.head = n;
        }
        if n != NONE {
            self.prev[n as usize] = p;
        } else {
            self.tail = p;
        }
        self.prev[s as usize] = NONE;
        self.next[s as usize] = NONE;
    }
    pub(crate) fn push_front(&mut self, s: u32) {
        self.ensure(s);
        self.prev[s as usize] = NONE;
        self.next[s as usize] = self.head;
        if self.head != NONE {
            self.prev[self.head as usize] = s;
        } else {
            self.tail = s;
        }
        self.head = s;
    }
    fn touch(&mut self, s: u32) {
        if self.head != s {
            self.unlink(s);
            self.push_front(s);
        }
    }
}

/// A Drain log template miner.
///
/// [`train`](Self::train) clusters lines and generalizes templates;
/// [`find`](Self::find) and [`parse`](Self::parse) match lines against the
/// learned templates without changing them. Matching takes `&self`, so a
/// trained `Drain` can be shared across threads (`Arc<Drain>`) or behind a
/// `RwLock` while training continues.
///
/// ```
/// use drain3::{Change, Config, Drain};
///
/// let mut drain = Drain::new(Config::default())?;
/// drain.train("connected to 10.0.0.1");
/// let t = drain.train("connected to 10.0.0.2");
/// assert_eq!(t.change, Change::TemplateChanged);
/// assert_eq!(drain.cluster(t.cluster_id).unwrap().template(), "connected to <*>");
///
/// let parsed = drain.parse("connected to 192.168.1.9").unwrap();
/// assert_eq!(parsed.params[0].value, "192.168.1.9");
/// # Ok::<(), drain3::Error>(())
/// ```
#[derive(Clone)]
pub struct Drain {
    pub(crate) cfg: Config,
    pub(crate) masker: Option<Masker>,
    pub(crate) seps: Separators,
    pub(crate) max_node_depth: usize,
    /// Root node for each token count.
    pub(crate) roots: Roots,
    pub(crate) nodes: Vec<Node>,
    pub(crate) slots: Vec<Option<Cluster>>,
    pub(crate) free: Vec<u32>,
    /// Id to slot, kept only when clusters can be evicted (otherwise slot = id - 1).
    pub(crate) by_id: FxHashMap<u64, u32>,
    pub(crate) lru: Option<Lru>,
    pub(crate) interner: Interner,
    /// Leaf insertion counter (Drain3's leaf list order).
    pub(crate) seq: u64,
    pub(crate) counter: u64,
    pub(crate) live: usize,
    /// oxidrain: cluster evicted by the most recent `train*` call, if any.
    pub(crate) evicted: Option<Cluster>,
    /// oxidrain: ids are not 1..=n (unbounded state loaded with gaps), so use `by_id`.
    pub(crate) sparse: bool,
    /// oxidrain: 1 + number of `begin_guesses` calls; stamped on what training changes.
    pub(crate) epoch: u64,
    /// oxidrain: `epoch` when a tree node was last created.
    grown: u64,
}

impl fmt::Debug for Drain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Drain")
            .field("config", &self.cfg)
            .field("clusters", &self.live)
            .field("nodes", &self.nodes.len())
            .finish()
    }
}

/// Smallest `k` with `k / n >= th` in `f64`, the exact comparison Drain3 makes.
#[inline]
fn needed(n: usize, th: f64) -> usize {
    if n == 0 {
        return 0;
    }
    let nf = n as f64;
    let mut k = ((th * nf).ceil().max(0.0) as usize).min(n + 1);
    while k > 0 && ((k - 1) as f64 / nf) >= th {
        k -= 1;
    }
    while k <= n && (k as f64 / nf) < th {
        k += 1;
    }
    k
}

impl Drain {
    /// Create an empty miner. Fails on an invalid config or masking regex.
    pub fn new(cfg: Config) -> Result<Self, Error> {
        cfg.validate()?;
        let masker = Masker::new(&cfg.masking)?;
        let seps = Separators::new(&cfg.extra_delimiters);
        Ok(Self {
            max_node_depth: cfg.depth - 2,
            lru: cfg.max_clusters.map(|_| Lru::new()),
            cfg,
            masker,
            seps,
            roots: Roots::default(),
            nodes: Vec::new(),
            slots: Vec::new(),
            free: Vec::new(),
            by_id: FxHashMap::default(),
            interner: Interner::default(),
            seq: 0,
            counter: 0,
            live: 0,
            evicted: None,
            sparse: false,
            epoch: 1,
            grown: 0,
        })
    }

    /// The configuration.
    pub fn config(&self) -> &Config {
        &self.cfg
    }

    /// Number of clusters.
    pub fn len(&self) -> usize {
        self.live
    }

    /// `true` before any line is trained.
    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    /// Cluster by id; `None` if unknown or evicted.
    pub fn cluster(&self, id: ClusterId) -> Option<&Cluster> {
        let slot = self.slot_of(id)?;
        self.slots.get(slot as usize)?.as_ref()
    }

    /// All clusters. Ordered by id unless `max_clusters` evicted some.
    pub fn clusters(&self) -> impl Iterator<Item = &Cluster> + '_ {
        self.slots.iter().flatten()
    }

    /// Mask (when configured) and tokenize a line the way training does.
    /// Tokens borrow the masked line, so they are returned owned.
    pub fn tokenize(&self, line: &str) -> Vec<String> {
        let prep = Prep::new(line, self.masker.as_ref(), &self.seps, false);
        let mut toks = Tokens::new();
        self.seps.split(&prep.text, &mut toks);
        toks.iter().map(|t| t.to_string()).collect()
    }

    /// Train on one line: join the most similar cluster (generalizing its
    /// template) or create a new one. Same as Drain3's `add_log_message`.
    pub fn train(&mut self, line: &str) -> Trained {
        let prep = Prep::new(line, self.masker.as_ref(), &self.seps, false);
        let mut toks = Tokens::new();
        self.seps.split(&prep.text, &mut toks);
        let (slot, change) = self.train_tokens(&toks);
        Trained {
            cluster_id: self.slot_cluster(slot).id,
            change,
        }
    }

    /// oxidrain: [`train`](Self::train) returning the cluster's slot, for [`cluster_at`](Self::cluster_at).
    #[inline]
    pub fn train_slot(&mut self, line: &str) -> (u32, Change) {
        if self.masker.is_none() && self.seps.general.is_empty() {
            let mut toks = Tokens::new();
            self.seps.split(line, &mut toks);
            return self.train_tokens(&toks);
        }
        let prep = Prep::new(line, self.masker.as_ref(), &self.seps, false);
        let mut toks = Tokens::new();
        self.seps.split(&prep.text, &mut toks);
        self.train_tokens(&toks)
    }

    /// oxidrain: the live cluster in `slot`.
    ///
    /// # Panics
    /// If the slot is empty.
    #[inline]
    pub fn cluster_at(&self, slot: u32) -> &Cluster {
        self.slot_cluster(slot)
    }

    /// oxidrain: call before each round of [`guess`](Self::guess) calls.
    pub fn begin_guesses(&mut self) {
        self.epoch += 1;
    }

    /// oxidrain: read-only half of training, for many threads at once. `Some` when the line would
    /// join a cluster and leave its template alone. `hints` is scratch space for one thread.
    /// Apply with [`commit`](Self::commit), in line order.
    pub fn guess(&self, line: &str, hints: &mut Vec<u32>) -> Option<Guess> {
        let prep;
        let text = if self.masker.is_none() && self.seps.general.is_empty() {
            line
        } else {
            prep = Prep::new(line, self.masker.as_ref(), &self.seps, false);
            &prep.text
        };
        let mut toks = Tokens::new();
        self.seps.split(text, &mut toks);
        let mut line = LineIds::new(&toks);
        let (leaf, missed) = self.leaf(&mut line)?;
        let node = &self.nodes[leaf as usize];
        if hints.len() < self.nodes.len() {
            hints.resize(self.nodes.len(), NONE);
        }
        let hint = match hints[leaf as usize] {
            NONE => node.hint,
            h => h,
        };
        let (slot, sim) = self.best_train(leaf, hint, &mut line)?;
        hints[leaf as usize] = slot;
        let c = self.slot_cluster(slot);
        (sim == c.fixed.len()).then_some(Guess { slot, leaf, missed, epoch: self.epoch })
    }

    /// oxidrain: train a line on its guess, if training it now would certainly do what was guessed.
    /// `false` (and nothing done) if not: call `train` instead. Lines trained since the guess may
    /// have changed the tree and the leaf, but:
    /// - Nodes are never removed, so the path only changes if the node where the line took the
    ///   wildcard child has a new child since.
    /// - Templates only lose constant tokens, so the line still matches all of its cluster's, and
    ///   only a cluster with at least as many constant tokens could win instead.
    #[inline]
    pub fn commit(&mut self, g: Guess) -> bool {
        let grown = match g.missed {
            NONE => 0,
            MANY => self.grown,
            node => self.nodes[node as usize].grown,
        };
        let node = &self.nodes[g.leaf as usize];
        if grown >= g.epoch || (node.dirty >= g.epoch && !self.still_best(node, g)) {
            return false;
        }
        self.nodes[g.leaf as usize].hint = g.slot;
        self.evicted = None;
        self.slots[g.slot as usize].as_mut().expect("clean leaf").size += 1;
        if let Some(lru) = self.lru.as_mut() {
            lru.touch(g.slot);
        }
        true
    }

    /// Whether `g`'s cluster certainly still wins in its leaf, which changed since the guess.
    fn still_best(&self, node: &Node, g: Guess) -> bool {
        // The slot may have been emptied, or have a new cluster.
        let Some(c) = self.slots[g.slot as usize].as_ref().filter(|c| c.born < g.epoch) else {
            return false;
        };
        let nfixed = c.fixed.len() as u32;
        if c.changed < g.epoch && node.dirty_before < g.epoch && node.peak < nfixed {
            return true; // it beat every other cluster, and those that changed cannot reach it
        }
        // It has the most constant tokens of the leaf, which is sorted by their number.
        node.clusters[0].slot == g.slot
            && node.clusters.get(1).map_or(true, |e| e.nfixed < nfixed)
            && c.fixed.len() >= needed(c.len(), self.cfg.sim_threshold)
    }

    /// [`train`](Self::train), also returning the line's parameters against
    /// its (possibly updated) template.
    pub fn train_with_params<'a>(&mut self, line: &'a str) -> (Trained, Vec<Param<'a>>) {
        let prep = Prep::new(line, self.masker.as_ref(), &self.seps, true);
        let mut toks = Tokens::new();
        self.seps.split(&prep.text, &mut toks);
        let (slot, change) = self.train_tokens(&toks);
        let params = self.extract(slot, &toks, &prep);
        let t = Trained {
            cluster_id: self.slot_cluster(slot).id,
            change,
        };
        (t, params)
    }

    /// Cluster a line belongs to (all constant tokens equal), using tree
    /// search only. Never changes the miner. Same as Drain3's `match`.
    pub fn find(&self, line: &str) -> Option<ClusterId> {
        self.find_with(line, Search::Never)
    }

    /// [`find`](Self::find) with an explicit [`Search`] strategy.
    pub fn find_with(&self, line: &str, search: Search) -> Option<ClusterId> {
        let prep = Prep::new(line, self.masker.as_ref(), &self.seps, false);
        let mut toks = Tokens::new();
        self.seps.split(&prep.text, &mut toks);
        self.match_tokens(&toks, search)
            .map(|s| self.slot_cluster(s).id)
    }

    /// Match a line and extract its parameters, borrowed from `line`.
    pub fn parse<'a>(&self, line: &'a str) -> Option<Parsed<'a>> {
        self.parse_with(line, Search::Never)
    }

    /// [`parse`](Self::parse) with an explicit [`Search`] strategy.
    pub fn parse_with<'a>(&self, line: &'a str, search: Search) -> Option<Parsed<'a>> {
        let prep = Prep::new(line, self.masker.as_ref(), &self.seps, true);
        let mut toks = Tokens::new();
        self.seps.split(&prep.text, &mut toks);
        let slot = self.match_tokens(&toks, search)?;
        Some(Parsed {
            cluster_id: self.slot_cluster(slot).id,
            params: self.extract(slot, &toks, &prep),
        })
    }

    // ---- internals -------------------------------------------------------

    #[inline]
    fn slot_of(&self, id: ClusterId) -> Option<u32> {
        if self.lru.is_some() || self.sparse {
            self.by_id.get(&id.get()).copied()
        } else {
            u32::try_from(id.get() - 1).ok()
        }
    }

    #[inline]
    fn slot_cluster(&self, slot: u32) -> &Cluster {
        self.slots[slot as usize]
            .as_ref()
            .expect("live slot holds a cluster")
    }

    fn match_tokens(&self, toks: &[&str], search: Search) -> Option<u32> {
        let mut line = LineIds::new(toks);
        match search {
            Search::Never => self.tree_search(&mut line),
            Search::Fallback => self
                .tree_search(&mut line)
                .or_else(|| self.full_search(&mut line)),
            Search::Always => self.full_search(&mut line),
        }
    }

    fn train_tokens(&mut self, toks: &[&str]) -> (u32, Change) {
        self.evicted = None; // oxidrain
        let mut line = LineIds::new(toks);
        let found = self.leaf(&mut line).and_then(|(leaf, _)| {
            let best = self.best_train(leaf, self.nodes[leaf as usize].hint, &mut line)?;
            self.nodes[leaf as usize].hint = best.0;
            Some(best)
        });
        let Some((slot, sim)) = found else {
            return (self.create(toks), Change::Created);
        };
        let c = self.slots[slot as usize].as_mut().expect("live slot");
        c.size += 1;
        let same = sim == c.fixed.len();
        if !same {
            self.generalize(slot, &mut line);
        }
        if let Some(lru) = self.lru.as_mut() {
            lru.touch(slot);
        }
        (slot, if same { Change::Unchanged } else { Change::TemplateChanged })
    }

    fn extract<'a>(&self, slot: u32, toks: &[&str], prep: &Prep<'a>) -> Vec<Param<'a>> {
        let c = self.slot_cluster(slot);
        let mut out = Vec::with_capacity(c.param_count() + 2);
        let mut fi = 0;
        for (i, tok) in toks.iter().enumerate() {
            if fi < c.fixed.len() && c.fixed[fi].pos as usize == i {
                fi += 1;
                prep.masked_values(tok, |value, rule| {
                    out.push(Param {
                        value,
                        mask: Some(rule),
                    })
                });
            } else {
                out.push(Param {
                    value: prep.original(tok),
                    mask: None,
                });
            }
        }
        out
    }

    /// Generalize a cluster's template with a line that differs from it. Drain3's `create_template`.
    fn generalize(&mut self, slot: u32, line: &mut LineIds) {
        let c = self.slots[slot as usize].take().expect("live slot");
        self.leaf_remove(slot, &c);
        let keep: SmallVec<[bool; 48]> = c.fixed.iter().map(|f| line.eq(f, &self.interner)).collect();
        let param = self.cfg.param_str.as_str();
        let mut fi = 0;
        let new_toks: SmallVec<[&str; 48]> = (0..c.len())
            .map(|i| {
                if fi < c.fixed.len() && c.fixed[fi].pos as usize == i {
                    fi += 1;
                    if keep[fi - 1] {
                        return c.token(i);
                    }
                    self.interner.release(c.token(i));
                }
                param
            })
            .collect();
        let mut rebuilt = Cluster::build(c.id, c.size, new_toks, param);
        for (dst, (src, _)) in rebuilt
            .fixed
            .iter_mut()
            .zip(c.fixed.iter().zip(&keep).filter(|(_, &k)| k))
        {
            dst.id = src.id;
        }
        rebuilt.leaf = c.leaf;
        rebuilt.seq = c.seq;
        rebuilt.born = c.born;
        rebuilt.changed = self.epoch;
        self.slots[slot as usize] = Some(rebuilt);
        self.leaf_add(slot);
    }

    /// oxidrain: list the cluster in `slot` in its leaf, at its `seq`.
    fn leaf_add(&mut self, slot: u32) {
        let c = self.slots[slot as usize].as_ref().expect("live slot");
        let node = &mut self.nodes[c.leaf as usize];
        node.touch(self.epoch, c.fixed.len());
        leaf_insert(&mut node.clusters, Entry::of(slot, c));
        match &mut node.index {
            Some(index) => index_add(index, slot, c),
            None => Self::index_leaf(node, &self.slots),
        }
    }

    /// oxidrain: build the index of a leaf that has become long.
    pub(crate) fn index_leaf(node: &mut Node, slots: &[Option<Cluster>]) {
        if node.clusters.len() < INDEX_MIN {
            return;
        }
        let mut index = Box::<Index>::default();
        for e in &node.clusters {
            index_add(&mut index, e.slot, slots[e.slot as usize].as_ref().expect("live"));
        }
        node.index = Some(index);
    }

    /// oxidrain: undo `leaf_add` for `c`, which was in `slot`.
    fn leaf_remove(&mut self, slot: u32, c: &Cluster) {
        let node = &mut self.nodes[c.leaf as usize];
        node.touch(self.epoch, 0);
        let nfixed = c.fixed.len() as u32;
        let at = node.clusters.partition_point(|x| x.nfixed > nfixed || (x.nfixed == nfixed && x.seq < c.seq));
        debug_assert_eq!(node.clusters[at].slot, slot);
        node.clusters.remove(at);
        if let Some(index) = &mut node.index {
            for f in c.fixed.iter() {
                if let std::collections::hash_map::Entry::Occupied(mut o) = index.entry(index_key(f.pos, f.id)) {
                    o.get_mut().retain(|s| *s != slot);
                    if o.get().is_empty() {
                        o.remove();
                    }
                }
            }
        }
    }

    /// Intern a new cluster's constant tokens.
    pub(crate) fn intern(interner: &mut Interner, c: &mut Cluster) {
        for k in 0..c.fixed.len() {
            let id = interner.acquire(c.token(c.fixed[k].pos as usize));
            c.fixed[k].id = id;
        }
    }

    fn create(&mut self, toks: &[&str]) -> u32 {
        if let (Some(max), Some(_)) = (self.cfg.max_clusters, self.lru.as_ref()) {
            if self.live >= max.get() {
                self.evict_lru();
            }
        }
        self.counter += 1;
        let id = ClusterId(NonZeroU64::new(self.counter).expect("counter starts at 1"));
        let mut cluster = Cluster::build(id, 1, toks.iter().copied(), &self.cfg.param_str);
        Self::intern(&mut self.interner, &mut cluster);
        let slot = match self.free.pop() {
            Some(s) => s,
            None => {
                self.slots.push(None);
                (self.slots.len() - 1) as u32
            }
        };
        cluster.born = self.epoch;
        cluster.changed = self.epoch;
        cluster.seq = self.seq;
        self.seq += 1;
        cluster.leaf = self.find_or_make_leaf(toks);
        // oxidrain: Drain3 purges stale ids when it adds a cluster to a leaf.
        self.nodes[cluster.leaf as usize].stale.clear();
        self.slots[slot as usize] = Some(cluster);
        self.leaf_add(slot);
        self.live += 1;
        if let Some(lru) = self.lru.as_mut() {
            lru.push_front(slot);
        }
        if self.lru.is_some() || self.sparse {
            self.by_id.insert(id.get(), slot);
        }
        slot
    }

    fn evict_lru(&mut self) {
        let Some(lru) = self.lru.as_ref() else {
            return;
        };
        let slot = lru.tail;
        if slot == NONE {
            return;
        }
        self.evicted = Some(self.evict_slot(slot));
    }

    /// oxidrain: remove the cluster in `slot`. Its id stays listed as stale in its leaf
    /// (Drain3 drops evicted ids lazily).
    fn evict_slot(&mut self, slot: u32) -> Cluster {
        if let Some(lru) = self.lru.as_mut() {
            lru.unlink(slot);
        }
        let c = self.slots[slot as usize].take().expect("evicted slot is live");
        if c.leaf != NONE {
            self.leaf_remove(slot, &c);
            self.nodes[c.leaf as usize].stale.push((c.seq, c.id.get())); // oxidrain: keep as stale id
        }
        for f in c.fixed.iter() {
            self.interner.release(c.token(f.pos as usize));
        }
        self.by_id.remove(&c.id.get());
        self.free.push(slot);
        self.live -= 1;
        c
    }

    /// oxidrain: number of clusters ever created (Drain3's `clusters_counter`).
    pub fn counter(&self) -> u64 {
        self.counter
    }

    /// oxidrain: cluster evicted by the most recent `train*` call, if any.
    pub fn evicted(&self) -> Option<&Cluster> {
        self.evicted.as_ref()
    }

    /// oxidrain: mark `id` most recently used, as a Drain3 `cache[id]` read does.
    /// No-op without `max_clusters` or for unknown ids.
    pub fn touch(&mut self, id: ClusterId) {
        let Some(slot) = self.slot_of(id) else { return };
        if self.slots.get(slot as usize).map_or(true, |c| c.is_none()) {
            return;
        }
        if let Some(lru) = self.lru.as_mut() {
            lru.touch(slot);
        }
    }

    /// oxidrain: reorder the LRU so the lowest id is least and the highest id is
    /// most recently used. This is what Drain3 does whenever it iterates
    /// `id_to_cluster.values()` (`get_total_cluster_size`, `save_state`, `load_state`).
    pub fn reset_lru_to_id_order(&mut self) {
        let Some(lru) = self.lru.as_mut() else { return };
        let mut live: Vec<(u64, u32)> = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(s, c)| c.as_ref().map(|c| (c.id.get(), s as u32)))
            .collect();
        live.sort_unstable();
        lru.head = NONE;
        lru.tail = NONE;
        for (_, slot) in live {
            lru.push_front(slot);
        }
    }

    fn new_node(&mut self) -> u32 {
        self.grown = self.epoch; // oxidrain
        self.nodes.push(Node::new());
        (self.nodes.len() - 1) as u32
    }

    fn wildcard_child(&mut self, cur: u32) -> u32 {
        let w = self.nodes[cur as usize].wildcard;
        if w != NONE {
            return w;
        }
        let n = self.new_node();
        self.nodes[cur as usize].wildcard = n;
        self.nodes[cur as usize].grown = self.epoch; // oxidrain
        n
    }

    fn new_child(&mut self, cur: u32, tok: &str) -> u32 {
        if tok == self.cfg.param_str {
            return self.wildcard_child(cur);
        }
        let n = self.new_node();
        // oxidrain: never released, because tree nodes are never removed.
        let id = self.interner.acquire(tok);
        self.nodes[cur as usize].children.insert(id, n);
        self.nodes[cur as usize].grown = self.epoch;
        n
    }

    /// The tree walk of Drain3's `add_seq_to_prefix_tree`. Returns the leaf.
    fn find_or_make_leaf(&mut self, toks: &[&str]) -> u32 {
        let tc = toks.len();
        let mut cur = match self.roots.get(tc) {
            Some(r) => r,
            None => {
                let r = self.new_node();
                self.roots.insert(tc, r);
                r
            }
        };
        let max_children = self.cfg.max_children;
        for (i, tok) in toks.iter().enumerate() {
            let depth = i + 1;
            if depth >= self.max_node_depth || depth >= tc {
                break;
            }
            let node = &self.nodes[cur as usize];
            let wild = node.wildcard;
            let len = node.child_count();
            let existing = if *tok == self.cfg.param_str {
                (wild != NONE).then_some(wild)
            } else {
                node.children.get(&self.interner.get(tok)).copied()
            };
            cur = match existing {
                Some(n) => n,
                None if self.cfg.parametrize_numeric_tokens && has_numbers(tok) => {
                    self.wildcard_child(cur)
                }
                None => {
                    if wild != NONE {
                        if len < max_children {
                            self.new_child(cur, tok)
                        } else {
                            wild
                        }
                    } else if len + 1 < max_children {
                        self.new_child(cur, tok)
                    } else {
                        self.wildcard_child(cur)
                    }
                }
            };
        }
        cur
    }

    /// Drain3's `tree_search` at threshold 1 with wildcards counted.
    fn tree_search(&self, line: &mut LineIds) -> Option<u32> {
        let (leaf, _) = self.leaf(line)?;
        self.best_exact(&self.nodes[leaf as usize].clusters, line)
    }

    /// The tree walk of Drain3's `tree_search`: the line's leaf node, and (oxidrain) `Guess::missed`.
    #[inline]
    fn leaf(&self, line: &mut LineIds) -> Option<(u32, u32)> {
        let tc = line.toks.len();
        let mut cur = self.roots.get(tc)?;
        let mut missed = NONE;
        // The parameter token is never interned, so it takes the wildcard child, as it should.
        for i in 0..(self.max_node_depth - 1).min(tc.saturating_sub(1)) {
            let node = &self.nodes[cur as usize];
            cur = match node.children.get(&line.id(i, &self.interner)) {
                Some(&n) => n,
                None => {
                    missed = if missed == NONE { cur } else { MANY };
                    node.wildcard
                }
            };
            if cur == NONE {
                return None;
            }
        }
        Some((cur, missed))
    }

    /// Drain3's `get_clusters_ids_for_seq_len` + `fast_match` at threshold 1.
    fn full_search(&self, line: &mut LineIds) -> Option<u32> {
        let root = self.roots.get(line.toks.len())?;
        let mut all = Vec::new();
        self.collect(root, &mut all);
        // Drain3 order: leaves depth first, each in insertion order. Among
        // full matches the most wildcards wins, then the earliest.
        let mut best: Option<&Entry> = None;
        for e in &all {
            if best.is_some_and(|b| e.params <= b.params) {
                continue;
            }
            if self.full_match(e, line) {
                best = Some(e);
            }
        }
        best.map(|b| b.slot)
    }

    /// Clusters under `node` in Drain3's order: node first, then children in
    /// insertion order (node indices grow with insertion).
    fn collect(&self, node: u32, out: &mut Vec<Entry>) {
        let n = &self.nodes[node as usize];
        let start = out.len();
        out.extend_from_slice(&n.clusters);
        out[start..].sort_unstable_by_key(|e| e.seq);
        let mut kids: SmallVec<[u32; 16]> = n.children.values().copied().collect();
        if n.wildcard != NONE {
            kids.push(n.wildcard);
        }
        kids.sort_unstable();
        for k in kids {
            self.collect(k, out);
        }
    }

    /// Whether every constant token of `e` equals the line's token there.
    #[inline]
    fn full_match(&self, e: &Entry, line: &mut LineIds) -> bool {
        let nfixed = e.nfixed as usize;
        if nfixed == 0 {
            return true;
        }
        if !line.eq(&e.probe, &self.interner) {
            return false;
        }
        if nfixed == 1 {
            return true;
        }
        let c = self.slots[e.slot as usize]
            .as_ref()
            .expect("leaf entry is live");
        c.fixed[..nfixed - 1]
            .iter()
            .rev()
            .all(|f| line.eq(f, &self.interner))
    }

    /// Drain3's `fast_match` at threshold 1 with wildcards counted as
    /// matches: the full match with the most wildcards, ties to the earliest.
    /// Walks the leaf from the back (most wildcards first) and stops at the
    /// first full match once its group of equal wildcard count is done.
    #[inline]
    fn best_exact(&self, leaf: &[Entry], line: &mut LineIds) -> Option<u32> {
        let mut best: Option<&Entry> = None;
        for e in leaf.iter().rev() {
            if let Some(b) = best {
                if e.nfixed != b.nfixed {
                    break;
                }
            }
            // Within a group, later entries in this walk were inserted earlier.
            if self.full_match(e, line) {
                best = Some(e);
            }
        }
        best.map(|b| b.slot)
    }

    /// Drain3's `fast_match` for training: most matching constant tokens,
    /// ties to the most wildcards, then the earliest; `None` below the similarity threshold.
    /// Cluster `hint` is scored first to start with a high bar. Returns the slot and its number
    /// of matching constant tokens.
    #[inline]
    fn best_train(&self, leaf: u32, hint: u32, line: &mut LineIds) -> Option<(u32, usize)> {
        let node = &self.nodes[leaf as usize];
        let needed = needed(line.toks.len(), self.cfg.sim_threshold);
        let mut best = Best { slot: NONE, sim: 0, params: 0, seq: 0 };
        let hinted = self.slots.get(hint as usize).and_then(Option::as_ref);
        if let Some(c) = hinted.filter(|c| c.leaf == leaf) {
            let sim = score_text(c, line.toks, needed);
            if sim >= needed {
                best = Best { slot: hint, sim, params: c.param_count() as u32, seq: c.seq };
            }
        }
        if node.clusters.len() > 1 || best.slot == NONE {
            let indexed = node.index.as_ref().is_some_and(|ix| self.search_index(ix, node.clusters.len(), hint, line, needed, &mut best));
            if !indexed {
                self.search_leaf(&node.clusters, hint, line, needed, &mut best);
            }
        }
        (best.slot != NONE).then_some((best.slot, best.sim))
    }

    /// Improve `best` from every entry but `hint`. The leaf is sorted by constant-token count, so
    /// the walk stops once no remaining candidate can reach the best score.
    fn search_leaf(&self, leaf: &[Entry], hint: u32, line: &mut LineIds, needed: usize, best: &mut Best) {
        for e in leaf {
            let nfixed = e.nfixed as usize;
            if nfixed < best.sim.max(needed) {
                break;
            }
            let req = best.required(e.params, e.seq, needed);
            if nfixed < req || e.slot == hint {
                continue;
            }
            let sim = self.similarity(e, line, req);
            if sim >= req {
                *best = Best { slot: e.slot, sim, params: e.params, seq: e.seq };
            }
        }
    }

    /// oxidrain: like `search_leaf`, through the leaf's index. A cluster with `needed` equal
    /// tokens has at least one among any `len - needed + 1` positions, so only clusters listed
    /// under the line's rarest tokens can win. `false` (nothing done) if that would not be faster.
    fn search_index(&self, index: &Index, leaf_len: usize, hint: u32, line: &mut LineIds, needed: usize, best: &mut Best) -> bool {
        let tc = line.toks.len();
        if needed == 0 {
            return false;
        }
        if needed > tc {
            return true;
        }
        // A tie can still win, so the bar is the best score itself.
        let bar = needed.max(best.sim);
        let mut lists: SmallVec<[&[u32]; 48]> = (0..tc)
            .map(|i| match line.id(i, &self.interner) {
                crate::intern::UNKNOWN => &[],
                id => index.get(&index_key(i as u32, id)).map_or(&[][..], |l| &l[..]),
            })
            .collect();
        lists.sort_unstable_by_key(|l| l.len());
        lists.truncate(tc - bar + 1);
        if lists.iter().map(|l| l.len()).sum::<usize>() * 2 > leaf_len {
            return false;
        }
        for &slot in lists.iter().flat_map(|l| l.iter()) {
            if slot == hint || slot == best.slot {
                continue;
            }
            let c = self.slot_cluster(slot);
            let params = c.param_count() as u32;
            let req = best.required(params, c.seq, needed);
            let sim = score_ids(&c.fixed, line, &self.interner, req);
            if sim >= req {
                *best = Best { slot, sim, params, seq: c.seq };
            }
        }
        true
    }

    /// Matching constant tokens of `e`, exact when it is at least `req`
    /// (scoring stops early once `req` is out of reach).
    #[inline]
    fn similarity(&self, e: &Entry, line: &mut LineIds, req: usize) -> usize {
        let nfixed = e.nfixed as usize;
        if nfixed == 0 {
            return 0;
        }
        let sim = usize::from(line.eq(&e.probe, &self.interner));
        let remaining = nfixed - 1;
        if sim + remaining < req || remaining == 0 {
            return sim;
        }
        let c = self.slots[e.slot as usize]
            .as_ref()
            .expect("leaf entry is live");
        sim + score_ids(&c.fixed[..nfixed - 1], line, &self.interner, req.saturating_sub(sim))
    }
}

/// Best training candidate so far; `slot == NONE` if there is none.
struct Best {
    slot: u32,
    sim: usize,
    params: u32,
    seq: u64,
}

impl Best {
    /// Score a candidate needs to replace this one.
    #[inline]
    fn required(&self, params: u32, seq: u64, needed: usize) -> usize {
        let wins_tie = params > self.params || (params == self.params && seq < self.seq);
        if self.slot == NONE || wins_tie {
            self.sim.max(needed)
        } else {
            (self.sim + 1).max(needed)
        }
    }
}

/// Number of `fixed` tokens equal to the line's, exact when it is at least `req` (stops early once
/// `req` is out of reach). Back to front: leading tokens are shared by the tree path, so
/// mismatches show up sooner at the end.
#[inline]
fn score_ids(fixed: &[Fixed], line: &mut LineIds, interner: &Interner, req: usize) -> usize {
    let mut left = fixed.len();
    let mut sim = 0;
    for f in fixed.iter().rev() {
        if sim + left < req {
            break;
        }
        sim += usize::from(line.eq(f, interner));
        left -= 1;
    }
    sim
}

/// oxidrain: `score_ids` comparing text, which is cheaper than hashing the line's tokens when
/// most of them are equal.
#[inline]
fn score_text(c: &Cluster, toks: &[&str], req: usize) -> usize {
    let text = c.text.as_bytes();
    let mut left = c.fixed.len();
    let mut sim = 0;
    for f in c.fixed.iter().rev() {
        if sim + left < req {
            break;
        }
        let tok = toks[f.pos as usize].as_bytes();
        sim += usize::from(tok.len() == f.len as usize && same_bytes(tok, &text[f.off as usize..][..tok.len()]));
        left -= 1;
    }
    sim
}

/// oxidrain: `a == b` for equal lengths, inline for the short tokens logs are made of.
#[inline(always)]
fn same_bytes(a: &[u8], b: &[u8]) -> bool {
    let n = a.len();
    let w8 = |s: &[u8], i: usize| u64::from_le_bytes(s[i..i + 8].try_into().expect("8 bytes"));
    let w4 = |s: &[u8], i: usize| u32::from_le_bytes(s[i..i + 4].try_into().expect("4 bytes"));
    match n {
        0..=3 => a.iter().zip(b).all(|(x, y)| x == y),
        4..=7 => w4(a, 0) == w4(b, 0) && w4(a, n - 4) == w4(b, n - 4),
        8..=16 => w8(a, 0) == w8(b, 0) && w8(a, n - 8) == w8(b, n - 8),
        17..=32 => w8(a, 0) == w8(b, 0) && w8(a, 8) == w8(b, 8) && w8(a, n - 16) == w8(b, n - 16) && w8(a, n - 8) == w8(b, n - 8),
        _ => a == b,
    }
}

#[cfg(test)]
mod tests {
    use super::needed;
    use crate::{Config, Drain};

    #[test]
    fn interner_stays_bounded_under_eviction() {
        let mut d = Drain::new(Config {
            max_clusters: std::num::NonZeroUsize::new(4),
            ..Config::default()
        })
        .unwrap();
        for i in 0..10_000 {
            d.train(&format!("w{i}a w{i}b w{i}c"));
        }
        assert_eq!(d.len(), 4);
        // oxidrain: plus the tree's child tokens, at most max_children of them here.
        assert!(d.interner.len() <= 4 * 3 + 100, "{}", d.interner.len());
    }

    #[test]
    fn needed_matches_float_division() {
        for n in 1..200usize {
            for th in [0.0, 0.1, 0.2, 0.3, 0.39, 0.4, 0.5, 0.6, 0.7, 0.9, 1.0] {
                let k = needed(n, th);
                let ok = |k: usize| (k as f64 / n as f64) >= th;
                if k <= n {
                    assert!(ok(k), "n={n} th={th} k={k}");
                }
                if k > 0 {
                    assert!(!ok(k - 1), "n={n} th={th} k={k}");
                }
            }
        }
    }
}

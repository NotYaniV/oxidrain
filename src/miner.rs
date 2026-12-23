//! Sharded miner: one crate `Drain` per token count, with Drain3's global state
//! (cluster ids, `clusters_counter`, LRU, root order) kept here.
//!
//! Exact by construction: in Drain3 lines of different token counts never interact except
//! through the id counter, the LRU (with `max_clusters`) and `cluster_count`. Shards are
//! trained in parallel by `train_batch`, then merged in input order: `Created` events get
//! global ids in that order and LRU touches are replayed in that order. With `max_clusters`,
//! a batch whose creations would overflow the bound is undone (shard backups) and trained
//! sequentially, so eviction timing is Drain3's.

use std::borrow::Cow;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use drain3::{Change, Cluster, ClusterId, Config, Search, Snapshot, SnapshotCluster, SnapshotNode, Splitter, SNAPSHOT_VERSION};
use rustc_hash::FxHashMap;

/// (children [(token, node)], cluster ids incl. stale) per node, in creation order.
pub type TreeNodes = Vec<(Vec<(String, u32)>, Vec<u64>)>;
/// `train_batch` result: (global id, change) per line, evicted (global id, cluster).
pub type Batch = (Vec<(u64, Change)>, Vec<(u64, Cluster)>);

/// Global LRU over cluster ids: a doubly linked list in a map (0 = none).
#[derive(Clone, Default)]
struct Lru {
    links: FxHashMap<u64, (u64, u64)>, // id -> (newer, older)
    head: u64,                         // most recently used
    tail: u64,                         // least recently used
}

impl Lru {
    fn push_front(&mut self, id: u64) {
        self.links.insert(id, (0, self.head));
        if self.head != 0 {
            self.links.get_mut(&self.head).expect("head linked").0 = id;
        } else {
            self.tail = id;
        }
        self.head = id;
    }

    fn unlink(&mut self, id: u64) -> bool {
        let Some((newer, older)) = self.links.remove(&id) else { return false };
        match newer {
            0 => self.head = older,
            n => self.links.get_mut(&n).expect("linked").1 = older,
        }
        match older {
            0 => self.tail = newer,
            o => self.links.get_mut(&o).expect("linked").0 = newer,
        }
        true
    }

    fn touch(&mut self, id: u64) {
        if self.head != id && self.unlink(id) {
            self.push_front(id);
        }
    }

    fn pop_tail(&mut self) -> Option<u64> {
        let t = self.tail;
        (t != 0 && self.unlink(t)).then_some(t)
    }

    /// Ids from least to most recently used.
    fn lru_first(&self) -> Vec<u64> {
        let mut out = Vec::with_capacity(self.links.len());
        let mut cur = self.tail;
        while cur != 0 {
            out.push(cur);
            cur = self.links[&cur].0;
        }
        out
    }

    fn reset(&mut self, ascending: impl IntoIterator<Item = u64>) {
        *self = Self::default();
        for id in ascending {
            self.push_front(id);
        }
    }
}

#[derive(Clone)]
struct Shard {
    d: drain3::Drain,
    /// Global id of each local id (local ids are 1..; index = local - 1). Includes evicted ids,
    /// which can still be listed as stale in a leaf.
    // grows by 8 bytes per cluster ever created; prune with the crate's stale lists if it matters.
    l2g: Vec<u64>,
    has_root: bool,
}

pub struct Miner {
    cfg: Config,
    sp: Splitter,
    // by token count; a map, because an indexed table would cost ~1 KB per token of the longest line.
    shards: FxHashMap<usize, Shard>,
    roots: Vec<usize>, // token counts in Drain3 root insertion order
    g2l: FxHashMap<u64, (u32, u64)>,
    counter: u64,
    lru: Option<Lru>, // Some iff max_clusters
    evicted: Option<(u64, Cluster)>,
}

fn cid(id: u64) -> ClusterId {
    ClusterId::new(id).expect("cluster ids start at 1")
}

impl Miner {
    pub fn new(cfg: Config) -> Result<Self, String> {
        let probe = drain3::Drain::new(cfg.clone()).map_err(|e| e.to_string())?;
        Ok(Self {
            sp: probe.splitter(),
            lru: cfg.max_clusters.map(|_| Lru::default()),
            cfg,
            shards: FxHashMap::default(),
            roots: Vec::new(),
            g2l: FxHashMap::default(),
            counter: 0,
            evicted: None,
        })
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    pub fn splitter(&self) -> &Splitter {
        &self.sp
    }

    /// Shard config: no masking, and with a global bound shards keep the crate's LRU and id map
    /// (needed for `evict`) but never evict on their own.
    fn shard_cfg(&self) -> Config {
        Config {
            max_clusters: self.cfg.max_clusters.map(|_| NonZeroUsize::MAX),
            ..self.cfg.clone()
        }
    }

    fn ensure(&mut self, tc: usize) {
        if !self.shards.contains_key(&tc) {
            let d = drain3::Drain::new(self.shard_cfg()).expect("validated config");
            self.shards.insert(tc, Shard { d, l2g: Vec::new(), has_root: false });
        }
    }

    fn shard(&self, tc: usize) -> Option<&Shard> {
        self.shards.get(&tc)
    }

    pub fn len(&self) -> usize {
        self.g2l.len()
    }

    pub fn counter(&self) -> u64 {
        self.counter
    }

    pub fn tokenize(&self, line: &str) -> Vec<String> {
        let mut r = Vec::new();
        let text = self.sp.split(Cow::Borrowed(line), &mut r);
        r.iter().map(|&(a, b)| text[a as usize..b as usize].to_string()).collect()
    }

    pub fn cluster(&self, gid: u64) -> Option<&Cluster> {
        let &(tc, lid) = self.g2l.get(&gid)?;
        self.shard(tc as usize)?.d.cluster(cid(lid))
    }

    /// Live ids, ascending.
    pub fn ids(&self) -> Vec<u64> {
        let mut ids: Vec<u64> = self.g2l.keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    pub fn total_size(&self) -> u64 {
        self.shards.values().flat_map(|s| s.d.clusters()).map(Cluster::size).sum()
    }

    /// Cluster evicted by the last `train*` call: (global id, cluster).
    pub fn evicted(&self) -> Option<(u64, &Cluster)> {
        self.evicted.as_ref().map(|(g, c)| (*g, c))
    }

    pub fn touch(&mut self, gid: u64) {
        if self.g2l.contains_key(&gid) {
            if let Some(lru) = self.lru.as_mut() {
                lru.touch(gid);
            }
        }
    }

    pub fn reset_lru(&mut self) {
        let ids = self.ids();
        if let Some(lru) = self.lru.as_mut() {
            lru.reset(ids);
        }
    }

    pub fn train(&mut self, masked: &str) -> (u64, Change) {
        let mut r = Vec::new();
        let text = self.sp.split(Cow::Borrowed(masked), &mut r);
        self.train_split(&text, &r)
    }

    /// Train one tokenized line (ranges into `text`), Drain3 order: create, evict LRU, touch.
    pub fn train_split(&mut self, text: &str, ranges: &[(u32, u32)]) -> (u64, Change) {
        self.evicted = None;
        let tc = ranges.len();
        self.ensure(tc);
        let t = self.shards.get_mut(&tc).expect("ensured").d.train_split(text, ranges);
        let gid = self.record(tc, t.cluster_id.get(), t.change);
        if matches!(t.change, Change::Created) {
            let over = match (self.cfg.max_clusters, self.lru.as_mut()) {
                (Some(max), Some(lru)) if self.g2l.len() > max.get() => lru.pop_tail(),
                _ => None,
            };
            if let Some(victim) = over {
                let (vtc, vlid) = self.g2l.remove(&victim).expect("lru ids are live");
                let created = (vtc as usize == tc).then_some(t.cluster_id);
                let shard = self.shards.get_mut(&(vtc as usize)).expect("live shard");
                let c = shard.d.evict(cid(vlid), created).expect("victim is live");
                self.evicted = Some((victim, c));
            }
        }
        (gid, t.change)
    }

    /// Global bookkeeping for one trained line, in input order.
    fn record(&mut self, tc: usize, lid: u64, change: Change) -> u64 {
        let shard = self.shards.get_mut(&tc).expect("trained shard");
        if !matches!(change, Change::Created) {
            let gid = shard.l2g[(lid - 1) as usize];
            if let Some(lru) = self.lru.as_mut() {
                lru.touch(gid);
            }
            return gid;
        }
        self.counter += 1;
        let gid = self.counter;
        debug_assert_eq!(lid as usize, shard.l2g.len() + 1);
        shard.l2g.push(gid);
        if !shard.has_root {
            shard.has_root = true;
            self.roots.push(tc);
        }
        self.g2l.insert(gid, (tc as u32, lid));
        if let Some(lru) = self.lru.as_mut() {
            lru.push_front(gid);
        }
        gid
    }

    /// Train in order, collecting evictions.
    fn train_seq(&mut self, items: &[(&str, &[(u32, u32)])]) -> Batch {
        let mut ev = Vec::new();
        let out = items
            .iter()
            .map(|(t, r)| {
                let res = self.train_split(t, r);
                ev.extend(self.evicted.take());
                res
            })
            .collect();
        (out, ev)
    }

    /// Train tokenized lines, shards in parallel on `threads` threads; same result as calling
    /// `train_split` on each line in order. Returns (global id, change) per line and the
    /// clusters evicted on the way (global id, cluster).
    pub fn train_batch(&mut self, items: &[(&str, &[(u32, u32)])], threads: usize) -> Batch {
        self.evicted = None;
        let bound = self.cfg.max_clusters.map(NonZeroUsize::get);
        // At capacity every creation evicts: speculation would always be undone.
        if threads <= 1 || bound.is_some_and(|max| self.g2l.len() >= max) {
            return self.train_seq(items);
        }
        let mut groups: FxHashMap<usize, Vec<u32>> = FxHashMap::default();
        for (i, (_, r)) in items.iter().enumerate() {
            groups.entry(r.len()).or_default().push(i as u32);
        }
        if groups.len() <= 1 {
            return self.train_seq(items);
        }
        for &tc in groups.keys() {
            self.ensure(tc);
        }
        // A line creates at most one cluster, so a batch that fits in the free capacity cannot
        // overflow. Otherwise clone every touched shard for the undo below; O(state) per call.
        let backup: Option<Vec<(usize, Shard)>> = bound
            .is_some_and(|max| items.len() > max - self.g2l.len())
            .then(|| groups.keys().map(|&tc| (tc, self.shards[&tc].clone())).collect());
        // Parallel: each shard trains its lines in input order. Largest groups first.
        let mut jobs: Vec<(usize, &mut drain3::Drain, &[u32])> = self
            .shards
            .iter_mut()
            .filter_map(|(&tc, s)| groups.get(&tc).map(|g| (tc, &mut s.d, g.as_slice())))
            .collect();
        jobs.sort_unstable_by_key(|j| std::cmp::Reverse(j.2.len()));
        let jobs: Vec<Mutex<(usize, &mut drain3::Drain, &[u32], Vec<(u64, Change)>)>> =
            jobs.into_iter().map(|(tc, d, g)| Mutex::new((tc, d, g, Vec::with_capacity(g.len())))).collect();
        let next = AtomicUsize::new(0);
        std::thread::scope(|sc| {
            let run = || loop {
                let j = next.fetch_add(1, Ordering::Relaxed);
                let Some(job) = jobs.get(j) else { break };
                let mut job = job.lock().expect("job lock");
                let (_, d, g, out) = &mut *job;
                for &i in g.iter() {
                    let (t, r) = items[i as usize];
                    let tr = d.train_split(t, r);
                    out.push((tr.cluster_id.get(), tr.change));
                }
            };
            for _ in 1..threads.min(jobs.len()) {
                sc.spawn(run);
            }
            run();
        });
        let mut results: FxHashMap<usize, std::vec::IntoIter<(u64, Change)>> = jobs
            .into_iter()
            .map(|m| {
                let (tc, _, _, out) = m.into_inner().expect("job lock");
                (tc, out.into_iter())
            })
            .collect();
        if let (Some(max), Some(backup)) = (bound, backup) {
            let created: usize = results.values().map(|it| it.as_slice().iter().filter(|r| matches!(r.1, Change::Created)).count()).sum();
            if self.g2l.len() + created > max {
                // Evictions would interleave with training: undo and go sequential (exact).
                for (tc, s) in backup {
                    self.shards.insert(tc, s);
                }
                return self.train_seq(items);
            }
        }
        let out = items
            .iter()
            .map(|(_, r)| {
                let tc = r.len();
                let (lid, change) = results.get_mut(&tc).and_then(Iterator::next).expect("one result per line");
                (self.record(tc, lid, change), change)
            })
            .collect();
        (out, Vec::new())
    }

    pub fn find(&self, masked: &str, search: Search) -> Option<u64> {
        let mut r = Vec::new();
        let _ = self.sp.split(Cow::Borrowed(masked), &mut r);
        let s = self.shard(r.len())?;
        s.d.find_with(masked, search).map(|id| s.l2g[(id.get() - 1) as usize])
    }

    /// Drain3-order tree plus clusters [(id, size, template)] by ascending id, and the LRU
    /// (least recently used first) when bounded.
    #[allow(clippy::type_complexity)]
    pub fn export(&self) -> (Vec<(usize, u32)>, TreeNodes, Vec<(u64, u64, String)>, Option<Vec<u64>>) {
        let param = &self.cfg.param_str;
        let (mut roots, mut nodes, mut clusters) = (Vec::new(), TreeNodes::new(), Vec::new());
        for &tc in &self.roots {
            let s = self.shard(tc).expect("root shard");
            let snap = s.d.snapshot();
            let base = nodes.len() as u32;
            let g = |l: &u64| s.l2g[(*l - 1) as usize];
            roots.extend(snap.roots.iter().map(|&(tc, r)| (tc, r + base)));
            for n in snap.nodes {
                let mut kids: Vec<(String, u32)> = n.children.into_iter().map(|(t, i)| (t, i + base)).collect();
                if let Some(w) = n.wildcard {
                    kids.push((param.clone(), w + base));
                }
                kids.sort_unstable_by_key(|&(_, i)| i);
                nodes.push((kids, n.clusters.iter().map(g).collect()));
            }
            clusters.extend(snap.clusters.into_iter().map(|c| (g(&c.id), c.size, c.template)));
        }
        for s in self.shards.values().filter(|s| !s.has_root) {
            // orphan-only shard (no tree): clusters only
            clusters.extend(s.d.snapshot().clusters.into_iter().map(|c| (s.l2g[(c.id - 1) as usize], c.size, c.template)));
        }
        clusters.sort_unstable_by_key(|c| c.0);
        (roots, nodes, clusters, self.lru.as_ref().map(Lru::lru_first))
    }

    /// Rebuild from Drain3 state (snapshot reader): roots [(token count, node)], nodes in
    /// preorder, clusters [(id, size, template)]. LRU left in id order, like Drain3's load.
    pub fn load(cfg: Config, counter: u64, roots: Vec<(usize, u32)>, nodes: TreeNodes, clusters: Vec<(u64, u64, String)>) -> Result<Self, String> {
        let mut m = Self::new(cfg)?;
        m.counter = counter;
        let param = m.cfg.param_str.clone();
        // New ids are counter + 1..., so an id above the counter would be handed out twice.
        let listed = nodes.iter().flat_map(|n| n.1.iter().copied());
        if let Some(id) = clusters.iter().map(|c| c.0).chain(listed).find(|id| !(1..=counter).contains(id)) {
            return Err(format!("cluster id {id} is not in 1..={counter} (clusters_counter)"));
        }
        let n = clusters.len();
        let mut by_id: FxHashMap<u64, (u64, String)> = clusters.into_iter().map(|(id, s, t)| (id, (s, t))).collect();
        if by_id.len() != n {
            return Err("duplicate cluster id".into());
        }
        // Orphans (clusters in no leaf, e.g. under a jsonpickle-reserved token) by token count.
        let in_tree: rustc_hash::FxHashSet<u64> = nodes.iter().flat_map(|n| n.1.iter().copied()).collect();
        let mut orphans: FxHashMap<usize, Vec<u64>> = FxHashMap::default();
        for (&id, (_, t)) in &by_id {
            if !in_tree.contains(&id) {
                orphans.entry(token_count(t)).or_default().push(id);
            }
        }
        let mut seen_tc = rustc_hash::FxHashSet::default();
        for (tc, root) in roots {
            if !seen_tc.insert(tc) {
                return Err(format!("duplicate root for token count {tc}"));
            }
            // Collect the subtree (preorder) and renumber its nodes 0..
            let mut order = Vec::new();
            let mut stack = vec![root];
            while let Some(n) = stack.pop() {
                let node = nodes.get(n as usize).ok_or_else(|| format!("node {n} out of range"))?;
                if order.len() > nodes.len() {
                    return Err("tree has a cycle".into());
                }
                order.push(n);
                stack.extend(node.0.iter().rev().map(|&(_, c)| c));
            }
            let index: FxHashMap<u32, u32> = order.iter().enumerate().map(|(i, &n)| (n, i as u32)).collect();
            let mut ids: Vec<u64> = order.iter().flat_map(|&n| nodes[n as usize].1.iter().copied()).collect();
            ids.extend(orphans.remove(&tc).unwrap_or_default());
            ids.sort_unstable();
            ids.dedup();
            m.push_shard(tc, true, &ids, &mut by_id, |l2l| {
                let snodes = order
                    .iter()
                    .map(|&n| {
                        let (children, cl) = &nodes[n as usize];
                        let mut wildcard = None;
                        let mut kids = Vec::new();
                        for (tok, c) in children {
                            if *tok == param {
                                wildcard = Some(index[c]);
                            } else {
                                kids.push((tok.clone(), index[c]));
                            }
                        }
                        SnapshotNode { children: kids, wildcard, clusters: cl.iter().map(|g| l2l[g]).collect() }
                    })
                    .collect();
                (vec![(tc, 0)], snodes)
            })?;
            m.roots.push(tc);
        }
        // Orphans whose token count has no root.
        let mut rest: Vec<(usize, Vec<u64>)> = orphans.into_iter().collect();
        rest.sort_unstable();
        for (tc, mut ids) in rest {
            ids.sort_unstable();
            m.push_shard(tc, false, &ids, &mut by_id, |_| (Vec::new(), Vec::new()))?;
        }
        m.reset_lru();
        Ok(m)
    }

    #[allow(clippy::type_complexity)]
    fn push_shard(
        &mut self,
        tc: usize,
        has_root: bool,
        ids: &[u64],
        by_id: &mut FxHashMap<u64, (u64, String)>,
        tree: impl FnOnce(&FxHashMap<u64, u64>) -> (Vec<(usize, u32)>, Vec<SnapshotNode>),
    ) -> Result<(), String> {
        // Local ids 1..=k in global id order (live and stale alike).
        let l2l: FxHashMap<u64, u64> = ids.iter().enumerate().map(|(i, &g)| (g, i as u64 + 1)).collect();
        let (roots, nodes) = tree(&l2l);
        let mut clusters = Vec::new();
        for &g in ids {
            if let Some((size, template)) = by_id.remove(&g) {
                clusters.push(SnapshotCluster { id: l2l[&g], size, template });
                self.g2l.insert(g, (tc as u32, l2l[&g]));
            }
        }
        let snap = Snapshot { version: SNAPSHOT_VERSION, config: self.shard_cfg(), counter: ids.len() as u64, roots, nodes, clusters };
        let d = drain3::Drain::from_snapshot(snap).map_err(|e| e.to_string())?;
        self.shards.insert(tc, Shard { d, l2g: ids.to_vec(), has_root });
        Ok(())
    }
}

fn token_count(template: &str) -> usize {
    if template.is_empty() {
        0
    } else {
        template.split(' ').count()
    }
}

//! Drain3 state in and out of the crate miner, for the snapshot codec.

use drain3::{Config, Drain, Snapshot, SnapshotCluster, SnapshotNode, SNAPSHOT_VERSION};

/// (children [(token, node)], cluster ids incl. stale) per node, in creation order.
pub type TreeNodes = Vec<(Vec<(String, u32)>, Vec<u64>)>;
/// (counter, roots [(token count, node)] in insertion order, nodes, clusters
/// [(id, size, template)] by ascending id, LRU-first ids or None if unbounded).
pub type Export = (u64, Vec<(usize, u32)>, TreeNodes, Vec<(u64, u64, String)>, Option<Vec<u64>>);

pub fn export(d: &Drain) -> Export {
    let snap = d.snapshot();
    let param = &snap.config.param_str;
    // Nodes are numbered in creation order, so sorting by node restores Drain3's dict order.
    let mut roots = snap.roots;
    roots.sort_unstable_by_key(|r| r.1);
    let nodes = snap
        .nodes
        .into_iter()
        .map(|n| {
            let mut kids = n.children;
            kids.extend(n.wildcard.map(|w| (param.clone(), w)));
            kids.sort_unstable_by_key(|k| k.1);
            (kids, n.clusters)
        })
        .collect();
    let lru = d.config().max_clusters.map(|_| snap.clusters.iter().rev().map(|c| c.id).collect());
    let mut clusters: Vec<_> = snap.clusters.into_iter().map(|c| (c.id, c.size, c.template)).collect();
    clusters.sort_unstable_by_key(|c| c.0);
    (snap.counter, roots, nodes, clusters, lru)
}

/// Rebuild from Drain3 state (snapshot reader): roots [(token count, node)], nodes in preorder,
/// clusters [(id, size, template)]. LRU left in id order, like Drain3's load.
pub fn load(cfg: Config, counter: u64, roots: Vec<(usize, u32)>, nodes: TreeNodes, mut clusters: Vec<(u64, u64, String)>) -> Result<Drain, String> {
    clusters.sort_unstable_by_key(|c| c.0);
    let nodes = nodes
        .into_iter()
        .map(|(children, clusters)| {
            let (wild, children): (Vec<_>, Vec<_>) = children.into_iter().partition(|(tok, _)| *tok == cfg.param_str);
            SnapshotNode { children, wildcard: wild.first().map(|w| w.1), clusters }
        })
        .collect();
    let clusters = clusters.into_iter().map(|(id, size, template)| SnapshotCluster { id, size, template }).collect();
    let snap = Snapshot { version: SNAPSHOT_VERSION, config: cfg, counter, roots, nodes, clusters };
    let mut d = Drain::from_snapshot(snap).map_err(|e| e.to_string())?;
    d.reset_lru_to_id_order();
    Ok(d)
}

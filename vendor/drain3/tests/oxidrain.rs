//! oxidrain fork additions: LRU touch/reset, eviction reporting, orphans,
//! over-bound snapshots, Python `isdigit` routing.

use std::num::NonZeroUsize;

use drain3::{Change, ClusterId, Config, Drain};

fn bounded(n: usize) -> Drain {
    Drain::new(Config {
        max_clusters: NonZeroUsize::new(n),
        ..Config::default()
    })
    .unwrap()
}

fn id(n: u64) -> ClusterId {
    ClusterId::new(n).unwrap()
}

#[test]
fn touch_changes_eviction_victim() {
    let mut d = bounded(2);
    d.train("alpha one");
    d.train("beta two three");
    d.touch(id(1)); // 1 becomes MRU, so 2 is the LRU victim
    d.train("gamma four five six");
    assert!(d.cluster(id(1)).is_some());
    assert!(d.cluster(id(2)).is_none());
    assert_eq!(d.evicted().unwrap().id(), id(2));
}

#[test]
fn reset_lru_to_id_order_makes_lowest_id_the_victim() {
    let mut d = bounded(2);
    d.train("alpha one");
    d.train("beta two three");
    d.touch(id(1));
    d.reset_lru_to_id_order(); // back to: 1 least recent, 2 most recent
    d.train("gamma four five six");
    assert!(d.cluster(id(1)).is_none());
    assert!(d.cluster(id(2)).is_some());
}

#[test]
fn evicted_is_cleared_by_next_train() {
    let mut d = bounded(1);
    d.train("alpha one");
    d.train("beta two three");
    assert_eq!(d.evicted().unwrap().template(), "alpha one");
    let t = d.train("beta two three");
    assert_eq!(t.change, Change::Unchanged);
    assert!(d.evicted().is_none());
}

#[test]
fn orphan_cluster_loads_counts_and_evicts() {
    let mut d = bounded(3);
    d.train("alpha one");
    d.train("beta two three");
    let mut snap = d.snapshot();
    // Drop cluster 1 from every leaf: it becomes an orphan, as Drain3 produces
    // when a tree token equals a jsonpickle tag like `py/object`.
    for n in &mut snap.nodes {
        n.clusters.retain(|&c| c != 1);
    }
    let mut d = Drain::from_snapshot(snap).unwrap();
    assert_eq!(d.len(), 2);
    assert!(d.cluster(id(1)).is_some());
    assert_eq!(d.find("alpha one"), None); // unreachable through the tree
    d.reset_lru_to_id_order();
    d.train("gamma four five six");
    d.train("delta seven eight nine ten"); // evicts the orphan without panicking
    assert!(d.cluster(id(1)).is_none());
    assert_eq!(d.evicted().unwrap().id(), id(1));
}

#[test]
fn over_bound_snapshot_loads_and_never_grows() {
    let mut big = bounded(10);
    for i in 0..5 {
        big.train(&format!("line{i} {}", "x ".repeat(i + 1)));
    }
    let mut snap = big.snapshot();
    snap.config.max_clusters = NonZeroUsize::new(3);
    let mut d = Drain::from_snapshot(snap).unwrap();
    assert_eq!(d.len(), 5); // nothing deleted at load
    d.train("brand new template here");
    assert_eq!(d.len(), 5); // one in, one out
    assert!(d.evicted().is_some());
}

#[test]
fn numeric_routing_follows_python_isdigit() {
    // parametrize_numeric_tokens routes tokens with digits to the wildcard
    // child. At depth 4 only the first token routes, so it is the one varied.
    // '½' and 'Ⅻ' are numeric but not isdigit() in Python: they route by value.
    let shares = |a: &str, b: &str| {
        let mut d = Drain::new(Config::default()).unwrap(); // sim_th 0.4: same leaf => merge
        let x = d.train(a).cluster_id;
        let y = d.train(b).cluster_id;
        x == y
    };
    assert!(shares("² v end", "³ v end"), "superscripts are isdigit");
    assert!(shares("٣ v end", "٤ v end"), "Arabic-Indic digits are isdigit");
    assert!(!shares("½ v end", "¼ v end"), "fractions are not isdigit");
    assert!(!shares("Ⅻ v end", "Ⅺ v end"), "Roman numerals are not isdigit");
}

#[test]
fn stale_ids_stay_in_leaf_until_new_cluster_joins_it() {
    // depth 4: leaf = first token. Cluster 1 ("x a") and 2 ("x b b") share no leaf;
    // 3 ("y c c") evicts 1 (LRU), whose id must stay listed in leaf "x" (2 tokens).
    let mut d = bounded(2);
    d.train("x a");
    d.train("x b b");
    d.train("y c c");
    let leaf_ids = |d: &Drain| -> Vec<Vec<u64>> {
        d.snapshot().nodes.iter().map(|n| n.clusters.clone()).filter(|c| !c.is_empty()).collect()
    };
    assert!(leaf_ids(&d).contains(&vec![1]), "evicted id 1 kept as stale: {:?}", leaf_ids(&d));
    // A snapshot with stale ids round-trips.
    let d2 = Drain::from_snapshot(d.snapshot()).unwrap();
    assert_eq!(d2.snapshot(), d.snapshot());
    // New cluster into the same leaf purges the stale id.
    d.train("x z");
    assert!(leaf_ids(&d).contains(&vec![4]), "{:?}", leaf_ids(&d));
    assert!(!leaf_ids(&d).iter().any(|l| l.contains(&1)));
}

/// oxidrain: native throughput probe. `cargo test --release --test oxidrain -- --ignored --nocapture`
#[test]
#[ignore]
fn native_train_throughput() {
    let mut lines = Vec::new();
    for e in std::fs::read_dir("../../tests/parity/data").unwrap() {
        let p = e.unwrap().path();
        if p.extension().is_some_and(|x| x == "log") {
            let s = String::from_utf8_lossy(&std::fs::read(&p).unwrap()).into_owned();
            lines.extend(s.lines().map(str::to_owned));
        }
    }
    let lines: Vec<String> = std::iter::repeat_n(lines, 3).flatten().collect();
    let mut best = f64::MAX;
    let rounds: usize = std::env::var("ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
    for _ in 0..rounds {
        let mut d = drain3::Drain::new(drain3::Config::default()).unwrap();
        let t = std::time::Instant::now();
        for l in &lines {
            std::hint::black_box(d.train(l));
        }
        best = best.min(t.elapsed().as_secs_f64());
    }
    println!("native train: {} lines, {:.0} lines/s, {:.0} ns/line", lines.len(), lines.len() as f64 / best, best * 1e9 / lines.len() as f64);
}

/// Deterministic pseudo-random lines from a small vocabulary: many merges, creations and
/// evictions, and leaves long enough to be indexed.
fn noisy_lines(n: usize, vocab: u64, seed: u64) -> Vec<String> {
    let mut x = seed;
    let mut next = |m: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 11) % m
    };
    (0..n)
        .map(|_| {
            let len = 1 + next(5);
            let toks: Vec<String> = (0..len)
                .map(|i| match next(10) {
                    0 => "<*>".to_string(),
                    1 => format!("n{}", next(vocab)),
                    _ => format!("{}{}", (b'a' + (next(vocab) % 26) as u8) as char, "x".repeat((next(vocab) / 26 + i) as usize % 20)),
                })
                .collect();
            toks.join(" ")
        })
        .collect()
}

fn noisy_configs() -> Vec<Config> {
    let mut out = Vec::new();
    for (sim_threshold, depth, max_clusters) in
        [(0.4, 4, None), (0.7, 5, None), (0.0, 4, None), (1.0, 3, None), (0.5, 4, NonZeroUsize::new(40)), (0.9, 6, NonZeroUsize::new(300))]
    {
        out.push(Config { sim_threshold, depth, max_clusters, max_children: 12, ..Config::default() });
    }
    out
}

/// Guessing a block of lines against one state, then committing in order, equals training.
#[test]
fn guess_and_commit_equal_train() {
    let mut hits = 0;
    for (k, cfg) in noisy_configs().into_iter().enumerate() {
        let lines = noisy_lines(6000, 60, 99 + k as u64);
        let (mut a, mut b) = (Drain::new(cfg.clone()).unwrap(), Drain::new(cfg).unwrap());
        for block in lines.chunks(200) {
            let mut guesses = Vec::new();
            for (i, l) in block.iter().enumerate() {
                // A new round for some of the lines left: guesses of different ages are in use.
                if i % 60 == 0 {
                    b.begin_guesses();
                    let mut hints = Vec::new();
                    let to = if i == 60 { 130 } else { block.len() };
                    guesses.resize(block.len(), None);
                    for j in i..to {
                        guesses[j] = b.guess(&block[j], &mut hints);
                    }
                }
                let g = guesses[i];
                let t = a.train(l);
                let got = match g.filter(|&g| b.commit(g)) {
                    Some(g) => {
                        hits += 1;
                        (b.cluster_at(g.slot()).id(), Change::Unchanged)
                    }
                    None => {
                        let t = b.train(l);
                        (t.cluster_id, t.change)
                    }
                };
                assert_eq!((t.cluster_id, t.change), got, "config {k}: {l:?}");
            }
        }
        assert_eq!(a.snapshot(), b.snapshot(), "config {k}");
    }
    assert!(hits > 5000, "only {hits} guesses held");
}

/// Training equals a direct transcription of Drain3's `fast_match` over the whole leaf.
#[test]
fn best_match_equals_brute_force() {
    for (k, cfg) in noisy_configs().into_iter().enumerate() {
        let th = cfg.sim_threshold;
        let mut d = Drain::new(cfg).unwrap();
        let mut longest = 0;
        for l in noisy_lines(3000, 400, 7 + k as u64) {
            let toks: Vec<&str> = l.split(' ').collect();
            let snap = (d.counter() % 7 == 0).then(|| d.snapshot()); // slow, so sampled
            let t = d.train(&l);
            let Some(snap) = snap else { continue };
            let Some(&(_, root)) = snap.roots.iter().find(|r| r.0 == toks.len()) else { continue };
            let mut node = Some(root);
            for tok in &toks[..(snap.config.depth - 3).min(toks.len() - 1)] {
                let n = &snap.nodes[node.unwrap() as usize];
                node = n.children.iter().find(|c| c.0 == *tok).map(|c| c.1).or(n.wildcard);
                if node.is_none() {
                    break;
                }
            }
            let ids = node.map_or(&[][..], |n| &snap.nodes[n as usize].clusters[..]);
            longest = longest.max(ids.len());
            let (mut best, mut max_sim, mut max_params) = (None, -1.0, -1i64);
            for id in ids {
                let Some(c) = snap.clusters.iter().find(|c| c.id == *id) else { continue };
                let tpl: Vec<&str> = c.template.split(' ').collect();
                let params = tpl.iter().filter(|t| **t == "<*>").count() as i64;
                let same = tpl.iter().zip(&toks).filter(|(a, b)| **a != "<*>" && a == b).count();
                let sim = same as f64 / toks.len() as f64;
                if sim > max_sim || (sim == max_sim && params > max_params) {
                    (best, max_sim, max_params) = (Some(*id), sim, params);
                }
            }
            let expect = best.filter(|_| max_sim >= th);
            let got = (t.change != Change::Created).then_some(t.cluster_id.get());
            assert_eq!(got, expect, "config {k}: {l:?}");
        }
        if k == 1 {
            assert!(longest > 100, "leaves too short ({longest}) to use the index");
        }
    }
}

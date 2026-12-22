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

/// oxidrain: train_split on Splitter output equals train on the raw line.
#[test]
fn train_split_matches_train() {
    let cfg = drain3::Config { extra_delimiters: vec!["_".into(), "=".into()], ..drain3::Config::default() };
    let (mut a, mut b) = (drain3::Drain::new(cfg.clone()).unwrap(), drain3::Drain::new(cfg).unwrap());
    let sp = b.splitter();
    for l in ["a_b=c d 1", "a_b=c  d 2", "x\u{1c}y z", "", "   ", "a_b=c e 3", "é_ü x"] {
        let mut r = Vec::new();
        let text = sp.split(std::borrow::Cow::Borrowed(l), &mut r);
        let (ta, tb) = (a.train(l), b.train_split(&text, &r));
        assert_eq!((ta.cluster_id, ta.change), (tb.cluster_id, tb.change), "{l:?}");
    }
}

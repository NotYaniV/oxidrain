# Vendored from crates.io `drain3` 0.4.0 (Apache-2.0, Akshat Agarwal)

Source: https://crates.io/crates/drain3/0.4.0 (repo commit 9d5e8e8).
Modified by the oxidrain project. Every change is marked `oxidrain:` in the code.

- `src/drain.rs`: `Drain::counter()`, `Drain::evicted()`, `Drain::touch(id)`, `Drain::reset_lru_to_id_order()`;
  `evict_lru` tolerates orphan clusters (`leaf == NONE`).
- `src/snapshot.rs`: `from_snapshot` accepts orphan clusters and snapshots with more
  clusters than `max_clusters` (one eviction per new cluster afterwards).

Generic parts of these changes should be offered upstream.
- `src/pydigit.rs` (new, generated) + `src/tokenize.rs`: `has_numbers` uses Python `str.isdigit` semantics instead of `char::is_numeric` (1114 code points differed).
- Stale ids: evicted ids stay listed in their leaf (`Node::stale`) until a new cluster is added to that leaf, as Drain3 does; `snapshot()` emits them and `from_snapshot` accepts them.
- Unbounded state with id gaps (e.g. written by a bounded miner) loads in `sparse` mode, using the `by_id` map instead of `slot = id - 1`.
- `Drain::guess(line)` (read-only, for many threads) and `Drain::commit(guess)` (in line order): batch training. A guess that later lines may have changed is refused, and the caller trains the line with `train_slot`.
- `Drain::train_slot(line)` + `Drain::cluster_at(slot)`: train without building a result.
- Tree children are keyed by interned token id, and leaves with 24 or more clusters have an index by `(position, token id)`. The last matched cluster of a leaf is scored first, comparing text instead of ids.
- `src/tokenize.rs`: ASCII lines are split 64 bytes at a time.
- `roots` is a map from token count to node, in `Drain` and in `Snapshot` (`SNAPSHOT_VERSION` 2). It was a vector indexed by token count, so one long line or one crafted root allocated a slot for every smaller count.

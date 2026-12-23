# Changelog

## 0.1.2

Faster, with the same output. Measured on an Apple M3 with the first 52,000 to 200,000 lines of six full-size logs, against 0.1.1:

- `add_log_message` takes about half the time without masks, and a bit over a third with Drain3's example masks.
- `add_log_messages` is about twice as fast on average (1.2x to 2.5x; 12x on HealthApp without masks). It now matches lines on all cores and commits them in order, so logs whose lines have the same length gain too, and so do miners with `max_clusters`.
- One case got slower: a short batch of very mixed logs on a new miner without masks takes about 1.4 times as long as in 0.1.1. After 200,000 lines the two are about even.
- Masks: ASCII lines are scanned once for all masks, then small DFAs run only where a mask can match. Other lines work as before.
- Leaves with many clusters are searched through an index.
- Release wheels are built with profile-guided optimisation, and ARM macOS wheels are now tested before release.

## 0.1.1

- Snapshots whose cluster ids are zero, repeated or above `clusters_counter` are rejected. They used to load and then hand out ids twice.
- Very long lines take far less memory: a 0.4 MB line with 200,000 tokens costs 17 MB, down from 172 MB. The same change stops a tiny crafted snapshot from aborting the process.
- `OXIDRAIN_MAX_SNAPSHOT_BYTES` now also covers uncompressed snapshots, and its default is 256 MB instead of 4 GB.
- Out-of-range integers in a snapshot raise `ValueError`, not `OverflowError`.
- Faster small batches with `max_clusters`, when the batch fits in the remaining capacity.
- Wheels for 64-bit x86 Windows.
- The README reports median speedups on two machines instead of one machine's best runs.

## 0.1.0

First release.

- Drain3 0.9.11-compatible `TemplateMiner` with a Rust core.
- `add_log_messages` for multi-core batch training.
- Reads and writes Drain3 snapshots without `jsonpickle`.
- File, Redis, Kafka and in-memory persistence.
- `oxidrain.compat` to stand in for `drain3` inside dependencies.
- Wheels for Linux and macOS, Python 3.10 to 3.14 and free-threaded 3.14.

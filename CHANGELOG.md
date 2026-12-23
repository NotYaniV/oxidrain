# Changelog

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

# Changelog

## 0.1.0

First release.

- Drain3 0.9.11-compatible `TemplateMiner` with a Rust core.
- `add_log_messages` for multi-core batch training.
- Reads and writes Drain3 snapshots without `jsonpickle`.
- File, Redis, Kafka and in-memory persistence.
- `oxidrain.compat` to stand in for `drain3` inside dependencies.
- Wheels for Linux and macOS, Python 3.10 to 3.14 and free-threaded 3.14.

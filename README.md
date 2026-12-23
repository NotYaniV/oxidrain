# oxidrain

[![CI](https://github.com/NotYaniV/oxidrain/actions/workflows/ci.yml/badge.svg)](https://github.com/NotYaniV/oxidrain/actions/workflows/ci.yml)

**[Drain3](https://github.com/logpai/Drain3) log template mining with a Rust core. Same templates, up to 110x the throughput.**

It turns raw log lines into templates:

```text
user alice logged in from 10.0.0.1   ─┐
user bob logged in from 10.0.0.2     ─┴─►  user <*> logged in from <IP>
```

oxidrain is an unofficial, independent project. It keeps Drain3's Python API and is tested line by line against the real drain3 0.9.11.

> **Status: alpha.** The API may change before 1.0.

## Benchmarks

| Case | drain3 0.9.11 (lines/s) | oxidrain (lines/s) | Speedup |
|---|---:|---:|---:|
| Batch, no masks | 77k | 8.51M | **110x** |
| Batch, `examples/drain3.ini` masks | 34k | 2.30M | **68x** |
| Per line, no masks | 77k | 1.97M | 25x |
| Per line, `examples/drain3.ini` masks | 34k | 496k | 15x |
| Per line, in-memory persistence, saving on every change | 1.0k | 6.7k | 6.5x |

Apple M-series (4 performance + 4 efficiency cores), free-threaded Python 3.14, 96,000 lines: 16 [Loghub](https://github.com/logpai/loghub) samples of 2,000 lines, repeated three times. Best of 5 runs; the persistence row is a single run over 32,000 lines. `bench.py` prints the median and the range, so compare these figures with the top of its range.

- **Batch rows use every core.** Drain3 has no batch API, so its number there is its single-threaded per-line loop. The per-line rows compare one thread with one thread.
- Every number includes the Python call overhead.

Reproduce it with `sh scripts/fetch_loghub.sh`, `pip install drain3`, then `python bench/bench.py --runs 5`.

## Install

```sh
pip install oxidrain
```

There are wheels for Python 3.10 to 3.14 and free-threaded 3.14, on Linux and macOS (x86-64 and ARM). Anywhere else, pip builds from source and needs a [Rust toolchain](https://rustup.rs) (1.82+).

Redis and Kafka persistence are extras: `pip install "oxidrain[redis]"` or `"oxidrain[kafka]"`. There are no other runtime dependencies.

## Use

```python
from oxidrain import TemplateMiner
from oxidrain.masking import MaskingInstruction
from oxidrain.template_miner_config import TemplateMinerConfig

config = TemplateMinerConfig()
config.masking_instructions = [MaskingInstruction(r"\d{1,3}(?:\.\d{1,3}){3}", "IP")]
miner = TemplateMiner(config=config)

# The batch call returns one cluster id per line
miner.add_log_messages([
    "user alice logged in from 10.0.0.1",
    "user bob logged in from 10.0.0.2",
    "disk sda1 is 91% full",
])  # [1, 1, 2]

for cluster in miner.drain.clusters:
    print(cluster)
# ID=1     : size=2         : user <*> logged in from <IP>
# ID=2     : size=1         : disk sda1 is 91% full

miner.extract_parameters("user <*> logged in from <IP>", "user alice logged in from 10.0.0.1")
# [ExtractedParameter(value='alice', mask_name='*'), ExtractedParameter(value='10.0.0.1', mask_name='IP')]
```

`add_log_message`, `match`, `drain3.ini` files and the persistence handlers work as they do in Drain3.

## Migrate from Drain3

Change `drain3` to `oxidrain` in your imports. Existing snapshots load as they are, and drain3 can load the ones oxidrain writes.

If the import is inside a dependency you can't edit, alias it at startup, before anything imports `drain3`:

```python
import oxidrain.compat
oxidrain.compat.install()
```

## What "same templates" means

The parity suite runs real drain3 0.9.11 in a separate environment and compares every line. It covers 13 configurations on 16 Loghub datasets plus a file of synthetic edge cases, against three stacks (Python 3.10, 3.11 and 3.13, with old and current jsonpickle). It checks:

- cluster ids, sizes, change types and templates
- `match` under all three search strategies
- `extract_parameters` and `print_tree`
- eviction order under `max_clusters`
- snapshots written by either library and loaded by the other

## Differences from Drain3

- **Snapshots load without `jsonpickle`.** `jsonpickle.loads` can execute code from a crafted snapshot. oxidrain reads known fields only.
- **File snapshots are written atomically**, so a crash can't leave a truncated file. The Kafka handler flushes after each save.
- **Compressed and uncompressed snapshots are detected on load.** A `compress_state` mismatch no longer fails.
- **Nothing is evicted at load.** If a snapshot holds more clusters than `max_clusters`, you get a warning and all of them are kept. Each new cluster then evicts one old one.
- **`LogCluster` objects are read-only**, and `drain.root_node` is not exposed.
- **Subclass overrides of `Drain`'s algorithm methods are not called**, because the algorithm runs in Rust. Custom masking instructions work.
- **Lone surrogates** (invalid Unicode from `errors="surrogateescape"`) become U+FFFD in templates.
- **Digits added in recent Unicode versions** can route differently on a Python whose Unicode tables are older than version 16.

## Known limits

- A `TemplateMiner` can't be pickled or deep-copied yet. Use a snapshot to move state between processes.
- Training calls on one miner run one at a time. Threads can share a miner, but adding threads doesn't make training faster; use `add_log_messages` for that.
- Mask patterns that can't be translated to Rust exactly run in Python's `re`: same output, slower. `miner.masking_backend` tells you which one is active.
- A mask that backtracks badly, such as `(a+)+$`, can hang on a hostile line when it runs in Python's `re`, as it can in Drain3. Python can't interrupt it. If you don't control the log source, keep `miner.masking_backend` at `"rust"` and cap line length before mining. The Rust backend avoids most such hangs, but not all: a line that hits its backtrack limit is retried in Python.
- Snapshots over 256 MB (stored size or JSON text) are refused on load. Raise `OXIDRAIN_MAX_SNAPSHOT_BYTES` if yours are bigger.
- With `max_clusters`, a batch that would evict clusters trains on one thread to stay exact.
- Not tested on Windows yet.

## Develop

```sh
python -m venv .venv && . .venv/bin/activate
pip install maturin pytest
maturin develop --release
sh scripts/fetch_loghub.sh
pytest tests --ignore=tests/parity
```

The parity suite needs reference environments; see [tests/parity/README.md](https://github.com/NotYaniV/oxidrain/blob/main/tests/parity/README.md).

## Credits and licence

- [Drain3](https://github.com/logpai/Drain3) by IBM and contributors (MIT): the original library. The Python layer here is adapted from it.
- [drain3 crate](https://github.com/akshatagarwl/drain3) by Akshat Agarwal (Apache-2.0): the Rust algorithm this project builds on, vendored with [changes](https://github.com/NotYaniV/oxidrain/blob/main/vendor/drain3/MODIFIED.md).
- [Loghub](https://github.com/logpai/loghub): the test and benchmark logs, downloaded rather than redistributed.

oxidrain is licensed under Apache-2.0. Files adapted from Drain3 stay under MIT. See [NOTICE](https://github.com/NotYaniV/oxidrain/blob/main/NOTICE).

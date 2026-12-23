# oxidrain

[![CI](https://github.com/NotYaniV/oxidrain/actions/workflows/ci.yml/badge.svg)](https://github.com/NotYaniV/oxidrain/actions/workflows/ci.yml)

**[Drain3](https://github.com/logpai/Drain3) log template mining with a Rust core. Same templates, about 5x to 40x faster per line in [our benchmarks](#benchmarks).**

It turns raw log lines into templates:

```text
user alice logged in from 10.0.0.1   ─┐
user bob logged in from 10.0.0.2     ─┴─►  user <*> logged in from <IP>
```

oxidrain is an unofficial, independent project. It keeps Drain3's Python API, with a few [differences](#differences-from-drain3), and is tested line by line against the real drain3 0.9.11.

> **Status: alpha.** The API may change before 1.0.

## Benchmarks

Speedup over drain3 0.9.11. The gain depends on your logs, masks and hardware, so measure on your own data.

**Per line** compares one thread with one thread. **Batch** compares `add_log_messages`, which can use every core, with drain3's single-threaded loop, because drain3 has no batch API.

### Windows, five full-size logs (oxidrain 0.1.1)

Not measured again since. 0.1.2 is faster on macOS; how much of that carries over to Windows is not known yet.

| Config | Per line | Batch |
|---|---:|---:|
| No masks | 6.2x (5.8x to 7.0x) | 20x (18x to 22x) |
| Drain3's example `drain3.ini` | 10x (7.8x to 12x) | 49x (36x to 59x) |
| Loghub's tuned settings per dataset | 7.2x (5.1x to 9.5x) | 27x (19x to 40x) |

Each cell is the geometric mean, then the lowest and highest log. Ryzen 7 5800H (8 cores), Python 3.13, median of 3 runs on the first 52,000 to 60,000 lines of the Loghub-2.0 Apache, BGL, Hadoop, HPC and OpenSSH logs. Repeated per-line runs differed by less than 10%. Batch runs are short, and the slowest took up to 1.5 times as long as the fastest.

A sixth log, HealthApp, is left out as an outlier. Without masks, drain3 drops to about 3,700 lines/s there and oxidrain was 111x faster per line.

### Apple M3, mixed samples (oxidrain 0.1.2)

| Case | drain3 (lines/s) | oxidrain (lines/s) | Speedup |
|---|---:|---:|---:|
| Per line, no masks | 77k | 3.42M | 44x |
| Per line, Drain3's example `drain3.ini` | 34k | 1.31M | 39x |
| Per line, in-memory persistence, saving on every change | 1.0k | 6.6k | 6.5x |
| Batch, no masks | 77k | 5.79M | 75x |
| Batch, Drain3's example `drain3.ini` | 34k | 3.57M | 105x |

8 cores (4 performance, 4 efficiency), free-threaded Python 3.14, release build, median of 5 runs. The persistence row is a single run. The input is 16 [Loghub](https://github.com/logpai/loghub) samples of 2,000 lines, repeated three times. Release builds are optimised with a profile of these same samples. In a separate test, full-size logs that were not in the profile gained as much from that step as logs that were.

Batch mode is at its slowest on input like this: short, and full of templates the miner has not seen yet. Without masks, 0.1.1 was faster here (7.75M lines/s). On longer runs over full-size logs, 0.1.2 is the faster one.

Reproduce this table with `sh scripts/fetch_loghub.sh`, `pip install drain3`, then `python bench/bench.py --runs 5`. A source build without the profile step (`maturin build --release --pgo`) is about 10% slower.

## Install

```sh
pip install oxidrain
```

There are wheels for Python 3.10 to 3.14 and free-threaded 3.14, on Linux (glibc) and macOS, both x86-64 and ARM, and on 64-bit x86 Windows from 0.1.1. Anywhere else, pip builds from source and needs a [Rust toolchain](https://rustup.rs) (1.82+).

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

Change `drain3` to `oxidrain` in your imports. Drain3 0.9 snapshots load as they are, up to the [size limit](#known-limits), and drain3 0.9.11 can load the ones oxidrain writes.

If the import is inside a dependency you can't edit, alias it at startup, before anything imports `drain3`:

```python
import oxidrain.compat
oxidrain.compat.install()
```

## What "same templates" means

The parity suite runs real drain3 0.9.11 in a separate environment and compares every line. It covers 13 configurations on 16 Loghub datasets plus a file of synthetic edge cases, against three stacks (Python 3.10, 3.11 and 3.13, with old and current jsonpickle). It checks:

- cluster ids, sizes, change types and templates
- `match` under all three search strategies
- `print_tree`, and `extract_parameters` with Drain3's example masks
- eviction order under `max_clusters`
- snapshots written by either library and loaded by the other, under three of the configurations

A separate one-off run compared `add_log_message` results, batch cluster ids and final templates on 11 full-size Loghub-2.0 logs (6.6 million lines) under three configurations. It found no differences with 0.1.2 on macOS, or with 0.1.1 on Windows.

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
- A mask that backtracks badly, such as `(a+)+$`, can hang on a hostile line when it runs in Python's `re`, as it can in Drain3. Python can't interrupt it. If you don't control the log source, keep `miner.masking_backend` at `"rust"` and cap line length before mining. The Rust backend avoids many such hangs, but not all: a line that hits its backtrack limit is retried in Python.
- Snapshots over 256 MB (stored size or JSON text) are refused on load. Raise `OXIDRAIN_MAX_SNAPSHOT_BYTES` if yours are bigger.
- Batch mode matches lines on all cores, but lines that create or change a template are trained on one thread to stay exact. A new miner gains less until it has seen most templates.
- The parity suite runs on Linux only. CI runs the other tests on Linux, Windows and Intel macOS, and release builds also run them on ARM Linux and ARM macOS.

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

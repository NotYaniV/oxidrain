"""Honest throughput: drain3 0.9.11 vs oxidrain, same process, same preloaded list[str].

Every contestant pays its full Python call overhead. Best of --runs, except the persistence case:
one run, because drain3 needs about a minute for it. Not a parity test.
Requires drain3 installed next to oxidrain (bench only; parity runs in separate venvs).

    python bench/bench.py [--repeat 3] [--runs 3]
"""
import argparse
import logging
import pathlib
import platform
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
# Real logs only (scripts/fetch_loghub.sh); Edge_2k.log is synthetic.
DATA = sorted(p for p in (ROOT / "tests/parity/data").glob("*_2k.log") if p.name != "Edge_2k.log")
INI = ROOT / "tests/parity/drain3_example.ini"
logging.disable(logging.CRITICAL)


def load_lines(repeat):
    lines = []
    for p in DATA:
        lines += p.read_text(encoding="utf-8", errors="replace").splitlines()
    return lines * repeat


def miner(lib, masks, persist):
    tm = __import__(f"{lib}.template_miner", fromlist=["TemplateMiner"])
    cfgmod = __import__(f"{lib}.template_miner_config", fromlist=["TemplateMinerConfig"])
    mem = __import__(f"{lib}.memory_buffer_persistence", fromlist=["MemoryBufferPersistence"])
    cfg = cfgmod.TemplateMinerConfig()
    if masks:
        cfg.load(str(INI))
    cfg.profiling_enabled = False
    cfg.snapshot_compress_state = False
    return tm.TemplateMiner(mem.MemoryBufferPersistence() if persist else None, cfg)


def best(fn, runs):
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return min(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()
    lines = load_lines(args.repeat)
    persist_lines = load_lines(1)
    print(f"{platform.machine()} {platform.system()} Python {sys.version.split()[0]}; "
          f"{len(lines)} lines ({len(DATA)} Loghub-2k files x{args.repeat}), best of {args.runs}\n")
    print(f"oxidrain masking backend with example.ini: {miner('oxidrain', True, False).masking_backend}\n")
    print(f"{'case':44} {'drain3 l/s':>12} {'oxidrain l/s':>12} {'speedup':>8}")
    base = {}  # drain3 has no batch API, so its per-line rate is the baseline for both
    for label, masks, persist, data in [
        ("no masks", False, False, lines),
        ("example.ini masks", True, False, lines),
        ("no masks + persistence (save per change)", False, True, persist_lines),
        ("no masks, oxidrain add_log_messages", False, None, lines),
        ("example.ini masks, oxidrain add_log_messages", True, None, lines),
    ]:
        rates = []
        for lib in ("drain3", "oxidrain"):
            key = (masks, bool(persist))
            if lib == "drain3" and key in base:
                rates.append(base[key])
                continue
            def run():
                m = miner(lib, masks, bool(persist))
                if persist is None and lib == "oxidrain":  # batch API; drain3 has none, so it loops
                    m.add_log_messages(data)
                    return
                add = m.add_log_message
                for line in data:
                    add(line)
            rates.append(len(data) / best(run, 1 if persist else args.runs))
            if lib == "drain3":
                base[key] = rates[0]
        print(f"{label:44} {rates[0]:12,.0f} {rates[1]:12,.0f} {rates[1] / rates[0]:7.1f}x")

    from oxidrain import _core
    def core():
        add = _core.Drain().add
        for line in lines:
            add(line)
    print(f"\n{'oxidrain _core.Drain.add (no facade)':44} {'':12} {len(lines) / best(core, args.runs):12,.0f}")


if __name__ == "__main__":
    main()

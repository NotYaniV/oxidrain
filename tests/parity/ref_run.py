"""Reference side of the parity harness. Runs inside a .ref/<stack> venv with drain3==0.9.11.

Never imports oxidrain. Reads a JSON job on stdin, writes a JSON result on stdout.
Job: {"files": [...], "configs": {name: {...}}}. Each config holds TemplateMinerConfig
fields plus "persist": true (attach MemoryBufferPersistence, so Drain3's save_state runs
on every change and resets the LRU), "ini": path (loaded first),
"extract": true (also compare extract_parameters per line).
"""
import io
import json
import logging
import sys

from drain3 import TemplateMiner
from drain3.memory_buffer_persistence import MemoryBufferPersistence
from drain3.template_miner_config import TemplateMinerConfig

logging.disable(logging.CRITICAL)
STRATEGIES = ("never", "fallback", "always")


def read_lines(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return [line.rstrip("\n") for line in f]


def run(lines, cfg):
    tmc = TemplateMinerConfig()  # explicit: never read drain3.ini from CWD
    if "ini" in cfg:
        tmc.load(cfg["ini"])
    tmc.profiling_enabled = False  # its reports would print to stdout; no effect on mining
    for k, v in cfg.items():
        if k not in ("persist", "ini", "extract"):
            setattr(tmc, k, v)
    handler = MemoryBufferPersistence() if cfg.get("persist") else None
    miner = TemplateMiner(handler, tmc)
    adds = []
    for line in lines:
        r = miner.add_log_message(line)
        adds.append([r["cluster_id"], r["change_type"], r["cluster_size"], r["template_mined"], r["cluster_count"]])
    matches = {}
    for s in STRATEGIES:
        out = []
        for line in lines:
            c = miner.match(line, s)
            out.append(None if c is None else c.cluster_id)
        matches[s] = out
    result = {"adds": adds, "matches": matches}
    if cfg.get("extract"):
        result["extract"] = [
            None if ps is None else [list(p) for p in ps]
            for ps in (miner.extract_parameters(a[3], line) for a, line in zip(adds, lines))
        ]
    drain = miner.drain
    max_len = max((len(drain.get_content_as_tokens(line)) for line in lines), default=0)
    result["ids_for_len"] = [drain.get_clusters_ids_for_seq_len(n) for n in range(max_len + 1)]
    result["counter"] = drain.clusters_counter
    buf = io.StringIO()
    drain.print_tree(buf, max_clusters=5)  # touches the LRU, so last
    result["tree"] = buf.getvalue()
    return result


def main():
    job = json.load(sys.stdin)
    files = {p: read_lines(p) for p in job["files"]}
    result = {name: {p: run(lines, cfg) for p, lines in files.items()} for name, cfg in job["configs"].items()}
    json.dump(result, sys.stdout)


if __name__ == "__main__":
    main()

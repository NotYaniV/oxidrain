"""Differential parity: oxidrain core vs real drain3 0.9.11 on Loghub-2k.

Reference runs in a separate venv (.ref/<stack>, see tests/parity/README.md), never in
this process. Default stack r1; set OXIDRAIN_PARITY_STACKS=r1,r2,r3 for all.
"""
import io
import json
import os
import pathlib
import subprocess

import pytest

from oxidrain import TemplateMiner
from oxidrain.memory_buffer_persistence import MemoryBufferPersistence
from oxidrain.template_miner_config import TemplateMinerConfig

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parent.parent
DATA = sorted((HERE / "data").glob("*_2k.log"))
STACKS = os.environ.get("OXIDRAIN_PARITY_STACKS", "r1").split(",")
STRATEGIES = ("never", "fallback", "always")

CONFIGS = {
    "default": {},
    "sim07": {"drain_sim_th": 0.7},
    "depth3": {"drain_depth": 3},
    "depth6": {"drain_depth": 6},
    "max_children3": {"drain_max_children": 3},
    "no_numeric": {"parametrize_numeric_tokens": False},
    "delims": {"drain_extra_delimiters": ["_", "=", "::"]},
    "lru50": {"drain_max_clusters": 50},
    "lru50_persist": {"drain_max_clusters": 50, "persist": True},
    "lru8_persist_depth3": {"drain_max_clusters": 8, "drain_depth": 3, "persist": True},
    "lru8": {"drain_max_clusters": 8},
    # Drain3's examples/drain3.ini: lookbehind masks, <: :> affixes, "_" delimiter, max_clusters=1024
    "example_ini": {"ini": str(HERE / "drain3_example.ini"), "extract": True},
    "example_ini_lru16": {"ini": str(HERE / "drain3_example.ini"), "drain_max_clusters": 16, "extract": True},
}

def read_lines(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return [line.rstrip("\n") for line in f]


def ours(lines, cfg):
    tmc = TemplateMinerConfig()
    if "ini" in cfg:
        tmc.load(cfg["ini"])
    tmc.profiling_enabled = False
    for k, v in cfg.items():
        if k not in ("ini", "extract", "persist"):
            setattr(tmc, k, v)
    miner = TemplateMiner(MemoryBufferPersistence() if cfg.get("persist") else None, tmc)
    adds = []
    for line in lines:
        r = miner.add_log_message(line)
        adds.append([r["cluster_id"], r["change_type"], r["cluster_size"], r["template_mined"], r["cluster_count"]])
    matches = {}
    for s in STRATEGIES:
        matches[s] = [None if c is None else c.cluster_id for c in (miner.match(line, s) for line in lines)]
    result = {"adds": adds, "matches": matches}
    if not cfg.get("persist"):  # oxidrain batch API: same ids as the per-line loop
        result["batch"] = TemplateMiner(None, tmc).add_log_messages(lines)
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
    drain.print_tree(buf, max_clusters=5)
    result["tree"] = buf.getvalue()
    return result


@pytest.fixture(scope="module", params=STACKS)
def reference(request):
    py = ROOT / ".ref" / request.param / "bin" / "python"
    if not py.exists():
        pytest.skip(f"reference venv {py} missing; see tests/parity/README.md")
    if not DATA:
        pytest.skip("no datasets; see tests/parity/README.md")
    job = {"files": [str(p) for p in DATA], "configs": CONFIGS}
    out = subprocess.run(
        [str(py), "-I", str(HERE / "ref_run.py")],
        input=json.dumps(job), capture_output=True, text=True, check=True,
    )
    return json.loads(out.stdout)


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i, x, y
    return None


@pytest.mark.parametrize("config", CONFIGS)
def test_parity(reference, config):
    failures = []
    for path in DATA:
        lines = read_lines(path)
        ref = reference[config][str(path)]
        got = ours(lines, CONFIGS[config])
        pairs = [("add", ref["adds"], got["adds"])]
        pairs += [(f"match[{s}]", ref["matches"][s], got["matches"][s]) for s in STRATEGIES]
        if "batch" in got:
            pairs.append(("add_log_messages", [a[0] for a in ref["adds"]], got["batch"]))
        for key in ("extract", "ids_for_len"):
            if key in got:
                pairs.append((key, ref[key], got[key]))
        if "tree" in got:
            pairs.append(("print_tree", ref["tree"].splitlines(), got["tree"].splitlines()))
            pairs.append(("clusters_counter", [ref["counter"]], [got["counter"]]))
        for kind, a, b in pairs:
            if len(a) != len(b):
                failures.append(f"{path.name} {kind}: length {len(a)} != {len(b)}")
                continue
            d = first_diff(a, b)
            if d:
                n = sum(x != y for x, y in zip(a, b))
                i, x, y = d
                src = lines[i] if kind in ("add", "extract") or kind.startswith("match") else ""
                failures.append(f"{path.name} {kind}: {n} diffs, first at index {i}\n  ref: {x!r}\n  got: {y!r}\n  line: {src!r}")
    assert not failures, "\n".join(failures)

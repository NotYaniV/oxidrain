"""Reference side of snapshot interop. Runs in a .ref/<stack> venv with drain3==0.9.11.

stdin: list of jobs {"config", "lines", "action": "write"|"continue", "state": b64?}
stdout: list of results. "write" trains `lines` with MemoryBufferPersistence and returns
the saved state; "continue" loads `state` and trains `lines`, returning per-line results,
the final clusters and print_tree text.
"""
import base64
import io
import json
import logging
import sys

from drain3 import TemplateMiner
from drain3.memory_buffer_persistence import MemoryBufferPersistence
from drain3.template_miner_config import TemplateMinerConfig

logging.disable(logging.CRITICAL)


def make(cfg, state=None):
    tmc = TemplateMinerConfig()
    if "ini" in cfg:
        tmc.load(cfg["ini"])
    tmc.profiling_enabled = False
    for k, v in cfg.items():
        if k != "ini":
            setattr(tmc, k, v)
    p = MemoryBufferPersistence()
    p.state = state
    return TemplateMiner(p, tmc), p


def run(job):
    state = base64.b64decode(job["state"]) if job.get("state") else None
    miner, p = make(job["config"], state)
    adds = []
    for line in job["lines"]:
        r = miner.add_log_message(line)
        adds.append([r["cluster_id"], r["change_type"], r["cluster_size"], r["template_mined"], r["cluster_count"]])
    if job["action"] == "write":
        return {"state": base64.b64encode(p.state).decode()}
    clusters = sorted([c.cluster_id, c.size, c.get_template()] for c in miner.drain.id_to_cluster.values())
    buf = io.StringIO()
    miner.drain.print_tree(buf, max_clusters=5)
    return {"adds": adds, "clusters": clusters, "tree": buf.getvalue()}


def safe(job):
    try:
        return run(job)
    except Exception as e:  # jsonpickle 1.5.1 on 3.11+ double-decodes escaped json:// keys
        return {"error": f"{type(e).__name__}: {e}"}


json.dump([safe(j) for j in json.load(sys.stdin)], sys.stdout)

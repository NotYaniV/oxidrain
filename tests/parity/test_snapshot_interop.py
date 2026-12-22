"""Two-way snapshot interop with real drain3 0.9.11.

For each stack (r1: jsonpickle 1.5.1 flat; r2: 1.5.1 py/state-wrapped; r3: jsonpickle 4),
dataset, config and compression: drain3 trains the first half and saves S_ref; oxidrain
trains the first half and saves S_ours. Baseline = drain3 loading S_ref and training the
second half. drain3 loading S_ours, and oxidrain loading S_ref, must equal the baseline.
"""
import base64
import io
import json
import subprocess

import pytest

from oxidrain import TemplateMiner
from oxidrain.memory_buffer_persistence import MemoryBufferPersistence
from oxidrain.template_miner_config import TemplateMinerConfig
from test_parity import DATA, HERE, ROOT, STACKS, read_lines

CONFIGS = {
    "default": {},
    "lru50": {"drain_max_clusters": 50},
    "example_ini": {"ini": str(HERE / "drain3_example.ini")},
}
COMPRESS = (True, False)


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


def ours(job):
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


def ref(stack, jobs):
    py = ROOT / ".ref" / stack / "bin" / "python"
    if not py.exists():
        pytest.skip(f"reference venv {py} missing")
    out = subprocess.run([str(py), "-I", str(HERE / "ref_snapshot.py")], input=json.dumps(jobs),
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


@pytest.mark.parametrize("stack", STACKS)
def test_snapshot_interop(stack):
    cases = []
    for path in DATA:
        lines = read_lines(path)
        half = len(lines) // 2
        for name, cfg in CONFIGS.items():
            for compress in COMPRESS:
                c = dict(cfg, snapshot_compress_state=compress)
                cases.append((f"{path.name}/{name}/compress={compress}", c, lines[:half], lines[half:]))

    s_ref = ref(stack, [{"config": c, "lines": a, "action": "write"} for _, c, a, _ in cases])
    s_ours = [ours({"config": c, "lines": a, "action": "write"}) for _, c, a, _ in cases]
    cont = ref(stack, [{"config": c, "lines": b, "action": "continue", "state": s["state"]}
                       for (_, c, _, b), s in zip(cases, s_ref)]
                      + [{"config": c, "lines": b, "action": "continue", "state": s["state"]}
                         for (_, c, _, b), s in zip(cases, s_ours)])
    baseline, ref_from_ours = cont[:len(cases)], cont[len(cases):]

    failures = []
    for i, ((label, c, _, b), base, theirs, s) in enumerate(zip(cases, baseline, ref_from_ours, s_ref)):
        job = {"config": c, "lines": b, "action": "continue", "state": s["state"]}
        if "error" in base:
            # drain3 cannot reload its own snapshot here: jsonpickle 1.5.1 on Python 3.11+ restores
            # py/state dicts twice, so an escaped "json://..." token key gets decoded twice and fails.
            # We read it correctly; it must give the same state as our own snapshot of the same run.
            base = ours({**job, "state": s_ours[i]["state"]})
            for who, got in (("oxidrain loading drain3 snapshot", ours(job)), ("drain3 loading oxidrain snapshot", theirs)):
                if got != base:
                    failures.append(f"{label}: {who} differs (drain3 self-reload broken on this stack)")
            continue
        mine = ours(job)
        for who, got in (("drain3 loading oxidrain snapshot", theirs), ("oxidrain loading drain3 snapshot", mine)):
            for key in ("adds", "clusters", "tree"):
                if got[key] != base[key]:
                    failures.append(f"{label}: {who}: {key} differs")
    assert not failures, "\n".join(failures[:20]) + f"\n({len(failures)} total)"

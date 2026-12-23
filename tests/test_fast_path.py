"""One-call Rust path (add_dict) and batch add_log_messages must equal the Python path exactly."""
import pathlib

import pytest

from oxidrain.template_miner import TemplateMiner
from oxidrain.template_miner_config import TemplateMinerConfig

DATA = pathlib.Path(__file__).parent / "parity" / "data"
INI = pathlib.Path(__file__).parent / "parity" / "drain3_example.ini"


class Slow(TemplateMiner):
    """Overriding add_log_message disables the fast path: the pure Python path, for reference."""

    def add_log_message(self, log_message):
        return super().add_log_message(log_message)


def lines():
    out = []
    for p in sorted(DATA.glob("*.log"))[:8]:
        out += p.read_text(encoding="utf-8", errors="replace").splitlines()
    return out + ["user 42 \ud800 x", "a\udcff b 7", ""]


def cfg(ini, max_clusters):
    c = TemplateMinerConfig()
    if ini:
        c.load(str(INI))
    c.profiling_enabled = False
    c.drain_max_clusters = max_clusters
    return c


@pytest.mark.parametrize("ini", [False, True])
@pytest.mark.parametrize("max_clusters", [None, 16])
def test_fast_equals_python_and_batch(ini, max_clusters):
    data = lines()
    slow, fast, batch = (cls(config=cfg(ini, max_clusters)) for cls in (Slow, TemplateMiner, TemplateMiner))
    assert not slow._fast and fast._fast
    expect = [slow.add_log_message(m) for m in data]
    got = [fast.add_log_message(data[0])]
    held = fast.drain.id_to_cluster.get(1)  # a live proxy across evictions
    got += [fast.add_log_message(m) for m in data[1:]]
    assert got == expect
    assert batch.add_log_messages(iter(data)) == [r["cluster_id"] for r in expect]
    for m in (slow, fast, batch):
        assert m.drain.clusters_counter == slow.drain.clusters_counter
    assert sorted((c.cluster_id, c.size, c.get_template()) for c in batch.drain.clusters) == \
        sorted((c.cluster_id, c.size, c.get_template()) for c in slow.drain.clusters)
    if max_clusters:  # cluster 1 got evicted; the held proxy keeps its last values
        assert fast.drain.id_to_cluster.get(1) is None
        assert held.size >= 1 and held.get_template()


@pytest.mark.parametrize("max_clusters", [None, 16, 300, 10_000])
def test_batch_chunks_equal_per_line_state(max_clusters):
    """Batch training (guess on many threads, commit in order) leaves the exact per-line state: tree,
    clusters, counter and LRU order, across chunk sizes that do and do not overflow the bound."""
    data = lines()
    one, many = TemplateMiner(config=cfg(True, max_clusters)), TemplateMiner(config=cfg(True, max_clusters))
    expect = [one.add_log_message(m)["cluster_id"] for m in data]
    got, i, step = [], 0, 1
    while i < len(data):
        got += many.add_log_messages(data[i:i + step])
        i, step = i + step, step * 3 % 4999 + 7
    assert got == expect
    assert many.drain._core.export() == one.drain._core.export()

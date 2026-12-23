"""Snapshot codec safety and edge cases. Interop with real drain3
lives in tests/parity/test_snapshot_interop.py."""
import base64
import json
import random
import zlib

import pytest

from oxidrain import _snapshot
from oxidrain.drain import Drain

LINES = ["connected to 10.0.0.1", "connected to 10.0.0.2", "user bob logged in", "user eve logged in",
         "json://x token here", "py/object first token", "", "disk 3 full"]


def trained(**kw):
    d = Drain(**kw)
    for line in LINES:
        d.add_log_message(line)
    return d


def state_of(d):
    return [(c.cluster_id, c.size, c.get_template()) for c in d.id_to_cluster.values()]


@pytest.mark.parametrize("compress", [True, False])
@pytest.mark.parametrize("max_clusters", [None, 3])
def test_roundtrip(compress, max_clusters):
    d = trained(max_clusters=max_clusters)
    snap = d._snapshot_bytes(compress)
    d2 = Drain(max_clusters=max_clusters)
    d2._load_snapshot(snap)
    assert state_of(d2) == state_of(d)
    assert d2.clusters_counter == d.clusters_counter


def test_mutations_raise_only_value_error():
    snap = trained(max_clusters=4)._snapshot_bytes(False)
    rng = random.Random(1)
    for _ in range(400):
        b = bytearray(snap)
        if rng.random() < 0.3:
            b = b[: rng.randrange(len(b))]
        else:
            for _ in range(rng.randint(1, 4)):
                b[rng.randrange(len(b))] = rng.randrange(256)
        try:
            Drain(max_clusters=4)._load_snapshot(bytes(b))
        except ValueError:
            pass


def test_zlib_bomb_hits_cap(monkeypatch):
    monkeypatch.setattr(_snapshot, "MAX_SNAPSHOT_BYTES", 10_000)
    bomb = base64.b64encode(zlib.compress(b"{" + b" " * 1_000_000 + b"}"))
    with pytest.raises(ValueError, match="OXIDRAIN_MAX_SNAPSHOT_BYTES"):
        Drain()._load_snapshot(bomb)


def test_py_id_rejected():
    snap = json.loads(trained()._snapshot_bytes(False))
    snap["root_node"] = {"py/id": 1}
    with pytest.raises(ValueError, match="py/id"):
        Drain()._load_snapshot(json.dumps(snap))


def test_legacy_string_keys_load():
    # drain3 0.9.0-0.9.1: id_to_cluster keys without keys=True, `depth` attribute
    snap = json.loads(trained()._snapshot_bytes(False))
    snap["id_to_cluster"] = {k[len("json://"):]: v for k, v in snap["id_to_cluster"].items()}
    snap["depth"] = snap.pop("log_cluster_depth")
    d = Drain()
    d._load_snapshot(json.dumps(snap))
    assert state_of(d) == state_of(trained())


def test_lone_surrogate_replaced(caplog):
    snap = json.loads(trained()._snapshot_bytes(False))
    first = next(iter(snap["id_to_cluster"].values()))
    first["log_template_tokens"]["py/tuple"][0] = "bad\udcff"
    d = Drain()
    d._load_snapshot(json.dumps(snap))  # json.dumps escapes it as \udcff, like jsonpickle
    assert d.id_to_cluster[1].get_template().startswith("bad�")


def test_over_bound_load_keeps_everything():
    d = trained()
    n = len(d.id_to_cluster)
    small = Drain(max_clusters=2)
    small._load_snapshot(d._snapshot_bytes(True))
    assert len(small.id_to_cluster) == n  # no eviction at load
    small.add_log_message("completely new template line here")
    assert len(small.id_to_cluster) == n  # one in, one out


def test_reserved_tag_token_dropped_from_tree_but_cluster_kept():
    d = trained()
    snap = json.loads(d._snapshot_bytes(False))
    assert "py/object" not in snap["root_node"]["key_to_child_node"]["3"]["key_to_child_node"]  # keys
    d2 = Drain()
    d2._load_snapshot(json.dumps(snap))
    assert state_of(d2) == state_of(d)  # orphan cluster survives, as in Drain3
    assert d2.match("py/object first token") is None  # unreachable through the tree


def test_json_keys_restored_last_like_jsonpickle():
    # jsonpickle (keys=True) rebuilds each dict with plain keys first, then json:// keys,
    # so Drain3's child order changes across a save/load; ours must change the same way.
    d = Drain()
    for line in ("json://x a", "plain a", "json://y a", "other a"):
        d.add_log_message(line)
    e = Drain()
    e._load_snapshot(d._snapshot_bytes(False))
    roots, nodes = e._core.tree()
    assert [tok for tok, _ in nodes[roots[0][1]][0]] == ["plain", "other", "json://x", "json://y"]


def test_input_over_cap_rejected(monkeypatch):
    snap = trained()._snapshot_bytes(False)
    monkeypatch.setattr(_snapshot, "MAX_SNAPSHOT_BYTES", len(snap))
    Drain()._load_snapshot(snap)
    for big in (snap + b" ", (snap + b" ").decode(), base64.b64encode(snap)):
        with pytest.raises(ValueError, match="OXIDRAIN_MAX_SNAPSHOT_BYTES"):
            Drain()._load_snapshot(big)


def test_writer_warns_when_snapshot_is_too_big_to_load(monkeypatch, caplog):
    monkeypatch.setattr(_snapshot, "MAX_SNAPSHOT_BYTES", 10)
    monkeypatch.setattr(_snapshot, "_warned", set())
    trained()._snapshot_bytes(True)
    assert "OXIDRAIN_MAX_SNAPSHOT_BYTES" in caplog.text


def test_huge_root_token_count_allocates_nothing():
    # An empty root is legal (all its clusters evicted). Tables sized by token count abort here.
    snap = json.loads(trained()._snapshot_bytes(False))
    snap["root_node"]["key_to_child_node"][str(2**59)] = {"key_to_child_node": {}, "cluster_ids": []}
    d = Drain()
    d._load_snapshot(json.dumps(snap))
    assert state_of(d) == state_of(trained())
    e = Drain()
    e._load_snapshot(d._snapshot_bytes(True))
    assert (2**59) in [tc for tc, _ in e._core.tree()[0]]


@pytest.mark.parametrize("key", ["-1", str(2**63), str(2**64 - 1), str(2**70)])
def test_root_token_count_out_of_range(key):
    snap = json.loads(trained()._snapshot_bytes(False))
    snap["root_node"]["key_to_child_node"][key] = {"key_to_child_node": {}, "cluster_ids": []}
    with pytest.raises(ValueError):
        Drain()._load_snapshot(json.dumps(snap))


def _set_counter(n):
    return lambda s: s.update(clusters_counter=n)


def _zero_id(s):
    s["id_to_cluster"]["json://0"] = s["id_to_cluster"].pop("json://1")


def _duplicate_id(s):
    s["id_to_cluster"]["1"] = s["id_to_cluster"]["json://1"]


def _stale_id_over_counter(s):
    node = s["root_node"]
    while node["key_to_child_node"]:
        node = next(iter(node["key_to_child_node"].values()))
    node["cluster_ids"].append(999)


@pytest.mark.parametrize("max_clusters", [None, 10])
@pytest.mark.parametrize("break_it", [
    _set_counter(1), _set_counter(0), _set_counter(-1), _set_counter(2**64 - 1),
    _zero_id, _duplicate_id, _stale_id_over_counter])
def test_cluster_ids_must_fit_the_counter(break_it, max_clusters):
    snap = json.loads(trained(max_clusters=max_clusters)._snapshot_bytes(False))
    if max_clusters:  # flat dict of clusters, so one mutation fits both shapes
        snap["id_to_cluster"] = snap["id_to_cluster"]["_Cache__data"]
    break_it(snap)
    d = trained()
    before = state_of(d)
    with pytest.raises(ValueError):
        d._load_snapshot(json.dumps(snap))
    assert state_of(d) == before  # a rejected snapshot leaves the miner alone

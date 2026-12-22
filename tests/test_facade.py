"""oxidrain facade semantics that differ from or go beyond Drain3."""
import pickle

import pytest

from oxidrain.drain import Drain, LogCluster


def test_logcluster_identity_and_live_reads():
    d = Drain()
    c, _ = d.add_log_message("connected to 10.0.0.1")
    assert d.match("connected to 10.0.0.1") is c
    assert d.id_to_cluster[1] is c
    d.add_log_message("connected to 10.0.0.2")
    assert c.size == 2  # held reference sees later training, as in Drain3
    assert c.get_template() == "connected to <*>"
    assert c.log_template_tokens == ("connected", "to", "<*>")


def test_logcluster_is_read_only():
    c, _ = Drain().add_log_message("a b")
    with pytest.raises(AttributeError, match="read-only"):
        c.size = 5


def test_evicted_cluster_freezes_at_final_values():
    d = Drain(max_clusters=1)
    c, _ = d.add_log_message("alpha one")
    d.add_log_message("alpha two")
    d.add_log_message("beta three four")  # evicts cluster 1
    assert d.id_to_cluster.get(1) is None
    assert (c.size, c.get_template()) == (2, "alpha <*>")
    assert str(c) == "ID=1     : size=2         : alpha <*>"


def test_id_to_cluster_missing_key_semantics():
    unbounded, bounded = Drain(), Drain(max_clusters=5)
    with pytest.raises(KeyError):
        unbounded.id_to_cluster[42]  # plain dict in Drain3
    assert bounded.id_to_cluster[42] is None  # LogClusterCache.__missing__


def test_root_node_not_exposed():
    with pytest.raises(AttributeError, match="root_node"):
        Drain().root_node


def test_logcluster_pickles_as_value():
    c, _ = Drain().add_log_message("x y z")
    c2 = pickle.loads(pickle.dumps(c))
    assert isinstance(c2, LogCluster)
    assert (c2.cluster_id, c2.size, c2.get_template()) == (1, 1, "x y z")


def test_file_persistence_atomic(tmp_path, monkeypatch):
    import os
    from oxidrain.file_persistence import FilePersistence
    fp = FilePersistence(tmp_path / "state.bin")
    fp.save_state(b"one")
    real, calls = os.replace, []

    def flaky(src, dst):  # first attempt hits a Windows-style lock, then succeeds
        calls.append(1)
        if len(calls) == 1:
            raise PermissionError("locked")
        real(src, dst)

    monkeypatch.setattr(os, "replace", flaky)
    fp.save_state(b"two")
    assert fp.load_state() == b"two" and len(calls) == 2
    assert [p.name for p in tmp_path.iterdir()] == ["state.bin"]  # no temp files left

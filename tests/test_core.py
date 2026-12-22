"""Checks for oxidrain._core: smoke, LRU fork API, exhaustive char parity with CPython."""

import unicodedata

import pytest

from oxidrain import _core


def _code_points(start=0):
    # Lone surrogates cannot cross into Rust &str.
    return (c for c in range(start, 0x110000) if not 0xD800 <= c <= 0xDFFF)


def test_train_and_match():
    d = _core.Drain()
    assert d.add("connected to 10.0.0.1")[:4] == (1, "cluster_created", 1, "connected to 10.0.0.1")
    assert d.add("connected to 10.0.0.2")[:4] == (1, "cluster_template_changed", 2, "connected to <*>")
    assert d.match("connected to 9.9.9.9") == 1
    assert d.match("nothing like it") is None
    with pytest.raises(AssertionError):
        d.match("x", "sometimes")


def test_lru_touch_reset_and_eviction_report():
    d = _core.Drain(max_clusters=2)
    d.add("alpha one")
    d.add("beta two three")
    d.touch(1)
    evicted = d.add("gamma four five six")[4]
    assert evicted == (2, 1, "beta two three")
    d.reset_lru()  # ids 1 < 3: 1 is now least recent
    assert d.add("delta seven eight nine ten")[4][0] == 1
    assert d.ids() == [3, 4]


def test_invalid_config():
    with pytest.raises(ValueError):
        _core.Drain(depth=2)
    with pytest.raises(ValueError):
        _core.Drain(max_clusters=0)


def test_whitespace_matches_python_split_exhaustively():
    d = _core.Drain()
    bad = [hex(c) for c in _code_points()
           if (len(d.tokenize(f"a{chr(c)}b")) == 2) != (len(f"a{chr(c)}b".split()) == 2)]
    assert bad == []


def test_numeric_routing_matches_python_isdigit_exhaustively():
    # At depth 4 only the first token routes. A token with a digit goes to the
    # wildcard child, where "0 v end" also goes, so the two lines merge.
    bad = []
    for c in _code_points(0x80):
        ch = chr(c)
        # The Rust table is Unicode 16; skip characters this interpreter doesn't know yet.
        if ch.isspace() or unicodedata.category(ch) == "Cn":
            continue
        d = _core.Drain()
        d.add(f"{ch} v end")
        if (d.add("0 v end")[0] == 1) != ch.isdigit():
            bad.append(hex(c))
    assert bad == []

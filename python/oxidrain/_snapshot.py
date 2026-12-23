# SPDX-License-Identifier: Apache-2.0
"""Drain3 0.9.x snapshot codec.

Reader: a whitelist decoder for the jsonpickle shapes Drain3 writes (flat and `py/state`
wrapped, `json://` keys, LogClusterCache / cachetools LRU, 0.9.0-era string keys). It
reads only `root_node`, `id_to_cluster` and `clusters_counter` (plus a few fields for
mismatch warnings) and never imports or calls anything named in the snapshot, unlike
`jsonpickle.loads` (Drain3 #112).

Writer: the flat shape, which drain3 0.9.11 loads under jsonpickle 1.5.1 and 4.x.

stdlib json/zlib in Python; move to Rust if save cost shows up in benchmarks.
"""
import base64
import binascii
import json
import logging
import os
import re
import zlib
from typing import NamedTuple, Optional

logger = logging.getLogger(__name__)

# Cap on the stored snapshot and on its JSON text. Everything the reader builds is linear in the
# text, so this one number bounds the memory a load can take.
MAX_SNAPSHOT_BYTES = int(os.environ.get("OXIDRAIN_MAX_SNAPSHOT_BYTES", 256 << 20))

# Union of jsonpickle.tags.RESERVED in 1.5.1 and 4.1.4. jsonpickle silently drops dict keys
# equal to these; the writer drops them too, so every jsonpickle version reads the same tree.
RESERVED = frozenset({
    "py/bytes", "py/function", "py/id", "py/initargs", "py/iterator", "py/mod", "py/newargs",
    "py/newargsex", "py/newobj", "py/object", "py/property", "py/reduce", "py/ref", "py/repr",
    "py/seq", "py/set", "py/state", "py/tuple", "py/type",
})

_SURROGATE = re.compile("[\ud800-\udfff]")
_warned = set()


def _warn_once(key, msg, *args):
    if key not in _warned:
        _warned.add(key)
        logger.warning(msg, *args)


class Snapshot(NamedTuple):
    counter: int
    roots: list  # [(token_count, node_index)] in insertion order
    nodes: list  # [([(token, child_index)], [cluster_id])], preorder
    clusters: list  # [(cluster_id, size, template)] by ascending id
    max_clusters: Optional[int]
    depth: Optional[int]
    param_str: Optional[str]


# ---------------------------------------------------------------- reader

def decode_envelope(state) -> bytes:
    """Return the JSON text. Compression is auto-detected."""
    if not isinstance(state, (str, bytes, bytearray)):
        raise ValueError(f"snapshot must be bytes or str, got {type(state).__name__}")
    if len(state) > MAX_SNAPSHOT_BYTES:
        raise ValueError(f"snapshot is larger than OXIDRAIN_MAX_SNAPSHOT_BYTES ({MAX_SNAPSHOT_BYTES})")
    if isinstance(state, str):
        state = state.encode("utf-8")
    data = bytes(state).lstrip()
    if data[:1] == b"{":
        return data
    try:
        raw = base64.b64decode(data)
    except (binascii.Error, ValueError) as e:
        raise ValueError(f"snapshot is neither JSON nor base64: {e}") from e
    d = zlib.decompressobj()
    try:
        text = d.decompress(raw, MAX_SNAPSHOT_BYTES)
    except zlib.error as e:
        raise ValueError(f"snapshot zlib data is invalid: {e}") from e
    if d.unconsumed_tail:
        raise ValueError(f"snapshot inflates beyond OXIDRAIN_MAX_SNAPSHOT_BYTES ({MAX_SNAPSHOT_BYTES})")
    if not d.eof:
        raise ValueError("snapshot zlib data is truncated")
    return text


def _unwrap(obj):
    """Attribute dict of a jsonpickle object, flat or `py/state` wrapped."""
    if not isinstance(obj, dict):
        raise ValueError(f"expected an object, got {type(obj).__name__}")
    if "py/id" in obj:
        raise ValueError("py/id references are not supported (never written by Drain3)")
    if "py/state" not in obj:
        return obj
    state = obj["py/state"]
    if isinstance(state, dict) and "py/tuple" in state:  # __slots__ class: (dict|None, slots)
        merged = {}
        for part in state["py/tuple"]:
            if isinstance(part, dict):
                merged.update(part)
        state = merged
    if not isinstance(state, dict):
        raise ValueError("unexpected py/state")
    return state


def _seq(v):
    if isinstance(v, dict) and "py/tuple" in v:
        v = v["py/tuple"]
    if not isinstance(v, list):
        raise ValueError("expected a list or tuple")
    return v


def _key(k):
    return json.loads(k[7:]) if k.startswith("json://") else k


def _jp_order(d):
    """Items in the order jsonpickle (keys=True) rebuilds the dict: plain keys, then json:// keys."""
    items = list(d.items())
    return [kv for kv in items if not kv[0].startswith("json://")] + [kv for kv in items if kv[0].startswith("json://")]


def _int(v):
    if isinstance(v, str):  # 0.9.0-0.9.1 snapshots: keys without keys=True
        v = int(v)
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(f"expected an int, got {v!r}")
    if not 0 <= v < 1 << 63:  # ids, sizes and token counts; the core counts on in u64
        raise ValueError(f"integer out of range: {v}")
    return v


def _text(s):
    if not isinstance(s, str):
        raise ValueError(f"expected a string, got {s!r}")
    if _SURROGATE.search(s):
        _warn_once("surrogate", "oxidrain: lone surrogates in snapshot replaced by U+FFFD")
        s = _SURROGATE.sub("�", s)
    return s


def read(state) -> Snapshot:
    """Decode a Drain3 snapshot. Raises ValueError on anything malformed."""
    text = decode_envelope(state)
    try:
        return _read(json.loads(text))
    except (KeyError, TypeError, AttributeError, IndexError, RecursionError, OverflowError) as e:
        raise ValueError(f"invalid Drain3 snapshot: {type(e).__name__}: {e}") from e
    except json.JSONDecodeError as e:
        raise ValueError(f"invalid Drain3 snapshot JSON: {e}") from e


def _read(top) -> Snapshot:
    top = _unwrap(top)
    i2c = top["id_to_cluster"]
    if not isinstance(i2c, dict):
        raise ValueError("id_to_cluster must be an object")
    if "py/object" in i2c or "py/state" in i2c:  # LogClusterCache / cachetools LRUCache
        data = _unwrap(i2c)["_Cache__data"]
    else:  # plain dict (unbounded)
        data = i2c
    clusters = []
    for k, v in data.items():
        v = _unwrap(v)
        cid = _int(_key(k))
        tokens = [_text(t) for t in _seq(v["log_template_tokens"])]
        clusters.append((cid, _int(v["size"]), " ".join(tokens)))
    clusters.sort()

    nodes = []

    def visit(node_obj):
        node = _unwrap(node_obj)
        idx = len(nodes)
        nodes.append(None)
        kids = [(_text(_key(k)), visit(child)) for k, child in _jp_order(node["key_to_child_node"])]
        nodes[idx] = (kids, [_int(i) for i in _seq(node["cluster_ids"])])
        return idx

    root = _unwrap(top["root_node"])
    roots = [(_int(_key(k)), visit(child)) for k, child in _jp_order(root["key_to_child_node"])]

    depth = top.get("log_cluster_depth", top.get("depth"))
    return Snapshot(
        counter=_int(top["clusters_counter"]),
        roots=roots,
        nodes=nodes,
        clusters=clusters,
        max_clusters=top.get("max_clusters"),
        depth=depth if isinstance(depth, int) else None,
        param_str=top.get("param_str") if isinstance(top.get("param_str"), str) else None,
    )


# ---------------------------------------------------------------- writer

def write(export, drain, compress: bool) -> bytes:
    """Encode the core's export() as a flat jsonpickle Drain3 snapshot."""
    counter, roots, nodes, clusters, lru_first = export

    def node_json(i):
        kids, ids = nodes[i]
        children = {}
        for tok, child in kids:
            if tok in RESERVED:  # jsonpickle drops these keys too
                _warn_once(("reserved", tok), "oxidrain: tree token %r cannot be stored in a "
                           "Drain3 snapshot (jsonpickle reserved tag); its subtree is dropped", tok)
                continue
            key = "json://" + json.dumps(tok) if tok.startswith("json://") else tok
            children[key] = node_json(child)
        return {"py/object": "drain3.drain.Node", "key_to_child_node": children, "cluster_ids": ids}

    data = {
        f"json://{cid}": {
            "py/object": "drain3.drain.LogCluster",
            "log_template_tokens": {"py/tuple": template.split(" ") if template else []},
            "cluster_id": cid,
            "size": size,
        }
        for cid, size, template in clusters
    }
    if lru_first is None:
        id_to_cluster = data
    else:
        id_to_cluster = {
            "py/object": "drain3.drain.LogClusterCache",
            "_Cache__data": data,
            "_Cache__currsize": len(data),
            "_Cache__maxsize": drain.max_clusters,
            "_LRUCache__order": {"py/reduce": [
                {"py/type": "collections.OrderedDict"}, {"py/tuple": []}, None, None,
                {"py/tuple": [{"py/tuple": [cid, None]} for cid in lru_first]},
            ]},
        }
    delims = drain.extra_delimiters
    top = {
        "py/object": "drain3.drain.Drain",
        "log_cluster_depth": drain.log_cluster_depth,
        "max_node_depth": drain.max_node_depth,
        "sim_th": drain.sim_th,
        "max_children": drain.max_children,
        "root_node": {
            "py/object": "drain3.drain.Node",
            "key_to_child_node": {str(tc): node_json(n) for tc, n in roots},
            "cluster_ids": [],
        },
        "profiler": {"py/object": "drain3.simple_profiler.NullProfiler"},
        "extra_delimiters": {"py/tuple": list(delims)} if isinstance(delims, tuple) else list(delims),
        "max_clusters": drain.max_clusters,
        "param_str": drain.param_str,
        "parametrize_numeric_tokens": drain.parametrize_numeric_tokens,
        "id_to_cluster": id_to_cluster,
        "clusters_counter": counter,
    }
    text = json.dumps(top).encode("utf-8")
    if len(text) > MAX_SNAPSHOT_BYTES:
        _warn_once("too big", "oxidrain: snapshot is %d bytes; loading it needs OXIDRAIN_MAX_SNAPSHOT_BYTES "
                   "raised above %d", len(text), MAX_SNAPSHOT_BYTES)
    return base64.b64encode(zlib.compress(text)) if compress else text

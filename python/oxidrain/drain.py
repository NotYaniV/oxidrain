# SPDX-License-Identifier: Apache-2.0
# Facade over oxidrain._core with Drain3 0.9.11's public `drain` API.
# Pure helpers (get_content_as_tokens, get_seq_distance, create_template, print format)
# are adapted from Drain3 (https://github.com/logpai/Drain3, MIT).
"""Drain3-compatible `Drain`, `LogCluster` and `LogClusterCache` backed by the Rust core.

Differences from Drain3 (see the README for the full list):
- LogCluster objects are live read-only proxies: identity and reads match Drain3,
  attribute assignment raises AttributeError.
- `root_node` / `Node` are not exposed; algorithm methods cannot be overridden.
"""
import logging
import weakref
from collections.abc import Mapping

from oxidrain import _core, _snapshot
from oxidrain.simple_profiler import NullProfiler, Profiler

logger = logging.getLogger(__name__)
_DOCS = "https://github.com/NotYaniV/oxidrain#differences-from-drain3"


class LogCluster:
    """Live, read-only view of one cluster. One instance per cluster id per Drain."""

    __slots__ = ("_drain", "cluster_id", "_frozen", "__weakref__")

    def __init__(self, drain, cluster_id):
        object.__setattr__(self, "_drain", drain)
        object.__setattr__(self, "cluster_id", cluster_id)
        object.__setattr__(self, "_frozen", None)  # (size, template) once evicted

    def _info(self):
        if self._frozen is not None:
            return self._frozen
        core = self._drain._core
        info = core.cluster(self.cluster_id)
        if info is None:  # evicted: the core kept our values because we are watched
            info = core.grave(self.cluster_id)
            if info is None:
                raise RuntimeError(f"cluster {self.cluster_id} is gone")
            object.__setattr__(self, "_frozen", info)
        return info

    @property
    def size(self):
        return self._info()[0]

    @property
    def log_template_tokens(self):
        template = self._info()[1]
        return tuple(template.split(" ")) if template else ()

    def get_template(self):
        return self._info()[1]

    def __str__(self):
        size, template = self._info()
        return f"ID={str(self.cluster_id).ljust(5)} : size={str(size).ljust(10)}: {template}"

    def __setattr__(self, name, value):
        raise AttributeError(f"oxidrain LogCluster is read-only (cannot set {name!r}); see {_DOCS}")

    def __reduce__(self):
        # pickles as a detached value; full miner pickling lands with the snapshot codec.
        return _detached, (self.cluster_id,) + tuple(self._info())


def _utf8(s):
    """Lone surrogates -> U+FFFD, warned once; a Rust &str cannot hold them."""
    _snapshot._warn_once("surrogate-input", "oxidrain: lone surrogates in log messages replaced by U+FFFD")
    return _snapshot._SURROGATE.sub("\ufffd", s)


def _detached(cluster_id, size, template):
    c = LogCluster(None, cluster_id)
    object.__setattr__(c, "_frozen", (size, template))
    return c


class LogClusterCache:
    """Name kept for imports and isinstance checks; oxidrain stores clusters in Rust."""


class _IdToCluster(Mapping):
    """Drain3's `id_to_cluster`: keys in ascending id (insertion) order.

    Bounded (max_clusters set): behaves like LogClusterCache, so `[k]` and iterating
    values/items touch the LRU, `[missing]` returns None, `.get` never touches.
    Unbounded: a plain dict, so `[missing]` raises KeyError.
    """

    def __init__(self, drain):
        self._drain = drain

    def __getitem__(self, key):
        d = self._drain
        if d._core.cluster(key) is None:
            if d.max_clusters is None:
                raise KeyError(key)
            return None
        d._core.touch(key)
        return d._proxy(key)

    def get(self, key, default=None):
        return self._drain._proxy(key) if self._drain._core.cluster(key) is not None else default

    def __contains__(self, key):
        return self._drain._core.cluster(key) is not None

    def __iter__(self):
        return iter(self._drain._core.ids())

    def __len__(self):
        return len(self._drain._core)

    def values(self):
        return _Values(self)

    def items(self):
        return ((k, self[k]) for k in self)


class _Values:
    """`id_to_cluster.values()`: each yielded cluster is touched, as in cachetools."""

    def __init__(self, mapping):
        self._m = mapping

    def __iter__(self):
        return (self._m[k] for k in self._m)

    def __len__(self):
        return len(self._m)


class Drain:
    def __init__(self,
                 depth=4,
                 sim_th=0.4,
                 max_children=100,
                 max_clusters=None,
                 extra_delimiters=(),
                 profiler: Profiler = NullProfiler(),
                 param_str="<*>",
                 parametrize_numeric_tokens=True):
        if depth < 3:
            raise ValueError("depth argument must be at least 3")
        # read at construction; changing these attributes later has no effect.
        self.log_cluster_depth = depth
        self.max_node_depth = depth - 2
        self.sim_th = sim_th
        self.max_children = max_children
        self.profiler = profiler
        self.extra_delimiters = extra_delimiters
        self.max_clusters = max_clusters
        self.param_str = param_str
        self.parametrize_numeric_tokens = parametrize_numeric_tokens
        self._core = _core.Drain(depth, sim_th, max_children, max_clusters, list(extra_delimiters),
                                 param_str, parametrize_numeric_tokens)
        self._proxies = weakref.WeakValueDictionary()
        self._gen = 0  # bumped by snapshot loads; stale proxies must not unwatch new ids
        self.id_to_cluster = _IdToCluster(self)

    def _proxy(self, cluster_id):
        p = self._proxies.get(cluster_id)
        if p is None:
            p = LogCluster(self, cluster_id)
            self._proxies[cluster_id] = p
            self._core.watch(cluster_id)
            weakref.finalize(p, self._unwatch, cluster_id, self._gen)
        return p

    def _unwatch(self, cluster_id, gen):
        if gen == self._gen:
            self._core.unwatch(cluster_id)

    @property
    def clusters(self):
        return self.id_to_cluster.values()

    @property
    def clusters_counter(self):
        return self._core.counter

    @property
    def root_node(self):
        raise AttributeError(f"oxidrain does not expose root_node/Node (the tree lives in Rust); see {_DOCS}")

    @staticmethod
    def has_numbers(s):
        return any(char.isdigit() for char in s)

    def get_content_as_tokens(self, content):
        content = content.strip()
        for delimiter in self.extra_delimiters:
            content = content.replace(delimiter, " ")
        return content.split()

    def get_seq_distance(self, seq1, seq2, include_params: bool):
        assert len(seq1) == len(seq2)
        if len(seq1) == 0:
            return 1.0, 0
        sim_tokens = 0
        param_count = 0
        for token1, token2 in zip(seq1, seq2):
            if token1 == self.param_str:
                param_count += 1
                continue
            if token1 == token2:
                sim_tokens += 1
        if include_params:
            sim_tokens += param_count
        return float(sim_tokens) / len(seq1), param_count

    def create_template(self, seq1, seq2):
        assert len(seq1) == len(seq2)
        ret_val = list(seq2)
        for i, (token1, token2) in enumerate(zip(seq1, seq2)):
            if token1 != token2:
                ret_val[i] = self.param_str
        return ret_val

    def _add(self, content: str):
        """(cluster_id, change_type, size, template, evicted) without building a proxy."""
        try:
            r = self._core.add(content)
        except UnicodeEncodeError:
            r = self._core.add(_utf8(content))
        return r

    def add_log_message(self, content: str):
        r = self._add(content)
        return self._proxy(r[0]), r[1]

    def match(self, content: str, full_search_strategy="never"):
        try:
            cluster_id = self._core.match(content, full_search_strategy)
        except UnicodeEncodeError:
            cluster_id = self._core.match(_utf8(content), full_search_strategy)
        return None if cluster_id is None else self._proxy(cluster_id)

    def get_total_cluster_size(self):
        # Same effect as Drain3 iterating id_to_cluster.values(): touches all, in id order.
        self._core.reset_lru()
        return self._core.total_size()

    def _snapshot_bytes(self, compress: bool) -> bytes:
        """State as a Drain3 0.9.11-loadable snapshot (flat jsonpickle shape)."""
        return _snapshot.write(self._core.export(), self, compress)

    def _load_snapshot(self, state) -> None:
        """Replace state from a Drain3 snapshot (any 0.9.x shape, compressed or not).

        Like Drain3's load_state, only the tree, clusters and counter are taken; this
        Drain's configuration wins, with warnings on mismatches and
        no eviction at load. Existing LogCluster objects become detached values.
        """
        snap = _snapshot.read(state)
        for field, theirs, ours in (("max_clusters", snap.max_clusters, self.max_clusters),
                                    ("depth", snap.depth, self.log_cluster_depth),
                                    ("param_str", snap.param_str, self.param_str)):
            if theirs is not None and theirs != ours:
                logger.warning("oxidrain: snapshot %s=%r differs from config %r; config wins", field, theirs, ours)
        if self.max_clusters is not None and len(snap.clusters) > self.max_clusters:
            logger.warning("oxidrain: snapshot has %d clusters, more than max_clusters=%d; none are "
                           "evicted at load, each new cluster evicts one", len(snap.clusters), self.max_clusters)
        for p in list(self._proxies.values()):
            info = self._core.cluster(p.cluster_id)
            if info is not None:
                object.__setattr__(p, "_frozen", info)
        self._core.load(snap.counter, snap.roots, snap.nodes, snap.clusters)
        self._proxies = weakref.WeakValueDictionary()
        self._gen += 1

    def get_clusters_ids_for_seq_len(self, seq_len: int):
        roots, nodes = self._core.tree()
        root = next((n for tc, n in roots if tc == seq_len), None)
        if root is None:
            return []
        out, stack = [], [root]
        while stack:  # preorder: a node's ids, then children in insertion order
            children, ids = nodes[stack.pop()]
            out.extend(ids)
            stack.extend(child for _, child in reversed(children))
        return out

    def print_tree(self, file=None, max_clusters=5):
        roots, nodes = self._core.tree()
        print("<root>", file=file)
        for tc, n in roots:
            self._print_node(f"<L={tc}>", n, 1, nodes, file, max_clusters)

    def _print_node(self, label, n, depth, nodes, file, max_clusters):
        children, ids = nodes[n]
        out_str = "\t" * depth + label
        if ids:
            out_str += f" (cluster_count={len(ids)})"
        print(out_str, file=file)
        for token, child in children:
            self._print_node(f'"{token}"', child, depth + 1, nodes, file, max_clusters)
        for cid in ids[:max_clusters]:
            print("\t" * (depth + 1) + str(self.id_to_cluster[cid]), file=file)

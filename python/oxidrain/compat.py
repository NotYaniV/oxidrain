# SPDX-License-Identifier: Apache-2.0
"""Opt-in `import drain3` -> oxidrain aliasing for code you cannot edit.

Call once at startup, before anything imports drain3:

    import oxidrain.compat; oxidrain.compat.install()

This shadows imports only. If a dependency pins drain3, its old jsonpickle/cachetools pins
stay in your resolve; relax them with your resolver (e.g. uv `override-dependencies`).
"""
import importlib
import importlib.util
import sys

MODULES = ("drain", "masking", "template_miner", "template_miner_config", "simple_profiler",
           "persistence_handler", "file_persistence", "memory_buffer_persistence",
           "redis_persistence", "kafka_persistence")


def install() -> None:
    existing = sys.modules.get("drain3")
    if existing is not None and getattr(existing, "__name__", None) != "oxidrain":
        raise RuntimeError("drain3 is already imported; call oxidrain.compat.install() before any drain3 import")
    import oxidrain
    sys.modules["drain3"] = oxidrain
    for name in MODULES:
        if name in ("redis_persistence", "kafka_persistence"):
            continue  # optional deps: aliased lazily below
        sys.modules[f"drain3.{name}"] = importlib.import_module(f"oxidrain.{name}")
    sys.meta_path.insert(0, _LazyAlias())


class _LazyAlias:
    """Resolve drain3.redis_persistence / drain3.kafka_persistence only when imported."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname in ("drain3.redis_persistence", "drain3.kafka_persistence"):
            return importlib.util.spec_from_loader(fullname, self)
        return None

    def create_module(self, spec):
        return importlib.import_module("oxidrain." + spec.name.split(".", 1)[1])

    def exec_module(self, module):
        sys.modules[module.__spec__.name] = module

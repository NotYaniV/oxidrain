"""Training run for profile-guided release builds (`maturin build --release --pgo`).

Exercises the hot paths on the Loghub-2k logs; run scripts/fetch_loghub.sh first.
"""
import logging
import pathlib

from oxidrain import TemplateMiner
from oxidrain.memory_buffer_persistence import MemoryBufferPersistence
from oxidrain.template_miner_config import TemplateMinerConfig

ROOT = pathlib.Path(__file__).resolve().parent.parent
logging.disable(logging.CRITICAL)


def miner(masks, persistence=None):
    config = TemplateMinerConfig()
    if masks:
        config.load(str(ROOT / "tests/parity/drain3_example.ini"))
    config.profiling_enabled = False
    return TemplateMiner(persistence, config)


logs = [p.read_text(encoding="utf-8", errors="replace").splitlines() for p in sorted((ROOT / "tests/parity/data").glob("*_2k.log"))]
assert len(logs) > 10, "run scripts/fetch_loghub.sh first"
for lines in logs:
    for masks in False, True:
        one, many = miner(masks), miner(masks)
        for _ in range(5):
            ids = [one.add_log_message(line)["cluster_id"] for line in lines]
            assert many.add_log_messages(lines) == ids
        for line in lines:
            one.match(line)
saved = MemoryBufferPersistence()
miner(True, saved).add_log_messages(logs[0])
miner(True, saved)

import subprocess
import sys

SCRIPT = """
import oxidrain.compat; oxidrain.compat.install()
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig
from drain3.memory_buffer_persistence import MemoryBufferPersistence
import oxidrain
m = TemplateMiner(MemoryBufferPersistence(), TemplateMinerConfig())
assert type(m).__module__ == "oxidrain.template_miner", type(m).__module__
assert m.add_log_message("hello world")["cluster_id"] == 1
print("ok")
"""

FAIL_SCRIPT = """
import sys, types
sys.modules['drain3'] = types.ModuleType('drain3')
import oxidrain.compat
try:
    oxidrain.compat.install()
except RuntimeError:
    print("refused")
"""


def run(code):
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()


def test_install_aliases_drain3():
    assert run(SCRIPT) == "ok"


def test_install_refuses_after_real_drain3_import():
    # Mixing objects from both libraries must be refused. A stub stands in for real drain3.
    assert run(FAIL_SCRIPT) == "refused"

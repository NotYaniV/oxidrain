"""Rust masker vs vendored Python LogMasker: verdict rules and byte-identical output."""
import pathlib
import random
import re
import sys

import pytest

from oxidrain import _core
from oxidrain._translate import Reject, compile_masker, python_mask, translate
from oxidrain.masking import LogMasker, MaskingInstruction
from oxidrain.template_miner import TemplateMiner
from oxidrain.template_miner_config import TemplateMinerConfig

DATA = pathlib.Path(__file__).parent / "parity" / "data"
INI = pathlib.Path(__file__).parent / "parity" / "drain3_example.ini"

ZOO = [
    r"\d+", r"\w+", r"\s+", r"\S+", r"\W", r"\D+", r"[^\s]+", r"[\w.-]+@[\w.-]+",
    r"\bfoo\b", r"\Bo+\B", r"o\b", r"x$", r"(?m)^\w", r"(?m)\w$", r"^\w+", r"\w+\Z", r"\A\w",
    r"(?s)a.b", r"a.b", r"(?i:x)?y", r"(?x) a \d  # comment",
    r"(\w)\1", r"(?P<q>['\"]).*?(?P=q)", r"a{2,3}?", r"(?:ab|a)(?:c|bcd)", r"[^a]", r"\x1c+", r"é+",
    r"(?<![a-z])\d+(?![a-z])", r"(?<=\s)\S+", r"(?<=é)x", r"(?>a+)b", r"[\d\s]+", r"[^\d\W]+", r"[\s\S]",
    r"((?<=[^A-Za-z0-9])|^)([\-\+]?\d+)((?=[^A-Za-z0-9])|$)",
    # consumed-lookaround mode edge cases
    r"(^|(?<=\s))\w+($|(?=\s))", r"(?<=x)\d+(?=\d)", r"\d+(?=\s|$)", r"\d(?=\d)", r"(?<=ab)c*(?=d|e)",
    r"(?<=\n)a", r"(?m)(?<=a)b$", r"(?<=[0-9])[0-9]", r"((?<=é)|^)\w+((?=\u0301)|\Z)", r"(?<=a|b)\w+?(?=..)",
    r"((?<=[^A-Za-z0-9])|^)(0x[a-f0-9A-F]+)((?=[^A-Za-z0-9])|$)", r"(?<=executed cmd )(\".+?\")",
]
if sys.version_info >= (3, 11):
    ZOO += [r"a++b", r"(?>ab|a)c", r"\d*+\w"]

ALPHABET = "ab xyzfoo0x1fcde executed cmd 0123456789-+_.é́٣\x1c  \n\t'\"@AZ:"


def fuzz_lines(n=3000, seed=7):
    rnd = random.Random(seed)
    return ["".join(rnd.choice(ALPHABET) for _ in range(rnd.randint(0, 40))) for _ in range(n)]


def dataset_lines():
    lines = []
    for p in sorted(DATA.glob("*.log")):
        lines += p.read_text(encoding="utf-8", errors="replace").splitlines()
    return lines


def rust(pattern, repl="<#>"):
    return _core.Masker([(*translate(pattern), repl)]).mask


@pytest.mark.parametrize("pattern", ZOO)
def test_zoo_differential(pattern):
    try:
        f = rust(pattern)
    except Reject:
        pytest.skip("rejected (PY path)")
    rx = re.compile(pattern)
    bad = [s for s in fuzz_lines() if f(s) != rx.sub("<#>", s)]
    assert not bad, (pattern, bad[:3])


def test_canonical_masks_on_all_datasets():
    cfg = TemplateMinerConfig()
    cfg.load(str(INI))
    m = LogMasker(cfg.masking_instructions, cfg.mask_prefix, cfg.mask_suffix)
    rust, why = compile_masker(m)
    assert why is None
    fast = python_mask(rust, m)
    bad = [s for s in dataset_lines() + fuzz_lines() if fast(s) != m.mask(s)]
    assert not bad, bad[:3]


class Custom(MaskingInstruction):
    def mask(self, content, mask_prefix, mask_suffix):
        return content


@pytest.mark.parametrize("instrs, reason", [
    ([MaskingInstruction(r"(?i)x", "X")], "unsupported flags"),
    ([MaskingInstruction(r"x*", "X")], "empty string"),
    ([MaskingInstruction(r"x", "\\1")], "backslash"),
    ([Custom(r"x", "X")], "overrides mask()"),
    ([MaskingInstruction(r"\d", "N"), MaskingInstruction(r"(a)?(?(1)b|c)", "C")], "unsupported opcode"),
])
def test_verdict_python(instrs, reason):
    fast, why = compile_masker(LogMasker(instrs, "<", ">"))
    assert fast is None and reason in why


def test_env_escape_hatch(monkeypatch):
    monkeypatch.setenv("OXIDRAIN_MASKING", "python")
    tm = TemplateMiner()
    assert tm.masking_backend == "python" and "OXIDRAIN_MASKING" in tm.masking_backend_reason


def test_miner_backend_and_fallbacks():
    cfg = TemplateMinerConfig()
    cfg.masking_instructions = [MaskingInstruction(r"\d+", "NUM"), MaskingInstruction(r"(a*)*\1b", "BT")]
    tm = TemplateMiner(config=cfg)
    assert tm.masking_backend == "rust" and tm.masking_backend_reason is None
    # lone surrogate (not valid UTF-8) and backtrack-limit lines are re-masked in Python, exact
    for s in ["12 \ud800 34", "a" * 18]:
        assert tm._mask(s) == tm.masker.mask(s)
    # Drain itself replaces lone surrogates by U+FFFD instead of crashing
    assert tm.add_log_message("user 42 \ud800")["template_mined"] == "user <NUM> \ufffd"
    assert tm.match("user 7 \udcff").cluster_id == 1

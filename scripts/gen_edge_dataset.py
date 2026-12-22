"""Generate tests/parity/data/Edge_2k.log: adversarial lines for parity + snapshot interop."""
import pathlib
import random

rng = random.Random(20261220)
templates = [
    "json://abc started job {n}",
    "json://\"quoted\" key {w}",
    "py/object created item {n}",
    "py/tuple holds {w} {w}",
    "py/foo survives {n}",
    "",
    "   ",
    "a\x1cb sep {w}",
    "x\x1d\x1ey\x1fz {n}",
    "² v end {w}",
    "½ v end {w}",
    "٣ arabic digit {w}",
    "<*> literal param {w}",
    "key=value user_{w} id={n}",
    "conn::open host_{w}::port {n}",
    "user {w} logged in from 10.0.{n}.{n} after {n} attempts",
    "error code 0x{h} at {h}:{h}:{h}:{h}",
    "tab\tseparated\tline {w}",
    " leading and trailing spaces {w} ",
    "único ñandú {w}",
    "日本語 ログ {w} 行",
    "{w} " * 12 + "long tail",
    "{w}",
]
words = ["alice", "bob", "carol", "dave", "eve", "frank", "x1", "y2", "z", "json://w", "py/object"]


def fill(t):
    out = t
    while "{n}" in out or "{w}" in out or "{h}" in out:
        out = out.replace("{n}", str(rng.randint(0, 999)), 1)
        out = out.replace("{w}", rng.choice(words), 1)
        out = out.replace("{h}", format(rng.randint(0, 0xFFFF), "x"), 1)
    return out


lines = [fill(rng.choice(templates)) for _ in range(2000)]
path = pathlib.Path(__file__).resolve().parent.parent / "tests/parity/data/Edge_2k.log"
path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
print(f"wrote {len(lines)} lines to {path}")

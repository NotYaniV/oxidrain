"""Python `re` pattern -> fancy-regex pattern, or Reject.

Walks CPython's own parse tree (escapes, verbose mode and classes already resolved), so this
only maps opcodes. Anything unknown is rejected and the whole masker stays in Python.
"""
import functools
import os
import re

try:  # 3.11+
    from re import _constants as C
    from re import _parser as P
except ImportError:  # 3.10
    import sre_constants as C  # type: ignore[no-redef]
    import sre_parse as P  # type: ignore[no-redef]

from oxidrain.masking import MaskingInstruction

_ALLOWED_FLAGS = re.UNICODE | re.VERBOSE | re.DOTALL | re.MULTILINE
_SURR = (0xD800, 0xDFFF)
DFA = "dfa"  # third value of `relax`, see _node


class Reject(Exception):
    pass


class _NoRelax(Exception):
    pass


def _ranges(lo, hi):
    """lo..hi minus surrogates (not Unicode scalar values, never in a Rust &str)."""
    if hi < _SURR[0] or lo > _SURR[1]:
        return [(lo, hi)]
    out = []
    if lo < _SURR[0]:
        out.append((lo, _SURR[0] - 1))
    if hi > _SURR[1]:
        out.append((_SURR[1] + 1, hi))
    return out


def _cls_item(lo, hi):
    return "".join(f"\\x{{{a:x}}}" if a == b else f"\\x{{{a:x}}}-\\x{{{b:x}}}" for a, b in _ranges(lo, hi))


@functools.cache
def _category(code):
    """Python's own \\d \\w \\s as explicit ranges, so UCD version and set quirks match exactly."""
    rx = {"d": r"\d+", "w": r"\w+", "s": r"\s+"}[code]
    everything = "".join(map(chr, range(0x110000)))
    return tuple((m.start(), m.end() - 1) for m in re.finditer(rx, everything))


def _complement(ranges):
    out, nxt = [], 0
    for lo, hi in ranges:
        if lo > nxt:
            out.append((nxt, lo - 1))
        nxt = hi + 1
    if nxt <= 0x10FFFF:
        out.append((nxt, 0x10FFFF))
    return tuple(out)


_CATS = {
    C.CATEGORY_DIGIT: ("d", False), C.CATEGORY_NOT_DIGIT: ("d", True),
    C.CATEGORY_WORD: ("w", False), C.CATEGORY_NOT_WORD: ("w", True),
    C.CATEGORY_SPACE: ("s", False), C.CATEGORY_NOT_SPACE: ("s", True),
}


def _cat_ranges(cat):
    if cat not in _CATS:
        raise Reject(f"unsupported category {cat}")
    code, neg = _CATS[cat]
    r = _category(code)
    return _complement(r) if neg else r


def _cls(items):
    body, neg = [], False
    for op, av in items:
        if op is C.NEGATE:
            neg = True
        elif op is C.LITERAL:
            body.append(_cls_item(av, av))
        elif op is C.RANGE:
            body.append(_cls_item(*av))
        elif op is C.CATEGORY:
            body.extend(_cls_item(lo, hi) for lo, hi in _cat_ranges(av))
        else:
            raise Reject(f"unsupported class item {op}")
    inner = "".join(body)
    if not inner:  # only surrogates: can never match a valid str
        return "[^\\x{0}-\\x{10ffff}]" if not neg else "(?s:.)"
    return f"[{'^' if neg else ''}{inner}]"


def _word():
    return _cls([(C.CATEGORY, C.CATEGORY_WORD)])


def _emit(sub, flags, relax):
    return "".join(_node(op, av, flags, relax) for op, av in sub)


def _node(op, av, flags, relax):
    """relax=True: lookarounds/atomicity stripped, a superset for the regex-crate prefilter.
    relax=DFA: exact on ASCII text and free of anything a DFA lacks, or _NoRelax."""
    if relax is DFA and (op in (C.ASSERT, C.ASSERT_NOT) or op is getattr(C, "ATOMIC_GROUP", None)
                         or op is getattr(C, "POSSESSIVE_REPEAT", None)):
        raise _NoRelax
    if op is C.LITERAL:
        if _SURR[0] <= av <= _SURR[1]:
            raise Reject("surrogate literal")
        return f"\\x{{{av:x}}}"
    if op is C.NOT_LITERAL:
        return _cls([(C.NEGATE, None), (C.LITERAL, av)])
    if op is C.ANY:
        return "(?s:.)" if flags & re.DOTALL else "."
    if op is C.IN:
        return _cls(av)
    if op is C.BRANCH:
        return "(?:" + "|".join(_emit(alt, flags, relax) for alt in av[1]) + ")"
    if op is C.SUBPATTERN:
        group, add, dele, p = av
        if add & ~_ALLOWED_FLAGS:
            raise Reject(f"unsupported scoped flags {int(add):#x}")
        inner = _emit(p, (flags | add) & ~dele, relax)
        return f"({inner})" if group is not None else f"(?:{inner})"
    if op in (C.MAX_REPEAT, C.MIN_REPEAT) or op is getattr(C, "POSSESSIVE_REPEAT", None):
        lo, hi, p = av
        q = f"{{{lo},}}" if hi is C.MAXREPEAT or hi == C.MAXREPEAT else f"{{{lo},{hi}}}"
        s = f"(?:{_emit(p, flags, relax)}){q}"
        if op is C.MIN_REPEAT:
            return s + "?"
        return s if op is C.MAX_REPEAT or relax else f"(?>{s})"
    if op is getattr(C, "ATOMIC_GROUP", None):
        return f"(?{':' if relax else '>'}{_emit(av, flags, relax)})"
    if op in (C.ASSERT, C.ASSERT_NOT):
        if relax:
            return ""
        direction, p = av
        kind = ("=" if op is C.ASSERT else "!")
        return f"(?{'<' if direction < 0 else ''}{kind}{_emit(p, flags, relax)})"
    if op is C.GROUPREF:
        if relax:
            raise _NoRelax
        return f"(?:\\{av})"
    if op is C.AT:
        m = flags & re.MULTILINE
        if av in (C.AT_BOUNDARY, C.AT_NON_BOUNDARY):
            if relax is DFA:
                return "(?-u:\\b)" if av is C.AT_BOUNDARY else "(?-u:\\B)"
            if relax:
                return ""
            w = _word()
            same, diff = f"(?:(?<={w})(?={w})|(?<!{w})(?!{w}))", f"(?:(?<={w})(?!{w})|(?<!{w})(?={w}))"
            return diff if av is C.AT_BOUNDARY else same
        if av is C.AT_BEGINNING:
            return "(?m:^)" if m else "\\A"
        if av is C.AT_BEGINNING_STRING:
            return "\\A"
        if av is C.AT_END and relax is DFA and not m:
            raise _NoRelax
        if av is C.AT_END:  # Python $ also matches before a final \n
            return "(?m:$)" if m else "" if relax else "(?=\\n?\\z)"
        if av is C.AT_END_STRING:
            return "\\z"
        raise Reject(f"unsupported anchor {av}")
    raise Reject(f"unsupported opcode {op}")


def _side(node, direction, flags):
    """Alternatives of a leading lookbehind (direction -1) or trailing lookahead (+1) group, as
    consumed regex-crate text: ([(text, width)], anchor_alt). None if it is not that shape."""
    op, av = node
    if op is C.SUBPATTERN:
        _, add, dele, p = av
        if add or dele or len(p) != 1:
            return None
        op, av = p[0]
    alts = av[1] if op is C.BRANCH else [[(op, av)]]
    out, anchor = [], None
    for alt in alts:
        if len(alt) != 1:
            return None
        aop, aav = alt[0]
        if aop is C.ASSERT and aav[0] == direction:
            lo, hi = aav[1].getwidth()
            if direction < 0 and lo != hi:
                return None
            out.append((_emit(aav[1], flags, False), lo if lo == hi else -1))
        elif aop is C.AT and direction < 0 and aav in (C.AT_BEGINNING, C.AT_BEGINNING_STRING) \
                and not (aav is C.AT_BEGINNING and flags & re.MULTILINE):
            anchor = "\\A"
        elif aop is C.AT and direction > 0 and aav in (C.AT_END, C.AT_END_STRING):  # width 0
            anchor = "(?m:$)" if aav is C.AT_END and flags & re.MULTILINE else \
                "\\n?\\z" if aav is C.AT_END else "\\z"
            out.append((anchor, 0))
        else:
            return None
    if direction < 0 and len({w for _, w in out}) > 1:
        return None
    return out, anchor


def _consumed(tree, flags):
    """Drain3's idiom `((?<=C)|^) X ((?=C)|$)` with the lookarounds *consumed*: plain regex-crate
    patterns (no backtracking VM), the real match in group `m`. (first, rest or None, lookbehind
    width in chars). `first` is used for the search from 0 (it has the ^ alternative, tried first:
    it gives the smaller real start); `rest` after a match, restarted `width` chars before its end.
    Exact: consumed start -> real start is strictly increasing, and leftmost-first order equals
    Python's backtracking order. Rust checks the middle has no fancy features (it must compile)."""
    items = list(tree)
    lb = _side(items[0], -1, flags) if items else None
    if lb:
        items = items[1:]
    la = _side(items[-1], 1, flags) if items else None
    if la:
        items = items[:-1]
    if not items or not (lb or la):
        return None
    middle = f"(?P<m>{_emit(items, flags, False)})"
    tail = "(?:" + "|".join(t for t, _ in la[0]) + ")" if la else ""
    # ahead: chars the lookahead consumed when the match ends before end of text (so Rust can skip
    # captures); 0 = no lookahead; None = unknown (variable width, or a mid-text zero-width anchor).
    ahead = 0
    if la:
        widths = {w for t, w in la[0] if t not in ("\\n?\\z", "\\z")}
        multiline_end = any(t == "(?m:$)" for t, _ in la[0])
        ahead = widths.pop() if len(widths) == 1 and not multiline_end else None
        ahead = None if ahead == -1 else ahead
    if not lb:
        return middle + tail, middle + tail, 0, ahead
    alts, anchor = lb
    body = "|".join(t for t, _ in alts)
    width = alts[0][1] if alts else 0
    first = "(?:" + "|".join(([anchor] if anchor else []) + ([body] if body else [])) + ")" + middle + tail
    rest = f"(?:{body}){middle}{tail}" if body else None
    return first, rest, width, ahead


def _one_char(node, direction, flags):
    """A one-character lookaround as (class text, negated), or None."""
    op, av = node
    if op not in (C.ASSERT, C.ASSERT_NOT) or av[0] != direction or len(av[1]) != 1 \
            or av[1][0][0] not in (C.LITERAL, C.NOT_LITERAL, C.IN):
        return None
    return _emit(av[1], flags, DFA), op is C.ASSERT_NOT


def _ascii(tree, flags):
    """The pattern split for the ASCII matcher in mask.rs, or None if it does not fit:
    (lookbehind [(text, negated)], may start at 0, X + lookahead, has a lookahead, which may be
    end of text). End of text is written as byte 0xff, which the matcher appends. Like `_consumed`, the lookahead is consumed, but the lookbehind
    is checked by the caller, which tries X at each position where it holds."""
    items = list(tree)

    def alternatives(node):
        op, av = node
        if op is C.SUBPATTERN and not av[1] and not av[2] and len(av[3]) == 1:
            op, av = av[3][0]
        return [list(a) for a in av[1]] if op is C.BRANCH else [[(op, av)]]

    def side(node, direction):
        out, edge = [], False
        for alt in alternatives(node):
            if len(alt) != 1:
                return None
            op, av = alt[0]
            one = _one_char(alt[0], direction, flags)
            if one:
                out.append(one)
                edge |= one[1]  # a negative lookaround also holds at the edge of the text
            elif direction < 0 and op is C.ASSERT and av[0] < 0 and all(o is C.LITERAL for o, _ in av[1]):
                out.append((_emit(av[1], flags, DFA), False))
            elif op is C.AT and not flags & re.MULTILINE and av in (
                    (C.AT_BEGINNING, C.AT_BEGINNING_STRING) if direction < 0 else (C.AT_END, C.AT_END_STRING)):
                edge = True
            elif op is C.AT and av is (C.AT_BEGINNING_STRING if direction < 0 else C.AT_END_STRING):
                edge = True
            else:
                return None
        return out, edge

    behind = side(items[0], -1)
    if behind:
        items = items[1:]
    ahead = side(items[-1], 1) if items else None
    if ahead:
        items = items[:-1]
    if not items or P.SubPattern(tree.state, items).getwidth()[0] < 1:
        return None
    body = _emit(items, flags, DFA)
    if ahead:
        alts = [f"[\\x{{0}}-\\x{{7f}}--[{t}]]" if neg else t for t, neg in ahead[0]]
        if ahead[1]:
            alts.append("\\n?(?-u:\\xff)")
        body = f"(?:{body})(?:{'|'.join(alts)})"
    anywhere = [("[\\x{0}-\\x{7f}]", False)], True
    return (*(behind or anywhere), body, bool(ahead), bool(ahead and ahead[1]))


def translate(pattern, flags=0):
    """(exact fancy-regex pattern, relaxed regex-crate superset or None, consumed form or None,
    ASCII form or None), or raise Reject."""
    if not isinstance(pattern, str):
        raise Reject("bytes pattern")
    try:
        tree = P.parse(pattern, flags)
    except re.error as e:
        raise Reject(f"parse error: {e}") from None
    gflags = tree.state.flags
    if gflags & ~_ALLOWED_FLAGS:
        raise Reject(f"unsupported flags {int(gflags & ~_ALLOWED_FLAGS):#x}")
    if tree.getwidth()[0] < 1:
        raise Reject("pattern can match the empty string")
    exact = _emit(tree, gflags, False)
    try:
        relaxed = _emit(tree, gflags, True)
    except _NoRelax:
        relaxed = None
    try:
        consumed = _consumed(tree, gflags)
    except (Reject, _NoRelax):
        consumed = None
    try:
        ascii_form = _ascii(tree, gflags)
    except (Reject, _NoRelax):
        ascii_form = None
    return exact, relaxed, consumed, ascii_form


def compile_masker(masker):
    """(_core.Masker, None) on the Rust path (no rules = identity), else (None, reason). One untranslatable rule keeps the whole masker in Python."""
    if os.environ.get("OXIDRAIN_MASKING") == "python":
        return None, "OXIDRAIN_MASKING=python"
    rules = []
    for mi in masker.masking_instructions:
        if type(mi).mask is not MaskingInstruction.mask:
            return None, f"{type(mi).__name__} overrides mask()"
        repl = masker.mask_prefix + mi.mask_with + masker.mask_suffix
        if "\\" in repl:
            return None, f"replacement {repl!r} contains a backslash"
        try:
            rules.append((*translate(mi.regex.pattern, mi.regex.flags), repl))
        except Reject as e:
            return None, f"pattern {mi.regex.pattern!r}: {e}"
    from oxidrain import _core
    try:
        return _core.Masker(rules), None
    except ValueError as e:
        return None, f"fancy-regex rejected a pattern: {e}"


def python_mask(rust, masker):
    """Exact mask(str) -> str: Rust, re-masking in Python the lines Rust gives up on
    (lone surrogates, backtrack limit)."""
    rust_mask, py = rust.mask, masker.mask

    def mask(s):
        r = rust_mask(s)
        return py(s) if r is None else r

    return mask

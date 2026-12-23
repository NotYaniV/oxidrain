//! Rust masker: Python `re.sub` semantics for patterns already translated by
//! `oxidrain._translate` (which guarantees no pattern can match the empty string).
//!
//! Each rule has the exact fancy-regex pattern and, when possible, a "relaxed" twin with
//! lookarounds stripped. The twin matches a superset, so it runs on regex-crate
//! automata to find candidate starts; the exact pattern is then tried anchored at each.
//! Exact because every exact-match start is a relaxed-match start, and `find_at` returns
//! the leftmost one.

use std::borrow::Cow;
use std::sync::Mutex;

use fancy_regex::{Regex, RegexInput};
use regex_automata::meta::{Cache, Regex as MRegex};
use regex_automata::util::primitives::NonMaxUsize;
use regex_automata::{Input, PatternID};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyString;

use crate::ascii;

// Regex-crate automata are used through `regex_automata::meta` with explicit caches: the regex
// crate's internal cache pool takes a mutex for every thread but the first, and batch masking
// runs ~70 searches per line on 7 threads.
enum Finder {
    /// No fancy features: regex-crate automata alone (fancy-regex would delegate to them anyway).
    Plain(MRegex),
    Prefiltered(MRegex, Regex),
    Fancy(Regex),
    /// Lookarounds consumed (see `_translate._consumed`): `first` for the search from 0, `rest`
    /// after a match, restarted `back` chars before its end; the real match is group `m`.
    /// `ahead`: chars the lookahead consumed when a match ends before end of text (None: unknown).
    Consumed { first: MRegex, rest: Option<MRegex>, back: usize, ahead: Option<usize>, group: usize },
}

/// Per-thread search caches: two per rule (first/plain/prefilter, rest).
pub struct Caches {
    general: Vec<[Option<Cache>; 2]>,
    ascii: ascii::Scratch,
    out: String,
}

fn search(re: &MRegex, c: &mut Option<Cache>, s: &str, from: usize) -> Option<(usize, usize)> {
    let c = c.get_or_insert_with(|| re.create_cache());
    re.search_with(c, &Input::new(s).range(from..)).map(|m| (m.start(), m.end()))
}

/// Byte offset `n` chars after `i` (or the end).
fn fwd(s: &str, i: usize, n: usize) -> usize {
    s[i..].char_indices().nth(n).map_or(s.len(), |(j, _)| i + j)
}

/// Byte offset `n` chars before `i` (or 0).
fn back(s: &str, i: usize, n: usize) -> usize {
    if n == 0 {
        return i;
    }
    s[..i].char_indices().rev().nth(n - 1).map_or(0, |(j, _)| j)
}

fn group_m(re: &MRegex) -> Option<usize> {
    re.group_info().to_index(PatternID::ZERO, "m")
}

impl Finder {
    /// Leftmost match at or after `pos` as (start, end). Err = runtime failure (backtrack limit).
    fn find(&self, s: &str, mut pos: usize, c: &mut [Option<Cache>; 2]) -> Result<Option<(usize, usize)>, ()> {
        match self {
            Finder::Plain(re) => Ok(search(re, &mut c[0], s, pos)),
            Finder::Fancy(re) => re.find_from_pos(s, pos).map(|o| o.map(|m| (m.start(), m.end()))).map_err(drop),
            Finder::Consumed { first, rest, back: w, ahead, group } => {
                let (re, from, k) = if pos == 0 {
                    (first, 0, 0)
                } else {
                    let Some(rest) = rest else { return Ok(None) };
                    (rest, back(s, pos, *w), 1)
                };
                let Some((ms, me)) = search(re, &mut c[k], s, from) else { return Ok(None) };
                // Span without captures when unambiguous: the lookbehind consumed exactly `w`
                // chars unless `^` matched at 0; the lookahead consumed `ahead` chars unless the
                // match reached end of text (where `$`/`\z` may have consumed less).
                if let Some(a) = ahead {
                    if !(pos == 0 && ms == 0) && (*a == 0 || me < s.len()) {
                        return Ok(Some((fwd(s, ms, *w), back(s, me, *a))));
                    }
                }
                let mut slots = vec![None::<NonMaxUsize>; 2 * group + 2];
                let cache = c[k].get_or_insert_with(|| re.create_cache());
                re.search_slots_with(cache, &Input::new(s).range(from..), &mut slots);
                Ok(slots[2 * group].zip(slots[2 * group + 1]).map(|(a, b)| (a.get(), b.get())))
            }
            Finder::Prefiltered(pre, re) => loop {
                let Some((at, _)) = search(pre, &mut c[0], s, pos) else { return Ok(None) };
                match re.find_input(RegexInput::new(s).from_pos(at).anchored(true)) {
                    Ok(Some(m)) => return Ok(Some((m.start(), m.end()))),
                    Ok(None) => pos = at + s[at..].chars().next().map_or(1, char::len_utf8),
                    Err(_) => return Err(()),
                }
            },
        }
    }
}

#[pyclass(frozen, module = "oxidrain._core")]
pub struct Masker {
    // a RegexSet pre-pass to skip rules was tried; slower (union DFA) on Drain3's masks.
    rules: Vec<(Finder, String)>,
    /// All the rules again, for ASCII lines; None if some rule does not fit.
    ascii: Option<Vec<ascii::Group>>,
    /// Caches for `apply` callers without their own (per-line path).
    pool: Mutex<Vec<Caches>>,
}

impl Masker {
    /// `f` on the masked line. None = backtrack limit hit (or an empty match, which the
    /// translator rules out): the caller re-masks the raw line in Python, so output stays exact.
    pub fn apply<T>(&self, line: &str, f: impl FnOnce(&str) -> T) -> Option<T> {
        if self.rules.is_empty() {
            return Some(f(line));
        }
        let mut c = self.pool.lock().ok().and_then(|mut p| p.pop()).unwrap_or_else(|| self.caches());
        let r = self.apply_with(line, &mut c).map(f);
        if let Ok(mut p) = self.pool.lock() {
            p.push(c);
        }
        r
    }

    pub fn caches(&self) -> Caches {
        Caches {
            general: self.rules.iter().map(|_| [None, None]).collect(),
            ascii: ascii::Scratch::default(),
            out: String::new(),
        }
    }

    /// `apply` with the caller's caches (one `Caches` per thread).
    pub fn apply_with<'a>(&self, line: &'a str, caches: &'a mut Caches) -> Option<&'a str> {
        let Caches { general, ascii, out } = caches;
        if let Some(groups) = self.ascii.as_ref().filter(|_| line.is_ascii()) {
            if let Ok(masked) = ascii::mask(groups, line, ascii) {
                return Some(masked);
            }
        }
        match self.general(line, general)? {
            Cow::Borrowed(s) => Some(s),
            Cow::Owned(s) => {
                *out = s;
                Some(out)
            }
        }
    }

    fn general<'a>(&self, line: &'a str, caches: &mut [[Option<Cache>; 2]]) -> Option<Cow<'a, str>> {
        let mut cur = Cow::Borrowed(line);
        for ((finder, repl), c) in self.rules.iter().zip(caches.iter_mut()) {
            let (mut out, mut last) = (String::new(), 0);
            while let Some((a, b)) = finder.find(&cur, last, c).ok()? {
                if b == a {
                    return None;
                }
                out.push_str(&cur[last..a]);
                out.push_str(repl);
                last = b;
            }
            if last > 0 {
                out.push_str(&cur[last..]);
                cur = Cow::Owned(out);
            }
        }
        Some(cur)
    }
}

fn value_err(e: impl ToString) -> PyErr {
    PyValueError::new_err(e.to_string())
}

#[pymethods]
impl Masker {
    /// rules: [(exact fancy-regex pattern, relaxed regex-crate pattern or None,
    /// consumed (first, rest or None, back, ahead) or None, ASCII form or None, literal replacement)].
    #[new]
    #[allow(clippy::type_complexity)]
    fn new(rules: Vec<(String, Option<String>, Option<(String, Option<String>, usize, Option<usize>)>, Option<ascii::Form>, String)>) -> PyResult<Self> {
        let ascii = ascii::Group::all(rules.iter().map(|r| (r.3.as_ref().and_then(ascii::Rule::new), r.4.clone())).collect());
        let rules = rules
            .into_iter()
            .map(|(exact, relaxed, consumed, _, repl)| {
                // Consumed form only if every part compiles on the regex crate (no fancy features).
                let consumed = consumed.and_then(|(f, r, back, ahead)| {
                    let first = MRegex::new(&f).ok()?;
                    let rest = match r {
                        Some(r) => Some(MRegex::new(&r).ok()?),
                        None => None,
                    };
                    let group = group_m(&first)?;
                    if rest.as_ref().is_some_and(|r| group_m(r) != Some(group)) {
                        return None;
                    }
                    Some(Finder::Consumed { first, rest, back, ahead, group })
                });
                if let Some(f) = consumed {
                    return Ok((f, repl));
                }
                let finder = match relaxed {
                    Some(r) if r == exact => Finder::Plain(MRegex::new(&r).map_err(value_err)?),
                    Some(r) => Finder::Prefiltered(
                        MRegex::new(&r).map_err(value_err)?,
                        Regex::new(&exact).map_err(value_err)?,
                    ),
                    None => Finder::Fancy(Regex::new(&exact).map_err(value_err)?),
                };
                Ok((finder, repl))
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Self { rules, ascii, pool: Mutex::new(Vec::new()) })
    }

    /// Whether ASCII lines take the fast matcher (for tests).
    #[getter]
    fn ascii(&self) -> bool {
        self.ascii.is_some()
    }

    /// Masked line, or None if this line must be masked in Python (lone surrogates, backtrack limit).
    /// An untouched line comes back as the same str object.
    fn mask<'py>(&self, line: &Bound<'py, PyString>) -> Option<Bound<'py, PyString>> {
        let raw = line.to_str().ok()?;
        self.apply(raw, |masked| {
            if masked == raw {
                line.clone()
            } else {
                PyString::new(line.py(), masked)
            }
        })
    }
}

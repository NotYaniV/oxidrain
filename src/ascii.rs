//! Masking for ASCII lines, which is nearly every log line.
//!
//! A match can only start where the previous byte satisfies the rule's lookbehind and the next two
//! bytes can begin the pattern. One pass over the line finds those positions for every rule at
//! once; an anchored DFA then runs at each, leftmost first, which is what `re.sub` does. The DFA
//! is leftmost-first, so it ends where Python's backtracking ends. Patterns that do not fit
//! (see `_translate._ascii`) and ambiguous lines go to the general matcher in `mask`.

use regex_automata::dfa::{dense, Automaton, StartKind};
use regex_automata::nfa::thompson;
use regex_automata::util::{primitives::StateID, start};
use regex_automata::{Anchored, MatchKind};
use regex_syntax::hir::{Class, ClassUnicode, ClassUnicodeRange, Hir, HirKind, Look};

/// `_translate._ascii`: lookbehinds, whether a match may start at 0, X plus consumed lookahead,
/// whether there is a lookahead, whether it may be the end of the text (written as `END`).
pub type Form = (Vec<(String, bool)>, bool, String, bool, bool);

/// Stands for the end of the text in a consumed lookahead; not an ASCII byte.
const END: u8 = 0xff;

/// Set of ASCII bytes.
type Set = [bool; 128];

pub struct Rule {
    /// Bytes allowed before a match, and whether it may start at 0.
    behind: Set,
    at_start: bool,
    /// Lookbehind of several bytes; `behind` then holds its last byte.
    literal: Vec<u8>,
    dfa: dense::DFA<Vec<u32>>,
    /// Start state by previous byte; the last one is for the start of the text.
    starts: Vec<StateID>,
    /// Bytes a match can start with.
    first: Set,
    /// Bytes that can follow the first one, in or after a match.
    second: Set,
    /// The DFA consumes a lookahead, which may be the end of the text (`END`).
    looks_ahead: bool,
    at_end: bool,
}

/// `hir` without the chars above ASCII, which cannot occur in the text.
fn ascii_only(hir: &Hir) -> Hir {
    match hir.kind() {
        HirKind::Class(Class::Unicode(c)) => {
            let mut c = c.clone();
            c.intersect(&ClassUnicode::new([ClassUnicodeRange::new('\0', '\x7f')]));
            Hir::class(Class::Unicode(c))
        }
        HirKind::Repetition(r) => Hir::repetition(r.with(ascii_only(&r.sub))),
        HirKind::Capture(c) => ascii_only(&c.sub),
        HirKind::Concat(v) => Hir::concat(v.iter().map(ascii_only).collect()),
        HirKind::Alternation(v) => Hir::alternation(v.iter().map(ascii_only).collect()),
        _ => hir.clone(),
    }
}

/// Union of one-char classes, each maybe negated.
fn set(classes: &[(String, bool)]) -> Option<Set> {
    let mut out = [false; 128];
    for (text, negated) in classes {
        let hir = regex_syntax::parse(text).ok()?;
        let has = |b: u8| match hir.kind() {
            HirKind::Class(Class::Unicode(c)) => Some(c.iter().any(|r| (r.start()..=r.end()).contains(&char::from(b)))),
            HirKind::Literal(l) if l.0.len() == 1 || !l.0.is_ascii() => Some(*l.0 == [b]),
            _ => None,
        };
        for b in 0..128u8 {
            out[b as usize] |= has(b)? != *negated;
        }
    }
    Some(out)
}

impl Rule {
    /// None: use the general matcher.
    pub fn new((behind, at_start, body, looks_ahead, at_end): &Form) -> Option<Self> {
        let (mut literal, mut classes) = (Vec::new(), behind.clone());
        if let [(text, false)] = &behind[..] {
            if let HirKind::Literal(l) = regex_syntax::parse(text).ok()?.kind() {
                literal = l.0.to_vec();
                classes = vec![(format!("\\x{{{:x}}}", literal.last()?), false)];
            }
        }
        let behind = set(&classes)?;
        let hir = ascii_only(&regex_syntax::ParserBuilder::new().utf8(false).build().parse(body).ok()?);
        if *at_end && hir.properties().look_set().contains_anchor_line() | hir.properties().look_set().contains(Look::End) {
            return None; // these would see END as text
        }
        let nfa = thompson::Compiler::new()
            .configure(thompson::Config::new().utf8(false).which_captures(thompson::WhichCaptures::None))
            .build_from_hir(&hir)
            .ok()?;
        let dfa = dense::Builder::new()
            .configure(
                dense::Config::new()
                    .match_kind(MatchKind::LeftmostFirst)
                    .start_kind(StartKind::Anchored)
                    .accelerate(false)
                    .dfa_size_limit(Some(1 << 20))
                    .determinize_size_limit(Some(1 << 22)),
            )
            .build_from_nfa(&nfa)
            .ok()?;
        let config = start::Config::new().anchored(Anchored::Yes);
        let starts = (0..=128u8)
            .map(|b| dfa.start_state(&config.clone().look_behind((b < 128).then_some(b))).ok())
            .collect::<Option<Vec<_>>>()?;
        let mut first = [false; 128];
        for (b, f) in first.iter_mut().enumerate() {
            *f = starts.iter().any(|&s| !dfa.is_dead_state(dfa.next_state(s, b as u8)));
        }
        let mut after: Vec<StateID> = (0..128 * starts.len()).map(|i| dfa.next_state(starts[i / 128], (i % 128) as u8)).collect();
        after.sort_unstable();
        after.dedup();
        let second = std::array::from_fn(|b| after.iter().any(|&s| !dfa.is_dead_state(dfa.next_state(s, b as u8))));
        Some(Self { behind, at_start: *at_start, literal, dfa, starts, first, second, looks_ahead: *looks_ahead, at_end: *at_end })
    }

    /// End of the match starting at `at`. Err: ambiguous, or `budget` (bytes to look at) spent.
    #[inline]
    fn end(&self, text: &[u8], at: usize, budget: &mut usize) -> Result<Option<usize>, ()> {
        if at > 0 && !text[..at].ends_with(&self.literal) {
            return Ok(None);
        }
        let mut state = self.starts[if at == 0 { 128 } else { text[at - 1] as usize }];
        let mut end = None;
        let mut i = at;
        // Match states are reached one byte late. True: dead (there are no quit states).
        let mut step = |b: u8, i: usize| {
            state = self.dfa.next_state(state, b);
            if self.dfa.is_special_state(state) {
                if !self.dfa.is_match_state(state) {
                    return true;
                }
                end = Some(i);
            }
            false
        };
        while i < text.len() && !step(text[i], i) {
            i += 1;
        }
        if i == text.len() && !(self.at_end && step(END, i)) {
            i += usize::from(self.at_end);
            if self.dfa.is_match_state(self.dfa.next_eoi_state(state)) {
                end = Some(i);
            }
        }
        *budget = budget.checked_sub(i - at).ok_or(())?;
        // Give back the lookahead: one byte, or an optional newline and END.
        match end {
            Some(e) if e > text.len() && text.ends_with(b"\n") => Err(()),
            Some(e) => Ok(Some(e - usize::from(self.looks_ahead))),
            None => Ok(None),
        }
    }
}

/// Up to eight rules whose candidate starts are found together, one bit per rule.
pub struct Group {
    rules: Vec<(Rule, String)>,
    /// By byte, one bit per rule: `first`, then from bit 8 `behind`, then from bit 16 `second`.
    table: [u32; 128],
    at_start: u8,
    /// Per rule: the rules that can start with a byte of its replacement.
    added: Vec<u8>,
}

/// Buffers for `mask`.
#[derive(Default)]
pub struct Scratch {
    starts: Vec<u8>,
    text: String,
    next: String,
}

impl Group {
    /// None unless every rule fits and every replacement is ASCII.
    pub fn all(rules: Vec<(Option<Rule>, String)>) -> Option<Vec<Group>> {
        let mut rules: Vec<(Rule, String)> =
            rules.into_iter().map(|(r, repl)| r.filter(|_| repl.is_ascii()).map(|r| (r, repl))).collect::<Option<_>>()?;
        let mut out = Vec::new();
        while !rules.is_empty() {
            let rest = rules.split_off(rules.len().min(8));
            let bits = |f: &dyn Fn(&Rule) -> bool| rules.iter().enumerate().fold(0, |m, (i, (r, _))| m | u8::from(f(r)) << i);
            let table: [u32; 128] =
                std::array::from_fn(|b| u32::from_le_bytes([bits(&|r| r.first[b]), bits(&|r| r.behind[b]), bits(&|r| r.second[b]), 0]));
            let at_start = bits(&|r| r.at_start);
            let added = rules.iter().map(|(_, repl)| repl.bytes().fold(0, |m, b| m | table[b as usize] as u8)).collect();
            out.push(Group { rules, table, at_start, added });
            rules = rest;
        }
        Some(out)
    }

    /// Mark every rule's candidate starts. Returns the rules that can start with some byte of the
    /// text, wherever it is.
    fn scan(&self, text: &[u8], starts: &mut Vec<u8>) -> u8 {
        starts.clear();
        let Some((&b, rest)) = text.split_first() else { return 0 };
        let of = |b: u8| self.table[(b & 127) as usize];
        let (mut behind, mut cur) = (u32::from(self.at_start), of(b));
        let mut seen = cur;
        starts.extend(rest.iter().map(|&b| {
            let next = of(b);
            let start = behind & cur & next >> 16;
            behind = cur >> 8;
            cur = next;
            seen |= next;
            start as u8
        }));
        starts.push((behind & cur) as u8);
        seen as u8
    }
}

/// First position at or after `from` with a bit of `rule` set.
#[inline]
fn next_start(starts: &[u8], from: usize, rule: u8) -> Option<usize> {
    let mut i = from;
    let word = u64::from(rule) * 0x0101_0101_0101_0101;
    while let Some(w) = starts.get(i..i + 8) {
        let hit = u64::from_le_bytes(w.try_into().expect("8 bytes")) & word;
        if hit != 0 {
            return Some(i + (hit.trailing_zeros() / 8) as usize);
        }
        i += 8;
    }
    starts.get(i..)?.iter().position(|s| s & rule != 0).map(|j| i + j)
}

/// Apply every rule in order to an ASCII line. Err: use the general matcher.
pub fn mask<'a>(groups: &[Group], line: &'a str, s: &'a mut Scratch) -> Result<&'a str, ()> {
    let Scratch { starts, text, next } = s;
    let mut changed = false;
    let mut budget = 32 * line.len() + 256;
    for g in groups {
        let mut seen = g.scan(if changed { &*text } else { line }.as_bytes(), starts);
        let mut stale = false; // `starts` is for an earlier version of the text
        for (k, (rule, repl)) in g.rules.iter().enumerate() {
            let bit = 1u8 << k;
            if seen & bit == 0 {
                continue;
            }
            if stale {
                seen = g.scan(text.as_bytes(), starts);
                stale = false;
            }
            let cur: &str = if changed { &*text } else { line };
            let mut last = 0;
            let mut from = 0;
            while let Some(at) = next_start(starts, from, bit) {
                match rule.end(cur.as_bytes(), at, &mut budget)? {
                    Some(end) => {
                        if last == 0 {
                            next.clear();
                        }
                        next.push_str(&cur[last..at]);
                        next.push_str(repl);
                        (last, from) = (end, end);
                    }
                    None => from = at + 1,
                }
            }
            if last > 0 {
                next.push_str(&cur[last..]);
                std::mem::swap(text, next);
                (changed, stale) = (true, true);
                seen |= g.added[k];
            }
        }
    }
    Ok(if changed { &*text } else { line })
}

//! Writes the rest of a table ahead of the model as guesses: records whose values stand in the prompt,
//! in a tool result or in the reasoning. Their ids go to the engine (`AHEAD`), which checks each one.

use crate::tokenizer::{FxBuild, Rendered, Tokenizer};
use std::collections::HashMap;
use std::ops::Range;

/// The most ids one text holds (the engine's limit).
pub const MAX_IDS: usize = 4096;
/// A text is written this far, in bytes.
const MAX_BYTES: usize = 16_000;
/// Bytes of the source kept, the last ones.
const MAX_SOURCE: usize = 256 << 10;
/// Bytes at the reply's end searched for records.
const LOOK_BACK: usize = 6_000;
/// Shorter texts are not sent.
const MIN_IDS: usize = 48;
/// Fewer ids left than this: the next text is written.
const LOW: usize = 640;
/// Right ids needed before sending again after a wrong text; grows fourfold.
const PROOF: usize = 16;
const MAX_PROOF: usize = 1024;
/// Right ids without a long step: the text is sent again.
const UNUSED: usize = 128;
/// A longer step took its ids from a text or a long draft.
const SMALL_STEP: usize = 8;

type Id = u32;

/// Which signs part two fields: the usual ones, blanks too, or blanks and every sign but `=`.
#[derive(Clone, Copy, PartialEq)]
enum Signs {
    Table,
    Blanks,
    Words,
}

fn is_sign(b: u8) -> bool {
    matches!(b, b',' | b'|' | b';' | b'\t' | b'\n' | b'<' | b'>' | b'"' | b'\'' | b':' | b'=' | b'(' | b')' | b'[' | b']' | b'{' | b'}' | b'*')
}

/// The signs that begin at byte `i`: where they end (`i` when none do).
fn signs_at(s: &[u8], i: usize, signs: Signs) -> usize {
    let blank = |b: u8| matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C);
    let mut j = i;
    while j < s.len() && (is_sign(s[j]) && !(signs == Signs::Words && s[j] == b'=') || signs != Signs::Table && blank(s[j])) {
        j += 1;
    }
    if j > i || signs != Signs::Table || s[i] != b' ' {
        return j;
    }
    // " - ", " x ", " + ", and a blank between two digits
    if i + 2 < s.len() && matches!(s[i + 1], b'-' | b'x' | b'+') && s[i + 2] == b' ' {
        return i + 3;
    }
    if i > 0 && i + 1 < s.len() && s[i - 1].is_ascii_digit() && s[i + 1].is_ascii_digit() {
        return i + 1;
    }
    i
}

/// The complete fields of `s`, and where the open one behind them begins.
fn cut(s: &[u8], signs: Signs) -> (Vec<Range<usize>>, usize) {
    let (mut fields, mut from, mut i) = (Vec::new(), 0, 0);
    while i < s.len() {
        let end = signs_at(s, i, signs);
        if end == i {
            i += 1;
            continue;
        }
        let (mut a, mut b) = (from, i);
        while a < b && s[a] == b' ' {
            a += 1;
        }
        while b > a && s[b - 1] == b' ' {
            b -= 1;
        }
        if b > a {
            fields.push(a..b);
        }
        (from, i) = (end, end);
    }
    (fields, from)
}

/// The fields of the text the values come from, and where each value stands.
struct Source {
    ids: HashMap<Box<[u8]>, Id, FxBuild>,
    names: Vec<Box<[u8]>>,
    values: Vec<Id>,
    at: Vec<Vec<u32>>,
}

/// Places of a value looked at, at most.
const PLACES: usize = 64;

impl Source {
    fn new(text: &[u8], signs: Signs) -> Source {
        let mut s = Source { ids: HashMap::default(), names: Vec::new(), values: Vec::new(), at: Vec::new() };
        for f in cut(text, signs).0 {
            let id = s.name(&text[f]);
            s.at[id as usize].push(s.values.len() as u32);
            s.values.push(id);
        }
        s
    }

    fn name(&mut self, v: &[u8]) -> Id {
        if let Some(&i) = self.ids.get(v) {
            return i;
        }
        let i = self.names.len() as Id;
        self.ids.insert(v.into(), i);
        self.names.push(v.into());
        self.at.push(Vec::new());
        i
    }

    fn places(&self, v: Id) -> &[u32] {
        let p = self.at.get(v as usize).map_or(&[][..], |p| p.as_slice());
        &p[p.len().saturating_sub(PLACES)..]
    }

    fn value(&self, p: i64) -> Option<Id> {
        usize::try_from(p).ok().and_then(|p| self.values.get(p).copied())
    }

    /// The first place of `v` behind `after`, else its last.
    fn near(&self, v: Id, after: i64) -> Option<i64> {
        let p = self.at.get(v as usize)?;
        let i = p.partition_point(|&x| x as i64 <= after);
        p.get(i).or(p.last()).map(|&x| x as i64)
    }
}

/// A value that counts: its text before the number, the number, its step, its width with leading zeros (0: none).
fn even(a: &[u8], b: &[u8]) -> Option<(Vec<u8>, i64, i64, usize)> {
    let digits = |v: &[u8]| {
        let k = v.len() - v.iter().rev().take_while(|c| c.is_ascii_digit()).count();
        let d = &v[k..];
        (!d.is_empty() && d.len() <= 12).then(|| (k, std::str::from_utf8(d).unwrap().parse::<i64>().unwrap(), d[0] == b'0' && d.len() > 1))
    };
    let ((ka, na, zero), (kb, nb, _)) = (digits(a)?, digits(b)?);
    (a[..ka] == b[..kb] && na != nb).then(|| (a[..ka].to_vec(), na, na - nb, if zero { a.len() - ka } else { 0 }))
}

/// Where a field of the next records comes from.
enum Plan {
    /// the same in every record
    Fixed(Id),
    /// at distance `d` from the value of the field `back` fields before it, searched behind the place `seen`
    Near { back: usize, d: i64, seen: i64 },
    /// `d` fields further in the source each time
    Step { d: i64, at: i64 },
    Count(Vec<u8>, i64, i64, usize),
    /// as `Near`, but the value is what stands in the source's between its first `pre` and its last `post`
    Part { back: usize, d: i64, seen: i64, pre: Vec<u8>, post: Vec<u8> },
    Unknown,
}

/// The records a link must hold in.
const RECORDS: i64 = 3;
const NEAR: [i64; 24] = [1, 2, 3, 4, 5, 6, -1, -2, -3, -4, -5, -6, 7, 8, 9, 10, 11, 12, -7, -8, -9, -10, -11, -12];

/// The end of a reply that writes records.
struct Found<'a> {
    out: &'a [u8],
    fields: Vec<Range<usize>>,
    /// where the field begins that is being written
    open: usize,
    /// a record's fields
    p: usize,
}

impl Found<'_> {
    /// The record's bytes.
    fn len(&self) -> usize {
        let n = self.fields.len();
        self.fields[n - 1].end - self.fields[n - 1 - self.p].end
    }

    /// The signs in front of field `i`.
    fn sig(&self, i: usize) -> &[u8] {
        &self.out[if i > 0 { self.fields[i - 1].end } else { 0 }..self.fields[i].start]
    }
}

/// The record `out` ends in the middle of, if it has written three.
fn record(out: &[u8], signs: Signs) -> Option<Found<'_>> {
    let (fields, mut open) = cut(out, signs);
    while out.get(open) == Some(&b' ') {
        open += 1; // a blank in front of a value is one of its signs
    }
    let n = fields.len();
    if n < 3 {
        return None;
    }
    let mut f = Found { out, fields, open, p: 0 };
    let sig = |i: usize| f.sig(i);
    // the record's length in fields, tried over a longer stretch first
    let same = |p: usize, over: usize| (0..over.min(n - 1 - p)).all(|i| sig(n - 1 - i) == sig(n - 1 - i - p));
    let one = || n > 4 && (2..5).all(|i| sig(n - i) == sig(n - 1));
    let p = [30, 0].into_iter().find_map(|far| (1..=((n - 1) / 2).min(40)).find(|&p| same(p, (2 * p - 1).max(far)) && (p > 1 || one())))?;
    if n < 3 * p + 1 {
        return None; // fewer than three records
    }
    if signs != Signs::Table && !(n - p..n).any(|i| sig(i).contains(&b'\n')) {
        return None; // blank-parted fields need a line end in the record
    }
    f.p = p;
    Some(f)
}

/// The records behind what was found as far as they can be told.
fn write(src: &mut Source, found: &Found) -> Option<Vec<u8>> {
    let Found { out, fields, open, p } = found;
    let (out, open, p, n) = (*out, *open, *p, fields.len());
    let sig = |i: usize| found.sig(i);
    let x: Vec<Id> = fields[n.saturating_sub(RECORDS as usize * p + 14)..].iter().map(|f| src.name(&out[f.clone()])).collect();
    let m = x.len();
    let get = |i: i64| usize::try_from(i).ok().and_then(|i| x.get(i).copied());
    let (m1, pi) = (m as i64, p as i64);
    let mut plan: Vec<Plan> = Vec::with_capacity(p);
    for i in 0..pi {
        let (a, b, c) = (get(m1 - pi + i)?, get(m1 - 2 * pi + i)?, get(m1 - 3 * pi + i));
        plan.push(linked(src, &get, m1, pi, i).or_else(|| (a == b).then_some(Plan::Fixed(a))).or_else(|| stepped(src, a, b, c)).unwrap_or_else(|| {
            let of = |v: Id| &src.names[v as usize];
            match (even(of(a), of(b)), c.and_then(|c| even(of(b), of(c)))) {
                (Some(e), Some(f)) if f.2 == e.2 => Plan::Count(e.0, e.1, e.2, e.3),
                _ => part(src, &get, m1, pi, i).unwrap_or(Plan::Unknown),
            }
        }));
        if matches!(plan.last(), Some(Plan::Unknown)) {
            break; // the text ends there
        }
    }
    let (last, begun) = (&out[fields[n - 1].end..open], &out[open..]);
    let first = sig(n - p);
    if !first.starts_with(last) || first.len() > last.len() && !begun.is_empty() {
        return None; // not the signs a record goes on with
    }
    let (mut t, mut y): (Vec<u8>, Vec<Id>) = (Vec::new(), x);
    'all: while t.len() < MAX_BYTES {
        for (i, f) in plan.iter_mut().enumerate() {
            let s = sig(n - p + i);
            t.extend_from_slice(if y.len() == m { &s[last.len()..] } else { s });
            let v = match f {
                Plan::Fixed(v) => Some(*v),
                Plan::Near { back, d, seen } => src.near(y[y.len() - *back], *seen).and_then(|q| {
                    *seen = q;
                    src.value(q + *d)
                }),
                Plan::Step { d, at } => {
                    *at += *d;
                    src.value(*at)
                }
                Plan::Count(w, a, d, width) => {
                    *a += *d;
                    (*a >= 0).then(|| src.name(&[w, format!("{a:0width$}", width = *width).as_bytes()].concat()))
                }
                Plan::Part { back, d, seen, pre, post } => src.near(y[y.len() - *back], *seen).and_then(|q| {
                    *seen = q;
                    let v = src.value(q + *d)?;
                    let v = src.names[v as usize].strip_prefix(&pre[..])?.strip_suffix(&post[..])?.to_vec();
                    (!v.is_empty()).then(|| src.name(&v))
                }),
                Plan::Unknown => None,
            };
            let Some(v) = v else { break 'all };
            t.extend_from_slice(&src.names[v as usize]);
            y.push(v);
        }
    }
    let t = t.strip_prefix(begun)?;
    (!t.is_empty()).then(|| t.to_vec())
}

/// In each of the last `RECORDS` records the value stood at one distance from the value of a field shortly before it.
fn linked(src: &Source, get: &impl Fn(i64) -> Option<Id>, m: i64, p: i64, i: i64) -> Option<Plan> {
    let (a, b) = (get(m - p + i)?, get(m - 2 * p + i)?);
    for j in 1..p.min(14) {
        let (Some(u), Some(v)) = (get(m - p + i - j), get(m - 2 * p + i - j)) else { continue };
        if u == v {
            continue;
        }
        for d in NEAR {
            let hit = |k: Id, want: Id| src.places(k).iter().map(|&x| x as i64).filter(move |&q| src.value(q + d) == Some(want));
            let Some(w) = hit(v, b).next() else { continue };
            let before = |r: i64| get(m - r * p + i).zip(get(m - r * p + i - j)).is_none_or(|(c, k)| src.places(k).is_empty() || hit(k, c).next().is_some());
            if !(3..=RECORDS).all(before) {
                continue;
            }
            let q: Vec<i64> = hit(u, a).collect();
            let Some(&last) = q.last() else { continue };
            return Some(Plan::Near { back: j as usize, d, seen: q.iter().copied().find(|&x| x > w).unwrap_or(last) });
        }
    }
    None
}

/// As `linked`, for a value that is part of the source's: the same text stands before it and behind it there in each of the records.
fn part(src: &Source, get: &impl Fn(i64) -> Option<Id>, m: i64, p: i64, i: i64) -> Option<Plan> {
    let of = |v: Id| &src.names[v as usize][..];
    for j in 1..p.min(14) {
        let pair = |r: i64| get(m - r * p + i).zip(get(m - r * p + i - j));
        let ((a, u), (b, v), (c, w)) = (pair(1)?, pair(2)?, pair(3)?);
        let few = |k: Id| (1..=8).contains(&src.places(k).len());
        if u == v || of(b).len() < 2 || !few(u) || !few(v) || !few(w) {
            continue;
        }
        let there = |k: Id, d: i64| src.places(k).iter().filter_map(move |&q| src.value(q as i64 + d).map(|x| (q as i64, x)));
        for d in NEAR {
            for (_, x) in there(v, d) {
                let Some(at) = of(x).windows(of(b).len()).position(|y| y == of(b)) else { continue };
                let (pre, post) = (&of(x)[..at], &of(x)[at + of(b).len()..]);
                let holds = |want: Id, y: Id| of(y).len() == pre.len() + of(want).len() + post.len() && of(y).starts_with(pre) && of(y).ends_with(post) && &of(y)[pre.len()..of(y).len() - post.len()] == of(want);
                if let (Some((seen, _)), true) = (there(u, d).filter(|t| holds(a, t.1)).last(), there(w, d).any(|t| holds(c, t.1))) {
                    return Some(Plan::Part { back: j as usize, d, seen, pre: pre.to_vec(), post: post.to_vec() });
                }
            }
        }
    }
    None
}

/// From record to record the value goes on by one step in the source.
fn stepped(src: &Source, a: Id, b: Id, c: Option<Id>) -> Option<Plan> {
    let last = |v: Id| src.places(v).iter().rev().take(8).map(|&x| x as i64);
    let mut steps: Vec<i64> = last(a).flat_map(|p| last(b).map(move |q| p - q).chain(src.near(b, p - 61).map(|q| p - q))).filter(|d| *d != 0 && d.abs() <= 60).collect();
    steps.sort_by_key(|d| (d.abs(), *d < 0));
    let fits = |d: i64| c.is_none_or(|c| c == b || src.places(c).is_empty() || src.places(b).iter().any(|&q| src.value(q as i64 - d) == Some(c)));
    let d = steps.into_iter().find(|&d| fits(d))?;
    let at = src.places(a).iter().rev().map(|&q| q as i64).find(|&q| src.value(q - d) == Some(b))?;
    Some(Plan::Step { d, at })
}

/// A text for the engine: `ids[0]` is a guess for the reply's id number `at`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Text {
    pub at: u32,
    pub serial: u32,
    pub ids: Vec<u32>,
}

/// Whether tables are written ahead (the admin socket's `drafts`).
pub struct Drafts(std::sync::atomic::AtomicBool);

impl Default for Drafts {
    fn default() -> Self {
        Drafts(true.into())
    }
}

impl Drafts {
    pub fn ahead(&self) -> bool {
        self.0.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// `drafts off` and `drafts ahead` set it, `drafts` says it.
    pub fn command(&self, state: &str) -> String {
        match state {
            "" => {}
            "off" | "ahead" => self.0.store(state == "ahead", std::sync::atomic::Ordering::Relaxed),
            _ => return "error: drafts off | ahead".into(),
        }
        if self.ahead() { "ahead" } else { "off" }.into()
    }
}

/// A source: not asked for, being indexed by a thread of its own, or there.
enum Indexed {
    No,
    Coming(std::sync::mpsc::Receiver<Source>),
    Ready(Source),
}

/// A source up to this size is indexed on the spot.
const INLINE: usize = 16 << 10;

impl Indexed {
    /// The index of `text`; None while it is being made.
    fn get(&mut self, text: &[u8], signs: Signs) -> Option<&mut Source> {
        if let Indexed::No = self {
            *self = if text.len() <= INLINE {
                Indexed::Ready(Source::new(text, signs))
            } else {
                let (tx, rx) = std::sync::mpsc::channel();
                let text = text.to_vec();
                std::thread::spawn(move || drop(tx.send(Source::new(&text, signs))));
                Indexed::Coming(rx)
            };
        }
        if let Indexed::Coming(rx) = self {
            *self = Indexed::Ready(rx.try_recv().ok()?);
        }
        match self {
            Indexed::Ready(s) => Some(s),
            _ => None,
        }
    }
}

/// Ids written for the reply's places from `at` on, and how many of them have come.
struct Written {
    at: usize,
    ids: Vec<u32>,
    right: usize,
    /// of those, the ones that came in long steps
    long: usize,
    /// right ones since it was sent or since the last long step
    unused: usize,
}

impl Written {
    fn new(at: usize, ids: Vec<u32>) -> Written {
        Written { at, ids, right: 0, long: 0, unused: 0 }
    }

    /// The ids of a step, the first the reply's number `at`: false when one differs.
    fn came(&mut self, at: usize, step: &[u32]) -> bool {
        let want = &self.ids[(at - self.at).min(self.ids.len())..];
        let same = want.iter().zip(step).take_while(|(a, b)| a == b).count();
        self.right += same;
        if step.len() > SMALL_STEP {
            self.long += same;
            self.unused = 0;
        } else {
            self.unused += same;
        }
        same == want.len().min(step.len())
    }

    fn left(&self) -> usize {
        self.ids.len() - self.right
    }
}

/// The writer of one reply.
pub struct Ahead {
    /// what stands before the part that is being written (the prompt; for an answer the reasoning too)
    before: Vec<u8>,
    sources: [Indexed; 3],
    /// the ids of the reply, the first of this part, and the part's bytes with the end of each of its ids
    ids: Vec<u32>,
    part: usize,
    bytes: Vec<u8>,
    ends: Vec<usize>,
    max_new: usize,
    think_end: Option<u32>,
    sent: Option<Written>,
    proof: Option<Written>,
    /// how many right ids a text must show before one is sent (0: none needed)
    need: usize,
    grown: usize,
    /// one try a record: no other before this many bytes
    rest_until: usize,
    serial: u32,
    /// for the log: texts sent, those that went wrong, right ids
    pub texts: u32,
    pub wrong: u32,
    pub right: usize,
}

impl Ahead {
    /// `before`: text between the prompt and the reply; `max_new`: the reply's id limit.
    pub fn new(prompt: &Rendered, before: &[u8], max_new: usize, think_end: Option<u32>) -> Ahead {
        let mut b = Vec::new();
        let from = prompt.text.len().saturating_sub(MAX_SOURCE);
        let mut at = from;
        for r in prompt.ranges.iter().filter(|r| r.end > from) {
            b.extend_from_slice(&prompt.text.as_bytes()[at..r.start.max(at)]);
            b.push(b'\n'); // the chat's markers are left out
            at = r.end;
        }
        b.extend_from_slice(&prompt.text.as_bytes()[at..]);
        b.extend_from_slice(before);
        Ahead {
            before: b,
            sources: [Indexed::No, Indexed::No, Indexed::No],
            ids: Vec::new(),
            part: 0,
            bytes: Vec::new(),
            ends: Vec::new(),
            max_new,
            think_end,
            sent: None,
            proof: None,
            need: 0,
            grown: PROOF,
            rest_until: 0,
            serial: 0,
            texts: 0,
            wrong: 0,
            right: 0,
        }
    }

    /// The ids of one step came; the text to send the engine now, if there is one.
    pub fn step(&mut self, tok: &Tokenizer, ids: &[u32]) -> Option<Text> {
        let at = self.ids.len();
        self.ids.extend_from_slice(ids);
        for (k, &id) in ids.iter().enumerate() {
            if Some(id) == self.think_end {
                // the answer begins: the reasoning is part of its source
                self.before.extend_from_slice(b"\n");
                self.before.append(&mut self.bytes);
                self.sources = [Indexed::No, Indexed::No, Indexed::No];
                self.ends.clear();
                self.rest_until = 0;
                self.part = at + k + 1;
                continue;
            }
            self.bytes.extend_from_slice(tok.token_bytes(id));
            self.ends.push(self.bytes.len());
        }
        if let Some(w) = self.sent.as_mut() {
            let (was, ok) = (w.right, w.came(at, ids));
            self.right += w.right - was;
            if !ok {
                self.grown = if w.long >= 32 { PROOF } else { (self.grown * 4).min(MAX_PROOF) };
                self.need = self.grown;
                self.wrong += 1;
                self.sent = None;
            } else if w.left() == 0 {
                self.sent = None;
            }
        }
        if let Some(w) = self.proof.as_mut() {
            if !w.came(at, ids) {
                self.proof = None;
            } else if w.right >= self.need.min(w.ids.len()) {
                self.need = 0;
                self.proof = None;
            }
        }
        if let Some(w) = self.sent.as_mut().filter(|w| w.unused >= UNUSED && w.left() >= UNUSED) {
            w.unused = 0;
            let (at, ids) = (self.ids.len(), w.ids[w.right..].to_vec());
            return Some(self.send(at, ids));
        }
        if self.proof.is_some() || self.sent.as_ref().is_some_and(|w| w.left() >= LOW) || self.bytes.len() < self.rest_until {
            return None;
        }
        let ids = self.next_ids(tok)?;
        let at = self.ids.len();
        if self.sent.as_ref().is_some_and(|w| ids.len() < w.left() + 32) {
            return None; // it reaches no further than the one the engine has
        }
        if self.need > 0 {
            self.proof = Some(Written::new(at, ids));
            return None;
        }
        let long = self.sent.as_ref().map_or(0, |w| w.long);
        self.sent = Some(Written { long, ..Written::new(at, ids.clone()) });
        Some(self.send(at, ids))
    }

    /// The empty text that takes back the one the engine has.
    pub fn take_back(&mut self) -> Option<Text> {
        self.sent.take()?;
        self.serial += 1;
        Some(Text { at: self.ids.len() as u32, serial: self.serial, ids: Vec::new() })
    }

    fn send(&mut self, at: usize, ids: Vec<u32>) -> Text {
        self.serial += 1;
        self.texts += 1;
        Text { at: at as u32, serial: self.serial, ids }
    }

    /// The ids behind the reply as it stands, as the model would cut them.
    fn next_ids(&mut self, tok: &Tokenizer) -> Option<Vec<u32>> {
        let mut from = self.bytes.len().saturating_sub(LOOK_BACK);
        while from < self.bytes.len() && self.bytes[from] & 0xC0 == 0x80 {
            from += 1;
        }
        let mut t = Vec::new();
        for (k, signs) in [Signs::Table, Signs::Blanks, Signs::Words].into_iter().enumerate() {
            if k == 1 && t.len() >= 12 {
                break; // blanks part fields only where the other signs tell nothing; then the way that reaches further
            }
            let Some(found) = record(&self.bytes[from..], signs) else { continue };
            let text = &self.before[self.before.len().saturating_sub(MAX_SOURCE)..];
            let Some(src) = self.sources[k].get(text, signs) else { return None };
            if let Some(u) = write(src, &found).filter(|u| u.len() > t.len()) {
                t = u;
                self.rest_until = self.bytes.len() + found.len();
            }
        }
        if t.is_empty() {
            return None;
        }
        let t = String::from_utf8(t).ok()?;
        // tokenized with the reply's last ids, which must come out unchanged
        let n = self.ends.len();
        let mut k = n;
        while k > 0 && self.bytes.len() - self.start(k - 1) < 160 {
            k -= 1;
        }
        let room = self.max_new.saturating_sub(self.ids.len()).min(MAX_IDS);
        let mut cut = t.len().min(64);
        while !t.is_char_boundary(cut) {
            cut -= 1;
        }
        let head = &t[..cut];
        for k in k..(k + 12).min(n) {
            let Ok(s) = std::str::from_utf8(&self.bytes[self.start(k)..]) else { continue };
            let as_it_came = |ids: &[u32]| ids.len() > n - k && ids[..n - k] == self.ids[self.part + k..];
            if !tok.encode_ids(&format!("{s}{head}"), &[]).is_ok_and(|ids| as_it_came(&ids)) {
                continue; // a cheap first try
            }
            let Ok(mut ids) = tok.encode_ids(&format!("{s}{t}"), &[]) else { continue };
            if as_it_came(&ids) {
                ids.pop(); // the last id may still change
                ids.drain(..n - k);
                ids.truncate(room);
                return (ids.len() >= MIN_IDS).then_some(ids);
            }
        }
        None
    }

    /// Where id `k` of this part begins in its bytes.
    fn start(&self, k: usize) -> usize {
        if k > 0 { self.ends[k - 1] } else { 0 }
    }
}

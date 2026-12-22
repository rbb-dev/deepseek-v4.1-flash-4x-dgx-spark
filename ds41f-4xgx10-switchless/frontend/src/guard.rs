//! Stop strings and the repetition-loop guard, applied to the generated stream.

use std::sync::Arc;

/// A request's stop strings, empty ones left out, with each one's failure table for matching it byte by byte. Built once per request
/// and shared (`Arc`) by every matcher the request makes.
pub struct StopSet {
    stops: Vec<String>,
    /// for each stop, `fail[i]`: the length of the longest proper prefix of `stop[..=i]` that is also its suffix
    fail: Vec<Vec<usize>>,
}

impl StopSet {
    pub fn new(stops: Vec<String>) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        let fail = stops
            .iter()
            .map(|st| {
                let b = st.as_bytes();
                let mut f = vec![0usize; b.len()];
                let mut k = 0;
                for i in 1..b.len() {
                    while k > 0 && b[i] != b[k] {
                        k = f[k - 1];
                    }
                    if b[i] == b[k] {
                        k += 1;
                    }
                    f[i] = k;
                }
                f
            })
            .collect();
        StopSet { stops, fail }
    }
}

impl Default for StopSet {
    fn default() -> Self {
        StopSet::new(Vec::new())
    }
}

/// Finds the client's stop strings in streamed text, holding back a tail that could be the start
/// of one. The stop string itself is not passed on. Each stop is matched as the bytes arrive (the
/// longest prefix of it that ends the text so far is kept for each), so a byte costs a step for each
/// stop and not a comparison of every possible tail.
pub struct StopMatcher {
    set: Arc<StopSet>,
    /// for each stop, the length of the longest prefix of it that is a suffix of the text since the last release
    state: Vec<usize>,
    buf: String,
    /// The stop string that ended the text (`matched`)
    hit: Option<String>,
}

impl StopMatcher {
    pub fn new(stops: Vec<String>) -> Self {
        StopMatcher::shared(Arc::new(StopSet::new(stops)))
    }

    /// A matcher over a stop list shared with others.
    pub fn shared(set: Arc<StopSet>) -> Self {
        let state = vec![0; set.stops.len()];
        StopMatcher { set, state, buf: String::new(), hit: None }
    }

    /// Text that can be passed on, and whether a stop string ended it.
    pub fn push(&mut self, s: &str) -> (String, bool) {
        if self.set.stops.is_empty() {
            return (s.to_string(), false);
        }
        let base = self.buf.len();
        self.buf.push_str(s);
        // the stop that starts earliest in the text wins (the first listed of equals), though a longer one may end after a shorter one
        let mut found: Option<(usize, usize)> = None;
        for (j, st) in self.set.stops.iter().enumerate() {
            let (st, fail) = (st.as_bytes(), &self.set.fail[j]);
            let mut m = self.state[j];
            for (i, &c) in self.buf.as_bytes()[base..].iter().enumerate() {
                while m > 0 && (m == st.len() || st[m] != c) {
                    m = fail[m - 1];
                }
                if st[m] == c {
                    m += 1;
                }
                if m == st.len() {
                    let start = base + i + 1 - st.len();
                    if found.map_or(true, |(p, _)| start < p) {
                        found = Some((start, j));
                    }
                    break;
                }
            }
            self.state[j] = m;
        }
        if let Some((p, j)) = found {
            let out = self.buf[..p].to_string();
            self.hit = Some(self.set.stops[j].clone());
            self.buf.clear();
            self.state.iter_mut().for_each(|m| *m = 0);
            return (out, true);
        }
        let keep = self.state.iter().copied().max().unwrap_or(0);
        let n = self.buf.len() - keep;
        let out = self.buf[..n].to_string();
        self.buf.drain(..n);
        (out, false)
    }

    /// The stop string that ended the text, once one has.
    pub fn matched(&self) -> Option<&str> {
        self.hit.as_deref()
    }

    /// End of the stream: the held-back tail is ordinary text after all.
    pub fn finish(&mut self) -> String {
        self.state.iter_mut().for_each(|m| *m = 0);
        std::mem::take(&mut self.buf)
    }
}

/// The kit's loop abort (adapter/loop_abort.py), same defaults: stop when the last `repeats`
/// copies of an n-gram of `ngram..=ngram_max` tokens are identical, when one token repeats
/// `identical` times, or when the last `line_repeats` non-empty lines (at least `line_min` chars)
/// of the last 512 tokens' text are identical.
#[derive(Clone, Debug)]
pub struct LoopGuard {
    pub ngram: usize,
    pub ngram_max: usize,
    pub repeats: usize,
    pub identical: usize,
    pub line_repeats: usize,
    pub line_min: usize,
}

pub const LINE_WINDOW_TOKENS: usize = 512;

impl Default for LoopGuard {
    fn default() -> Self {
        LoopGuard { ngram: 32, ngram_max: 256, repeats: 4, identical: 64, line_repeats: 8, line_min: 16 }
    }
}

/// Python's str.splitlines boundaries.
fn is_line_break(c: char) -> bool {
    matches!(c, '\n' | '\r' | '\x0b' | '\x0c' | '\x1c' | '\x1d' | '\x1e' | '\u{85}' | '\u{2028}' | '\u{2029}')
}

fn py_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\x1c'..='\x1f')
}

impl LoopGuard {
    /// The number of tokens to keep if the output is looping (one copy of the cycle, or one token
    /// of a run; all of it for repeated lines), else None. `tail_text` is the text of the last
    /// LINE_WINDOW_TOKENS ids.
    pub fn check(&self, ids: &[u32], tail_text: &str) -> Option<usize> {
        let n = ids.len();
        if n == 0 {
            return None;
        }
        if self.identical > 0 && n >= self.identical {
            let last = ids[n - 1];
            let run = ids.iter().rev().take_while(|&&x| x == last).count();
            if run >= self.identical {
                return Some(n - run + 1);
            }
        }
        if self.ngram > 0 && self.repeats > 0 {
            let max_p = self.ngram_max.max(self.ngram).min(n / self.repeats);
            for period in self.ngram..=max_p {
                let unit = &ids[n - period..];
                if (1..self.repeats).all(|r| &ids[n - (r + 1) * period..n - r * period] == unit) {
                    return Some(n - (self.repeats - 1) * period);
                }
            }
        }
        if self.line_repeats > 0 && self.line_min > 0 {
            let lines: Vec<&str> =
                tail_text.split(is_line_break).filter(|l| !l.trim_matches(py_space).is_empty()).map(|l| l.trim_end_matches(py_space)).collect();
            if lines.len() >= self.line_repeats {
                let last = lines[lines.len() - 1];
                if last.chars().count() >= self.line_min && lines[lines.len() - self.line_repeats..].iter().all(|l| *l == last) {
                    return Some(n);
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_strings() {
        let mut m = StopMatcher::new(vec!["STOP".into(), "\n\n".into()]);
        let (a, s1) = m.push("hello ST");
        assert_eq!((a.as_str(), s1), ("hello ", false));
        let (b, s2) = m.push("ORM");
        assert_eq!((b.as_str(), s2), ("STORM", false));
        let (c, s3) = m.push("x\n");
        assert_eq!((c.as_str(), s3), ("x", false));
        let (d, s4) = m.push("\nrest");
        assert_eq!((d.as_str(), s4), ("", true));
    }

    /// The stop strings as the matcher first held them: one copy per call, the held tail found by comparing every possible length.
    struct Naive {
        stops: Vec<String>,
        buf: String,
        hit: Option<String>,
    }

    impl Naive {
        fn new(stops: Vec<String>) -> Self {
            Naive { stops: stops.into_iter().filter(|s| !s.is_empty()).collect(), buf: String::new(), hit: None }
        }

        fn push(&mut self, s: &str) -> (String, bool) {
            if self.stops.is_empty() {
                return (s.to_string(), false);
            }
            self.buf.push_str(s);
            if let Some((p, st)) = self.stops.iter().filter_map(|st| self.buf.find(st.as_str()).map(|p| (p, st))).min_by_key(|&(p, _)| p) {
                let out = self.buf[..p].to_string();
                self.hit = Some(st.clone());
                self.buf.clear();
                return (out, true);
            }
            let mut keep = 0;
            for st in &self.stops {
                for k in (1..st.len().min(self.buf.len() + 1)).rev() {
                    let at = self.buf.len() - k;
                    if self.buf.is_char_boundary(at) && st.starts_with(&self.buf[at..]) {
                        keep = keep.max(k);
                        break;
                    }
                }
            }
            let n = self.buf.len() - keep;
            let out = self.buf[..n].to_string();
            self.buf.drain(..n);
            (out, false)
        }

        fn finish(&mut self) -> String {
            std::mem::take(&mut self.buf)
        }
    }

    /// The stop list is built once and shared by every matcher a request makes (the request, its generation, a repair's second matcher).
    #[test]
    fn matchers_share_one_stop_list() {
        let set = std::sync::Arc::new(StopSet::new(vec!["END".into(), String::new()]));
        let (mut a, b) = (StopMatcher::shared(set.clone()), StopMatcher::shared(set.clone()));
        assert_eq!(std::sync::Arc::strong_count(&set), 3, "no matcher keeps a copy of the strings");
        assert_eq!(a.push("xEN"), ("x".to_string(), false));
        assert_eq!(a.push("D!"), (String::new(), true));
        assert_eq!(a.matched(), Some("END"));
        drop(b);
    }

    /// A long stop whose prefix repeats in the text: a held tail as long as the stop is kept, found where the stop really starts, and
    /// released as soon as it cannot be the stop.
    #[test]
    fn a_long_stop_with_a_repeating_prefix() {
        let stop = format!("{}b", "a".repeat(5000));
        let mut m = StopMatcher::new(vec![stop.clone()]);
        let mut text = String::new();
        for _ in 0..4999 {
            let (out, hit) = m.push("a");
            assert!(!hit);
            text.push_str(&out);
        }
        // 4999 a's held (a prefix of the stop); one more is still a prefix, then a c ends it
        assert_eq!(m.push("a"), (String::new(), false));
        assert_eq!(m.push("a"), ("a".to_string(), false), "5001 a's: the first one can no longer start the stop");
        assert_eq!(m.push("c"), ("a".repeat(5000) + "c", false));
        assert_eq!(text, "");
        // the stop itself, after text of the same letter
        let mut m = StopMatcher::new(vec![stop]);
        let (out, hit) = m.push(&format!("{}{}b tail", "a".repeat(1000), "a".repeat(5000)));
        assert_eq!((out.len(), hit), (1000, true));
        assert_eq!(m.matched().map(str::len), Some(5001));
    }

    /// Many long stops that share a long prefix, fed that prefix a byte at a time: the first matcher compared every held tail with every
    /// stop at every byte (20 stops x about 5,000 million byte comparisons, 10^11 in all: minutes), this one takes a step a byte for each
    /// stop (2 million steps: well under a second even unoptimised). The time is checked every 1,000 pushes, so the first matcher fails
    /// at the 20 s bound and does not run to its end.
    #[test]
    fn many_long_stops_with_a_common_prefix_are_matched_in_linear_time() {
        let stops: Vec<String> = (0..20).map(|i| format!("{}{i:03}", "a".repeat(99_999))).collect();
        let mut m = StopMatcher::new(stops);
        let t0 = std::time::Instant::now();
        for i in 0..99_999 {
            assert_eq!(m.push("a"), (String::new(), false));
            if i % 1000 == 0 {
                assert!(t0.elapsed() < std::time::Duration::from_secs(20), "{i} pushes took {:?}", t0.elapsed());
            }
        }
        assert_eq!(m.push("000"), (String::new(), true));
        assert_eq!(m.matched().map(str::len), Some(100_002));
        assert!(t0.elapsed() < std::time::Duration::from_secs(20), "took {:?}", t0.elapsed());
    }

    /// The matcher against the first one on random text over a small alphabet (multi-byte characters among them), random stops and random
    /// chunking: the same text out, the same stop, the same held tail at the end.
    #[test]
    fn the_matcher_agrees_with_the_first_one_on_random_input() {
        let alphabet = ["a", "b", "c", "\u{e9}", "\u{20ac}", "\n"];
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        for case in 0..3000 {
            let stops: Vec<String> = (0..1 + next(3)).map(|_| (0..1 + next(6)).map(|_| alphabet[next(alphabet.len())]).collect()).collect();
            let mut a = StopMatcher::new(stops.clone());
            let mut b = Naive::new(stops.clone());
            let mut done = false;
            for _ in 0..1 + next(12) {
                let chunk: String = (0..next(7)).map(|_| alphabet[next(alphabet.len())]).collect();
                let (ra, rb) = (a.push(&chunk), b.push(&chunk));
                assert_eq!(ra, rb, "case {case}: stops {stops:?}, chunk {chunk:?}");
                if ra.1 {
                    assert_eq!(a.matched(), b.hit.as_deref(), "case {case}: stops {stops:?}");
                    done = true;
                    break;
                }
            }
            if !done {
                assert_eq!(a.finish(), b.finish(), "case {case}: the held tail, stops {stops:?}");
            }
        }
    }

    #[test]
    fn loops() {
        let g = LoopGuard::default();
        let cycle: Vec<u32> = (0..6).collect();
        let ids: Vec<u32> = cycle.iter().cycle().take(36 * 4).cloned().collect();
        assert_eq!(g.check(&ids, ""), Some(36));
        assert_eq!(g.check(&ids[..36 * 4 - 1], ""), None);
        assert_eq!(g.check(&vec![7; 64], ""), Some(1));
        let text = "line that repeats itself\n".repeat(8);
        assert_eq!(g.check(&[1, 2, 3], &text), Some(3));
        assert_eq!(g.check(&[1, 2, 3], &"short\n".repeat(8)), None);
    }
}

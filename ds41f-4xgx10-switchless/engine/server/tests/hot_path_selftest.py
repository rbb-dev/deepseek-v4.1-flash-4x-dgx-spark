#!/usr/bin/env python3
"""Source scan of what stands on a request's path (host only, no GPU, no sockets). Each row reads a function's
body (comments and string literals blanked, braces matched) in server/serve.cpp, cmd.cpp or cmd.h and says where a call stands:
  V3  pf_piece publishes the STATS frame between each run_prefill( (a piece, a paused pass going on) and the pf_ran( that waits for it, and nowhere
      else (the device computes the chunk meanwhile); control: a publish after the wait and a missing one are seen;
      loop()'s publish is guarded by an empty prompt queue; idle_wait publishes (a long prompt waiting for a line)
  V4  watch_tick returns while a prompt is being read (pfq_.front()->begun) unless the watch is two periods late; pf_piece asks
      chunk_ride_due and sets kPfWatch; run_prefill calls mem_watch_run after m.prefill_slice( and m.prefill_resume( and only under kPfWatch
      (control: the call moved above them is seen); cmd.h names kPfWatch = 4
  V2  the two step callbacks (decode_one's, decode_batch's) hold no publish(, lend_pause_due(, ride_watch( or
      ride_split( and read the clock only where the turn rule needs it; each of the four loops calls step()
      once, as the last statement of its turn, and holds no ride.
  L1  an image read that lent room reserves its line by its current reservation (Flight::line_upto()), never by f.upto: no kStReserve and no
      room_for in img_grow, img_trim, line_regrow, img_lend_open, img_lend_settle or img_lend_repay names f.upto (img_lend_whole alone takes the
      whole, at the read's end); control: the same bodies with line_upto() put back to upto fail the row
  L2  the lend's order: pf_end is pf_first, which sends the first token (emit), then pf_rest, which calls img_lend_whole (a park for the reply's horizon is not on the read's way), and
      park_borrower pushes the next lend out (reclaim::lend_next_after_park) after park_flight; control: the call moved above the token, the push-out
      taken out, and both are seen
  L3  the wait line_regrow says ends wherever the read's piece goes on: every `return true` of line_regrow ends it first (lend_wait_end), and
      pf_piece calls line_regrow for a read whose wait still stands though its loans are repaid; control: the ends taken out are seen
  L4  the tier gate counts every borrower the read lent to, wherever the run's builder holds it: img_lend_tier_need looks in rot_ and in the builder's
      two lists (fl, later), which run() hands through img_lend_open; control: the lists taken out are seen
  L5  a lent line short of room does not park a borrower while a tier can still give: line_regrow and img_lend_whole ask reclaim::lend_waits_for_tiers
      (of lend_tier_groups_now(): the prefill's second set not counted while a prompt is read on it) before park_borrower; control: the ask taken out is seen
  L6  the lend keeps no counter that nothing reads: each `++x_total_` in the lend's functions (img_lend_open, img_lend_settle, img_lend_repay, park_borrower,
      line_regrow, img_lend_whole) names a member that STATS or a line reads elsewhere; control: a counter with no reader is seen
  python3 hot_path_selftest.py [--rows V3,V4,V2,L1,L2,L3,L4,L5,L6] [SERVE [CMD_CPP [CMD_H]]]     (default: all rows, the files beside this one)
Exit 0 all rows pass, 1 a row fails.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]
rows = {'V3', 'V4', 'V2', 'L1', 'L2', 'L3', 'L4', 'L5', 'L6'}
if args and args[0] == '--rows':
    rows = set(args[1].split(','))
    args = args[2:]
SERVE = args[0] if len(args) > 0 else os.path.join(HERE, '..', 'serve.cpp')
CMDCPP = args[1] if len(args) > 1 else os.path.join(HERE, '..', 'cmd.cpp')
CMDH = args[2] if len(args) > 2 else os.path.join(HERE, '..', 'cmd.h')
fails = 0


def report(case, ok, what):
    global fails
    print('%s %s: %s' % ('PASS' if ok else 'FAIL', case, what))
    fails += not ok


def blank(src):
    """comments, string and character literals made spaces (newlines kept), so braces and words in them count for nothing"""
    out, i, n = [], 0, len(src)
    while i < n:
        c = src[i]
        if src.startswith('//', i):
            j = src.find('\n', i)
            j = n if j < 0 else j
            out.append(' ' * (j - i))
            i = j
        elif src.startswith('/*', i):
            j = src.find('*/', i)
            j = n if j < 0 else j + 2
            out.append(re.sub(r'[^\n]', ' ', src[i:j]))
            i = j
        elif c in '"\'':
            j = i + 1
            while j < n and src[j] != c:
                j += 2 if src[j] == '\\' else 1
            j = min(j + 1, n)
            out.append(c + re.sub(r'[^\n]', ' ', src[i + 1:j - 1]) + c)
            i = j
        else:
            out.append(c)
            i += 1
    return ''.join(out)


def match(src, i, open_c, close_c):
    depth = 0
    for j in range(i, len(src)):
        if src[j] == open_c:
            depth += 1
        elif src[j] == close_c:
            depth -= 1
            if depth == 0:
                return j
    return -1


def body(src, anchor):
    """the text between the braces of the function or lambda whose head matches `anchor` (a regex up to just before its parameter list)"""
    m = re.search(anchor, src)
    if not m:
        return None
    p = src.index('(', m.end())
    q = match(src, p, '(', ')')
    b = src.index('{', q)
    e = match(src, b, '{', '}')
    return src[b + 1:e]


serve = blank(open(SERVE, errors='replace').read())
cmdcpp = blank(open(CMDCPP, errors='replace').read())
cmdh = blank(open(CMDH, errors='replace').read())


def have(case, text, what):
    if text is None:
        report(case, False, what + ': the function is not in the file')
    return text is not None


def count(pat, text):
    return len(re.findall(pat, text))


if 'V3' in rows:
    pf = body(serve, r'bool pf_piece\b')
    if have('V3', pf, 'pf_piece'):
        def between(b):  # run_prefill, publish, pf_ran, in this order
            calls = re.findall(r'\b(run_prefill|publish|pf_ran|m_\.wait|m_\.drain)\(', b[b.find('run_prefill('):].replace('m_.wait(k)', 'm_.wait('))
            return calls == ['run_prefill', 'publish', 'pf_ran'] + ROWS + ['run_prefill', 'publish', 'pf_ran']
        ROWS = ['m_.wait']  # run_rows' own wait
        ran = body(serve, r'bool pf_ran\b') or ''
        report('V3', between(pf) and 'm_.drain()' in ran and 'm_.wait(' in ran and 'publish(' not in ran,
               'pf_piece: %d publish( call(s), one between each run_prefill( and its pf_ran(, which waits' % count(r'\bpublish\(', pf))
        report('V3', not between(pf.replace('publish();', '', 1)) and not between(re.sub(r'publish\(\);(\s*)return pf_ran\(r, R, k, cut\);', r'const bool ok = pf_ran(r, R, k, cut);\1publish(); return ok;', pf, count=1)),
               'control: a missing publish and one after the wait are seen')
    lp = body(serve, r'void loop\b')
    if have('V3', lp, 'loop'):
        bare = count(r'(?m)^\s*publish\(\);', lp)
        guarded = count(r'if \(pfq_\.empty\(\)\) publish\(\);', lp)
        report('V3', bare == 0 and guarded == 1, 'loop(): %d unguarded publish(), %d under `if (pfq_.empty())`' % (bare, guarded))
    iw = body(serve, r'void idle_wait\b')
    if have('V3', iw, 'idle_wait'):
        report('V3', 'publish(' in iw, 'idle_wait publishes: %d call(s)' % count(r'\bpublish\(', iw))

if 'V4' in rows:
    wt = body(serve, r'void watch_tick\b')
    if have('V4', wt, 'watch_tick'):
        report('V4', 'pfq_.front()->begun' in wt and 'defer_to_chunk(' in wt,
               'watch_tick holds the guard (a prompt being read, unless the watch is two periods late): pfq_.front()->begun %d, defer_to_chunk %d' %
               (count(r'pfq_\.front\(\)->begun', wt), count(r'defer_to_chunk\(', wt)))
    pf = body(serve, r'bool pf_piece\b')
    if have('V4', pf, 'pf_piece'):
        report('V4', 'chunk_ride_due(' in pf and 'kPfWatch' in pf and re.search(r'run_prefill\([^;]*;[\s\S]*watch_at_\s*=', pf) is not None,
               'pf_piece asks chunk_ride_due(, sets kPfWatch and sets watch_at_ after run_prefill')
    rp = body(cmdcpp, r'uint64_t run_prefill\b')
    if have('V4', rp, 'run_prefill'):
        def rides(b):
            a, z, w = b.find('m.prefill_slice('), b.find('m.prefill_resume('), b.find('mem_watch_run(')
            return min(a, z) >= 0 and w > max(a, z) and count(r'\bmem_watch_run\(', b) == 1 and re.search(r'if \(c\.flags & kPfWatch\)\s*mem_watch_run\(', b) is not None
        ride = 'if (c.flags & kPfWatch) mem_watch_run(m.rank());'
        report('V4', rides(rp), 'run_prefill: mem_watch_run( %s m.prefill_slice( and m.prefill_resume( and under `c.flags & kPfWatch`' % ('after' if rides(rp) else 'NOT after'))
        report('V4', ride in rp and not rides(ride + rp.replace(ride, '')), 'control: the call moved above the pass is seen')
    report('V4', re.search(r'kPfWatch\s*=\s*4\b', cmdh) is not None, 'cmd.h names kPfWatch = 4 beside kPfSample and kPfCed')

CALLBACKS = (('decode_one callback', serve, r'decode_loop\(m_, c, wd_, \[&\]'), ('decode_batch callback', serve, r'const OnBatch cb = \[&\]'))
CLOCK = {
    'decode_one callback': (("the first token's dec1_ms", r'f\.tu\.dec1_ms < 0\) f\.tu\.dec1_ms = 1e3 \* \(now_s\(\)', 1),
                            ("a token's time (note_token)", r'note_token\(f, now_s\(\)\);', 1),
                            ("a request's end (t_done)", r'done_sent = true, f\.t_done = now_s\(\);', 3)),
    'decode_batch callback': (("the first token's dec1_ms", r'f\.tu\.dec1_ms < 0\) f\.tu\.dec1_ms = 1e3 \* \(now_s\(\)', 1),
                              ("the step's time, once a step (`if (t_step == 0)`)", r'if \(t_step == 0\) t_step = now_s\(\);', 1),
                              ("a request's end (t_done)", r'done_sent = true, f\.t_done = now_s\(\);', 3)),
}
RIDES = ('ride', 'split_ride_run', 'state_ride', 'ride_split', 'ride_watch')
if 'V2' in rows:
    ends = body(serve, r'void tell_end\b') or ''
    for name, src, anchor in CALLBACKS:
        b = body(src, anchor)
        if not have('V2', b, name):
            continue
        # tell_end, written out
        b = re.sub(r'\btell_end\(f, [^;]*\);', lambda m: ends, b)
        hits = {w: count(r'\b%s\(' % w, b) for w in ('publish', 'lend_pause_due', 'ride_watch', 'ride_split')}
        report('V2', not any(hits.values()), '%s: %s' % (name, ', '.join('%s %d' % kv for kv in hits.items())))
        lines = [ln for ln in b.split('\n') if 'now_s()' in ln]
        seen, tied, ok = [], 0, True
        for what, pat, n in CLOCK[name]:
            hit = [ln for ln in lines if re.search(pat, ln)]
            ok = ok and len(hit) == n and all(ln.count('now_s()') == 1 for ln in hit)
            tied += sum(ln.count('now_s()') for ln in hit)
            seen.append('%s %d' % (what, len(hit)))
        other = count(r'\bnow_s\(\)', b) - tied
        report('V2', ok and other == 0, '%s: now_s() reads: %s; any other %d' % (name, ', '.join(seen), other))
    for name, anchor in (('spec_loop', r'DecodeEnd spec_loop\b'), ('decode_loop', r'DecodeEnd decode_loop\b'),
                         ('batch_loop', r'std::vector<BatchEnd> batch_loop\b'), ('spec_batch_loop', r'std::vector<DecodeEnd> spec_batch_loop\b')):
        b = body(cmdcpp, anchor)
        if not have('V2', b, name):
            continue
        n = count(r'\bstep\(\)', b)
        lines = b.split('\n')
        at = [i for i, ln in enumerate(lines) if ln.strip() == 'if (step) step();']
        nxt = next((ln.strip() for ln in lines[at[-1] + 1:] if ln.strip()), '') if at else ''
        rides = [w for w in RIDES if re.search(r'\b%s\(' % w, b)]
        report('V2', n == 1 and len(at) == 1 and nxt == '}' and not rides,
               '%s: %d step() call(s), `if (step) step();` %d time(s) and the last statement of its turn (the line after it: `%s`); rides in the loop: %s' % (
                   name, n, len(at), nxt, rides or 'none'))
    sh = body(serve, r'(?:void|bool) step_hook\b')
    if have('V2', sh, 'step_hook'):
        report('V2', count(r'\bnow_s\(\)', sh) == 1, 'step_hook: %d now_s()' % count(r'\bnow_s\(\)', sh))

if 'L1' in rows:
    LENT = (('img_grow', r'int img_grow\b', 3), ('img_trim', r'void img_trim\b', 1), ('line_regrow', r'bool line_regrow\b', 0),
            ('img_lend_open', r'bool img_lend_open\b', 0), ('img_lend_settle', r'void img_lend_settle\b', 0), ('img_lend_repay', r'void img_lend_repay\b', 0))
    WHOLE = r'(?:kStReserve|room_for)\b[^;]*\b(?:f|rf)\s*\.\s*upto\b'
    for name, anchor, want in LENT:
        b = body(serve, anchor)
        if not have('L1', b, name):
            continue
        bad, uses = re.findall(WHOLE, b), count(r'\bline_upto\(\)', b)
        report('L1', not bad and uses >= want, '%s: %d kStReserve / room_for with f.upto, %d line_upto() (at least %d)' % (name, len(bad), uses, want))
    g = body(serve, r'int img_grow\b')
    if g is not None:
        report('L1', re.search(WHOLE, g.replace('line_upto()', 'upto')) is not None, 'control: img_grow with line_upto() put back to upto is seen')

if 'L2' in rows:
    def whole_after_token(end, first, rest):
        return re.fullmatch(r'\s*return pf_first\(r\) && pf_rest\(r\);\s*', end) is not None and 'emit(f, r.first, r.first_row)' in first and \
            'img_lend_whole(' not in first and 'img_lend_whole(r)' in rest
    def pushed_after_park(b):  # between park_flight( and the `return true` that follows it: the success path
        k = b.find('park_flight(')
        n, r_ = b.find('lend_next_after_park(', k), b.find('return true', k)
        return 0 <= k < n < r_
    pe, pb = body(serve, r'bool pf_end\b'), body(serve, r'bool park_borrower\b')
    p1, p2 = body(serve, r'bool pf_first\b'), body(serve, r'bool pf_rest\b')
    if have('L2', pe, 'pf_end') and have('L2', p1, 'pf_first') and have('L2', p2, 'pf_rest'):
        report('L2', whole_after_token(pe, p1, p2), 'pf_end: img_lend_whole( stands after the first token is emitted')
        report('L2', not whole_after_token(pe, 'img_lend_whole(r);' + p1, p2.replace('img_lend_whole(r);', '')), 'control: the call moved above the token is seen')
        report('L2', not whole_after_token(' return pf_rest(r) && pf_first(r); ', p1, p2), 'control: the two parts the other way round are seen')
    if have('L2', pb, 'park_borrower'):
        report('L2', pushed_after_park(pb), 'park_borrower: lend_next_after_park( stands after park_flight(')
        report('L2', not pushed_after_park(pb.replace('lend_next_after_park(', 'lend_next_gone(')), 'control: the push-out taken out is seen')
        stmt = re.search(r'img_lend_next_\s*=\s*reclaim::lend_next_after_park\([^;]*\);', pb)
        if have('L2', stmt, 'the push-out statement'):
            moved = pb.replace(stmt.group(0), '', 1)
            e_ = moved.index('held.erase(')
            moved = moved[:moved.index(';', e_) + 1] + ' ' + stmt.group(0) + moved[moved.index(';', e_) + 1:]
            report('L2', not pushed_after_park(moved), 'control: the push-out on the failure path (after held.erase) is seen')

if 'L3' in rows:
    lr, pp = body(serve, r'bool line_regrow\b'), body(serve, r'bool pf_piece\b')
    ENDED = r'\blend_wait_end\(r\);\s*return true;'
    if have('L3', lr, 'line_regrow'):
        n_true, n_end = count(r'\breturn true;', lr), count(ENDED, lr)
        report('L3', n_true >= 3 and n_end == n_true, 'line_regrow: %d return true, %d of them after lend_wait_end(r)' % (n_true, n_end))
        report('L3', count(ENDED, lr.replace('lend_wait_end(r);', '')) != n_true, 'control: the ends taken out are seen')
    if have('L3', pp, 'pf_piece'):
        report('L3', re.search(r'if\s*\([^;]*\blend_noted\b[^;]*\)\s*&&\s*!line_regrow\(r,\s*R\)', pp) is not None,
               'pf_piece: line_regrow is called while the read\'s wait stands (r.lend_noted), not only while its line is lent')

if 'L4' in rows:
    tn, op = body(serve, r'int64_t img_lend_tier_need\b'), body(serve, r'bool img_lend_open\b')
    def sees_lists(b):
        return all(count(r'\b%s\b' % w, b) > 0 for w in ('rot_', 'fl', 'later'))
    if have('L4', tn, 'img_lend_tier_need'):
        report('L4', sees_lists(tn), 'img_lend_tier_need: looks in rot_, fl and later for a borrower')
        report('L4', not sees_lists(re.sub(r'\blater\b', 'none', tn)), 'control: the builder\'s list taken out is seen')
    if have('L4', op, 'img_lend_open'):
        report('L4', re.search(r'img_lend_tier_need\([^;]*\bfl\b[^;]*\blater\b[^;]*\)', op) is not None, 'img_lend_open: hands fl and later to img_lend_tier_need')
    report('L4', re.search(r'img_lend_open\(lend,[^;]*\bfl\b[^;]*\blater\b[^;]*\)', serve) is not None, 'run(): hands fl and later to img_lend_open')

if 'L5' in rows:
    def asks_first(b):
        k, p = b.find('lend_waits_for_tiers(lend_tier_groups_now()'), b.find('park_borrower(')
        return 0 <= k < p
    for name, anchor in (('line_regrow', r'bool line_regrow\b'), ('img_lend_whole', r'void img_lend_whole\b')):
        b = body(serve, anchor)
        if have('L5', b, name):
            report('L5', asks_first(b), '%s: lend_waits_for_tiers( stands before park_borrower(' % name)
            report('L5', not asks_first(b.replace('lend_waits_for_tiers(', 'lend_never(')), 'control: the ask taken out is seen (%s)' % name)

if 'L6' in rows:
    def unread(counter, text):  # mentions of `counter` that are not its declaration or its own increment
        uses = [m for m in re.finditer(r'\b%s\b' % counter, text)]
        incs = count(r'\+\+\s*%s\b' % counter, text)
        return len(uses) - incs - count(r'\b(?:uint64_t|int64_t|size_t|int)\s+%s\b' % counter, text) - count(r'[,]\s*%s\s*=' % counter, text)
    lend_fns = (r'bool img_lend_open\b', r'void img_lend_settle\b', r'void img_lend_repay\b', r'bool park_borrower\b', r'bool line_regrow\b', r'void img_lend_whole\b')
    bodies = ' '.join(b for b in (body(serve, a) for a in lend_fns) if b)
    counters = sorted(set(re.findall(r'\+\+\s*(\w+_total_)\b', bodies)))
    for c in counters:
        report('L6', unread(c, serve) > 0, '%s: %d reading(s) beside its declaration and increment' % (c, unread(c, serve)))
    report('L6', unread('img_x_total_', 'uint64_t img_x_total_ = 0; ++img_x_total_;') <= 0, 'control: a counter with no reader is seen')

print('hot_path_selftest: %s' % ('%d failed' % fails if fails else 'all rows pass'))
sys.exit(1 if fails else 0)

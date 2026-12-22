#!/usr/bin/env python3
"""The judge of engram_lend_test.py's resize arm, host only (no engine, no Spark, no ssh). Run by selftests.sh, or alone:

    python3 -m unittest engram_lend_judge_test -v      (from engine/server/tests)

The readings are the recorded ones; each is labelled. A judge that fails every reading cannot tell drift from a leak, so the
cases are in pairs: the recorded readings (a build that did nothing wrong) must pass and every leak fixture must fail, each by
the rule that is meant to see it and by no other (a band made infinite hides the fixture, so the fixture does reach its rule).

  run B          four Sparks, resize 2032 -> 2048 -> 6912 -> 4096 (the old judge failed the shrink on all four)
  run A          four Sparks, resize 4096 -> 2048 -> 6912 -> 4096. Recorded: each leg's range, the failing hosts' values, and
                 the net of the round trip, 276 to 366 MiB lower on all four (the legs' wants add up to 0, so the net is the sum of the
                 differences). The values not recorded are set inside their ranges so that the nets span the recorded 276..366
  cycles         run A, three round trips 4096 <-> 6912 on a quiet engine: each round trip's total per Spark; the split between
                 its legs is assumed: the grow leg +214 (MemAvailable at 6912 MiB read ~200 MiB above the 4096 MiB level). The flat
                 trips are eight recorded totals (four Sparks, two trips): the judge is shown on these eight and nothing more
  old judge      the check cmd_resize made before, kept here as the control
"""
import argparse
import contextlib
import io
import math
import os
import random
import re
import shlex
import sys
import tempfile
import threading
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engram_lend_test as el  # noqa: E402

MIB = 1048576
HOSTS = ['local', 'node2', 'node3', 'node4']
START = (2130706248, 1)  # the start of run B: 2032 MiB, 1 group (its "at start" line)


def held(mib):
    return (mib * MIB // 264) * 264


# the cache's (bytes, groups) at each size: STATS of runs B and A
S2048, S4096, S6912 = (held(2048), 1), (held(4096), 14), (held(6912), 31)


def arithmetic(frm, to):
    """what MemAvailable should move by: the groups that changed hands less the block's change (the test's own function)"""
    return (to[1] - frm[1]) * 178.0 - (el.block_mib(to[0], 2032) - el.block_mib(frm[0], 2032))


W_1222 = [arithmetic(START, S2048), arithmetic(S2048, S6912), arithmetic(S6912, S4096)]
G_1222 = [0, 30, -17]  # the groups each change moved
W_1120 = [arithmetic(S4096, S2048), arithmetic(S2048, S6912), arithmetic(S6912, S4096)]
G_1120 = [-13, 30, -17]
W_UP, W_BACK = arithmetic(S4096, S6912), arithmetic(S6912, S4096)  # one repeated round trip: the wants add up to 0


def legs_of(wants, ds, groups):
    return [(w, list(map(float, d)), g) for w, d, g in zip(wants, ds, groups)]


# run B: MemAvailable moved by, per Spark: 2032 -> 2048, 2048 -> 6912, 6912 -> 4096
D_1222 = [[-11, -12, -17, -11], [272, 269, 301, 265], [-279, -279, -283, -274]]
R1222 = legs_of(W_1222, D_1222, G_1222)

# run A: 4096 -> 2048 (recorded -227..-261; node3 -261 and node4 -258 failed the flat check), 2048 -> 6912 (+200..+221), 6912 -> 4096
# (-219..-341; local -341, node2 -264, node3 -265 failed, node4 -219 passed). The rest is inside those ranges: local -227 (the range's
# end), node2 -240, leg 2 at +200..+202. Nets (sum of the legs): -366 -304 -326 -276 = the recorded 276..366, both ends reached.
D_1120 = [[-227, -240, -261, -258], [202, 200, 200, 201], [-341, -264, -265, -219]]
R1120 = legs_of(W_1120, D_1120, G_1120)
NET_1120_RECORDED = (276.0, 366.0)

# run A resize-cycles at 4096 MiB, per Spark, cycle by cycle (node1 = local): the first round trip, then two more
CYCLES = [[-122, -137, -146, -181], [27, 6, 48, 32], [28, -2, 0, -15]]
UP_EXTRA = 214.0  # assumed split: the grow leg reads this far above its arithmetic, the way back carries the rest
NULL_SPREAD = 53.8  # the null control of run A (MiB)


def trip(extras):
    """one repeated round trip (4096 -> 6912 -> 4096) whose total off the arithmetic is `extras[h]` on each Spark"""
    return [(W_UP, [W_UP + UP_EXTRA] * len(extras), 17), (W_BACK, [W_BACK + x - UP_EXTRA for x in extras], -17)]


def recorded_trip(k):
    """the k-th repeated round trip, k from 0, from the eight recorded totals (two trips, reused in turn)"""
    return trip(CYCLES[1 + k % 2])


def flat_trips(n=2):
    return [leg for k in range(n) for leg in recorded_trip(k)]


def with_trips(legs, *per_trip):
    return legs + [leg for extras in per_trip for leg in trip(extras)]


def spread(legs, extras_by_leg):
    """legs with the given per-Spark amounts added to each leg's reading"""
    return [(w, [d + x for d, x in zip(ds, xs)], *rest) for (w, ds, *rest), xs in zip(legs, extras_by_leg)]


def extras_of(legs):
    return [[d - w for d in ds] for w, ds, *_ in legs]


def old_judge(legs, tol=256.0):
    """what cmd_resize checked before: every leg, every Spark, |d - want| <= tol"""
    return [(i, h) for i, (w, ds, *_) in enumerate(legs) for h, d in enumerate(ds) if abs(d - w) > tol]


def judge(legs, n_main=3, **bands):
    return el.judge_resize(legs, n_main, **bands)


def failed_rules(checks):
    return sorted({c.rule for c in checks if not c.ok})


def failed_hosts(checks):
    return sorted({c.host for c in checks if not c.ok})


INF = float('inf')
# what a band made infinite removes
BAND_RULES = {'cycle_flat': {'trip', 'trips'}, 'round_band': {'round'}, 'leg_band': {'leg'}, 'flat_leg_band': {'leg'}}


class TheRecordedReadingsPass(unittest.TestCase):
    """the readings of builds that did nothing wrong"""

    def test_wants_are_the_tests_arithmetic(self):
        # the printed lines of run B: -17, +118, +14 and the repeated round trip's +-14
        self.assertEqual([round(w) for w in W_1222], [-17, 118, 14])
        self.assertAlmostEqual(W_UP + W_BACK, 0.0, places=3)
        self.assertAlmostEqual(sum(W_1120), 0.0, places=3)

    def test_the_11_20_fixture_is_the_record(self):
        # the net of the round trip is the sum of the legs' readings (the wants add up to 0): recorded 276..366 lower on all four
        nets = sorted(-sum(leg[1][h] for leg in R1120) for h in range(4))
        self.assertEqual((nets[0], nets[-1]), NET_1120_RECORDED)
        # each leg's values inside its recorded range, the failing hosts' values as recorded
        self.assertTrue(all(-261 <= d <= -227 for d in D_1120[0]) and all(200 <= d <= 221 for d in D_1120[1]) and all(-341 <= d <= -219 for d in D_1120[2]))
        self.assertEqual((D_1120[0][2], D_1120[0][3], D_1120[2][0], D_1120[2][1], D_1120[2][2], D_1120[2][3]), (-261, -258, -341, -264, -265, -219))

    def test_old_judge_fails_the_12_22_run_on_every_spark(self):
        # RED: the shrink leg failed on all four, the others passed (the recording's own lines)
        self.assertEqual(old_judge(R1222), [(2, 0), (2, 1), (2, 2), (2, 3)])

    def test_old_judge_fails_11_20(self):
        self.assertTrue(old_judge(R1120))

    def test_old_judge_fails_the_first_round_trip_of_the_cycles_run(self):
        self.assertEqual(sorted(h for _, h in old_judge(trip(CYCLES[0]))), [0, 1, 2, 3])

    def test_new_judge_passes_the_12_22_run(self):
        self.assertEqual(failed_rules(judge(R1222)), [])

    def test_new_judge_passes_the_11_20_run(self):
        self.assertEqual(failed_rules(judge(R1120)), [])

    def test_new_judge_passes_the_recorded_flat_cycles(self):
        # run A: the first round trip (listed) and two more; and run B with the two more behind it
        self.assertEqual(failed_rules(judge(trip(CYCLES[0]) + flat_trips(), n_main=2)), [])
        self.assertEqual(failed_rules(judge(R1222 + flat_trips())), [])

    def test_no_drift_at_all_passes(self):
        zero = [(w, [w] * 4, g) for w, g in zip(W_1222, G_1222)] + [(W_UP, [W_UP] * 4, 17), (W_BACK, [W_BACK] * 4, -17)] * 2
        self.assertEqual(failed_rules(judge(zero)), [])
        self.assertEqual(old_judge(zero), [])  # the control: the old judge can pass something


class TheRepeatArmOnACleanBuild(unittest.TestCase):
    """--repeat N must not fail a clean build as N grows: the eight recorded trip totals, reused, and the reviewer's simulation of them"""

    def test_the_recorded_totals_reused_verbatim_for_5_and_8_trips(self):
        for n in (2, 3, 5, 8):
            v = judge(R1222 + flat_trips(n))
            self.assertEqual(failed_rules(v), [], 'N=%d' % n)

    def test_every_spark_at_its_largest_recorded_total_for_5_trips(self):
        worst = [max(abs(CYCLES[1][h]), abs(CYCLES[2][h])) for h in range(4)]  # 28 6 48 32 (sign: the recorded side)
        v = judge(R1222 + [leg for _ in range(5) for leg in trip(worst)])
        self.assertEqual(failed_rules(v), [])

    def test_simulated_clean_builds_never_fail_at_any_N(self):
        # the 8 recorded totals as a sample: mean +15.5, sd 21.3 (a simulation on 8 samples, not a measurement); four Sparks, 2000 runs a N
        vals = [27, 28, 6, -2, 48, 0, 32, -15]
        mean = sum(vals) / len(vals)
        sd = (sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) ** .5
        rng = random.Random(1)
        for n in (2, 3, 4, 5, 8):
            bad = 0
            for _ in range(2000):
                legs = list(R1222)
                for _ in range(n):
                    legs += trip([rng.gauss(mean, sd) for _ in range(4)])
                bad += bool(failed_rules(judge(legs)))
            self.assertLess(bad / 2000.0, 0.01, 'N=%d: %d of 2000 clean runs failed' % (n, bad))

    def test_the_sum_of_the_trips_is_held_to_cycle_flat_times_root_n(self):
        trips = judge(R1222 + flat_trips(5))
        t = [c for c in trips if c.rule == 'trips']
        self.assertTrue(t and all(abs(c.band - el.CYCLE_FLAT * math.sqrt(5)) < 1e-9 for c in t))

    def test_the_per_trip_leak_the_repeat_arm_sees(self):
        # the largest leak per round trip (MiB, on the way back, no drift on the trips) that still passes every rule; the header states it
        for n, expect in ((1, 128.0), (2, 90.5), (3, 73.9), (5, 57.2), (8, 45.3)):
            best = 0
            for leak in range(0, 200):
                legs = with_trips(R1222, *[[-float(leak)] * 4] * n)
                if failed_rules(judge(legs)):
                    break
                best = leak
            self.assertLessEqual(abs(best - expect), 1.0, 'N=%d: %d' % (n, best))


class EveryLeakFails(unittest.TestCase):
    """each fixture is caught by the rule meant for it and by no other; with that rule's band infinite it passes"""

    def check(self, legs, rules, hosts=None, n_main=3, hidden_by=None):
        v = judge(legs, n_main)
        self.assertEqual(failed_rules(v), sorted(rules))
        if hosts is not None:
            self.assertEqual(failed_hosts(v), sorted(hosts))
        if hidden_by:  # the fixture reaches its rule: make the band infinite and nothing else is left
            self.assertEqual(failed_rules(judge(legs, n_main, **{hidden_by: INF})), sorted(set(rules) - BAND_RULES[hidden_by]))

    def test_a_leak_of_150_a_round_trip(self):
        legs = with_trips(R1222, [-150.0] * 4, [-150.0] * 4)
        self.check(legs, ['trip', 'trips'], range(4), hidden_by='cycle_flat')

    def test_a_leak_of_300_a_round_trip(self):
        # the way back reads -300 - 214 = -514: past the leg band too (the leg rule sees it alone with the cycle rule hidden)
        legs = with_trips(R1222, [-300.0] * 4, [-300.0] * 4)
        self.check(legs, ['leg', 'trip', 'trips'], range(4), hidden_by='cycle_flat')

    def test_a_leak_of_100_a_round_trip_is_caught_by_the_sum_of_the_trips(self):
        # each trip is inside the band; three of them are not: a leak accumulates, drift does not
        legs = with_trips(R1222, [-100.0] * 4, [-100.0] * 4, [-100.0] * 4)
        self.check(legs, ['trips'], range(4), hidden_by='cycle_flat')

    def test_a_leak_of_one_spark_only(self):
        legs = with_trips(R1222, [0.0, 0.0, 0.0, -200.0], [0.0, 0.0, 0.0, -200.0])
        self.check(legs, ['trip', 'trips'], [3], hidden_by='cycle_flat')

    def test_trips_that_each_leave_the_band_but_cancel_are_caught_by_the_trip_rule_alone(self):
        legs = with_trips(R1222, [140.0] * 4, [-140.0] * 4)
        self.check(legs, ['trip'], range(4), hidden_by='cycle_flat')

    def test_a_leak_spread_over_the_legs_of_one_pass(self):
        # 300 and 150 on the last two changes: each leg is inside its band, the three together are not
        legs = spread(R1222, [[0.0] * 4, [-300.0] * 4, [-150.0] * 4])
        self.check(legs, ['round'], range(4), hidden_by='round_band')

    def test_a_block_accounting_fault_on_the_change_that_moves_no_group(self):
        # 2032 -> 2048 moves no group: it reads within +-6 MiB of its arithmetic on a clean build (run B), so 150 is a fault there,
        # and nowhere else would 150 be seen
        legs = spread(R1222, [[-150.0] * 4, [0.0] * 4, [0.0] * 4])
        self.check(legs, ['leg'], range(4), hidden_by='flat_leg_band')
        self.assertEqual(failed_rules(judge(legs, flat_leg_band=INF, leg_band=el.LEG_BAND)), [])

    def test_block_not_released(self):
        # the shrink's pages stay: MemAvailable lacks the block's 3,040 MiB
        legs = spread(R1222, [[0.0] * 4, [0.0] * 4, [-3039.0] * 4])
        self.check(legs, ['leg', 'round'], range(4))
        self.assertEqual(failed_rules(judge(legs, leg_band=INF)), ['round'])
        self.assertEqual(failed_rules(judge(legs, round_band=INF)), ['leg'])

    def test_groups_not_given_back(self):
        legs = spread(R1222, [[0.0] * 4, [0.0] * 4, [3026.0] * 4])
        self.check(legs, ['leg', 'round'], range(4))

    def test_block_not_committed_on_a_grow(self):
        legs = spread(R1222, [[0.0] * 4, [5200.0] * 4, [0.0] * 4])
        self.check(legs, ['leg', 'round'], range(4))

    def test_one_spark_leaks_600_on_the_shrink(self):
        legs = spread(R1222, [[0.0] * 4, [0.0] * 4, [0.0, 0.0, 0.0, -600.0]])
        self.check(legs, ['leg', 'round'], [3])

    def test_old_judge_catches_the_gross_ones_too(self):
        # the old judge was not wrong about faults, it was wrong about drift
        legs = spread(R1222, [[0.0] * 4, [0.0] * 4, [-3039.0] * 4])
        self.assertTrue(old_judge(legs))


class TheBandsBindExactly(unittest.TestCase):
    """synthetic wants of 0, so a reading is its own distance from the arithmetic"""

    def legs(self, *extras, groups=(5, 5, 5)):
        return [(0.0, list(map(float, xs)), g) for xs, g in zip(extras, groups)]

    def test_leg_band(self):
        b = el.LEG_BAND
        self.assertEqual(failed_rules(judge(self.legs([b], [-b], [0.0]), round_band=INF)), [])
        self.assertEqual(failed_rules(judge(self.legs([b + 1], [-b - 1], [0.0]), round_band=INF)), ['leg'])

    def test_flat_leg_band_binds_only_a_change_that_moves_no_group(self):
        f = el.FLAT_LEG_BAND
        self.assertEqual(failed_rules(judge(self.legs([f], [0.0], [0.0], groups=(0, 5, 5)))), [])
        self.assertEqual(failed_rules(judge(self.legs([f + 1], [0.0], [0.0], groups=(0, 5, 5)))), ['leg'])
        self.assertEqual(failed_rules(judge(self.legs([f + 1], [0.0], [0.0], groups=(1, 5, 5)))), [])  # one group moved: the leg band
        self.assertEqual(failed_rules(judge(self.legs([f + 1], [0.0], [0.0]))), [])  # no group count given: the leg band

    def test_round_band(self):
        r = el.ROUND_BAND
        self.assertEqual(failed_rules(judge(self.legs([r / 2], [r / 2], [0.0]))), [])
        self.assertEqual(failed_rules(judge(self.legs([r / 2 + 1], [r / 2], [0.0]))), ['round'])

    def test_cycle_band_per_trip_and_in_all(self):
        c = el.CYCLE_FLAT
        main = self.legs([0.0], [0.0], [0.0])
        up_back = lambda x: [(0.0, [x], 17), (0.0, [0.0], -17)]  # noqa: E731
        self.assertEqual(failed_rules(judge(main + up_back(c), n_main=3)), [])
        self.assertEqual(failed_rules(judge(main + up_back(c + 1), n_main=3)), ['trip', 'trips'])
        # two trips of c * sqrt(2) / 2 + 1 are each inside the band, the two together (c * sqrt(2) + 2) are not
        x = c * math.sqrt(2) / 2 + 1
        self.assertEqual(failed_rules(judge(main + up_back(x) * 2, n_main=3)), ['trips'])

    def test_bands_are_named_and_overridable(self):
        legs = self.legs([100.0], [0.0], [0.0])
        self.assertEqual(failed_rules(judge(legs, leg_band=50.0, round_band=50.0)), ['leg', 'round'])

    def test_an_odd_number_of_repeated_legs_is_a_bug(self):
        with self.assertRaises(ValueError):
            judge(self.legs([0.0], [0.0], [0.0], [0.0], groups=(5, 5, 5, 5)), n_main=3)

    def test_the_constants_follow_the_recorded_numbers_by_the_stated_rule(self):
        # header: each band 1.5 x the worst value its rule saw (rounded up to 10); the flat-leg band and the cycle band at least
        # 2 x the null's spread (53.8). Recorded: a leg 355 (run A shrink), a round trip's net 366 (run A), a trip 48 and two together 55
        self.assertGreaterEqual(el.ROUND_BAND, 1.5 * 366.0)
        self.assertLess(el.ROUND_BAND, 1.5 * 366.0 + 10.0)
        self.assertGreaterEqual(el.LEG_BAND, 1.4 * 355.0)
        self.assertLessEqual(el.LEG_BAND, 1.5 * 355.0)
        self.assertGreaterEqual(el.FLAT_LEG_BAND, 2 * NULL_SPREAD)
        self.assertLess(el.FLAT_LEG_BAND, 2 * NULL_SPREAD + 10.0)
        self.assertGreaterEqual(el.CYCLE_FLAT, 2 * NULL_SPREAD)
        self.assertGreaterEqual(el.CYCLE_FLAT, 1.5 * 55.0)
        self.assertLessEqual(el.CYCLE_FLAT, 3.0 * 55.0)


class WhatTheRunPrints(unittest.TestCase):
    def test_worst_values_for_the_recalibration(self):
        legs = with_trips(R1222, CYCLES[1], CYCLES[2])
        w = el.worst_of(legs, 3)
        self.assertAlmostEqual(w['leg'], 297.0, delta=1.0)  # run B's shrink, node3 -283 against +14
        self.assertAlmostEqual(w['flat_leg'], 6.0, delta=1.0)  # 2032 -> 2048 moves no group
        self.assertAlmostEqual(w['round'], 137.6, delta=1.0)
        self.assertAlmostEqual(w['trip'], 48.0, delta=0.01)
        self.assertAlmostEqual(w['trips'], 55.0, delta=0.01)
        self.assertEqual(w['n_trips'], 2)

    def test_no_repeats_no_trip_values(self):
        w = el.worst_of(R1222, 3)
        self.assertIsNone(w['trip'])
        self.assertIsNone(w['trips'])


SAMPLE = """MemTotal:       126000000 kB
MemFree:          5242880 kB
MemAvailable:    10240000 kB
Active(anon):      204800 kB
HugePages_Total:     1024
HugePages_Free:      1000
Hugepagesize:        2048 kB
"""


class MeminfoFields(unittest.TestCase):
    def test_parse_gives_every_field_in_mib(self):
        f = el.parse_meminfo(SAMPLE)
        self.assertEqual(sorted(f), ['Active(anon)', 'HugePages_Free', 'HugePages_Total', 'Hugepagesize', 'MemAvailable', 'MemFree', 'MemTotal'])
        self.assertEqual(f['MemAvailable'], 10000.0)
        self.assertEqual(f['MemFree'], 5120.0)
        self.assertEqual(f['Active(anon)'], 200.0)
        self.assertEqual((f['HugePages_Total'], f['HugePages_Free']), (1024.0, 1000.0))  # counts, not sizes: never divided

    def test_a_stray_line_is_ignored(self):
        # a banner or a warning on the remote shell's stdout must not stop the read (the awk it replaced ignored such lines)
        f = el.parse_meminfo('Warning: Permanently added x to the list of known hosts.\n' + SAMPLE + 'garbage\n')
        self.assertEqual(f['MemAvailable'], 10000.0)
        self.assertNotIn('Warning', f)

    def test_change_lists_every_field_that_moved_largest_first(self):
        a = el.parse_meminfo(SAMPLE)
        b = dict(a, MemFree=a['MemFree'] - 290.0, MemAvailable=a['MemAvailable'] - 279.0, **{'Active(anon)': a['Active(anon)'] + 1.5})
        ch = el.fields_change(a, b)
        self.assertEqual([n for n, _ in ch], ['MemFree', 'MemAvailable', 'Active(anon)'])
        self.assertEqual(dict(ch)['MemFree'], -290.0)
        self.assertNotIn('MemTotal', dict(ch))

    def test_meminfo_still_gives_one_number_a_host(self):
        # tenant_test.py and the fault arm read MemAvailable as a list of numbers
        fake = [dict(el.parse_meminfo(SAMPLE)), dict(el.parse_meminfo(SAMPLE), MemAvailable=7.0)]
        with mock.patch.object(el, 'meminfo_fields', lambda hosts: fake):
            self.assertEqual(el.meminfo(['a', 'b']), [10000.0, 7.0])

    def run_reader(self, outputs):
        seen = []

        def fake_run(cmd, **kw):
            seen.append(cmd)
            host = 'local' if cmd[0] == 'cat' else cmd[3]
            r = mock.Mock(returncode=0, stdout=outputs[host], stderr='')
            if not outputs[host]:
                r.returncode, r.stderr = 255, 'ssh: connect to host failed'
            return r
        with mock.patch.object(el.subprocess, 'run', fake_run):
            return el.meminfo_fields(list(outputs)), seen

    def test_meminfo_fields_reads_this_box_and_each_host_in_order(self):
        out, seen = self.run_reader({'local': SAMPLE, 'u@w1': SAMPLE.replace('10240000', '1024000')})
        self.assertEqual([f['MemAvailable'] for f in out], [10000.0, 1000.0])
        self.assertEqual(sorted(c[0] for c in seen), ['cat', 'ssh'])

    def test_the_hosts_are_read_at_once(self):
        # each read waits for the other: read one after the other, the first would wait for ever (the readings are one instant, not seconds apart)
        gate = threading.Barrier(2)

        def fake_run(cmd, **kw):
            gate.wait(timeout=3)
            return mock.Mock(returncode=0, stdout=SAMPLE, stderr='')
        with mock.patch.object(el.subprocess, 'run', fake_run):
            out = el.meminfo_fields(['local', 'u@w1'])
        self.assertEqual(len(out), 2)

    def test_an_empty_read_stops_the_run_naming_the_host(self):
        with self.assertRaises(SystemExit) as cm:
            self.run_reader({'local': SAMPLE, 'u@w1': ''})
        self.assertIn('u@w1', str(cm.exception))
        self.assertIn('255', str(cm.exception))


GROUPS_AT = {2048: 1, 4096: 14, 6912: 31}  # the groups the cache holds at each size (STATS of runs B and A)
STEP = 16  # model/tenant.h kStepGroups: the most groups one command moves


class Sim:
    """the engine as the resize arm sees it (STATS) and the Sparks' /proc/meminfo. A CONFIG lands after `delay` STATS reads (STATS say
    pending until the goal is reached). A change over `step` groups is several commands, as the engine does it (kStepGroups = 16; run B
    record reads ok 1, 2, 4, 6 for changes of 0, +30, -17 groups): each command is its own `ok` and its own hand-over line, one STATS read
    apart; step=None lands a change in one command. The memory moves when the change reaches its goal (mem_at 'landing') or at the CONFIG
    (mem_at 'config': the groups leave the pool at once); it follows the arithmetic (groups, block) plus what `extras[leg][host]` adds on that
    change; the other fields are fixed but MemFree, which moves with MemAvailable. With `log`, rank 0's journal lines are appended as the
    engine prints them: `proof_fail` adds the shrink proof's line, `drop` leaves out the lines of the n-th change, `extra_log` adds lines
    after each change"""
    def __init__(self, extras, delay=2, log=None, proof_fail=False, drop=None, mem_at='landing', extra_log=(), extra_at=None, late=None, step=STEP):
        self.cache, self.groups, self.ok = START[0], START[1], 1  # what STATS say
        self.mem_cache, self.mem_groups = START  # what /proc/meminfo shows
        self.extras, self.leg, self.delay, self.step = extras, 0, delay, step
        self.history = []
        self.drift = [0.0] * len(HOSTS)
        self.target, self.wait = None, 0
        self.log, self.proof_fail, self.drop, self.mem_at, self.extra_log = log, proof_fail, drop, mem_at, list(extra_log)
        self.extra_at, self.late, self.timers = extra_at, late, []

    def move_memory(self, mib):
        self.mem_cache, self.mem_groups = held(mib), GROUPS_AT[mib]
        xs = self.extras[self.leg] if self.leg < len(self.extras) else [0.0] * len(HOSTS)
        self.drift = [d + x for d, x in zip(self.drift, xs)]

    def config(self, mib):
        el.ASKED[0] = mib
        if abs(self.cache / MIB - mib) <= 1.0:
            return
        self.target, self.wait = mib, self.delay
        if self.mem_at == 'config':
            self.move_memory(mib)

    def write(self, text):
        def put():
            with open(self.log, 'a') as f:
                f.write(text)
        if self.late is not None and self.leg == self.late[0]:  # the follower is behind the engine for this change: its lines come late
            t = threading.Timer(self.late[1], put)
            self.timers.append(t)
            t.start()
        else:
            put()

    def say(self, frm, to, g0, g1):
        if not (self.log and self.leg != self.drop):
            return
        if g1 >= g0:
            self.write('store: Engram cache %d -> %d MiB: %d groups (%.0f MiB) left the pool; this rank\'s block 100 MiB resident, 100 %% in huge pages, made in 60 ms\n' %
                       (frm, to, g1 - g0, 0))
        else:
            self.write('store: Engram cache %d -> %d MiB: %d groups back in the pool\n' % (frm, to, g0 - g1))
            if self.proof_fail:
                self.write("store: Engram cache shrink: the block's pages or the pool's handles did not add up (counted)\n")

    def command(self):
        """one command of the change: up to `step` groups, an `ok`, a hand-over line"""
        goal, g0, mib0 = GROUPS_AT[self.target], self.groups, self.cache / MIB
        g1 = goal if not self.step else g0 + max(-self.step, min(self.step, goal - g0))
        to = self.target if g1 == goal else round(mib0 + (self.target - mib0) * (g1 - g0) / float(goal - g0))
        self.say(round(mib0), to, g0, g1)
        self.cache, self.groups = held(to), g1
        self.ok += 1
        if g1 != goal:
            self.wait = 1  # the server asks again at once
            return
        if self.mem_at == 'landing':
            self.move_memory(self.target)
        if self.log and self.leg != self.drop and self.extra_at in (None, self.leg):
            for ln in self.extra_log:
                self.write(ln + '\n')
        self.history.append(self.target)
        self.leg += 1
        self.target = None

    def stats(self):
        if self.target is not None:
            self.wait -= 1
            if self.wait <= 0:
                self.command()
        return dict(cache_bytes=self.cache, groups=self.groups, pending_mib=self.target or 0, lookups=0, hits=0, ok=self.ok, failed=0, owed=0,
                    huge=100, evictions=0)

    def fields(self, hosts):
        out = []
        for k in range(len(hosts)):
            avail = 9000.0 + 100.0 * k + self.mem_groups * 178.0 - el.block_mib(self.mem_cache, 2032) + self.drift[k]
            out.append({'MemAvailable': avail, 'MemFree': avail - 3000.0, 'AnonPages': 4000.0, 'Cached': 200.0})
        return out


def failed_kinds(out):
    """the rule behind each FAIL line of the resize arm's output"""
    kinds = set()
    for ln in out.splitlines():
        if not ln.startswith('  FAIL'):  # a check's line; main()'s own `FAIL: n check(s) failed` has no indent
            continue
        if 'off the arithmetic' in ln:
            kinds.add('leg')
        elif 'the legs are' in ln:
            kinds.add('round')
        elif 'round trips together' in ln:
            kinds.add('trips')
        elif re.search(r'round trip \d+ \(', ln):
            kinds.add('trip')
        elif 'the log' in ln or 'shrink proof' in ln:
            kinds.add('log')
        else:
            kinds.add('other: ' + ln.strip()[:60])
    return kinds


class Harness(unittest.TestCase):
    """the arm, or main(), against a Sim"""
    settle = 0.0  # how long the arm may wait for the log (the tests that need the wait say so)

    def parse(self, *argv):
        a = el.make_parser().parse_args(['resize', '--socket', 's', '--hosts', *HOSTS, *argv])
        a.mem_settle_s = 0  # the simulated memory moves at once
        return a

    def drive(self, sim, call):
        buf = io.StringIO()
        asked = el.ASKED[0]
        try:
            with mock.patch.object(el, 'Engine', lambda path: object()), mock.patch.object(el, 'stats', lambda e: sim.stats()), \
                    mock.patch.object(el, 'config_mib', lambda e, mib: sim.config(mib)), mock.patch.object(el, 'meminfo_fields', sim.fields), \
                    mock.patch.object(el, 'LOG_SETTLE_S', self.settle), mock.patch.object(el, 'fails', 0), contextlib.redirect_stdout(buf):
                rc = call()
                n = el.fails
        finally:
            el.ASKED[0] = asked
            for t in getattr(sim, 'timers', []):
                t.join()
        return rc, n, buf.getvalue()

    def run_arm(self, extras, *argv, **sim_kw):
        sim = Sim(extras, **sim_kw)
        a = self.parse(*argv)
        rc, n, out = self.drive(sim, lambda: el.cmd_resize(a))
        return sim, n, out

    def run_main(self, extras, argv, **sim_kw):
        argv = [*argv, '--mem-settle-s', '0'] if argv[0] == 'resize' else argv
        sim = Sim(extras, **sim_kw)
        with mock.patch.object(sys, 'argv', ['engram_lend_test.py'] + argv):
            rc, n, out = self.drive(sim, el.main)
        return sim, rc, n, out


class ResizeArmAgainstASimulatedEngine(Harness):
    def test_run_1222(self):
        sim, n, out = self.run_arm(extras_of(R1222))
        self.assertEqual((sim.history, n), ([2048, 6912, 4096], 0), out)

    def test_repeat_goes_back_and_forth_over_the_last_two_sizes(self):
        sim, n, out = self.run_arm(extras_of(R1222 + flat_trips()), '--repeat', '2')
        self.assertEqual(sim.history, [2048, 6912, 4096, 6912, 4096, 6912, 4096])
        self.assertEqual(n, 0, out)

    def test_five_recorded_flat_trips_do_not_fail_a_clean_build(self):
        sim, n, out = self.run_arm(extras_of(R1222 + flat_trips(5)), '--repeat', '5')
        self.assertEqual(n, 0, out)

    def test_a_leak_per_round_trip_fails_the_run(self):
        legs = with_trips(R1222, [-150.0] * 4, [-150.0] * 4)
        sim, n, out = self.run_arm(extras_of(legs), '--repeat', '2')
        self.assertGreater(n, 0)
        self.assertEqual(failed_kinds(out), {'trip', 'trips'})

    def test_the_after_reading_waits_for_the_landing(self):
        # the engine's memory moves when the change lands, after a few STATS reads: a reading taken before that sees no change at all
        sim, n, out = self.run_arm(extras_of(R1222), delay=3, mem_at='landing')
        self.assertEqual(n, 0, out)
        self.assertIn('MemAvailable moved by +272 MiB', out)

    def test_the_before_reading_comes_before_the_config(self):
        # the groups leave the pool the moment the change starts: a reading taken after the CONFIG would see part of the change already
        sim, n, out = self.run_arm(extras_of(R1222), delay=3, mem_at='config')
        self.assertEqual(n, 0, out)
        self.assertIn('MemAvailable moved by +272 MiB', out)

    def test_a_size_the_cache_already_has_is_no_change(self):
        # the engine answers it 'same' and counts nothing: the log shows one change, and so the arm expects one
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, 'rank0.log')
            open(log, 'w').close()
            sim, n, out = self.run_arm(extras_of(R1222[:1]), '--sizes', '2048,2048', '--log', log, log=log)
        self.assertEqual((sim.history, n), ([2048], 0), out)
        self.assertIn('the log shows each of the 1 hand-over commands (1 lines', out)

    def test_the_fields_that_moved_are_printed_and_the_still_ones_are_not(self):
        sim, n, out = self.run_arm(extras_of(R1222))
        self.assertIn('MemFree', out)
        self.assertNotIn('AnonPages', out)
        self.assertNotIn('Cached', out)

    def test_the_run_prints_the_numbers_a_recalibration_reads(self):
        sim, n, out = self.run_arm(extras_of(R1222 + flat_trips()), '--repeat', '2')
        self.assertRegex(out, r'worst: leg [0-9.]+ .*no-group leg [0-9.]+ .*round [0-9.]+ .*round trip [0-9.]+ \(band [0-9.]+\), all 2 together [0-9.]+')
        self.assertIn('all 2 together 55 (band 181)', out)  # the band the total is held to: 128 x sqrt(2)
        self.assertIn('round trip 48 (band 128)', out)

    def test_repeat_needs_two_sizes(self):
        with self.assertRaises(SystemExit):
            self.run_arm([], '--repeat', '1', '--sizes', '4096')


class EachRuleThroughTheArm(Harness):
    """a leak that trips exactly one rule must come out of cmd_resize as FAIL lines of that rule, and of none other"""

    def only(self, extras, kind, *argv):
        sim, n, out = self.run_arm(extras, *argv)
        self.assertEqual(failed_kinds(out), {kind}, out)
        self.assertEqual(n, len([ln for ln in out.splitlines() if ln.startswith('  FAIL')]))
        return out

    def test_leg(self):
        # +600 on the grow and -600 on the shrink: each change past its band, the sum back where it was
        self.only(extras_of(spread(R1222, [[0.0] * 4, [600.0] * 4, [-600.0] * 4])), 'leg')

    def test_leg_that_moves_no_group(self):
        out = self.only(extras_of(spread(R1222, [[-150.0] * 4, [0.0] * 4, [0.0] * 4])), 'leg')
        self.assertIn('no group moved', out)

    def test_round(self):
        self.only(extras_of(spread(R1222, [[0.0] * 4, [-300.0] * 4, [-150.0] * 4])), 'round')

    def test_trip(self):
        self.only(extras_of(with_trips(R1222, [140.0] * 4, [-140.0] * 4)), 'trip', '--repeat', '2')

    def test_trips(self):
        self.only(extras_of(with_trips(R1222, [-100.0] * 4, [-100.0] * 4, [-100.0] * 4)), 'trips', '--repeat', '3')


class TheCommandLine(Harness):
    def test_repeat_is_off_by_default(self):
        a = self.parse('--sizes', '2048,6912,4096')
        self.assertEqual(a.repeat, 0)
        self.assertFalse(a.log)
        self.assertEqual((a.leg_band_mib, a.flat_leg_band_mib, a.round_band_mib, a.cycle_flat_mib),
                         (el.LEG_BAND, el.FLAT_LEG_BAND, el.ROUND_BAND, el.CYCLE_FLAT))

    def test_the_old_tolerance_is_gone_from_resize(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            self.parse('--tol-mib', '256')
        self.assertEqual(cm.exception.code, 2)

    def test_each_band_option_reaches_its_rule(self):
        big = '1000000'
        cases = [('--leg-band-mib', {'leg'}), ('--flat-leg-band-mib', {'leg'}), ('--round-band-mib', {'round'}), ('--cycle-flat-mib', {'trip', 'trips'})]
        legs = extras_of(R1222 + flat_trips())
        for opt, kinds in cases:
            bands = {'--leg-band-mib': big, '--flat-leg-band-mib': big, '--round-band-mib': big, '--cycle-flat-mib': big}
            bands[opt] = '1'
            argv = ['resize', '--socket', 's', '--hosts', *HOSTS, '--repeat', '2'] + [x for kv in bands.items() for x in kv]
            sim, rc, n, out = self.run_main(legs, argv)
            self.assertEqual(failed_kinds(out), kinds, '%s: %s' % (opt, out))
            self.assertEqual(rc, 1)

    def test_recordsh_calls_resize_with_no_repeat_and_the_changes_stay_the_same(self):
        # the CONFIG sequence of the committed recording: record.sh's own call line, parsed, run through main()
        record = os.path.join(HERE, '..', '..', 'model', 'tests', 'traces', 'record.sh')
        calls = [ln for ln in open(record) if 'engram_lend_test.py resize' in ln]
        self.assertEqual(len(calls), 1)
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, 'rank0.log')
            open(log, 'w').close()
            line = calls[0].split('engram_lend_test.py ', 1)[1].strip()
            line = line.replace('"$SOCK"', 'S').replace('$hosts', ' '.join(HOSTS)).replace('"$OUT/engram_lend/rank0.log"', log)
            self.assertNotIn('$', line, 'record.sh names a variable this test does not know: %s' % line)
            argv = shlex.split(line)
            self.assertNotIn('--repeat', argv)
            self.assertIn('--log', argv)
            self.assertEqual(el.make_parser().parse_args(argv).repeat, 0)
            sim, rc, n, out = self.run_main(extras_of(R1222), argv, log=log)
        self.assertEqual((sim.history, rc, n), ([2048, 6912, 4096], 0, 0), out)
        self.assertIn('the log shows each of the 5 hand-over commands (5 lines', out)  # the shrink proof is read in the recording: run B's ok 1, 2, 4, 6


class TheShrinkProofIsRead(Harness):
    """the engine counts a failed shrink proof and prints one line on rank 0 (the change stands): the arm reads that line from the log it is given"""

    def with_log(self, pre='', **kw):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        log = os.path.join(d.name, 'rank0.log')
        with open(log, 'w') as f:
            f.write(pre)
        sim, n, out = self.run_arm(extras_of(R1222), '--log', log, log=log, **kw)
        return sim, n, out

    def test_a_clean_run_passes_and_says_what_it_read(self):
        sim, n, out = self.with_log()
        self.assertEqual(n, 0, out)
        self.assertIn('the log shows each of the 5 hand-over commands (5 lines', out)
        self.assertIn('no shrink proof reported a mismatch', out)

    def test_a_failed_shrink_proof_fails_the_run(self):
        sim, n, out = self.with_log(proof_fail=True)
        self.assertEqual(failed_kinds(out), {'log'}, out)
        self.assertIn('did not add up', out)

    def test_a_hand_over_the_engine_reports_failed_fails_the_run(self):
        sim, n, out = self.with_log(extra_log=['store: Engram cache 2048 -> 6912 MiB failed: a rank\'s check failed; the cache stays at 2048 MiB'])
        self.assertEqual(failed_kinds(out), {'log'}, out)
        self.assertIn('reported failed', out)

    def test_a_log_that_misses_a_change_fails_the_run(self):
        # a log that stopped following would pass vacuously: every change judged must be in it
        sim, n, out = self.with_log(drop=2)
        self.assertEqual(failed_kinds(out), {'log'}, out)

    def test_lines_from_before_the_run_are_not_read(self):
        sim, n, out = self.with_log(pre="store: Engram cache shrink: the block's pages or the pool's handles did not add up (counted)\n"
                                        'store: Engram cache 1 -> 2 MiB failed: x\n')
        self.assertEqual(n, 0, out)

    def test_without_a_log_nothing_is_read(self):
        sim, n, out = self.run_arm(extras_of(R1222))
        self.assertNotIn('the log', out)

    def test_the_engine_steps_a_change_over_16_groups_in_commands(self):
        # run B's record: ok 1, 2, 4, 6 for changes of 0, +30 and -17 groups: five commands, five lines, three changes (model/tenant.h kStepGroups)
        sim, n, out = self.with_log()
        self.assertEqual((sim.ok, sim.history), (6, [2048, 6912, 4096]))
        self.assertEqual(n, 0, out)
        self.assertIn('the log shows each of the 5 hand-over commands (5 lines', out)

    def test_an_engine_that_lands_each_change_in_one_command_reads_the_same(self):
        sim, n, out = self.with_log(step=None)
        self.assertEqual((sim.ok, n), (4, 0), out)
        self.assertIn('the log shows each of the 3 hand-over commands (3 lines', out)

    def test_a_hand_over_line_the_arm_did_not_ask_for_fails_the_run(self):
        # something else moved the cache while the readings were taken: the readings are not the arm's changes alone
        sim, n, out = self.with_log(extra_log=['store: Engram cache 6911 -> 6000 MiB: 5 groups back in the pool'], extra_at=1)
        self.assertEqual(failed_kinds(out), {'log'}, out)
        self.assertIn('each of the 5 hand-over commands (6 lines', out)

    def test_a_follower_that_lags_the_engine_is_waited_for(self):
        self.settle = 3.0
        sim, n, out = self.with_log(late=(2, 0.4))
        self.assertEqual(n, 0, out)

    def test_a_follower_that_never_catches_up_is_not_waited_for_ever(self):
        self.settle = 0.3
        sim, n, out = self.with_log(late=(2, 1.5))
        self.assertEqual(failed_kinds(out), {'log'}, out)

    def test_the_wait_for_the_follower_polls_and_does_not_spin(self):
        self.settle = 0.6
        reads, real = [], el.read_log
        with mock.patch.object(el, 'read_log', lambda path, since: (reads.append(1), real(path, since))[1]):
            sim, n, out = self.with_log(drop=2)  # the last change never shows: the arm waits out the settle
        self.assertEqual(failed_kinds(out), {'log'}, out)
        self.assertLess(len(reads), 12)  # a read every 0.25 s, not thousands

    def test_the_log_must_be_there(self):
        with self.assertRaises(SystemExit) as cm:
            self.run_arm(extras_of(R1222), '--log', os.path.join(tempfile.gettempdir(), 'no-such-dir-engram', 'rank0.log'))
        self.assertIn('not there', str(cm.exception))

    def test_the_harness_leaves_the_asked_size_as_it_found_it(self):
        old = el.ASKED[0]
        self.addCleanup(el.ASKED.__setitem__, 0, old)
        el.ASKED[0] = 7
        self.run_arm(extras_of(R1222))
        self.assertEqual(el.ASKED[0], 7)


if __name__ == '__main__':
    unittest.main()

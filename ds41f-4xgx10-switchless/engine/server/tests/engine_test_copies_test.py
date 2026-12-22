"""engine-test.sh and the serving copies it keeps (pico.env.serving, bin/dsgb10_rank.serving): a test takes them for the serving
installation only while they are. Host only: a temporary HOME with a stand-in installation, and stand-ins for systemctl and
journalctl on the PATH; no engine, no GPU, no Spark.

    python3 -m unittest engine_test_copies_test -v      (from engine/server/tests)

  fresh      no copies: the test makes them from the installed files and goes on (the engine started)
  again      copies an earlier test made, the installation still holding that test's binary and settings: kept, it goes on
  stale      copies, and an installation the tests did not leave (setup.sh installed another release since): refused before
             anything is touched, both md5s of each file printed and the two ways out named
  unknown    copies and no record of the test that left them: refused the same way
  restored   copies equal to the installed files (put back by hand, the copies left): kept, it goes on
  interrupted
             a test cut off after it edited pico.env and before it installed its binary (after an earlier test, and as the very
             first test): the next run keeps the copies (they are the serving ones), says an interrupted test left the
             installation, and names the way back (put the copies back), never "remove the copies"
  install cut
             a test cut off while it writes its binary (a stand-in install that writes part of the file, then fails): the
             installed binary is still the old one, the next run reads an interrupted test and keeps the copies
  copy cut   the very first test cut off while it makes the copies (a stand-in cp that fails on the binary): the next run
             makes the copies again from the installation (untouched), and both are the installed files
  old record a record of fcb81f4's form ("BIN ENV", no key) is read as what the last test left
  disk tag   every test runs on the one kept test cache: `--disk-tag test --disk-gib 48` is added after the test's own arguments; a test's own
             --disk-tag is refused unless COLD_CACHE=1 names a temporary tag for a test that needs a cold cache (then the exact command that
             removes that tag's files on the four Sparks is printed, and the installed pico-ctl.sh must have it); the serving tag, a tag the
             engine would refuse, a start with no tier on the kept test cache (the start deletes its tag's files), another size than the
             kept cache's (the start would cut it) and other weights or abliteration files than the cache's (it would replay conversations made
             under the others) are refused too, each before anything is touched. A test's own --disk-gib is kept when it names one: on the
             kept cache it must be its size, on a cold cache it is the cold cache's
"""
import hashlib
import os
import re
import shutil
import socket
import stat
import subprocess
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(HERE, 'engine-test.sh')

SYSTEMCTL = """#!/bin/bash
echo "systemctl $*" >> "$HOME/calls"
case " $* " in *" is-active "*) exit 0;; *" show "*) echo 0; exit 0;; esac
exit 0
"""
JOURNALCTL = """#!/bin/bash
exit 0
"""


def md5(path):
    with open(path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()[:8]


def read(path):
    with open(path) as f:
        return f.read()


class CopiesTests(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp(prefix='etc.', dir='/tmp')  # short: the socket's path is at most 108 bytes (AF_UNIX)
        self.p = os.path.join(self.home, 'dsgb10')
        for d in ('bin', 'run', 'logs', 'testdata'):
            os.makedirs(os.path.join(self.p, d))
        self.write('bin/dsgb10_rank', '#!/bin/true\ninstalled release\n', 0o755)
        self.write('pico.env', 'ENGINE_ARGS=--weights w\nKEEP_GIB=64\n')
        self.write('testdata/tokens.npy', 'x')
        # the installed pico-ctl.sh: drop-tag removes a cold cache, tag-files says whether a tag has files (exit 0 none anywhere, 1 some, 2 not read: TAGFILES_RC)
        self.write('bin/pico-ctl.sh', '#!/bin/bash\n# prepare | ready | reap | install | status | cache | drop-tag TAG | tag-files TAG\n[ "$1" != tag-files ] || exit ${TAGFILES_RC:-0}\nexit 0\n', 0o755)
        fakes = os.path.join(self.home, 'fakes')
        os.makedirs(fakes)
        for name, body in (('systemctl', SYSTEMCTL), ('journalctl', JOURNALCTL)):
            with open(os.path.join(fakes, name), 'w') as f:
                f.write(body)
            os.chmod(os.path.join(fakes, name), 0o755)
        # the engine's socket, as a started engine leaves it
        s = socket.socket(socket.AF_UNIX)
        s.bind(os.path.join(self.p, 'run', 'engine.sock'))
        s.close()
        # the test the tool runs: a stand-in that passes
        self.tests = os.path.join(self.home, 'tests')
        os.makedirs(self.tests)
        with open(os.path.join(self.tests, 'noop_test.py'), 'w') as f:
            f.write('print("noop ran")\n')
        self.binary = os.path.join(self.home, 'test_rank')
        with open(self.binary, 'w') as f:
            f.write('#!/bin/true\na test build\n')
        os.chmod(self.binary, 0o755)
        self.env = dict(os.environ, HOME=self.home, PATH=fakes + ':' + os.environ['PATH'], TESTDIR=self.tests,
                        TOKENS=os.path.join(self.p, 'testdata', 'tokens.npy'))

    def tearDown(self):
        shutil.rmtree(self.home, ignore_errors=True)

    def write(self, rel, text, mode=0o644):
        path = os.path.join(self.p, rel)
        with open(path, 'w') as f:
            f.write(text)
        os.chmod(path, mode)

    def run_tool(self, env=None, args='--slots 2'):
        return subprocess.run(['bash', TOOL, self.binary, args, 'noop_test.py'], env=env or self.env,
                              capture_output=True, text=True, timeout=60)

    def cut_off_at_install(self):
        """a run cut off where it installs its binary (a stand-in install that fails): pico.env edited, the binary not yet"""
        cut = os.path.join(self.home, 'cut')
        os.makedirs(cut, exist_ok=True)
        with open(os.path.join(cut, 'install'), 'w') as f:
            f.write('#!/bin/bash\nexit 1\n')
        os.chmod(os.path.join(cut, 'install'), 0o755)
        p = self.run_tool(dict(self.env, PATH=cut + ':' + self.env['PATH']), args='--slots 7')  # another test's settings
        self.assertNotEqual(p.returncode, 0, 'the stand-in cut the run off')
        self.assertNotIn('noop ran', p.stdout)

    def calls(self):
        c = os.path.join(self.home, 'calls')
        return read(c) if os.path.exists(c) else ''

    def test_fresh(self):
        p = self.run_tool()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn('noop ran', p.stdout)
        self.assertEqual(read(os.path.join(self.p, 'bin', 'dsgb10_rank.serving')), '#!/bin/true\ninstalled release\n')

    def test_noablit_removes_every_serving_variant_and_keeps_the_tests_own(self):
        # NOABLIT=1 starts the engine without the serving --ablit files, the first one too (it follows ENGINE_ARGS= with no space
        # before it), and keeps an --ablit the test adds itself, which then is variant 1
        self.write('pico.env', 'ENGINE_ARGS=--ablit /s/ablit.bin --weights w --ablit /s/derisked.bin\nKEEP_GIB=64\n')
        p = subprocess.run(['bash', TOOL, self.binary, '--ablit /t/test.ablit --disk-tag noablit', 'noop_test.py'],
                           env=dict(self.env, NOABLIT='1', COLD_CACHE='1'), capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        args = [l for l in read(os.path.join(self.p, 'pico.env')).splitlines() if l.startswith('ENGINE_ARGS=')][0]
        self.assertEqual(re.findall(r'--ablit (\S+)', args), ['/t/test.ablit'], args)
        self.assertIn('--weights w', args)

    def test_again(self):
        self.assertEqual(self.run_tool().returncode, 0)  # the first test makes the copies and leaves its own state
        p = self.run_tool()                              # the next one, nothing changed in between
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn('noop ran', p.stdout)
        self.assertEqual(read(os.path.join(self.p, 'bin', 'dsgb10_rank.serving')), '#!/bin/true\ninstalled release\n')

    def stale_case(self, keep_record):
        self.assertEqual(self.run_tool().returncode, 0)
        if not keep_record:  # copies a tool without the record made (an older engine-test.sh)
            for n in os.listdir(self.p):
                if n.startswith('engine-test.'):
                    os.remove(os.path.join(self.p, n))
        # setup.sh installs another release over the test's files; the copies stay
        self.write('bin/dsgb10_rank', '#!/bin/true\nthe next release\n', 0o755)
        self.write('pico.env', 'ENGINE_ARGS=--weights w --leases\nKEEP_GIB=64\n')
        before = {n: md5(os.path.join(self.p, n)) for n in ('pico.env', 'pico.env.serving', 'bin/dsgb10_rank', 'bin/dsgb10_rank.serving')}
        os.remove(os.path.join(self.home, 'calls'))
        p = self.run_tool()
        out = p.stdout + p.stderr
        self.assertNotEqual(p.returncode, 0, out)
        self.assertNotIn('noop ran', out)
        self.assertEqual(self.calls(), '', 'nothing stopped or started')
        after = {n: md5(os.path.join(self.p, n)) for n in before}
        self.assertEqual(before, after, 'no file touched')
        for n, h in before.items():  # each file's md5 named
            self.assertIn(h, out, n)
        self.assertIn('rm ', out)           # the way out when the installed files are the serving ones
        self.assertIn('cp -p ', out)        # the way out when the copies are

    def test_stale(self):
        self.stale_case(keep_record=True)

    def test_unknown(self):
        self.stale_case(keep_record=False)

    def test_restored(self):
        self.assertEqual(self.run_tool().returncode, 0)
        # put back by hand, the copies (and any record) left in place
        shutil.copy2(os.path.join(self.p, 'pico.env.serving'), os.path.join(self.p, 'pico.env'))
        shutil.copy2(os.path.join(self.p, 'bin', 'dsgb10_rank.serving'), os.path.join(self.p, 'bin', 'dsgb10_rank'))
        p = self.run_tool()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn('noop ran', p.stdout)


    def stand_in(self, name, body):
        d = os.path.join(self.home, 'cut-' + name)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, name), 'w') as f:
            f.write(body)
        os.chmod(os.path.join(d, name), 0o755)
        return dict(self.env, PATH=d + ':' + self.env['PATH'])

    def test_install_cut(self):
        self.assertEqual(self.run_tool().returncode, 0)
        # install -m MODE SRC DST: the first 10 bytes of SRC written to DST, then a failure (a run killed while it writes)
        env = self.stand_in('install', '#!/bin/bash\nwhile [[ $1 == -* ]]; do case $1 in -m) shift 2;; *) shift;; esac; done\n'
                                       'head -c 10 "$1" > "$2"; exit 1\n')
        p = self.run_tool(env, args='--slots 7')
        self.assertNotEqual(p.returncode, 0)
        p = self.run_tool()
        out = p.stdout + p.stderr
        self.assertEqual(p.returncode, 0, out)
        self.assertIn('an interrupted test', out)
        self.assertNotIn('REFUSED', out)
        self.assertEqual(read(os.path.join(self.p, 'bin', 'dsgb10_rank.serving')), '#!/bin/true\ninstalled release\n')

    def test_copy_cut(self):
        real_cp = shutil.which('cp')
        env = self.stand_in('cp', '#!/bin/bash\nfor a in "$@"; do case $a in */bin/dsgb10_rank) exit 1;; esac; done\n'
                                  'exec %s "$@"\n' % real_cp)
        p = self.run_tool(env)
        self.assertNotEqual(p.returncode, 0, 'the stand-in cut the first copies off')
        self.assertEqual(read(os.path.join(self.p, 'bin', 'dsgb10_rank')), '#!/bin/true\ninstalled release\n', 'nothing installed')
        p = self.run_tool()
        out = p.stdout + p.stderr
        self.assertEqual(p.returncode, 0, out)
        self.assertNotIn('REFUSED', out)
        self.assertIn('noop ran', out)
        self.assertEqual(read(os.path.join(self.p, 'bin', 'dsgb10_rank.serving')), '#!/bin/true\ninstalled release\n')
        self.assertEqual(read(os.path.join(self.p, 'pico.env.serving')), 'ENGINE_ARGS=--weights w\nKEEP_GIB=64\n')

    def test_old_record(self):
        self.assertEqual(self.run_tool().returncode, 0)
        held = os.path.join(self.p, 'engine-test.held')
        with open(held, 'w') as f:  # the record as fcb81f4 wrote it: the two md5s, no key
            f.write('%s %s\n' % (md5(os.path.join(self.p, 'bin', 'dsgb10_rank')), md5(os.path.join(self.p, 'pico.env'))))
        p = self.run_tool()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn('noop ran', p.stdout)

    def interrupted_case(self, after_a_test):
        if after_a_test:
            self.assertEqual(self.run_tool().returncode, 0)
        self.cut_off_at_install()
        with open(os.path.join(self.p, 'pico.env')) as f:
            self.assertIn('--slots 7', f.read(), 'the cut-off run had edited pico.env')
        p = self.run_tool()
        out = p.stdout + p.stderr
        self.assertEqual(p.returncode, 0, out)
        self.assertIn('noop ran', out)
        self.assertIn('an interrupted test', out)
        self.assertNotIn('REFUSED', out)
        self.assertEqual(read(os.path.join(self.p, 'bin', 'dsgb10_rank.serving')), '#!/bin/true\ninstalled release\n')
        self.assertEqual(read(os.path.join(self.p, 'pico.env.serving')), 'ENGINE_ARGS=--weights w\nKEEP_GIB=64\n')

    def test_interrupted(self):
        self.interrupted_case(after_a_test=True)

    def test_interrupted_first(self):
        self.interrupted_case(after_a_test=False)


    # ---- the one kept test cache (the disk tag and size every test start gets)
    def engine_args(self):
        """the ENGINE_ARGS line the tool left in pico.env"""
        return [l for l in read(os.path.join(self.p, 'pico.env')).splitlines() if l.startswith('ENGINE_ARGS=')][0]

    def last(self, flag):
        found = re.findall(r'%s (\S+)' % re.escape(flag), self.engine_args())
        return found[-1] if found else None

    def refused_untouched(self, p, *words):
        """a refusal: exit 2, each word named, and nothing touched (no unit stopped or started, no copies, pico.env as it was)"""
        out = p.stdout + p.stderr
        self.assertEqual(p.returncode, 2, out)
        self.assertNotIn('noop ran', out)
        for w in words:
            self.assertIn(w, out)
        self.assertEqual(self.calls(), '', 'nothing stopped or started')
        self.assertFalse(os.path.exists(os.path.join(self.p, 'pico.env.serving')), 'no serving copy made')
        self.assertEqual(read(os.path.join(self.p, 'pico.env')), 'ENGINE_ARGS=--weights w\nKEEP_GIB=64\n', 'pico.env as it was')

    def test_every_test_start_runs_on_the_kept_test_cache(self):
        p = self.run_tool()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(self.last('--disk-tag'), 'test')
        self.assertEqual(self.last('--disk-gib'), '48')
        self.assertTrue(self.engine_args().endswith('--slots 2 --disk-tag test --disk-gib 48'), self.engine_args())  # after the test's own arguments
        self.assertEqual(re.findall(r'--disk-tag (\S+)', self.engine_args()).count('service'), 0)

    def test_a_temporary_tag_may_come_from_the_environment_but_only_for_a_cold_cache(self):
        self.refused_untouched(self.run_tool(dict(self.env, TEST_DISK_TAG='bigtest')), 'TEST_DISK_TAG', 'COLD_CACHE=1')  # a second kept cache is the sprawl the rule ended
        p = self.run_tool(dict(self.env, TEST_DISK_TAG='bigtest', COLD_CACHE='1', TEST_DISK_GIB='24'))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual((self.last('--disk-tag'), self.last('--disk-gib')), ('bigtest', '24'))
        self.assertIn('pico-ctl.sh drop-tag bigtest', p.stdout)
        p = self.run_tool(dict(self.env, TEST_DISK_TAG='test'))  # the kept cache's own name is no loophole
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(self.last('--disk-tag'), 'test')

    def test_the_kept_cache_has_one_size(self):
        # a test cache of another size would be cut (smaller: its conversations dropped) or left as it is: either way not the cache the next test expects
        self.refused_untouched(self.run_tool(dict(self.env, TEST_DISK_GIB='24')), 'TEST_DISK_GIB', 'COLD_CACHE=1')
        self.refused_untouched(self.run_tool(dict(self.env, TEST_DISK_GIB='96')), 'TEST_DISK_GIB', 'COLD_CACHE=1')
        p = self.run_tool(dict(self.env, TEST_DISK_GIB='48'))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)

    def test_a_tests_own_disk_gib_is_kept(self):
        # a test that names a size has its size: on a cold cache it is the cold cache's; on the kept cache only its own size will do
        self.refused_untouched(self.run_tool(args='--slots 2 --disk-gib 1'), '--disk-gib 1', 'COLD_CACHE=1')
        self.refused_untouched(self.run_tool(args='--slots 2 --disk-gib 0'), '--disk-gib 0', 'COLD_CACHE=1')
        p = self.run_tool(args='--slots 2 --disk-gib 48')
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual((self.last('--disk-tag'), self.last('--disk-gib')), ('test', '48'))
        p = self.run_tool(dict(self.env, COLD_CACHE='1'), args='--slots 2 --disk-gib 4 --disk-tag tmpsmall')
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual((self.last('--disk-tag'), self.last('--disk-gib')), ('tmpsmall', '4'))
        self.assertNotIn('replaced', p.stdout)
        p = self.run_tool(dict(self.env, COLD_CACHE='1', TEST_DISK_GIB='8'), args='--slots 2 --disk-gib 4 --disk-tag tmpsmall')  # the environment names it too: it wins, and says so
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(self.last('--disk-gib'), '8')
        self.assertIn('--disk-gib 4', p.stdout)

    def test_other_weights_or_abliteration_files_need_a_cold_cache(self):
        # the cache does not look at the weights or the abliteration files: the kept cache would replay conversations made under the serving ones
        self.refused_untouched(self.run_tool(dict(self.env, NOABLIT='1')), 'NOABLIT', 'COLD_CACHE=1')
        for flag in ('--ablit /t/x.ablit', '--weights /w/x.dsw', '--draft-weights /w/d.dsw', '--vision-weights /w/v', '--hashmap /w/h.bin'):
            self.refused_untouched(self.run_tool(args='--slots 2 ' + flag), flag.split()[0], 'COLD_CACHE=1')
        p = self.run_tool(dict(self.env, COLD_CACHE='1'), args='--weights /w/x.dsw --disk-tag tmpw')
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)

    def test_a_cold_cache_needs_the_installed_pico_ctl_to_remove_it(self):
        # the printed command is pico-ctl.sh's drop-tag: an installation that does not have it would leave the files on all four Sparks
        os.remove(os.path.join(self.p, 'bin', 'pico-ctl.sh'))
        self.refused_untouched(self.run_tool(dict(self.env, COLD_CACHE='1'), args='--disk-tag tmpold'), 'drop-tag', 'pico-ctl.sh', 'install')
        self.write('bin/pico-ctl.sh', '#!/bin/bash\n# prepare | ready | reap | install | status\n', 0o755)  # the old one
        out = self.run_tool(dict(self.env, COLD_CACHE='1'), args='--disk-tag tmpold')
        self.assertEqual(out.returncode, 2, out.stdout + out.stderr)
        self.assertIn('drop-tag', out.stdout)
        self.assertIn(os.path.join('deploy', 'pico-ctl.sh'), out.stdout)  # where the new one is in this tree
        p = self.run_tool()  # the kept cache needs no removal command
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)

    def test_a_cold_cache_is_a_tag_nothing_has_written(self):
        # a file of that tag left by an earlier run, an abort or another test would be reused (same binary, same geometry) and a prompt-processing bench would read its conversations
        out = self.run_tool(dict(self.env, COLD_CACHE='1', TAGFILES_RC='1'), args='--disk-tag tmpused')
        self.refused_untouched(out, 'tmpused', 'drop-tag', 'already')
        out = self.run_tool(dict(self.env, COLD_CACHE='1', TAGFILES_RC='2'), args='--disk-tag tmpused')
        self.refused_untouched(out, 'tmpused', 'tag-files', 'not')
        p = self.run_tool(dict(self.env, COLD_CACHE='1', TAGFILES_RC='0'), args='--disk-tag tmpnew')  # nothing of the tag anywhere: cold
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        p = self.run_tool(dict(self.env, TAGFILES_RC='1'))  # the kept cache is meant to have files
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)

    def test_a_pico_ctl_without_tag_files_cannot_vouch_for_a_cold_cache(self):
        self.write('bin/pico-ctl.sh', '#!/bin/bash\n# prepare | ready | reap | install | status | cache | drop-tag TAG\n', 0o755)  # has drop-tag, not tag-files
        self.refused_untouched(self.run_tool(dict(self.env, COLD_CACHE='1'), args='--disk-tag tmpnew'), 'tag-files', 'install')

    def test_the_trace_recorders_calls_run_on_a_cold_cache(self):
        # model/tests/traces/record.sh: one start per recording, on a temporary tag of its own (tr<HHMM><name>), the test's own --disk-gib (48, 32, 1, or 0 for no tier),
        # --setenv for the trace and the store check after it, and the env TESTDIR TOKENS MAXCTX; it names COLD_CACHE=1 (a call without it is the kept cache's and is refused)
        calls = [('--disk-gib 48', 'trserve', '48'), ('--slots 1 --big-slots 0 --snap-every 4096 --pool-tokens 240000 --disk-gib 32', 'trdisk', '32'),
                 ('--slots 2 --big-slots 0 --pool-tokens 250000 --disk-gib 1', 'trimagelinkr1c', '1'), ('--slots 2 --big-slots 0 --pool-tokens 2241331 --disk-gib 0', 'trresume', '0'),
                 ('--slots 4 --big-slots 0 --pool-free-gib 10 --disk-gib 48', 'trfactor', '48')]
        for args, tag, gib in calls:
            full = args + ' --disk-tag ' + tag + ' --setenv DSGB10_STORE_TRACE=/home/x/traces/' + tag + '/tr --setenv DSGB10_STORE_CHECK=1 --setenv DSGB10_VMM_POISON=1'
            env = dict(self.env, MAXCTX='1048576')
            p = self.run_tool(dict(env, COLD_CACHE='1'), args=full)
            self.assertEqual(p.returncode, 0, tag + ': ' + p.stdout + p.stderr)
            self.assertEqual((self.last('--disk-tag'), self.last('--disk-gib')), (tag, gib), tag)
            self.assertIn('pico-ctl.sh drop-tag ' + tag, p.stdout)
        p = self.run_tool(dict(self.env, MAXCTX='1048576'), args=full)  # the same call without COLD_CACHE=1
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
        self.assertIn('COLD_CACHE=1', p.stdout)

    def test_a_cold_cache_must_fit_the_disk(self):
        # the engine offers the free space less 32 GiB and takes the smaller: a cold cache larger than that would be made smaller without a word
        os.makedirs(os.path.join(self.p, 'spill'))
        df = os.path.join(self.home, 'fakes', 'df')

        def free(gib):
            with open(df, 'w') as f:
                f.write('#!/bin/bash\necho "Filesystem 1G-blocks Used Available Capacity Mounted on"\necho "/dev/x 500 %d %d 96%% /"\n' % (500 - gib, gib))
            os.chmod(df, 0o755)
        free(60)
        p = self.run_tool(dict(self.env, COLD_CACHE='1', TEST_DISK_GIB='48'), args='--disk-tag tmpbig')  # 48 + 32 > 60
        out = p.stdout + p.stderr
        self.assertEqual(p.returncode, 2, out)
        self.assertIn('free', out)
        self.assertIn('tmpbig', out)
        self.assertFalse(os.path.exists(os.path.join(self.p, 'pico.env.serving')), 'nothing touched')
        free(100)
        p = self.run_tool(dict(self.env, COLD_CACHE='1', TEST_DISK_GIB='48'), args='--disk-tag tmpbig')  # 48 + 32 <= 100
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        p = self.run_tool()  # the kept cache is the Spark's own business: its file is there, counted free by the engine
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)

    def test_a_tests_own_disk_tag_is_refused(self):
        self.refused_untouched(self.run_tool(args='--slots 2 --disk-tag mine'), 'COLD_CACHE=1', '--disk-tag')

    def test_the_serving_tag_is_always_refused(self):
        self.refused_untouched(self.run_tool(args='--disk-tag service'), 'service')
        self.refused_untouched(self.run_tool(dict(self.env, COLD_CACHE='1'), args='--disk-tag service'), 'service')
        self.refused_untouched(self.run_tool(dict(self.env, TEST_DISK_TAG='service')), 'service')

    def test_a_tag_the_engine_would_refuse_is_refused(self):
        self.refused_untouched(self.run_tool(dict(self.env, TEST_DISK_TAG='Bad Tag')), 'TEST_DISK_TAG')
        self.refused_untouched(self.run_tool(dict(self.env, COLD_CACHE='1'), args='--disk-tag ' + 'x' * 33), '32')

    def test_a_cold_cache_test_names_its_temporary_tag_and_gets_the_command_that_removes_it(self):
        p = self.run_tool(dict(self.env, COLD_CACHE='1'), args='--slots 2 --disk-tag tmpcold')
        out = p.stdout + p.stderr
        self.assertEqual(p.returncode, 0, out)
        self.assertEqual(self.last('--disk-tag'), 'tmpcold')  # its own tag, not the kept test cache's
        self.assertEqual(self.last('--disk-gib'), '48')
        self.assertIn('COLD CACHE', out)
        cmd = [l for l in out.splitlines() if 'pico-ctl.sh drop-tag tmpcold' in l]
        self.assertTrue(cmd, 'the exact command that removes the tag\'s files on all four Sparks is printed:\n' + out)
        self.assertIn(os.path.join(self.p, 'bin', 'pico-ctl.sh'), cmd[0])  # a path that runs as printed
        self.assertIn('at once', out)

    def test_a_cold_cache_test_without_a_tag_of_its_own_is_refused(self):
        self.refused_untouched(self.run_tool(dict(self.env, COLD_CACHE='1')), 'COLD_CACHE=1', 'temporary')

    def test_a_cold_cache_test_cannot_take_the_kept_test_cache_for_its_temporary_tag(self):
        self.refused_untouched(self.run_tool(dict(self.env, COLD_CACHE='1'), args='--disk-tag test'), 'temporary')

    def test_a_start_with_no_tier_needs_a_cold_cache(self):
        # a start with no disk tier deletes its tag's cache files: never the kept test cache's
        self.refused_untouched(self.run_tool(dict(self.env, TEST_DISK_GIB='0')), 'TEST_DISK_GIB', 'COLD_CACHE=1')
        p = self.run_tool(dict(self.env, TEST_DISK_GIB='0', COLD_CACHE='1'), args='--disk-tag tmpnone')
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual((self.last('--disk-tag'), self.last('--disk-gib')), ('tmpnone', '0'))

    def test_the_size_must_be_a_number(self):
        self.refused_untouched(self.run_tool(dict(self.env, TEST_DISK_GIB='lots')), 'TEST_DISK_GIB')


if __name__ == '__main__':
    unittest.main()

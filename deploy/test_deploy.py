"""Host tests of what the installer puts in place for images: the memory-limit helper on every Spark, the media worker on every
Spark, and the settings and docs that name them agreeing with each other (nothing here touches systemd, docker or a Spark: a fake
source tree, a temporary HOME and a stand-in systemctl).

    python3 -m unittest test_deploy -v
"""
import json
import os
import re
import hashlib
import shutil
import struct
import signal
import subprocess
import time
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def read(path):
    with open(os.path.join(REPO, path)) as f:
        return f.read()


# The engine's served --memlimit-socket (engine/server/main.cpp's served list), a leading ~/ being the engine's $HOME.
ENGINE_SOCKET = "dsgb10/run/pico-memlimit.sock"

FAKES = {
    # ssh [-n] [-o X]... HOST CMD: CMD run here, in HOST's own home under the fake root
    "ssh": """#!/bin/bash
while [[ $1 == -* ]]; do case $1 in -o) shift 2;; *) shift;; esac; done
host=$1; shift
export HOME="$FAKE_ROOT/$host"; mkdir -p "$HOME"; cd "$HOME" && exec bash -c "$*"
""",
    # scp [-q] [-o X]... SRC... HOST:DEST (DEST relative to that home)
    "scp": """#!/bin/bash
args=(); while (($#)); do case $1 in -q) shift;; -o) shift 2;; *) args+=("$1"); shift;; esac; done
dest=${args[-1]}; unset 'args[-1]'; host=${dest%%:*}; path=${dest#*:}
case $path in /*) t=$path;; *) t="$FAKE_ROOT/$host/$path";; esac
exec cp "${args[@]}" "$t"
""",
    # systemctl: logged; is-active answers "running" only for a unit named in $FAKE_ROOT/active; ActiveState is "active" for those,
    # what $FAKE_ROOT/state says of the unit ("UNIT STATE" a line), else "inactive"
    "systemctl": "#!/bin/bash\necho \"$HOME $*\" >> \"$FAKE_ROOT/systemctl.log\"\n"
                 "if [[ \" $* \" == *\" is-active \"* ]]; then for u in \"$@\"; do grep -qxF -e \"$u\" \"$FAKE_ROOT/active\" < /dev/null 2>/dev/null && exit 0; done; exit 3; fi\n"
                 "[[ ! -e \"$FAKE_ROOT/nobus\" ]] || { echo 'Failed to connect to bus' >&2; exit 1; }\n"
                 "if [[ \" $* \" == *\" show -p ActiveState --value \"* ]]; then u=${*: -1}; s=$(sed -n \"s/^$u //p\" \"$FAKE_ROOT/state\" 2>/dev/null); "
                 "grep -qxF -e \"$u\" \"$FAKE_ROOT/active\" 2>/dev/null && s=active; echo \"${s:-inactive}\"; exit 0; fi\n",
    # curl: /health answers at once (the first-answer checks after it then fail: no engine here)
    # a download (-o FILE URL) is a copy from $FAKE_ROOT/hub/REPO/REV/FILE, or $FAKE_ROOT/github/REPO/REV/FILE for https://github.invalid
    "curl": "#!/bin/bash\nout=; url=; while (($#)); do case $1 in -o) out=$2; shift 2;; -*) shift;; *) url=$1; shift;; esac; done\n"
            "[[ -z $out ]] || { p=${url#*://*/}; d=hub; [[ $url != https://github.invalid/* ]] || d=github; cp \"$FAKE_ROOT/$d/${p/\\/resolve\\//\\/}\" \"$out\" || exit 22; }\nexit 0\n",
    # the build's tools: their arguments logged, nothing built
    "cmake": "#!/bin/bash\necho \"cmake $*\" >> \"$FAKE_ROOT/build.log\"\n",
    "cargo": "#!/bin/bash\necho \"cargo $*\" >> \"$FAKE_ROOT/build.log\"\n",
    "make": "#!/bin/bash\necho \"make $*\" >> \"$FAKE_ROOT/build.log\"\n",
    "loginctl": "#!/bin/bash\n[[ $1 == show-user ]] && echo yes\nexit 0\n",
    # docker: a build that succeeds, and every image the same layers on every Spark
    "docker": "#!/bin/bash\n[[ $1 == image && $2 == inspect ]] && echo '[\"sha256:1\"]'\nexit 0\n",
    # sudo -n CMD...: the command itself (a stand-in Spark's own files, under its home)
    "sudo": "#!/bin/bash\n[[ $1 == -n ]] && shift\nexec \"$@\"\n",
}


STAND_IN_MAKE_ABLIT = """import sys
a = sys.argv[1:]
out = a[a.index("--out") + 1]
end = a.index("--ckpt") if "--ckpt" in a else a.index("--out")
open(out, "wb").write(" ".join([a[0]] + a[2:end]).encode() + b"\\n" + open(a[1], "rb").read())
"""
STAND_IN_VARIANTS = [
    ("ablit", "pub/edits", "a" * 40, "abliteration-edit.npz", b"the edit", "edit", "-"),
    ("derisked", "github:pub/banks", "b" * 40, "dir/bank.npz", b"the bank", "bank", "alpha=4.0,layers=14-39,norm-restore=row"),
]


def stand_in_built(kind, params, source):
    """What the stand-in make_ablit.py writes for a variant: its arguments (without paths), a newline, the source file."""
    if kind == "bank":
        head = "--bank " + " ".join("--%s %s" % tuple(kv.split("=")) for kv in params.split(","))
    elif kind == "direction":
        head = "--direction " + " ".join("--%s %s" % tuple(kv.split("=")) for kv in params.split(","))
    elif kind == "edit":
        head = "--edit"
    elif kind == "update":
        head = "--update"
    elif kind == "steer":
        head = "--steer"
    else:
        head = "--" + kind
    return head.encode() + b"\n" + source


class SetupTests(unittest.TestCase):
    """deploy/setup.sh's settings, install, units and media steps run for real, every Spark a home under a fake root (ssh and scp
    stand-ins run there), with stand-ins for systemctl, loginctl and docker."""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, True)
        repo = os.path.join(self.root, "repo")
        shutil.copytree(HERE, os.path.join(repo, "deploy"), ignore=shutil.ignore_patterns("__pycache__", "fabric-xfer"))
        with open(os.path.join(repo, "deploy", "pico-ctl.sh"), "w") as f:
            f.write("#!/bin/bash\nexit 0\n")  # rank 0's own install is InstallTests'
        ablit = os.path.join(repo, "ds41f-4xgx10-switchless", "tools", "ablit")
        os.makedirs(ablit)
        with open(os.path.join(ablit, "make_ablit.py"), "w") as f:  # a stand-in that writes what it was asked for, then its source file
            f.write(STAND_IN_MAKE_ABLIT)
        vision = os.path.join(repo, "ds41f-4xgx10-switchless", "tools", "vision")
        os.makedirs(vision)
        for name in ("Dockerfile.media-worker", "media_worker.py", "video_frames.py"):  # the worker image's files, as the repository has them
            shutil.copy(os.path.join(REPO, "ds41f-4xgx10-switchless", "tools", "vision", name), vision)
        ckpt = self.ckpt = os.path.join(self.root, "ckpt")
        os.makedirs(os.path.join(ckpt, "inference"))
        open(os.path.join(ckpt, "inference", "config.json"), "w").write("{}")
        with open(os.path.join(repo, "deploy", "setup.conf"), "w") as f:
            f.write("CHECKPOINT=%s\n" % ckpt)
            for r in range(4):
                f.write('SPARK%d="spark%d %s 10.255.0.%d 10.255.1.%d"\n' % (r, r, "rank0" if r == 0 else "w%d" % r, 1 + r, 1 + r))
            f.write("NETWORK=no\nGPU_CLOCK=2200\nEXTRA_LISTEN=\n")
        fake = os.path.join(self.root, "fakebin")
        os.makedirs(fake)
        for name, text in FAKES.items():
            with open(os.path.join(fake, name), "w") as f:
                f.write(text)
            os.chmod(os.path.join(fake, name), 0o755)
        self.home = {r: os.path.join(self.root, "rank0" if r == 0 else "w%d" % r) for r in range(4)}
        for h in self.home.values():  # every Spark's ~/dsgb10, as the setup's earlier steps leave it
            os.makedirs(os.path.join(h, "dsgb10", "bin"))
        self.env = dict(os.environ, HOME=self.home[0], USER="tester", FAKE_ROOT=self.root, PATH=fake + ":" + os.environ["PATH"])
        self.setup_sh = os.path.join(repo, "deploy", "setup.sh")
        self.stand_in_checkpoint()
        self.write_ablit_conf(STAND_IN_VARIANTS)

    def write_ablit_conf(self, variants, built=None):
        """A stand-in hub holding each variant's source file, and a deploy/ablit.conf naming them (built: the expected sha256s)."""
        lines = ["# stand-in list"]
        for i, (suffix, repo, rev, file, source, kind, params) in enumerate(variants):
            path = os.path.join(self.root, *(("github", repo[7:]) if repo.startswith("github:") else ("hub", repo)), rev, file)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(source)
            want = (built or {}).get(suffix) or hashlib.sha256(stand_in_built(kind, params, source)).hexdigest()
            lines.append("%s %s %s %s %s %s %s %s" % (suffix, repo, rev, file, hashlib.sha256(source).hexdigest(), kind, params, want))
        self.conf = os.path.join(self.root, "ablit.conf")
        with open(self.conf, "w") as f:
            f.write("\n".join(lines) + "\n")
        self.env["SETUP_ABLIT_CONF"] = self.conf
        self.env["SETUP_HUB"] = "https://hub.invalid"
        self.env["SETUP_GITHUB"] = "https://github.invalid"
        self.env["SETUP_ABLIT_PYTHON"] = "python3"  # the stand-in builder needs no numpy: nothing is installed

    def run_steps(self, *steps):
        p = subprocess.run(["bash", self.setup_sh, *steps], env=self.env, capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)

    def env_file(self, r, name):
        with open(os.path.join(self.home[r], "dsgb10", name)) as f:
            return dict(l.split("=", 1) for l in f.read().splitlines() if l and not l.startswith("#"))

    def test_rank_0s_media_env_holds_only_what_differs_per_spark(self):
        # pico.env holds the worker's image and the checkpoint on rank 0; a copy in media.env, read after it, would shadow an edit
        self.run_steps("settings")
        self.assertEqual(set(self.env_file(0, "media.env")), {"MEDIA_HOST", "MEDIA_ALLOW"})
        w = self.env_file(1, "media.env")
        self.assertEqual((w["MEDIA_HOST"], w["MEDIA_ALLOW"]), ("10.255.0.2", "10.255.0.1,10.255.1.1"))
        self.assertEqual(w["MEDIA_IMAGE"], self.env_file(0, "pico.env")["MEDIA_IMAGE"])

    def test_pico_env_offers_no_setting_that_media_env_overrides(self):
        # MEDIA_HOST and MEDIA_ALLOW live in each Spark's media.env, read after pico.env: offered in pico.env, an edit there does nothing
        self.run_steps("settings")
        text = open(os.path.join(self.home[0], "dsgb10", "pico.env")).read()
        for key in self.env_file(0, "media.env"):
            self.assertNotRegex(text, r"(?m)^#?\s*%s=" % key, "pico.env offers %s, which media.env sets" % key)

    def image_files(self, worker_text):
        vision = os.path.join(os.path.dirname(os.path.dirname(self.setup_sh)), "ds41f-4xgx10-switchless", "tools", "vision")
        for name, text in (("Dockerfile.media-worker", "FROM x\n"), ("media_worker.py", worker_text), ("video_frames.py", "v\n")):
            open(os.path.join(vision, name), "w").write(text)

    def test_the_worker_image_tag_follows_its_files(self):
        # the image's tag is made from its files: a machine that ran another release keeps that release's image under its own tag,
        # never re-pointed, and the same files give the same tag
        self.image_files("one\n")
        self.run_steps("settings")
        first = self.env_file(0, "pico.env")["MEDIA_IMAGE"]
        self.assertRegex(first, r"^pico-media:[0-9a-f]{12}$")
        self.run_steps("settings")
        self.assertEqual(self.env_file(0, "pico.env")["MEDIA_IMAGE"], first, "the same files: the same tag")
        self.image_files("two\n")
        self.run_steps("settings")
        self.assertNotEqual(self.env_file(0, "pico.env")["MEDIA_IMAGE"], first, "a changed worker: another tag")
        self.assertEqual(self.env_file(1, "media.env")["MEDIA_IMAGE"], self.env_file(0, "pico.env")["MEDIA_IMAGE"])

    def test_a_changed_image_in_pico_env_reaches_every_worker_with_the_media_step(self):
        self.run_steps("settings")
        env = os.path.join(self.home[0], "dsgb10", "pico.env")
        text = open(env).read()
        open(env, "w").write(re.sub(r"^MEDIA_IMAGE=.*$", "MEDIA_IMAGE=pico-media:next", text, flags=re.M))
        self.run_steps("media")
        for r in (1, 2, 3):
            self.assertEqual(self.env_file(r, "media.env")["MEDIA_IMAGE"], "pico-media:next", "Spark %d" % r)

    def test_install_gives_every_worker_the_helper_at_the_engines_socket(self):
        self.run_steps("install")
        for r in (1, 2, 3):
            h = self.home[r]
            for f in ("dsgb10/bin/pico_memlimit.py", ".config/systemd/user/pico-memlimit.service", ".config/systemd/user/pico-media.service",
                      "dsgb10/media-model/inference/config.json"):
                self.assertTrue(os.path.exists(os.path.join(h, f)), "Spark %d has no %s" % (r, f))
            c = json.load(open(os.path.join(h, "dsgb10", "pico-memlimit.json")))
            self.assertEqual(c["socket"], os.path.join(h, ENGINE_SOCKET), "Spark %d's helper is not where its engine looks" % r)
            self.assertIsNone(c["front"])

    def test_a_checkpoint_downloaded_into_dsgb10_model_stays_the_model(self):
        # setup.md's download puts the checkpoint in ~/dsgb10/model itself (hf download --local-dir ~/dsgb10/model): with CHECKPOINT
        # naming that folder, the install leaves it the model, with no link made inside it
        model = os.path.join(self.home[0], "dsgb10", "model")
        shutil.copytree(self.ckpt, model)
        conf = os.path.join(os.path.dirname(self.setup_sh), "setup.conf")
        text = open(conf).read()
        open(conf, "w").write(re.sub(r"(?m)^CHECKPOINT=.*$", "CHECKPOINT=" + model, text))
        self.run_steps("install")
        self.assertTrue(os.path.isdir(model) and not os.path.islink(model), "~/dsgb10/model is no longer the folder")
        self.assertEqual(sorted(os.listdir(model)), sorted(os.listdir(self.ckpt)), "a link was made inside the checkpoint's folder")

    def test_a_model_folder_that_is_not_the_checkpoint_stops_the_install(self):
        # a real ~/dsgb10/model that is another folder than setup.conf's CHECKPOINT: the install says so and changes nothing there
        model = os.path.join(self.home[0], "dsgb10", "model")
        os.makedirs(model)
        p = subprocess.run(["bash", self.setup_sh, "install"], env=self.env, capture_output=True, text=True, timeout=120)
        self.assertNotEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("dsgb10/model", p.stdout + p.stderr)
        self.assertEqual(os.listdir(model), [], "a link was made inside the other folder")

    def ring_conf(self):
        """setup.conf of a cabled ring: hostnames and LAN addresses only (the ssh stand-in's homes are named by the address)."""
        conf = os.path.join(os.path.dirname(self.setup_sh), "setup.conf")
        with open(conf, "w") as f:
            f.write("CHECKPOINT=%s\nCABLING=ring\nRING_NET=10.20\n" % self.ckpt)
            for r in range(4):
                f.write('SPARK%d="spark%d 192.0.2.%d"\n' % (r, r, r))
            f.write("NETWORK=no\nGPU_CLOCK=2200\nEXTRA_LISTEN=\n")
        for r in (1, 2, 3):
            self.home[r] = os.path.join(self.root, "192.0.2.%d" % r)
            os.makedirs(os.path.join(self.home[r], "dsgb10", "bin"))

    def test_a_ring_gets_its_addresses_and_no_direct_mode(self):
        # every cable's two ends share a subnet per rail, port 0 of a Spark on port 1 of the next, and each address is used once
        self.ring_conf()
        self.run_steps("install", "settings")
        fleet = self.env_file(0, "fleet.conf")
        self.assertEqual([fleet[k] for k in ("NEXT_DEV0", "NEXT_DEV1", "PREV_DEV0", "PREV_DEV1")], ["mlx5_0", "mlx5_2", "mlx5_1", "mlx5_3"])
        used = []
        for r in range(4):
            for d in (0, 1):
                near, far = fleet["RANK%d_NEXT_IP%d" % (r, d)], fleet["RANK%d_PREV_IP%d" % ((r + 1) % 4, d)]
                self.assertEqual(near.rsplit(".", 1)[0], far.rsplit(".", 1)[0], "the cable from Spark %d, rail %d" % (r, d))
                used += [near, far]
        self.assertEqual(len(set(used)), 16, used)
        self.assertEqual(len({a.rsplit(".", 1)[0] for a in used}), 8, "a subnet a cable and rail")
        self.assertNotIn("<", "".join(fleet.values()))
        self.assertEqual([fleet["RANK%d_STATS_IP" % r] for r in range(4)], ["192.0.2.%d" % r for r in range(4)], "where pico.env looks for them")
        env = self.env_file(0, "pico.env")
        self.assertIn("--setenv DSGB10_RING_DIRECT=0 ", env["ENGINE_ARGS"])
        self.assertIn("192.0.2.2:9760", env["FRONT_ARGS"], "Spark 2 shares no cable with rank 0: its LAN address")
        self.assertNotIn("10.20.", env["FRONT_ARGS"])
        w = self.env_file(2, "media.env")
        self.assertEqual((w["MEDIA_HOST"], w["MEDIA_ALLOW"]), ("192.0.2.2", "192.0.2.0,192.0.2.0"))

    def test_a_switch_keeps_the_served_direct_mode(self):
        self.run_steps("settings")
        self.assertNotIn("DSGB10_RING_DIRECT", self.env_file(0, "pico.env")["ENGINE_ARGS"])

    def test_every_variant_is_built_from_its_pinned_source_and_named_in_pico_env_in_order(self):
        self.run_steps("settings")
        for suffix, _, _, _, source, kind, params in STAND_IN_VARIANTS:
            with open(os.path.join(self.home[0], "dsgb10", "ablit", suffix + ".bin"), "rb") as f:
                self.assertEqual(f.read(), stand_in_built(kind, params, source), suffix)
        env = self.env_file(0, "pico.env")
        d = os.path.join(self.home[0], "dsgb10", "ablit")
        self.assertTrue(env["ENGINE_ARGS"].startswith("--ablit %s/ablit.bin --ablit %s/derisked.bin --vision-weights" % (d, d)), env["ENGINE_ARGS"])
        self.assertTrue(env["FRONT_ARGS"].startswith("--ablit-alias ablit --ablit-alias derisked --tokenizer"), env["FRONT_ARGS"])
        self.assertNotIn("<", env["ENGINE_ARGS"] + env["FRONT_ARGS"])
        # each variant named once in the whole file: a comment that named the placeholders would be filled in too, and the
        # first-answer check (step start) would then ask every variant twice
        with open(os.path.join(self.home[0], "dsgb10", "pico.env")) as f:
            raw = f.read()
        for suffix in ("ablit", "derisked"):
            self.assertEqual(raw.count("--ablit-alias %s " % suffix) + raw.count("--ablit-alias %s\n" % suffix), 1, suffix)
            self.assertEqual(raw.count("%s/%s.bin" % (d, suffix)), 1, suffix)

    def test_direction_and_steer_kinds_build_without_a_checkpoint_and_refuse_bad_parameters(self):
        with open(self.conf) as f:
            saved = f.read()
        # a checkpoint that is not the one this release serves does not stop them: they read no checkpoint
        del self.env["SETUP_INDEX_SHA256"]
        source = b"the direction"
        path = os.path.join(os.path.dirname(self.setup_sh), "ablit", "dir.npy")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(source)
        built = stand_in_built("direction", "alpha=1.0,layers=0-39", source)
        row = "dirv - - deploy/ablit/dir.npy %s direction alpha=1.0,layers=0-39 %s\n" % (
            hashlib.sha256(source).hexdigest(), hashlib.sha256(built).hexdigest())
        steer_source = b"the steer"
        spath = os.path.join(os.path.dirname(self.setup_sh), "ablit", "steer.npz")
        with open(spath, "wb") as f:
            f.write(steer_source)
        sbuilt = stand_in_built("steer", "-", steer_source)
        srow = "stv - - deploy/ablit/steer.npz %s steer - %s\n" % (
            hashlib.sha256(steer_source).hexdigest(), hashlib.sha256(sbuilt).hexdigest())
        with open(self.conf, "w") as f:
            f.write(row + srow)
        p = subprocess.run(["bash", self.setup_sh, "settings"], env=self.env, capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        d = os.path.join(self.home[0], "dsgb10", "ablit")
        with open(os.path.join(d, "dirv.bin"), "rb") as f:
            self.assertEqual(f.read(), built, "no checkpoint for a direction")
        with open(os.path.join(d, "stv.bin"), "rb") as f:
            self.assertEqual(f.read(), sbuilt, "no checkpoint for a steer file")
        # a bad parameter name of a direction is refused (with the built file gone, so the build runs again)
        os.remove(os.path.join(d, "dirv.bin"))
        with open(self.conf, "w") as f:
            f.write(row.replace("alpha=1.0,layers=0-39", "alpha=1.0,norm-restore=row"))
        p = subprocess.run(["bash", self.setup_sh, "settings"], env=self.env, capture_output=True, text=True, timeout=120)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("has the parameter", p.stdout + p.stderr)
        with open(self.conf, "w") as f:
            f.write(saved)

    def test_a_variant_from_a_file_of_this_repository(self):
        source = b"the update"
        path = os.path.join(os.path.dirname(self.setup_sh), "ablit", "up.npz")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(source)
        built = b"--update\n" + source
        row = "own - - deploy/ablit/up.npz %s update - %s\n" % (hashlib.sha256(source).hexdigest(), hashlib.sha256(built).hexdigest())
        with open(self.conf, "w") as f:
            f.write(row)
        d = os.path.join(self.home[0], "dsgb10", "ablit")
        for old in ("own", "other"):  # what an earlier release downloaded
            os.makedirs(os.path.join(d, "source", old))
        self.run_steps("settings")
        with open(os.path.join(d, "own.bin"), "rb") as f:
            self.assertEqual(f.read(), built, "no checkpoint, no parameters")
        self.assertEqual(os.listdir(os.path.join(d, "source")), ["other"], "nothing downloaded, the variant's former download gone")
        os.remove(os.path.join(d, "own.bin"))
        with open(path, "wb") as f:
            f.write(b"another")
        for text, want in ((row, "missing or not the pinned one"), (row.replace("- -", "- " + "a" * 40, 1), "needs a 40-digit revision"),
                           (row.replace("- -", "pub/x -", 1), "needs a 40-digit revision")):
            with open(self.conf, "w") as f:
                f.write(text)
            p = subprocess.run(["bash", self.setup_sh, "settings"], env=self.env, capture_output=True, text=True, timeout=120)
            self.assertNotEqual(p.returncode, 0, want)
            self.assertIn(want, p.stdout + p.stderr)
            self.assertFalse(os.path.exists(os.path.join(d, "own.bin")))

    def test_built_and_downloaded_files_are_kept_and_nothing_is_downloaded_again(self):
        self.run_steps("settings")
        shutil.rmtree(os.path.join(self.root, "hub"))  # a run that downloaded anything would fail now
        shutil.rmtree(os.path.join(self.root, "github"))
        self.run_steps("settings")
        built = {s: os.path.join(self.home[0], "dsgb10", "ablit", s + ".bin") for s in ("ablit", "derisked")}
        os.remove(built["derisked"])
        self.run_steps("settings")  # rebuilt from the source file kept in ~/dsgb10/ablit/source
        self.assertTrue(os.path.exists(built["derisked"]))
        shutil.rmtree(os.path.join(self.home[0], "dsgb10", "ablit", "source"))
        os.remove(built["derisked"])
        p = subprocess.run(["bash", self.setup_sh, "settings"], env=self.env, capture_output=True, text=True, timeout=120)
        self.assertNotEqual(p.returncode, 0, "no source on disk and none on the hub")
        self.assertIn("downloading", p.stdout + p.stderr)

    def test_a_source_that_is_not_the_pinned_one_stops_the_setup(self):
        self.run_steps("settings")
        shutil.rmtree(os.path.join(self.home[0], "dsgb10", "ablit"))
        path = os.path.join(self.root, "hub", "pub", "edits", "a" * 40, "abliteration-edit.npz")
        open(path, "wb").write(b"another file")
        p = subprocess.run(["bash", self.setup_sh, "settings"], env=self.env, capture_output=True, text=True, timeout=120)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("is not the pinned one", p.stdout + p.stderr)

    def test_a_built_file_that_is_not_the_expected_one_is_removed_and_stops_the_setup(self):
        self.write_ablit_conf(STAND_IN_VARIANTS, built={"derisked": "0" * 64})
        p = subprocess.run(["bash", self.setup_sh, "settings"], env=self.env, capture_output=True, text=True, timeout=120)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("the file built for derisked is not the expected one", p.stdout + p.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.home[0], "dsgb10", "ablit", "derisked.bin")))

    def test_a_bad_variant_list_stops_before_anything_is_built(self):
        five = [(n, "pub/edits", "a" * 40, "f%s.npz" % n, b"x" + n.encode(), "edit", "-") for n in ("one", "two", "three", "four", "five")]
        for variants, want in ((five, "more than 4 variants"), (STAND_IN_VARIANTS + STAND_IN_VARIANTS[:1], "used once"),
                               ([("a", "p/e", "a" * 40, "f.npz", b"x", "pickle", "-")], "not edit, bank, update, direction or steer"),
                               ([("Bad-Name", "p/e", "a" * 40, "f.npz", b"x", "edit", "-")], "lower-case suffix")):
            self.write_ablit_conf(variants)
            p = subprocess.run(["bash", self.setup_sh, "settings"], env=self.env, capture_output=True, text=True, timeout=120)
            self.assertNotEqual(p.returncode, 0, want)
            self.assertIn(want, p.stdout + p.stderr)
            self.assertFalse(os.path.exists(os.path.join(self.home[0], "dsgb10", "ablit")), "something was built before the list was refused: " + want)

    def test_the_variants_are_built_from_the_checkpoint_this_release_serves_only(self):
        del self.env["SETUP_INDEX_SHA256"]
        p = subprocess.run(["bash", self.setup_sh, "settings"], env=self.env, capture_output=True, text=True, timeout=120)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("is not the one this release serves", p.stdout + p.stderr)

    def test_a_ring_refuses_rail_addresses_and_an_unknown_cabling_stops(self):
        conf = os.path.join(os.path.dirname(self.setup_sh), "setup.conf")
        text = open(conf).read()
        for line, want in (("CABLING=ring", "needs two values on a ring"), ("CABLING=mesh", "must be switch or ring")):
            with open(conf, "w") as f:
                f.write(text + line + "\n")
            p = subprocess.run(["bash", self.setup_sh, "settings"], env=self.env, capture_output=True, text=True, timeout=120)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn(want, p.stdout + p.stderr)

    def test_a_rings_network_is_checked_over_every_cable_and_no_further(self):
        # the four Sparks' files as the ring templates make them: in place; each Spark pings its two neighbours' ends, never the opposite Spark
        self.ring_conf()
        shutil.copytree(os.path.join(REPO, "network"), os.path.join(self.root, "repo", "network"))
        ping = os.path.join(self.root, "fakebin", "ping")
        with open(ping, "w") as f:
            f.write("#!/bin/bash\necho \"$(basename \"$HOME\") ${@: -1}\" >> \"$FAKE_ROOT/ping.log\"\n")
        os.chmod(ping, 0o755)
        source = open(self.setup_sh).read()
        fn = source[source.index("# Spark r's address on its cable"):source.index("# ---- main ---")]
        script = "set -euo pipefail\nREPO=%s\n%s\nload_config\nfor r in 0 1 2 3; do rail_plan $r > \"$FAKE_ROOT/plan$r\"; peer_addresses $r > \"$FAKE_ROOT/peers$r\"; done\npfc_unit\n" % (
            os.path.join(self.root, "repo"), 'say() { echo "$*"; }; die() { echo "STOPPED: $*" >&2; exit 1; }\n' + fn)
        p = subprocess.run(["bash", "-c", script], env=self.env, capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("roce-pfc-ring.service", p.stdout)
        ends = {}
        for r in range(4):
            plan = open(os.path.join(self.root, "plan%d" % r)).read()
            self.assertEqual(len(re.findall(r"mtu: 9000", plan)), 4)
            for a in re.findall(r"addresses: \[([0-9.]+)/24\]", plan):
                ends[a] = r
        self.assertEqual(len(ends), 16)
        for r in range(4):
            peers = open(os.path.join(self.root, "peers%d" % r)).read().split()
            self.assertEqual(len(set(peers)), 4)
            self.assertEqual({ends[a] for a in peers}, {(r + 1) % 4, (r + 3) % 4}, "Spark %d" % r)

    def test_the_workers_files_go_by_cable_where_there_is_one(self):
        # on a ring, Sparks 1 and 3 get one run of the RDMA copy each, with their own files only, and Spark 2 goes over the LAN; on a switch there is one run for all
        for cabling in ("ring", "switch"):
            log = os.path.join(self.root, "copies-" + cabling)
            stub = ('say() { :; }\nCABLING=%s LAN=(l0 l1 l2 l3) RAIL_A=(a0 a1 a2 a3) RAIL_B=(b0 b1 b2 b3) CUT=/cut REPO=%s\n'
                    'rsync() { { echo "rsync ${@: -1}"; cat; } >> "%s"; }\n' % (cabling, self.root, log))
            xfer = os.path.join(self.root, "deploy", "fabric-xfer")
            os.makedirs(xfer, exist_ok=True)
            with open(os.path.join(xfer, "fabric-xfer.sh"), "w") as f:
                f.write('#!/bin/bash\n{ echo "xfer $3 $4"; cat; } >> "%s"\n' % log)
            os.chmod(os.path.join(xfer, "fabric-xfer.sh"), 0o755)
            source = open(self.setup_sh).read()
            fn = source[source.index("send_files() {"):source.index("send_to_workers() {")]
            p = subprocess.run(["bash", "-c", "set -euo pipefail\n" + stub + fn + "printf '1\\tone\\n2\\ttwo\\n3\\tthree\\nall\\n' | send_files t /dev/null 1 2 3"],
                               env=self.env, capture_output=True, text=True, timeout=60)
            self.assertEqual(p.returncode, 0, p.stderr)
            got = open(log).read()
            if cabling == "ring":
                self.assertEqual(got, "xfer l1 a1,b1\none\nall\nrsync l2:dsgb10/\ntwo\nall\nxfer l3 a3,b3\nthree\nall\n")
            else:
                self.assertEqual(got, "xfer l1,l2,l3 a1,b1;a2,b2;a3,b3\n1\tone\n2\ttwo\n3\tthree\nall\n")

    def test_a_network_equal_but_for_its_comments_is_in_place(self):
        # each Spark's netplan file and flow-control unit as the repository makes them, their comment lines changed (a release that
        # reworded them): the setup takes the network as in place and installs nothing (before this, every Spark read "missing")
        shutil.copytree(os.path.join(REPO, "network"), os.path.join(self.root, "repo", "network"))
        unit = open(os.path.join(REPO, "network", "roce-pfc.service")).read()
        template = open(os.path.join(REPO, "network", "51-cx7-roce-static.yaml")).read()
        for r in range(4):
            etc = os.path.join(self.home[r], "etc")
            os.makedirs(os.path.join(etc, "netplan"))
            os.makedirs(os.path.join(etc, "systemd", "system"))
            plan = template.replace("10.255.0.N/", "10.255.0.%d/" % (1 + r)).replace("10.255.1.N/", "10.255.1.%d/" % (1 + r))
            open(os.path.join(etc, "netplan", "51-cx7-roce-static.yaml"), "w").write("# an older comment\n" + plan)
            open(os.path.join(etc, "systemd", "system", "roce-pfc.service"), "w").write(
                "# the release before reworded this\n# and this\n" + "\n".join(l for l in unit.splitlines() if not l.lstrip().startswith("#")) + "\n")
        env = dict(self.env, SETUP_ETC="$HOME/etc")
        p = subprocess.run(["bash", self.setup_sh, "network"], env=env, capture_output=True, text=True, timeout=120)
        out = p.stdout + p.stderr
        self.assertNotIn("is missing", out, out)
        self.assertIn("the rails' setup is in place on all four Sparks", out, out)

    def network_step(self, in_place, on_answer="return 0", network="yes"):
        """setup.sh's network step with the Sparks stood in for by shell functions: rail_setup_in_place answers from IN_PLACE
        (bash test text on $1, the rank), `on` logs "RANK COMMAND" and runs ON_ANSWER, the checks of the fabric pass, and
        network/install-roce-pfc.sh is a stand-in that logs its arguments. Returns (exit code, output, on log, installer log)."""
        shutil.copytree(os.path.join(REPO, "network"), os.path.join(self.root, "repo", "network"))
        rec = os.path.join(self.root, "repo", "network", "install-roce-pfc.sh")
        with open(rec, "w") as f:
            f.write("#!/bin/bash\necho \"$*\" >> \"$FAKE_ROOT/pfc-install.log\"\n")
        os.chmod(rec, 0o755)
        source = open(self.setup_sh).read()
        fn = source[source.index("# Spark r's address on its cable"):source.index("# ---- main ---")]
        stubs = ('rail_setup_in_place() { %s; }\n'
                 'on() { echo "$*" >> "$FAKE_ROOT/on.log"; %s; }\n'
                 'on_in() { cat > /dev/null; }\non_script() { cat > /dev/null; }\npeer_addresses() { :; }\n') % (in_place, on_answer)
        script = "set -euo pipefail\nREPO=%s\n%s\nload_config\nNETWORK=%s\n%s\nstep_network\n" % (
            os.path.join(self.root, "repo"), 'say() { echo "$*"; }; die() { echo "STOPPED: $*" >&2; exit 1; }\n' + fn, network, stubs)
        p = subprocess.run(["bash", "-c", script], env=self.env, capture_output=True, text=True, timeout=120)
        log = lambda n: open(os.path.join(self.root, n)).read() if os.path.exists(os.path.join(self.root, n)) else ""
        return p.returncode, p.stdout + p.stderr, log("on.log"), log("pfc-install.log")

    def test_rank_0s_flow_control_unit_is_installed_here_not_over_ssh_to_itself(self):
        # only rank 0 lacks the rails' setup (a first install): the installer gets "local" for it, never rank 0's own LAN
        # address (docs/setup.md asks for ssh keys from rank 0 to the other three Sparks only)
        rc, out, _, installed = self.network_step(in_place='[[ $1 != 0 ]]')
        self.assertEqual(rc, 0, out)
        self.assertEqual(installed.split(), ["--start", "local"], installed)

    def test_a_flow_control_unit_that_is_not_applied_is_run_again(self):
        # every Spark's files in place and the unit enabled, but on Spark 2 the unit is not active (it failed at boot, or a driver
        # reload cleared PFC): the unit is run again there, and only there; the netplan file is not touched
        rc, out, on, installed = self.network_step(
            in_place="true", on_answer='[[ $1 == 2 && $2 == *"is-active -q roce-pfc.service"* ]] && return 1; return 0')
        self.assertEqual(rc, 0, out)
        self.assertEqual(installed, "", "nothing is installed when the files are in place")
        restarts = [l for l in on.splitlines() if "systemctl restart roce-pfc.service" in l]
        self.assertEqual(restarts, ["2 sudo -n systemctl restart roce-pfc.service"], on)
        self.assertNotIn("netplan", on)

    def test_a_flow_control_unit_that_is_not_applied_is_left_alone_with_network_no(self):
        # NETWORK=no: setup changes nothing on the network; an unapplied unit stops the setup with the command to run instead
        rc, out, on, _ = self.network_step(
            in_place="true", on_answer='[[ $1 == 2 && $2 == *"is-active -q roce-pfc.service"* ]] && return 1; return 0', network="no")
        self.assertNotEqual(rc, 0, out)
        self.assertIn("systemctl restart roce-pfc.service", out)
        self.assertNotIn("systemctl restart", on, "NETWORK=no restarted the unit")

    def test_a_ring_installs_rank_0s_ring_unit_here_and_the_workers_over_ssh(self):
        # a cabled ring: the installer gets --ring --start, "local" for rank 0 and the workers' LAN addresses
        self.ring_conf()
        rc, out, _, installed = self.network_step(in_place="false")
        self.assertEqual(rc, 0, out)
        self.assertEqual(installed.split(), ["--ring", "--start", "local", "tester@192.0.2.1", "tester@192.0.2.2", "tester@192.0.2.3"], installed)

    def test_a_spark_whose_unit_was_just_installed_is_not_run_again(self):
        # the unit installed with --start is not checked and run a second time in the same step (a second link restart)
        rc, out, on, installed = self.network_step(
            in_place='[[ $1 != 2 ]]', on_answer='[[ $1 == 2 && $2 == *"is-active -q roce-pfc.service"* ]] && return 1; return 0')
        self.assertEqual(rc, 0, out)
        self.assertIn("tester@w2", installed)
        self.assertNotIn("systemctl restart roce-pfc.service", on, "the Spark just installed was run again")

    def test_the_flow_control_installer_writes_the_ring_unit_with_ring(self):
        fake = os.path.join(self.root, "fakebin")
        with open(os.path.join(fake, "dcb"), "w") as f:
            f.write("#!/bin/bash\necho 'prio-pfc 3:on'\n")
        os.chmod(os.path.join(fake, "dcb"), 0o755)
        os.makedirs(os.path.join(self.home[0], "etc", "systemd", "system"), exist_ok=True)
        p = subprocess.run(["bash", os.path.join(REPO, "network", "install-roce-pfc.sh"), "--ring", "--start", "local"],
                           env=dict(self.env, ROCE_PFC_ETC="$HOME/etc"), capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(open(os.path.join(self.home[0], "etc", "systemd", "system", "roce-pfc.service")).read(),
                         open(os.path.join(REPO, "network", "roce-pfc-ring.service")).read())

    def test_the_flow_control_installer_needs_no_ssh_to_this_spark_and_no_shared_staging_file(self):
        # install-roce-pfc.sh itself: "local" is this machine, run without ssh; a worker gets the unit on ssh's standard input.
        # The stand-in scp fails (a copy staged in /tmp is what a fixed, world-writable path allowed others to replace)
        fake = os.path.join(self.root, "fakebin")
        with open(os.path.join(fake, "scp"), "w") as f:
            f.write("#!/bin/bash\necho \"scp $*\" >> \"$FAKE_ROOT/scp.log\"\nexit 1\n")
        with open(os.path.join(fake, "dcb"), "w") as f:
            f.write("#!/bin/bash\necho 'prio-pfc pfc-cap 8 macsec-bypass off delay 0 3:on'\n")
        ssh_log = os.path.join(self.root, "ssh.log")
        with open(os.path.join(fake, "ssh"), "w") as f:  # the stand-in ssh, logging the host; rank 0 has no key to itself
            f.write(FAKES["ssh"].replace("host=$1; shift\n", "host=$1; shift\necho \"$host\" >> \"$FAKE_ROOT/ssh.log\"\n"
                                         "[[ $host == local || $host == *rank0* ]] && { echo 'Permission denied (publickey)' >&2; exit 255; }\n"))
        for d in (self.home[0], os.path.join(self.root, "tester@w1")):
            os.makedirs(os.path.join(d, "etc", "systemd", "system"), exist_ok=True)
        env = dict(self.env, ROCE_PFC_ETC="$HOME/etc")
        p = subprocess.run(["bash", os.path.join(REPO, "network", "install-roce-pfc.sh"), "--start", "local", "tester@w1"],
                           env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        unit = open(os.path.join(REPO, "network", "roce-pfc.service")).read()
        for d in (self.home[0], os.path.join(self.root, "tester@w1")):
            self.assertEqual(open(os.path.join(d, "etc", "systemd", "system", "roce-pfc.service")).read(), unit, d)
        self.assertEqual(open(ssh_log).read().split(), ["tester@w1"])
        self.assertFalse(os.path.exists(os.path.join(self.root, "scp.log")), "a copy was staged with scp")

    def build_jobs(self, conf_line=None, engine_active=False):
        """setup.sh build on the stand-in rank 0 (cmake, cargo and make stand-ins log their arguments): the -j of each build."""
        os.makedirs(os.path.join(self.root, "repo", "ds41f-4xgx10-switchless", "frontend"), exist_ok=True)
        xfer = os.path.join(self.root, "repo", "deploy", "fabric-xfer")
        os.makedirs(xfer, exist_ok=True)
        with open(os.path.join(xfer, "fabric-xfer"), "w") as f:
            f.write("#!/bin/bash\nexit 0\n")
        os.chmod(os.path.join(xfer, "fabric-xfer"), 0o755)
        if conf_line:
            open(os.path.join(os.path.dirname(self.setup_sh), "setup.conf"), "a").write(conf_line + "\n")
        open(os.path.join(self.root, "active"), "w").write("pico-engine\n" if engine_active else "")
        if os.path.exists(os.path.join(self.root, "build.log")):
            os.remove(os.path.join(self.root, "build.log"))
        self.run_steps("build")
        log = open(os.path.join(self.root, "build.log")).read()
        return re.findall(r"^cmake --build \S+ -j(\d+)", log, re.M), re.findall(r"^cargo build --release -j(\d+)", log, re.M)

    def test_the_build_takes_every_core_with_the_engine_stopped(self):
        n = str(os.cpu_count())
        self.assertEqual(self.build_jobs(), ([n], [n]), "the engine's and the front-end's builds with every core (nproc %s)" % n)

    def test_setup_refuses_while_the_engine_or_the_front_end_runs_and_changes_nothing(self):
        # setup replaces the binaries and starts the services: beside a running engine it would end with the old one serving
        for unit in ("pico-engine", "pico-front"):
            open(os.path.join(self.root, "active"), "w").write(unit + "\n")
            for f in ("build.log", "systemctl.log"):
                if os.path.exists(os.path.join(self.root, f)):
                    os.remove(os.path.join(self.root, f))
            p = subprocess.run(["bash", self.setup_sh, "build", "install", "units", "start"], env=self.env,
                               capture_output=True, text=True, timeout=120)
            out = p.stdout + p.stderr
            self.assertNotEqual(p.returncode, 0, unit + " running: setup ran on\n" + out)
            self.assertIn("systemctl --user stop pico-front pico-engine", out, unit)
            self.assertIn(unit, out)
            self.assertFalse(os.path.exists(os.path.join(self.root, "build.log")), unit + ": a build ran")
            calls = open(os.path.join(self.root, "systemctl.log")).read().splitlines()
            self.assertTrue(all(" show -p ActiveState " in c for c in calls), unit + ": systemctl did more than ask\n" + "\n".join(calls))

    def test_setup_refuses_beside_an_engine_that_starts_or_stops(self):
        # the unit is "activating" for the whole load of the weights and between two tries, "deactivating" while requests end
        for unit in ("pico-engine", "pico-front"):
            for state in ("activating", "deactivating", "reloading"):
                open(os.path.join(self.root, "state"), "w").write("%s %s\n" % (unit, state))
                p = subprocess.run(["bash", self.setup_sh], env=self.env, capture_output=True, text=True, timeout=120)
                self.assertNotEqual(p.returncode, 0, "%s %s: setup ran on\n%s" % (unit, state, p.stdout + p.stderr))
                self.assertIn("%s (%s)" % (unit, state), p.stdout + p.stderr)
                self.assertFalse(os.path.exists(os.path.join(self.root, "build.log")), "%s %s: a build began" % (unit, state))
        open(os.path.join(self.root, "state"), "w").write("pico-engine failed\n")  # a failed engine runs nothing: setup may go on
        p = subprocess.run(["bash", self.setup_sh, "units"], env=self.env, capture_output=True, text=True, timeout=120)
        self.assertNotIn("setup replaces the binaries", p.stdout + p.stderr)
        open(os.path.join(self.root, "nobus"), "w").close()  # no user bus to ask: setup goes on to its steps, never a silent end
        p = subprocess.run(["bash", self.setup_sh, "nosuchstep"], env=self.env, capture_output=True, text=True, timeout=120)
        self.assertIn("no step 'nosuchstep'", p.stdout + p.stderr)

    def test_start_restarts_a_running_worker_and_helper_on_every_spark_before_the_engine(self):
        # an upgrade over a running install: setup has refused a running engine, so restarting the workers ends no request,
        # and a running old worker must not survive setup (systemctl start leaves a running unit as it is)
        open(os.path.join(self.root, "active"), "w").write("pico-media\npico-memlimit\n")
        subprocess.run(["bash", self.setup_sh, "start"], env=self.env, capture_output=True, text=True, timeout=120)
        calls = open(os.path.join(self.root, "systemctl.log")).read().splitlines()
        engine = [i for i, c in enumerate(calls) if c.endswith("start pico-engine")]
        self.assertTrue(engine, "the engine was not started\n" + "\n".join(calls))
        for r in range(4):
            want = "%s --user restart pico-media pico-memlimit" % self.home[r]
            self.assertIn(want, calls, "Spark %d's worker and helper not restarted\n" % r + "\n".join(calls))
            self.assertLess(calls.index(want), engine[0], "Spark %d restarted after the engine's start" % r)

    def test_build_jobs_in_setup_conf_is_taken(self):
        self.assertEqual(self.build_jobs(conf_line="BUILD_JOBS=7"), (["7"], ["7"]))

    def test_units_enable_the_worker_and_the_helper_on_every_spark(self):
        self.run_steps("units")
        log = open(os.path.join(self.root, "systemctl.log")).read().splitlines()
        for r in range(4):
            self.assertIn("%s --user enable pico-media pico-memlimit" % self.home[r], log, "Spark %d" % r)
        self.assertIn("%s --user enable pico-engine pico-front" % self.home[0], log)


    def stand_in_checkpoint(self):
        """The checkpoint folder gets an index file; returns its sha256, which the run is told is the pin."""
        index = os.path.join(self.ckpt, "model.safetensors.index.json")
        with open(index, "w") as f:
            f.write('{"metadata": {"total_size": 1}, "weight_map": {}}')
        os.utime(index, (1765000000, 1765000000))
        self.env["SETUP_INDEX_SHA256"] = hashlib.sha256(open(index, "rb").read()).hexdigest()
        return self.env["SETUP_INDEX_SHA256"]

    def stand_in_rank_files(self, r, marker, source=None, created="2026-12-15T01:02:03Z"):
        """Spark r's weight file (a header only: what setup reads of it) and its marker (None: no marker)."""
        d = os.path.join(self.home[r], "dsgb10", "weights")
        os.makedirs(d, exist_ok=True)
        hdr = struct.pack("<8sIIIIII QQQQ II 64s256s32s", b"DSGB10W\0", 1, 4096, r, 4, 0, 512, 0, 0, 0, 0, 4096, 0, b"model",
                          (source or self.ckpt).encode(), created.encode())
        with open(os.path.join(d, "rank%d.dsw" % r), "wb") as f:
            f.write(hdr.ljust(4096, b"\0"))
        if marker is not None:
            with open(os.path.join(d, ".complete-rank%d" % r), "w") as f:
                f.write(marker)

    def weights_run(self):
        p = subprocess.run(["bash", self.setup_sh, "weights"], env=self.env, capture_output=True, text=True, timeout=120)
        return p, p.stdout + p.stderr

    def snapshot(self):
        """Every rank's weight file and marker, byte for byte."""
        out = {}
        for r in range(4):
            d = os.path.join(self.home[r], "dsgb10", "weights")
            for n in sorted(os.listdir(d)) if os.path.isdir(d) else []:
                out[(r, n)] = open(os.path.join(d, n), "rb").read()
        return out

    def test_files_marked_with_this_checkpoint_are_kept(self):
        ident = self.stand_in_checkpoint()
        for r in range(4):
            self.stand_in_rank_files(r, "index %s\n" % ident)
        before = self.snapshot()
        p, out = self.weights_run()
        self.assertEqual(p.returncode, 0, out)
        self.assertEqual(out.count("cut from this checkpoint: kept"), 4, out)
        self.assertEqual(self.snapshot(), before)

    def test_files_marked_with_another_checkpoint_are_refused_and_left_as_they_are(self):
        ident = self.stand_in_checkpoint()
        for r in range(4):
            self.stand_in_rank_files(r, "index %s\n" % (ident if r != 2 else "0" * 64))
        before = self.snapshot()
        p, out = self.weights_run()
        self.assertNotEqual(p.returncode, 0, out)
        self.assertIn("Spark 2", out)
        self.assertIn("cut from another checkpoint", out)
        self.assertIn("Changing the checkpoint", out)
        self.assertEqual(self.snapshot(), before, "a file or marker was changed")

    def test_an_old_marker_is_adopted_only_for_a_file_cut_from_this_checkpoint_after_its_last_file(self):
        ident = self.stand_in_checkpoint()
        for r in range(4):
            self.stand_in_rank_files(r, "")
        p, out = self.weights_run()
        self.assertEqual(p.returncode, 0, out)
        self.assertEqual(out.count("recorded, kept"), 4, out)
        for r in range(4):
            self.assertEqual(open(os.path.join(self.home[r], "dsgb10", "weights", ".complete-rank%d" % r)).read(), "index %s\n" % ident)

    def test_an_old_marker_on_a_file_cut_from_another_folder_is_refused(self):
        self.stand_in_checkpoint()
        for r in range(4):
            self.stand_in_rank_files(r, "", source="/home/x/models/DeepSeek-V4.1-Flash-1017")
        before = self.snapshot()
        p, out = self.weights_run()
        self.assertNotEqual(p.returncode, 0, out)
        self.assertIn("no record of its checkpoint", out)
        self.assertEqual(self.snapshot(), before)

    def test_an_old_marker_on_a_file_older_than_the_checkpoints_files_is_refused(self):
        self.stand_in_checkpoint()
        for r in range(4):
            self.stand_in_rank_files(r, "", created="2025-11-01T00:00:00Z")
        p, out = self.weights_run()
        self.assertNotEqual(p.returncode, 0, out)
        self.assertIn("cut from another checkpoint", out)


    def check_run(self, free_gib):
        """The check step with `free_gib` GiB free on every Spark (a stand-in df); its output."""
        df = os.path.join(self.root, "fakebin", "df")
        with open(df, "w") as f:
            f.write("#!/bin/bash\necho Avail; echo %d\n" % (free_gib << 20))
        os.chmod(df, 0o755)
        p = subprocess.run(["bash", self.setup_sh, "check"], env=self.env, capture_output=True, text=True, timeout=120)
        return p.stdout + p.stderr

    def test_the_check_names_files_of_another_checkpoint_before_anything_is_changed(self):
        ident = self.stand_in_checkpoint()
        for r in range(4):
            self.stand_in_rank_files(r, "index %s\n" % (ident if r != 2 else "0" * 64))
        out = self.check_run(900)
        self.assertIn("Spark 2 (", out)
        self.assertIn("cut from another checkpoint", out)
        self.assertIn("Changing the checkpoint", out)
        self.assertEqual(out.count("cut from another checkpoint"), 1, "a Spark with this checkpoint's files was named too: " + out)

    def test_an_upgrade_that_keeps_the_weights_needs_little_space(self):
        ident = self.stand_in_checkpoint()
        for r in range(4):
            self.stand_in_rank_files(r, "index %s\n" % ident)
        self.assertNotIn("GiB needed", self.check_run(32))
        self.assertEqual(self.check_run(5).count("only 5 GiB free"), 4, "an upgrade needs some space too")

    def test_a_first_install_needs_the_room_for_the_cut_and_names_the_ssd_cache(self):
        self.stand_in_checkpoint()
        spill = os.path.join(self.home[1], "dsgb10", "spill")
        os.makedirs(spill)
        with open(os.path.join(spill, "rank1.service.spill"), "wb") as f:
            f.truncate(3 << 30)
        out = self.check_run(120)
        self.assertIn("550 GiB needed", out)
        self.assertEqual(out.count("150 GiB needed"), 3, out)
        line = next(x for x in out.splitlines() if "Spark 1" in x and "GiB needed" in x)
        self.assertIn("dsgb10/spill", line, "the engine's SSD cache is what may be deleted")
        self.assertIn("3 GiB", line)
        self.assertFalse(any("dsgb10/spill" in x for x in out.splitlines() if "Spark 2" in x), out)

    def test_a_checkpoint_that_is_not_the_one_this_release_serves_is_refused(self):
        self.stand_in_checkpoint()
        del self.env["SETUP_INDEX_SHA256"]
        p, out = self.weights_run()
        self.assertNotEqual(p.returncode, 0, out)
        self.assertIn("not the checkpoint this release serves", out)
        self.assertIn("DeepSeek-V4.1-Flash-1214", out)


class InstallTests(unittest.TestCase):
    def install(self, home=None):
        """pico-ctl.sh install run against a fake source tree, in a temporary HOME, with a systemctl that does nothing (HOME: run
        again in that one, its source tree and installed files as they are)."""
        if home is not None:
            p = subprocess.run(["bash", os.path.join(HERE, "pico-ctl.sh"), "install", os.path.join(home, "src")],
                               env=dict(os.environ, HOME=home, USER="tester", PATH=os.path.join(home, "fakebin") + ":" + os.environ["PATH"]),
                               capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            return home
        home = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, home, True)
        src = os.path.join(home, "src")
        for p in ("engine/build/server/dsgb10_rank", "frontend/target/release/dsfront", "engine/server/fleet.sh",
                  "engine/server/tools/evict_cache.py", "tools/stack4/cfmlp_cml.bin", "tools/gpu-clock", "tools/wait-addr"):
            os.makedirs(os.path.dirname(os.path.join(src, p)), exist_ok=True)
            open(os.path.join(src, p), "w").write("x")
        os.makedirs(os.path.join(home, "dsgb10", "bin"))
        open(os.path.join(home, "dsgb10", "bin", "fleet.conf"), "w").write("x")
        fake = os.path.join(home, "fakebin")
        os.makedirs(fake)
        with open(os.path.join(fake, "systemctl"), "w") as f:
            f.write("#!/bin/sh\nexit 0\n")
        os.chmod(os.path.join(fake, "systemctl"), 0o755)
        # USER's home is not /home/USER here: the engine finds the helper at ~/dsgb10/run/pico-memlimit.sock, ~ being $HOME
        env = dict(os.environ, HOME=home, USER="tester", PATH=fake + ":" + os.environ["PATH"])
        p = subprocess.run(["bash", os.path.join(HERE, "pico-ctl.sh"), "install", src], env=env, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        return home

    def test_install_puts_the_helper_and_its_unit_in_place(self):
        home = self.install()
        unit = os.path.join(home, ".config/systemd/user/pico-memlimit.service")
        self.assertTrue(os.path.exists(unit), "no pico-memlimit.service installed")
        script = re.search(r"^ExecStart=\S+ (\S+) (\S+)", open(unit).read(), re.M)
        self.assertIsNotNone(script, "the unit names no script and config")
        path = script.group(1).replace("%h", home)
        self.assertTrue(os.path.exists(path), "the unit's script %s is not installed" % path)
        cfg = script.group(2).replace("%h", home)
        self.assertTrue(os.path.exists(cfg), "the unit's config %s is not installed" % cfg)
        c = json.load(open(cfg))
        self.assertNotIn("<user>", json.dumps(c), "a placeholder left in the config")
        self.assertIsNotNone(c.get("front"), "rank 0's config names dsfront's unit")
        self.assertEqual(c["socket"], os.path.join(home, ENGINE_SOCKET), "the helper listens where the engine's served default looks")

    def test_install_puts_the_media_worker_unit_in_place(self):
        home = self.install()
        self.assertTrue(os.path.exists(os.path.join(home, ".config/systemd/user/pico-media.service")))

    def test_install_keeps_what_ran_for_a_rollback_and_a_second_install_keeps_it(self):
        # an upgrade: the engine, the front-end and pico.env that ran are kept as .prev (docs/operations.md, Rollback);
        # installing the same build again keeps those copies instead of overwriting them with the new build
        home = self.install()
        bin_ = os.path.join(home, "dsgb10", "bin")
        open(os.path.join(home, "dsgb10", "pico.env"), "w").write("old settings\n")
        src = os.path.join(home, "src")
        for p, text in (("engine/build/server/dsgb10_rank", "new engine"), ("frontend/target/release/dsfront", "new front")):
            open(os.path.join(src, p), "w").write(text)
        self.install(home)
        self.assertEqual(open(os.path.join(bin_, "dsgb10_rank.prev")).read(), "x")
        self.assertEqual(open(os.path.join(bin_, "dsfront.prev")).read(), "x")
        self.assertEqual(open(os.path.join(home, "dsgb10", "pico.env.prev")).read(), "old settings\n")
        self.assertEqual(open(os.path.join(bin_, "dsgb10_rank")).read(), "new engine")
        open(os.path.join(home, "dsgb10", "pico.env"), "w").write("new settings\n")
        self.install(home)  # the same build again
        self.assertEqual(open(os.path.join(bin_, "dsgb10_rank.prev")).read(), "x")
        self.assertEqual(open(os.path.join(home, "dsgb10", "pico.env.prev")).read(), "old settings\n")

    def test_an_install_with_a_binary_missing_changes_nothing_and_a_rerun_keeps_the_old_copies(self):
        # an install that cannot finish (the front-end not built) must stop before it copies anything: a rerun after the build
        # then keeps the engine that ran as .prev, never the new one
        home = self.install()
        bin_ = os.path.join(home, "dsgb10", "bin")
        src = os.path.join(home, "src")
        open(os.path.join(src, "engine/build/server/dsgb10_rank"), "w").write("new engine")
        os.remove(os.path.join(src, "frontend/target/release/dsfront"))
        p = subprocess.run(["bash", os.path.join(HERE, "pico-ctl.sh"), "install", src],
                           env=dict(os.environ, HOME=home, USER="tester", PATH=os.path.join(home, "fakebin") + ":" + os.environ["PATH"]),
                           capture_output=True, text=True)
        self.assertNotEqual(p.returncode, 0, "an install with the front-end missing must stop")
        self.assertEqual(open(os.path.join(bin_, "dsgb10_rank")).read(), "x", "the engine was replaced by an install that stopped")
        self.assertFalse(os.path.exists(os.path.join(bin_, "dsgb10_rank.prev")))
        open(os.path.join(src, "frontend/target/release/dsfront"), "w").write("new front")
        self.install(home)
        self.assertEqual(open(os.path.join(bin_, "dsgb10_rank.prev")).read(), "x")
        self.assertEqual(open(os.path.join(bin_, "dsgb10_rank")).read(), "new engine")

    def test_an_install_cut_off_anywhere_keeps_the_rollback_copies_through_a_rerun(self):
        # an upgrade cut off while it copies or renames (a full disk, a kill), then run again: .prev is what ran before the upgrade, whole, never the
        # new engine and never half a file. The stand-ins fail or are killed at one step, on the file whose name ends as given
        half = "#!/bin/bash\nfor t; do :; done\nif [[ $t == */%s* ]]; then printf 'ha' > \"$t\"; kill -9 $PPID; exit 1; fi\nexec /usr/bin/%s \"$@\"\n"
        full = "#!/bin/bash\nfor t; do :; done\nif [[ $t == */%s* ]]; then echo 'No space left on device' >&2; exit 1; fi\nexec /usr/bin/%s \"$@\"\n"
        kill = "#!/bin/bash\nfor t; do :; done\nif [[ $t == */%s ]]; then kill -9 $PPID; exit 1; fi\nexec /usr/bin/%s \"$@\"\n"
        pair = ("dsgb10_rank", "dsfront")
        steps = [(tool, text % (name, tool), "%s at %s, %s" % (tool, name, how))
                 for tool, how, text, names in (("install", "no space", full, pair), ("install", "killed halfway", half, pair), ("cp", "killed halfway", half, pair),
                                                ("mv", "killed before it", kill, ("dsgb10_rank.prev", "dsfront.prev", "dsfront.for-*") + pair))
                 for name in names]
        for tool, text, what in steps:
            with self.subTest(what):
                home = self.install()
                bin_ = os.path.join(home, "dsgb10", "bin")
                read = lambda n: open(os.path.join(bin_, n)).read()
                open(os.path.join(home, "dsgb10", "pico.env"), "w").write("old settings\n")
                for f, t in (("engine/build/server/dsgb10_rank", "new engine"), ("frontend/target/release/dsfront", "new front")):
                    open(os.path.join(home, "src", f), "w").write(t)
                fake = os.path.join(home, "fakebin", tool)
                open(fake, "w").write(text)
                os.chmod(fake, 0o755)
                p = subprocess.run(["bash", os.path.join(HERE, "pico-ctl.sh"), "install", os.path.join(home, "src")],
                                   env=dict(os.environ, HOME=home, USER="tester", PATH=os.path.join(home, "fakebin") + ":" + os.environ["PATH"]),
                                   capture_output=True, text=True)
                self.assertNotEqual(p.returncode, 0, "the stand-in did not cut the install off")
                self.assertIn(read("dsgb10_rank"), ("x", "new engine"), "what is installed is a whole engine")
                self.assertIn(read("dsfront"), ("x", "new front"), "what is installed is a whole front-end")
                for n in ("dsgb10_rank.prev", "dsfront.prev"):
                    if os.path.exists(os.path.join(bin_, n)):
                        self.assertEqual(read(n), "x", "a kept copy is whole")
                os.remove(fake)
                self.install(home)
                self.assertEqual((read("dsgb10_rank"), read("dsfront")), ("new engine", "new front"))
                self.assertEqual((read("dsgb10_rank.prev"), read("dsfront.prev")), ("x", "x"), "the pair that ran before the upgrade")
                self.assertEqual(open(os.path.join(home, "dsgb10", "pico.env.prev")).read(), "old settings\n")
                self.assertEqual([f for f in os.listdir(bin_) if f.endswith((".new", ".tmp")) or ".for-" in f], [], "no copy is left behind")

    def test_half_a_front_end_from_a_cut_install_is_never_put_in_place(self):
        # the engine's copy of a cut-off install is gone (engine-test.sh uses the same name), the front-end's is half: the next install starts over
        home = self.install()
        bin_ = os.path.join(home, "dsgb10", "bin")
        with open(os.path.join(bin_, "dsfront.new"), "w") as f:
            f.write("ha")
        for f, t in (("engine/build/server/dsgb10_rank", "new engine"), ("frontend/target/release/dsfront", "new front")):
            open(os.path.join(home, "src", f), "w").write(t)
        self.install(home)
        self.assertEqual([open(os.path.join(bin_, n)).read() for n in ("dsgb10_rank", "dsfront", "dsgb10_rank.prev", "dsfront.prev")],
                         ["new engine", "new front", "x", "x"])


class CtlTests(unittest.TestCase):
    """pico-ctl.sh's ready and prepare against stand-in systemctl and ssh, in a temporary HOME."""

    def ctl(self, verb, systemctl, ssh="#!/bin/bash\nexit 255\n", env=None, timeout=60):
        home = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, home, True)
        for d in ("dsgb10/bin", "dsgb10/run", "fakebin"):
            os.makedirs(os.path.join(home, d))
        # a fleet of one worker, without the real fleet file's checks
        open(os.path.join(home, "dsgb10", "bin", "fleet.sh"), "w").write("fleet_load() { FLEET_WORKERS=(tester@w1); }\n")
        for name, text in (("systemctl", systemctl), ("ssh", ssh)):
            with open(os.path.join(home, "fakebin", name), "w") as f:
                f.write(text)
            os.chmod(os.path.join(home, "fakebin", name), 0o755)
        e = dict(os.environ, HOME=home, USER="tester", PATH=os.path.join(home, "fakebin") + ":" + os.environ["PATH"], **(env or {}))
        return subprocess.run(["bash", os.path.join(HERE, "pico-ctl.sh"), verb], env=e, capture_output=True, text=True, timeout=timeout)

    def test_ready_stops_at_once_when_rank_0_has_exited(self):
        # systemd reports MainPID 0 once rank 0 has exited; "kill -0 0" succeeds (it tests the caller's own process group), so
        # ready waited its full 30 minutes before saying anything. It must stop within a poll or two.
        p = self.ctl("ready", "#!/bin/bash\n[[ \" $* \" == *\" show \"* ]] && echo 0\nexit 0\n", timeout=20)
        self.assertNotEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("exited before it served", p.stderr)

    def test_prepare_waits_for_a_silent_worker_only_until_its_deadline(self):
        # a worker that never answers ssh: prepare stops when SSH_WAIT_S has passed (here 3 s), naming the worker, instead of
        # trying 60 times 10 s and then going on as if it had answered
        p = self.ctl("prepare", "#!/bin/bash\nexit 0\n", env={"SSH_WAIT_S": "3"}, timeout=30)
        self.assertNotEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("tester@w1 did not answer ssh within 3 s", p.stderr)


class CacheFilesTests(unittest.TestCase):
    """pico-ctl.sh's cache and drop-tag verbs: the SSD cache files of every tag in each Spark's spill directory (the serving tag `service` and
    the tests' and arms' own), run against a fleet of one worker whose home is a folder under a fake root (ssh is the stand-in of FAKES)."""

    def setUp(self):
        self.home = tempfile.mkdtemp()
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.home, True)
        self.addCleanup(shutil.rmtree, self.root, True)
        self.worker = os.path.join(self.root, "tester@w1")
        for d in ("dsgb10/bin", "fakebin"):
            os.makedirs(os.path.join(self.home, d))
        os.makedirs(self.worker)
        with open(os.path.join(self.home, "dsgb10", "bin", "fleet.sh"), "w") as f:
            f.write("fleet_load() { FLEET_WORKERS=(tester@w1); }\n")
        self.fakes = os.path.join(self.home, "fakebin")
        self.stand_in("ssh", FAKES["ssh"])

    def stand_in(self, name, text):
        with open(os.path.join(self.fakes, name), "w") as f:
            f.write(text)
        os.chmod(os.path.join(self.fakes, name), 0o755)

    def put(self, home, name, gib=0, folder=False, head=(1, 1, 7)):
        """a cache file of `gib` GiB (sparse) in the spill directory of the Spark whose home is `home`, or an ids folder holding a file. A .spill file has
        the engine's header (model/file_header.h) in both copies: `head` is its cache format, model results, file set and image encoder's number (1 when
        not given), None for no header"""
        d = os.path.join(home, "dsgb10", "spill")
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, name)
        if folder:
            os.makedirs(path, exist_ok=True)
            with open(os.path.join(path, "a.ids"), "w") as f:
                f.write("x")
        else:
            with open(path, "wb") as f:
                f.truncate(int(gib * (1 << 30)))
                if gib and head and name.endswith(".spill"):
                    words = [0x3130484647514344, 1, 0, 0, head[0] | head[1] << 32, (head + (1,))[3], 1, 1, 1, 0, 0, 0, head[2], 0, 0, 0]
                    for at in (0, 384 << 10):
                        f.seek(at)
                        f.write(struct.pack("<16Q", *words))
        return path

    def engine_reads(self, text):
        """the installed engine's answer to --cache-versions (None: an engine that does not know the question)"""
        path = os.path.join(self.home, "dsgb10", "bin", "dsgb10_rank")
        with open(path, "w") as f:
            f.write("#!/bin/sh\n" + ("echo 'unknown argument' >&2; exit 2\n" if text is None else '[ "$1" = --cache-versions ] && echo "%s"\n' % text))
        os.chmod(path, 0o755)

    def ctl(self, *args, timeout=60):
        env = dict(os.environ, HOME=self.home, USER="tester", FAKE_ROOT=self.root, PATH=self.fakes + ":" + os.environ["PATH"])
        return subprocess.run(["bash", os.path.join(HERE, "pico-ctl.sh"), *args], env=env, capture_output=True, text=True, timeout=timeout)

    def test_cache_lists_every_tags_files_on_every_spark_and_names_the_way_out(self):
        files = [self.put(self.home, "rank0.service.spill", 2), self.put(self.home, "rank0.test.spill", 1), self.put(self.home, "rank0.old-arm.spill", 3),
                 self.put(self.worker, "rank1.service.spill", 2), self.put(self.worker, "rank1.cold.spill", 5)]
        p = self.ctl("cache")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        lines = [l for l in p.stdout.splitlines() if "cache files" in l]
        l0 = [l for l in lines if "rank 0" in l]
        l1 = [l for l in lines if "tester@w1" in l]
        self.assertEqual((len(l0), len(l1)), (1, 1), p.stdout)
        for want in ("service 2.00 GiB", "old-arm 3.00 GiB", "test 1.00 GiB", "other tags 4.00 GiB"):
            self.assertIn(want, l0[0])
        for want in ("service 2.00 GiB", "cold 5.00 GiB", "other tags 5.00 GiB"):
            self.assertIn(want, l1[0])
        self.assertIn("drop-tag", p.stdout)  # the note names how a finished tag's files go
        self.assertTrue(all(os.path.exists(f) for f in files), "a note: nothing is removed")

    def test_a_spark_with_only_the_serving_tags_file_says_so(self):
        self.put(self.home, "rank0.service.spill", 2)
        self.put(self.worker, "rank1.service.spill", 2)
        p = self.ctl("cache")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(p.stdout.count("no other tag's files"), 2, p.stdout)
        self.assertNotIn("drop-tag", p.stdout)

    def test_cache_is_a_note_never_a_refusal(self):
        self.put(self.home, "rank0.service.spill", 2)
        self.stand_in("ssh", "#!/bin/bash\nexit 255\n")  # the worker does not answer
        p = self.ctl("cache")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("tester@w1", p.stdout)
        self.assertIn("not read", p.stdout)
        self.assertIn("service 2.00 GiB", p.stdout)

    def test_prepare_prints_the_cache_note_before_it_starts_the_ranks(self):
        with open(os.path.join(HERE, "pico-ctl.sh")) as f:
            text = f.read()
        body = re.search(r"\nprepare\(\) \{\n(.*?)\n\}\n", text, re.S).group(1)
        self.assertIn("cache_note", body)
        self.assertLess(body.index("cache_note"), body.index("setsid nohup"), "the note comes before the ranks are started")

    def test_drop_tag_removes_the_tags_files_on_every_spark_and_nothing_else(self):
        gone = [self.put(self.home, n) for n in ("rank0.cold.spill", "rank0.cold.index", "rank0.cold.index.new", "rank0.cold.want", "rank0.cold.want.new", "server.cold.index")]
        gone += [self.put(self.home, "ids.cold", folder=True), self.put(self.worker, "rank1.cold.spill"), self.put(self.worker, "rank1.cold.index"),
                 self.put(self.worker, "ids.cold", folder=True)]
        kept = [self.put(self.home, n) for n in ("rank0.service.spill", "rank0.cold2.spill", "rank0.cold2.want", "rank0.test.spill", "rank0.xcold.spill", "server.service.index")]
        kept += [self.put(self.home, "ids.service", folder=True), self.put(self.worker, "rank1.service.spill"), self.put(self.worker, "rank1.cold2.spill")]
        p = self.ctl("drop-tag", "cold")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual([f for f in gone if os.path.exists(f)], [], "the tag's files are gone on every Spark")
        self.assertEqual([f for f in kept if not os.path.exists(f)], [], "no other file is touched (another tag, one that merely contains the name, the serving tag's)")
        self.assertIn("cold", p.stdout)
        self.assertEqual(len([l for l in p.stdout.splitlines() if "removed" in l]), 2, p.stdout)  # one line a Spark

    def test_drop_tag_refuses_the_serving_tag(self):
        files = [self.put(self.home, "rank0.service.spill", 1), self.put(self.worker, "rank1.service.spill", 1)]
        p = self.ctl("drop-tag", "service")
        self.assertNotEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("service", p.stderr)
        self.assertTrue(all(os.path.exists(f) for f in files))

    def test_drop_tag_refuses_what_is_not_a_tag(self):
        files = [self.put(self.home, "rank0.test.spill", 1), self.put(self.worker, "rank1.test.spill", 1)]
        for bad in ("", "../x", "A", "a b", "a*", "x" * 33):
            p = self.ctl("drop-tag", bad) if bad else self.ctl("drop-tag")
            self.assertNotEqual(p.returncode, 0, "%r: %s" % (bad, p.stdout + p.stderr))
            self.assertTrue(all(os.path.exists(f) for f in files), bad)
        fine = self.put(self.home, "rank0.fine-1_x.spill", 1)  # the control: a tag of the allowed characters goes
        p = self.ctl("drop-tag", "fine-1_x")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertFalse(os.path.exists(fine))

    def test_drop_tag_refuses_the_tag_the_running_engine_uses(self):
        # the engine holds its files open: they go when it is stopped, not under it (a stand-in pgrep names a process whose command line is an engine's)
        sleeper = subprocess.Popen(["python3", "-c", "import time; time.sleep(120)", "--disk-tag", "service", "--disk-tag", "cold"])
        self.addCleanup(sleeper.wait)
        self.addCleanup(sleeper.kill)
        self.stand_in("pgrep", "#!/bin/bash\necho %d\n" % sleeper.pid)
        files = [self.put(self.home, "rank0.cold.spill", 1), self.put(self.worker, "rank1.cold.spill", 1)]
        p = self.ctl("drop-tag", "cold")
        self.assertNotEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("running engine", p.stderr)
        self.assertTrue(all(os.path.exists(f) for f in files))
        other = self.put(self.home, "rank0.other.spill", 1)  # another tag is not the engine's: removed
        p = self.ctl("drop-tag", "other")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertFalse(os.path.exists(other))

    # ---- what the next serving start will do with the kept file (the exact condition: free space plus the file itself, less 32 GiB, against the file)
    def df(self, home, gib):
        """a stand-in df that reports `gib` GiB available for the Spark whose home is `home` (the stand-in runs in each Spark's own home)"""
        with open(os.path.join(home, ".df_avail"), "w") as f:
            f.write(str(gib << 30))
        self.stand_in("df", "#!/bin/bash\necho 'Filesystem 1-blocks Used Available Capacity Mounted on'\necho \"/dev/x 9999999999999 0 $(cat \"$HOME/.df_avail\") 1% /\"\n")

    def pico_env(self, text):
        with open(os.path.join(self.home, "dsgb10", "pico.env"), "w") as f:
            f.write(text)

    def test_cache_says_a_full_disk_takes_nothing_from_the_file(self):
        self.put(self.home, "rank0.service.spill", 50), self.put(self.worker, "rank1.service.spill", 50)
        self.df(self.home, 70), self.df(self.worker, 20)  # rank 0 offers 70 + 50 - 32 = 88 GiB, the worker its file: 20 + 50 - 32 is less
        p = self.ctl("cache")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertNotIn("will cut", p.stdout)
        self.assertIn("holds", p.stdout)
        self.assertIn("the smallest offer, 50.00 GiB on tester@w1", p.stdout)
        l0 = [l for l in p.stdout.splitlines() if "cache files on rank 0" in l][0]
        self.assertIn("offer 88.00 GiB", l0)

    def test_cache_says_the_serving_start_holds_the_file(self):
        self.put(self.home, "rank0.service.spill", 50), self.put(self.worker, "rank1.service.spill", 50)
        self.df(self.home, 70), self.df(self.worker, 40)  # 40 + 50 - 32 = 58 GiB: the file stays
        p = self.ctl("cache")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertNotIn("will cut", p.stdout)
        self.assertIn("holds", p.stdout)

    def test_cache_says_when_the_engine_cannot_use_the_kept_files(self):
        # the rule the start decides by (model/start_rule.h): every file is one this engine reads, and the four are one set
        self.df(self.home, 500), self.df(self.worker, 500)
        both = lambda a, b: (self.put(self.home, "rank0.service.spill", 50, head=a), self.put(self.worker, "rank1.service.spill", 50, head=b))
        self.engine_reads("2 1")
        for a, b, engine, why in (((2, 1, 7), (2, 1, 7), "2 1", None), ((1, 1, 7), (1, 1, 7), "2 1", "cache format 1"), ((2, 1, 7), (2, 3, 7), "2 1", "model results 3"),
                                  ((2, 1, 7, 2), (2, 1, 7, 1), "2 1", "not of one set"), ((2, 1, 7), None, "2 1", "no header"), ((2, 1, 7), (2, 1, 8), "2 1", "not of one set"), ((2, 1, 7), (1, 1, 7), None, "not of one set")):
            with self.subTest(a=a, b=b, engine=engine):
                both(a, b), self.engine_reads(engine)
                p = self.ctl("cache")
                self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
                if why is None:
                    self.assertIn("holds", p.stdout)
                else:
                    self.assertNotIn("holds", p.stdout)
                    self.assertIn("new cache files on every Spark", p.stdout)
                    self.assertIn(why, p.stdout)

    def test_cache_says_when_the_engine_does_not_tell_its_cache_version(self):
        self.put(self.home, "rank0.service.spill", 50), self.put(self.worker, "rank1.service.spill", 50)
        self.df(self.home, 500), self.df(self.worker, 500)
        for engine in (None, "2 1; rm x"):
            self.engine_reads(engine)
            p = self.ctl("cache")
            self.assertIn("holds", p.stdout)
            self.assertIn("not compared", p.stdout)

    def test_cache_reads_the_headers_second_copy_when_the_first_is_damaged(self):
        self.engine_reads("1 1")
        self.df(self.home, 500), self.df(self.worker, 500)
        for f in (self.put(self.home, "rank0.service.spill", 50), self.put(self.worker, "rank1.service.spill", 50)):
            with open(f, "r+b") as h:
                h.write(bytes(4096))
        p = self.ctl("cache")
        self.assertIn("holds", p.stdout)

    def test_cache_counts_a_lowered_disk_gib_as_the_cut_too_and_a_short_disk_as_no_tier(self):
        self.put(self.home, "rank0.service.spill", 50), self.put(self.worker, "rank1.service.spill", 50)
        self.df(self.home, 500), self.df(self.worker, 500)
        self.pico_env("ENGINE_ARGS=--weights w --disk-gib 40 --pool-free-gib 6\n")
        p = self.ctl("cache")
        self.assertIn("50.00 GiB to 40.00 GiB", p.stdout)
        self.df(self.worker, 0)
        self.pico_env("ENGINE_ARGS=--weights w\n")
        self.put(self.worker, "rank1.service.spill", 33)
        p = self.ctl("cache")
        self.assertIn("50.00 GiB to 33.00 GiB (the smallest file)", p.stdout)
        self.put(self.worker, "rank1.service.spill", 0.5)  # under 1 GiB: no tier this start, the files are left
        p = self.ctl("cache")
        self.assertIn("no tier", p.stdout)
        self.assertIn("left", p.stdout)

    def test_cache_says_a_file_will_grow_back(self):
        self.put(self.home, "rank0.service.spill", 40), self.put(self.worker, "rank1.service.spill", 40)
        for home, name in ((self.home, "rank0.service.want"), (self.worker, "rank1.service.want")):
            os.makedirs(os.path.join(home, "dsgb10", "spill"), exist_ok=True)
            with open(os.path.join(home, "dsgb10", "spill", name), "w") as f:
                f.write(str(50 << 30) + "\n")
        self.df(self.home, 500), self.df(self.worker, 500)
        p = self.ctl("cache")
        self.assertIn("grow back", p.stdout)
        self.assertIn("50.00 GiB", p.stdout)

    def test_drop_tag_refuses_the_tag_a_worker_runs(self):
        sleeper = subprocess.Popen(["python3", "-c", "import time; time.sleep(120)", "--disk-tag", "cold"])
        self.addCleanup(sleeper.wait)
        self.addCleanup(sleeper.kill)
        # pgrep answers on the worker's Spark only: rank 0 runs nothing
        self.stand_in("pgrep", "#!/bin/bash\n[[ $HOME == *w1 ]] && echo %d\n" % sleeper.pid)
        files = [self.put(self.home, "rank0.cold.spill", 1), self.put(self.worker, "rank1.cold.spill", 1)]
        p = self.ctl("drop-tag", "cold")
        self.assertNotEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("running engine", p.stderr)
        self.assertIn("tester@w1", p.stderr)
        self.assertTrue(all(os.path.exists(f) for f in files))

    def test_drop_tag_removes_nothing_when_a_worker_cannot_be_asked_what_it_runs(self):
        # the first ssh to the worker fails, the next would answer: "not read" is not "no engine there"
        sleeper = subprocess.Popen(["python3", "-c", "import time; time.sleep(120)", "--disk-tag", "cold"])
        self.addCleanup(sleeper.wait)
        self.addCleanup(sleeper.kill)
        self.stand_in("pgrep", "#!/bin/bash\n[[ $HOME == *w1 ]] && echo %d\n" % sleeper.pid)
        self.stand_in("ssh", '#!/bin/bash\n[ -e "$FAKE_ROOT/failed" ] || { touch "$FAKE_ROOT/failed"; exit 255; }\n' + FAKES["ssh"].split("\n", 1)[1])
        files = [self.put(self.home, "rank0.cold.spill", 1), self.put(self.worker, "rank1.cold.spill", 1)]
        p = self.ctl("drop-tag", "cold")
        self.assertNotEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("tester@w1", p.stderr)
        self.assertIn("nothing was removed", p.stderr)
        self.assertTrue(all(os.path.exists(f) for f in files))

    def test_drop_tag_refuses_the_tag_the_installed_settings_name(self):
        # the installed pico.env is what starts the engine next: its tag is the serving one, whatever it is called (a test's settings stay there until the serving ones are put back)
        files = [self.put(self.home, "rank0.prod.spill", 1), self.put(self.worker, "rank1.prod.spill", 1)]
        self.pico_env("ENGINE_ARGS=--weights w --disk-tag prod\n")
        p = self.ctl("drop-tag", "prod")
        self.assertNotEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("pico.env", p.stderr)
        self.assertTrue(all(os.path.exists(f) for f in files))
        other = self.put(self.home, "rank0.other.spill", 1)
        p = self.ctl("drop-tag", "other")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertFalse(os.path.exists(other))

    # ---- the serving settings are what the verdict is about, not a test's
    def test_cache_judges_the_serving_settings_while_a_test_holds_the_installed_ones(self):
        self.put(self.home, "rank0.service.spill", 50), self.put(self.worker, "rank1.service.spill", 50)
        self.df(self.home, 500), self.df(self.worker, 500)
        self.pico_env("ENGINE_ARGS=--weights w --disk-tag test --disk-gib 48\n")  # what engine-test.sh installs for a test
        with open(os.path.join(self.home, "dsgb10", "pico.env.serving"), "w") as f:
            f.write("ENGINE_ARGS=--weights w --pool-free-gib 6\n")  # the serving ones: no --disk-gib, so the served 512
        p = self.ctl("cache")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertNotIn("will cut", p.stdout)  # a test's 48 GiB cap is not what the next serving start will use
        self.assertIn("holds", p.stdout)
        os.remove(os.path.join(self.home, "dsgb10", "pico.env.serving"))  # no test holds the settings: the installed ones are the serving ones
        self.pico_env("ENGINE_ARGS=--weights w --disk-gib 40\n")
        p = self.ctl("cache")
        self.assertIn("50.00 GiB to 40.00 GiB", p.stdout)

    def test_cache_reads_the_serving_tag_the_settings_name(self):
        # the serving tag is the last --disk-tag of the settings, `service` only when they name none
        self.put(self.home, "rank0.prod.spill", 50), self.put(self.worker, "rank1.prod.spill", 50), self.put(self.home, "rank0.test.spill", 1)
        for home, name in ((self.home, "rank0.prod.want"), (self.worker, "rank1.prod.want")):
            with open(os.path.join(home, "dsgb10", "spill", name), "w") as f:
                f.write(str(60 << 30) + "\n")
        self.df(self.home, 500), self.df(self.worker, 500)
        self.pico_env("ENGINE_ARGS=--weights w --disk-tag prod --disk-gib 55\n")
        p = self.ctl("cache")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        l0 = [l for l in p.stdout.splitlines() if "cache files on rank 0" in l][0]
        self.assertIn("prod 50.00 GiB (the serving tag)", l0)
        self.assertIn("other tags 1.00 GiB: test 1.00 GiB", l0)
        self.assertNotIn("there is no kept file", p.stdout)
        self.assertNotIn("no kept file", p.stdout)
        self.assertIn("grow back", p.stdout)  # prod's record of 60 GiB, read from rank?.prod.want, as far as the offer (55) goes
        self.assertIn("55.00 GiB", p.stdout)

    def test_cache_says_the_record_of_a_larger_size_goes_when_disk_gib_holds_the_files(self):
        self.put(self.home, "rank0.service.spill", 50), self.put(self.worker, "rank1.service.spill", 50)
        for home, name in ((self.home, "rank0.service.want"), (self.worker, "rank1.service.want")):
            with open(os.path.join(home, "dsgb10", "spill", name), "w") as f:
                f.write(str(80 << 30) + "\n")
        self.df(self.home, 500), self.df(self.worker, 500)
        self.pico_env("ENGINE_ARGS=--weights w --disk-gib 50\n")
        p = self.ctl("cache")
        self.assertIn("holds", p.stdout)
        self.assertIn("record", p.stdout)  # the size to grow back to is dropped: --disk-gib is the size now

    def test_drop_tag_refuses_the_serving_settings_tag_too(self):
        files = [self.put(self.home, "rank0.prod.spill", 1), self.put(self.worker, "rank1.prod.spill", 1)]
        self.pico_env("ENGINE_ARGS=--weights w --disk-tag test --disk-gib 48\n")  # a test's settings are installed
        with open(os.path.join(self.home, "dsgb10", "pico.env.serving"), "w") as f:
            f.write("ENGINE_ARGS=--weights w --disk-tag prod\n")
        p = self.ctl("drop-tag", "prod")
        self.assertNotEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("pico.env.serving", p.stderr)
        self.assertTrue(all(os.path.exists(f) for f in files))

    # ---- tag-files: whether a tag has files anywhere (a cold cache is one nothing has written)
    def test_tag_files_says_where_a_tags_files_are(self):
        p = self.ctl("tag-files", "cold")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)  # none anywhere
        self.put(self.worker, "rank1.cold.spill", 1)
        p = self.ctl("tag-files", "cold")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("tester@w1", p.stdout)
        self.assertIn("rank1.cold.spill", p.stdout)
        self.put(self.home, "rank0.cold.want", 0)  # a record alone is a file of the tag too
        os.remove(os.path.join(self.worker, "dsgb10", "spill", "rank1.cold.spill"))
        p = self.ctl("tag-files", "cold")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("rank 0", p.stdout)
        p = self.ctl("tag-files", "cold2")  # another tag's files are not this tag's
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)

    def test_tag_files_refuses_what_is_not_a_tag_and_says_when_a_spark_was_not_read(self):
        self.assertNotEqual(self.ctl("tag-files", "A b").returncode, 0)
        self.assertNotEqual(self.ctl("tag-files").returncode, 0)
        self.stand_in("ssh", "#!/bin/bash\nexit 255\n")
        p = self.ctl("tag-files", "cold")
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)  # not read: neither "none" nor "exist"
        self.assertIn("not read", p.stdout + p.stderr)


class ForgetTests(unittest.TestCase):
    """service.sh forget: every file the engine keeps for the serving tag goes, on all four Sparks (ssh is the stand-in of FAKES)."""

    def test_forget_removes_every_kept_file_of_the_serving_tag_and_nothing_else(self):
        home, root = tempfile.mkdtemp(), tempfile.mkdtemp()
        for d in (home, root):
            self.addCleanup(shutil.rmtree, d, True)
        with open(os.path.join(HERE, "fleet.conf.example")) as f:
            fleet = re.sub(r"<rank(\d)-lan-address>", r"w\1", f.read())
        fleet = re.sub(r"<rank(\d)-rail-([ab])-address>", lambda m: "10.255.%d.%d" % ("ab".index(m[2]), 1 + int(m[1])), fleet)
        with open(os.path.join(home, "fleet.conf"), "w") as f:
            f.write(re.sub(r"<rank(\d)-hostname>", r"spark\1", fleet))
        os.makedirs(os.path.join(home, "fakebin"))
        with open(os.path.join(home, "fakebin", "ssh"), "w") as f:
            f.write(FAKES["ssh"])
        os.chmod(os.path.join(home, "fakebin", "ssh"), 0o755)
        gone, kept = [], []
        for r in range(4):
            spill = os.path.join(home if r == 0 else os.path.join(root, "w%d" % r), "dsgb10", "spill")
            os.makedirs(spill)
            for tag, files in (("service", gone), ("test", kept)):
                files += [os.path.join(spill, "rank%d.%s.%s" % (r, tag, end)) for end in ("spill", "index", "index.new", "want", "want.new")]
                files += [os.path.join(spill, "server.%s.index" % tag)] if r == 0 else []
        for path in gone + kept:
            open(path, "w").close()
        env = dict(os.environ, HOME=home, FAKE_ROOT=root, FLEET=os.path.join(home, "fleet.conf"), PATH=os.path.join(home, "fakebin") + ":" + os.environ["PATH"])
        service = os.path.join(HERE, "..", "ds41f-4xgx10-switchless", "engine", "server", "service.sh")
        p = subprocess.run(["bash", service, "forget"], env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual([f for f in gone if os.path.exists(f)], [], p.stdout + p.stderr)
        self.assertEqual([f for f in kept if not os.path.exists(f)], [], "another tag's files are not touched")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)


class AgreeTests(unittest.TestCase):
    def test_the_example_lists_a_media_worker_on_every_spark(self):
        front = next(l for l in read("deploy/pico.env.example").splitlines() if l.startswith("FRONT_ARGS="))
        addrs = re.search(r"--media-addr (\S+)", front).group(1).split(",")
        self.assertEqual(len(addrs), 4, "FRONT_ARGS' --media-addr names %d workers, not one a Spark: %s" % (len(addrs), addrs))

    def test_no_document_promises_a_429_the_front_end_never_sends(self):
        # over --front-mib the front-end drops idle sessions; it refuses no request for it (no 429 in frontend/src)
        for doc in ("README.md", "docs/configuration.md", "docs/api.md", "docs/how-it-works.md", "docs/vision.md", "docs/media.md", "docs/operations.md"):
            text = read(doc)
            self.assertFalse(re.search(r"429[^.\n|]*(Retry-After|--front-mib)|(--front-mib|memory line)[^.|]*429", text),
                             "%s promises a 429 for the front-end's memory" % doc)

    def test_no_page_describes_the_old_work_area(self):
        for doc in ("docs/vision.md", "docs/media.md", "docs/store.md"):
            text = read(doc)
            for old in ("One image at a time", "two groups (356 MiB)", "taken once at start", "never while the engine runs",
                        "two groups of the store, 356 MiB", "128 chunks (356 MiB), from the start on"):
                self.assertNotIn(old, text, "%s still says: %s" % (doc, old))

    def test_every_front_end_flag_is_on_the_options_page(self):
        # dsfront's usage text (frontend/src/main.rs) and docs/options.md must name the same flags
        src = read("ds41f-4xgx10-switchless/frontend/src/main.rs")
        usage = src[src.index('"usage:'):]
        usage = usage[:usage.index('"\n')]
        flags = set(re.findall(r"^\s+(--[a-z][a-z0-9-]+)", usage, re.M))
        self.assertGreater(len(flags), 20)
        options = read("docs/options.md")
        self.assertEqual(sorted(f for f in flags if not re.search(r"`%s[ `]" % re.escape(f), options)), [], "flags of dsfront missing from docs/options.md")

    def test_no_page_says_a_variant_the_engine_did_not_load_runs_as_the_plain_model(self):
        # the front end and the engine refuse a variant's name whose file is not loaded; it is never answered by the plain model
        for doc, phrase in (("docs/ablit.md", "a request for an alias runs as published"),
                            ("docs/setup.md", "without `--ablit` on the engine they run as the plain name")):
            self.assertNotIn(phrase, read(doc), doc)
        self.assertRegex(read("docs/ablit.md"), r"did not load is refused", "docs/ablit.md must say an unloaded variant is refused")
        self.assertRegex(read("docs/options.md"), r"`--ablit-alias SUFFIX`.*refused", "the options page must say an unloaded variant is refused")

    def test_the_operations_pages_name_every_user_unit(self):
        # deploy/ installs four user units on every Spark; the pages that say how to run them must name all four
        units = sorted(os.path.basename(f)[:-len(".service")] for f in os.listdir(HERE) if re.match(r"pico-.*\.service$", f))
        self.assertEqual(len(units), 4, units)
        ops = read("docs/operations.md")
        for doc in ("docs/operations.md", "deploy/README.md"):
            text = read(doc)
            self.assertNotRegex(text, r"(?i)\bthree (user )?units\b", doc)
            for u in units:
                self.assertIn(u, text, "%s does not name %s" % (doc, u))
        stop = re.search(r"\| stop everything \| `([^`]*)`", ops)
        self.assertIsNotNone(stop)
        for u in units:
            self.assertIn(u, stop.group(1), "operations.md's stop-everything command leaves %s running" % u)
        self.assertNotIn("and `ablit.bin` to the workers", ops, "prepare copies every file of ~/dsgb10/ablit, not one")

    def test_the_layout_names_every_top_level_folder(self):
        index = read("docs/README.md")
        layout = index[index.index("## Repository layout"):]
        tracked = subprocess.run(["git", "-C", REPO, "ls-files"], capture_output=True, text=True, check=True).stdout.split()
        folders = sorted({p.split("/")[0] for p in tracked if "/" in p and not p.startswith(".")})
        self.assertEqual([f for f in folders if "`%s/" % f not in layout], [], "folders missing from docs/README.md's Repository layout")

    def test_the_test_index_names_every_test(self):
        # docs/tests.md says it lists every test: every test program a CMakeLists.txt builds, every test script and the fabric-xfer
        # tests must have a row (the altar1 tree is not this engine's and keeps its own records)
        tracked = [f for f in subprocess.run(["git", "-C", REPO, "ls-files"], capture_output=True, text=True, check=True).stdout.split()
                   if not f.startswith(("altar1-4xgx10-switchless/", ".github/"))]
        names = set()
        for f in tracked:
            base = os.path.basename(f)
            if base == "CMakeLists.txt":
                names |= {n for n in re.findall(r"add_executable\(\s*([A-Za-z0-9_]+)", read(f)) if "test" in n or "check" in n}
            elif re.match(r"(test_.*\.(py|sh)|.*_test\.(py|sh)|.*_check\.sh)$", base):  # scripts by file name; compiled tests by target
                names.add(re.sub(r"\.(py|sh)$", "", base))
        names |= set(re.findall(r"^TESTS\s*=\s*(.*)$", read("deploy/fabric-xfer/Makefile"), re.M)[0].replace("tests/", "").split())
        self.assertGreater(len(names), 150)
        index = read("docs/tests.md")
        self.assertEqual(sorted(n for n in names if not re.search(r"(?<![A-Za-z0-9_])%s(?![A-Za-z0-9_])" % re.escape(n), index)), [], "tests missing from docs/tests.md")

    def test_no_document_names_a_flag_the_front_end_no_longer_has(self):
        for doc in ("README.md", "docs/configuration.md", "docs/api.md", "docs/how-it-works.md", "docs/vision.md", "docs/media.md", "docs/operations.md", "docs/store.md"):
            self.assertFalse("--front-image-mib" in read(doc), "%s names --front-image-mib" % doc)

    def test_the_variant_list_pins_each_source_and_each_built_file_and_the_docs_name_them(self):
        self.assertFalse(os.path.exists(os.path.join(REPO, "ds41f-4xgx10-switchless", "tools", "ablit", "ablit.bin")),
                         "built files are made at setup, not kept in the repository")
        rows = [l.split() for l in read("deploy/ablit.conf").splitlines() if l.strip() and not l.startswith("#")]
        self.assertEqual([r[0] for r in rows], ["ablit", "derisked", "thinkingless"], "the slot order")
        for r in rows:
            self.assertEqual(len(r), 8, r)
            self.assertRegex(r[2], r"^[0-9a-f]{40}$" if r[1] != "-" else r"^-$")
            self.assertRegex(r[4], r"^[0-9a-f]{64}$")
            self.assertRegex(r[7], r"^[0-9a-f]{64}$")
        by = {r[0]: r for r in rows}
        self.assertEqual(by["ablit"][2:6], ["3c7192a49e3babdabdab4df1a7b60ccd4e2e96a7", "abliteration-edit.npz",
                                             "a9260cd27c35e3a363bac0b279e8f56557155ae85b5ed17de37d3bd33b8e76f4", "edit"])
        self.assertEqual(by["ablit"][7], "79e433efc9a37eec99777a89493c1dd915a6cd1bb45e1974f0d0217946eb6361")
        self.assertEqual(by["derisked"][1:4], ["-", "-", "deploy/ablit/derisked-v2.npz"])
        self.assertEqual((by["derisked"][5], by["derisked"][6]), ("update", "-"))
        self.assertEqual(by["thinkingless"][1:4], ["-", "-", "deploy/ablit/thinkingless-L20-31.npz"])
        self.assertEqual((by["thinkingless"][5], by["thinkingless"][6]), ("steer", "-"))
        self.assertEqual(by["thinkingless"][7], "b28c80bad46da078867373fc7ec2c4c4ed11f86327109244b484b7ba590964f5")
        for name in ("derisked", "thinkingless"):
            with open(os.path.join(REPO, by[name][3]), "rb") as f:
                self.assertEqual(hashlib.sha256(f.read()).hexdigest(), by[name][4], "the repository's own file: " + name)
            self.assertIn(by[name][4], read("deploy/ablit/README.md"), "deploy/ablit/README.md does not give %s's sha256" % name)
        for doc in ("docs/setup.md", "docs/ablit.md"):
            for r in rows:
                self.assertIn(r[7], read(doc), "%s does not give the sha256 of %s's built file" % (doc, r[0]))

    def test_the_example_and_the_pages_name_the_checkpoint_this_release_serves(self):
        rev = "1589ebaad349c28fa53ee02584ff0b48c1728522"
        index = re.search(r"(?m)^INDEX_SHA256=\$\{SETUP_INDEX_SHA256:-([0-9a-f]{64})\}$", read("deploy/setup.sh")).group(1)
        self.assertEqual(index, "defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e")
        example = read("deploy/setup.conf.example")
        self.assertIn("DeepSeek-V4.1-Flash-1214 --revision " + rev, example)
        self.assertIn("models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/" + rev, example)
        self.assertNotIn("1017", example)
        for doc in ("docs/setup.md", "docs/layout.md"):
            self.assertIn(rev, read(doc), "%s does not name the revision" % doc)
        self.assertIn(index, read("docs/setup.md"), "setup.md does not give the index's sha256")

    def test_every_served_default_is_in_the_served_line_and_the_options_page(self):
        # engine/server/served.h is what the engine runs with; the line in docs/configuration.md and docs/options.md's served
        # table must name every flag and variable it holds, with its value
        h = read("ds41f-4xgx10-switchless/engine/server/served.h")
        h = h[h.index("inline constexpr Flag kFlags[] = {"):h.index("#else")]
        flags = re.findall(r'\{"(--[a-z0-9-]+)", (?:"([^"]*)"|nullptr), (?:true|false)\}', h)
        envs = re.findall(r'\{"((?:DSGB10|DSK)_[A-Z0-9_]+)", "([^"]*)"\}', h)
        self.assertGreater(len(flags), 10)
        self.assertGreater(len(envs), 30)
        page = read("docs/configuration.md")
        line = page[page.index("## The served engine line"):page.index("## Settings you are likely to change")]
        for flag, value in flags:
            self.assertIn(flag + (" " + value if value else ""), line, "the served line lacks " + flag)
        options = read("docs/options.md")
        served = options[options.index("### Served settings"):options.index("### Other settings")]
        for name, value in envs:
            self.assertIn("--setenv %s=%s" % (name, value), line, "the served line lacks " + name)
            row = [l for l in served.splitlines() if "`%s`" % name in l]
            self.assertTrue(row, "docs/options.md's served table lacks " + name)
            names = re.findall(r"`([A-Z0-9_]+)`", row[0].split("|")[1])  # a row may name two variables, their values ";"-separated
            values = [v.strip() for v in row[0].split("|")[2].split(";")]
            self.assertEqual(values[names.index(name)] if len(values) == len(names) else values[0], value, "docs/options.md: " + name)

    def test_the_served_name_is_the_same_in_the_front_end_and_the_pages(self):
        name = re.search(r'pub const MODEL_NAME: &str = "([^"]+)"', read("ds41f-4xgx10-switchless/frontend/src/served.rs")).group(1)
        self.assertEqual(name, "deepseek-v4.1-flash-1214")
        self.assertIn("`%s`" % name, read("docs/options.md"))
        self.assertIn('"model":"%s"' % name, read("docs/setup.md"))


class CompactionTests(unittest.TestCase):
    """the kernel's background compaction is off while the engine runs"""
    V, B = "/proc/sys/vm/compaction_proactiveness", "/proc/sys/kernel/random/boot_id"

    def setUp(self):
        CacheFilesTests.setUp(self)
        self.stand_in("sudo", FAKES["sudo"])
        self.stand_in("sysctl", '#!/bin/bash\n[[ $1 == -qw && $2 =~ ^vm.compaction_proactiveness=([0-9]+)$ ]] || exit 2\n[ ! -e "$HOME/refuse" ] || exit 1\necho "${BASH_REMATCH[1]}" > "$HOME/value"\n')
        with open(os.path.join(HERE, "pico-ctl.sh")) as f:
            text = f.read()
        self.script = text[:text.rindex("\ncase ")].replace(self.V, "\\$HOME/value").replace(self.B, "\\$HOME/boot")
        for home, value in ((self.home, 20), (self.worker, 35)):
            os.makedirs(os.path.join(home, "dsgb10", "run"), exist_ok=True)
            self.write(home, "value", value)
            self.write(home, "boot", "b1")

    stand_in = CacheFilesTests.stand_in

    def write(self, home, name, value):
        with open(os.path.join(home, name), "w") as f:
            f.write("%s\n" % value)

    def values(self):
        return [open(os.path.join(h, "value")).read().strip() for h in (self.home, self.worker)]

    def run_it(self, what):
        env = dict(os.environ, HOME=self.home, USER="tester", FAKE_ROOT=self.root, PATH=self.fakes + ":" + os.environ["PATH"])
        p = subprocess.run(["bash", "-c", self.script + "\nload_fleet\nkernel_compaction " + what], env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        return p.stdout

    def test_off_and_every_sparks_own_value_back(self):
        self.run_it("off")
        self.assertEqual(self.values(), ["0", "0"])
        self.run_it("off")  # a second start keeps the first value
        self.run_it("back")
        self.assertEqual(self.values(), ["20", "35"])

    def test_a_value_set_by_hand_meanwhile_stays(self):
        self.run_it("off")
        self.write(self.home, "value", 50)
        self.run_it("back")
        self.assertEqual(self.values(), ["50", "35"])

    def test_a_note_from_before_a_reboot_is_not_used(self):
        self.run_it("off")
        self.write(self.home, "boot", "b2")
        self.run_it("back")
        self.assertEqual(self.values(), ["0", "35"])

    def test_a_refusal_is_a_note_and_changes_nothing(self):
        self.write(self.worker, "refuse", 1)
        self.assertIn("refused on tester@w1", self.run_it("off"))
        self.assertEqual(self.values(), ["0", "35"])
        self.run_it("back")
        self.assertEqual(self.values(), ["20", "35"])

    def test_a_refused_way_back_keeps_the_note_for_the_next_stop(self):
        self.run_it("off")
        self.write(self.worker, "refuse", 1)
        self.assertIn("refused on tester@w1", self.run_it("back"))
        self.assertEqual(self.values(), ["20", "0"])
        os.remove(os.path.join(self.worker, "refuse"))
        self.run_it("back")
        self.assertEqual(self.values(), ["20", "35"])

    def test_without_a_note_the_value_is_not_touched(self):
        os.rmdir(os.path.join(self.worker, "dsgb10", "run"))  # the note cannot be written
        self.assertIn("refused on tester@w1", self.run_it("off"))
        self.assertEqual(self.values(), ["0", "35"])

    def test_a_worker_that_hangs_at_the_stop_does_not_keep_rank_0s_value(self):
        self.run_it("off")
        self.stand_in("ssh", "#!/bin/bash\nexec sleep 300\n")
        env = dict(os.environ, HOME=self.home, USER="tester", FAKE_ROOT=self.root, PATH=self.fakes + ":" + os.environ["PATH"])
        p = subprocess.Popen(["bash", "-c", self.script + "\nreap"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        try:
            end = time.time() + 5
            while self.values()[0] != "20" and time.time() < end:
                time.sleep(0.05)
            self.assertEqual(self.values()[0], "20")
        finally:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()

    def test_the_start_turns_it_off_and_the_stop_puts_it_back(self):
        body = lambda n: re.search(r"\n%s\(\) \{\n(.*?)\n\}\n" % n, self.script, re.S).group(1)
        self.assertLess(body("prepare").index("compact_memory"), body("prepare").index("kernel_compaction off"))
        self.assertLess(body("prepare").index("kernel_compaction off"), body("prepare").index("setsid nohup"))
        self.assertIn("kernel_compaction back", body("reap"))


if __name__ == "__main__":
    unittest.main()

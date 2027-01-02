"""Regression tests for deploy/mi50/run-dsv41.sh using a fake docker binary.

Runs on Linux/WSL only: the launcher is invoked with sh and a fake `docker`
placed first in PATH, so no real Docker daemon or deployment is touched.
"""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "deploy" / "mi50" / "run-dsv41.sh"
DEFAULT_NAME = "strata-dsv41"
GUARDED = ["strata-mi50", "strata-split", "strata-glm5", "strata-dsv41", "strata-qwen4"]

FAKE_DOCKER = '''#!/usr/bin/env python3
import json, os, sys

state_path = os.environ["FAKE_DOCKER_STATE"]
log_path = os.environ["FAKE_DOCKER_LOG"]
args = sys.argv[1:]

def finish(state, code):
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(state, f)
    sys.exit(code)

with open(state_path, encoding="utf-8") as f:
    state = json.load(f)
with open(log_path, "a", encoding="utf-8") as f:
    f.write(json.dumps(args) + "\\n")

containers = state.setdefault("containers", {})
missing = state.setdefault("missing_images", [])
fail = state.setdefault("fail", [])
lag = state.setdefault("lag", {})

if not args:
    finish(state, 2)

cmd = args[0]

def fail_if(name):
    if name in fail:
        print("fake docker: %s failed" % name, file=sys.stderr)
        finish(state, 1)

if cmd == "inspect" and len(args) >= 2 and args[1] in ("-f", "--format"):
    name = args[-1]
    if name not in containers:
        finish(state, 1)
    print("true" if containers[name].get("running") else "false")
    finish(state, 0)

if cmd == "inspect":
    name = args[1] if len(args) > 1 else ""
    if name in containers:
        finish(state, 0)
    if lag.get(name, 0) > 0:
        lag[name] -= 1
        finish(state, 0)
    finish(state, 1)

if cmd == "image" and len(args) >= 3 and args[1] == "inspect":
    finish(state, 1 if args[2] in missing else 0)

if cmd == "container" and len(args) >= 3 and args[1] == "inspect":
    finish(state, 0 if args[2] in containers else 1)

if cmd == "stop":
    fail_if("stop")
    name = args[-1]
    if name not in containers:
        finish(state, 1)
    containers[name]["running"] = False
    finish(state, 0)

if cmd == "rm":
    fail_if("rm")
    names = [a for a in args[1:] if not a.startswith("-")]
    if not names or names[-1] not in containers:
        finish(state, 1)
    del containers[names[-1]]
    finish(state, 0)

if cmd == "run":
    fail_if("run")
    if "--name" not in args:
        finish(state, 125)
    containers[args[args.index("--name") + 1]] = {"running": True}
    finish(state, 0)

print("fake docker: unsupported command: %r" % (args,), file=sys.stderr)
finish(state, 42)
'''


@unittest.skipUnless(os.name == "posix", "launcher tests need Linux/WSL (sh + fake docker)")
class RunDsv41LauncherTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        bindir = root / "bin"
        bindir.mkdir()
        docker = bindir / "docker"
        docker.write_text(FAKE_DOCKER, encoding="utf-8", newline="\n")
        docker.chmod(0o755)
        self.home = root / "home"
        self.home.mkdir()
        self.log = root / "docker.log"
        self.state_file = root / "state.json"
        self.env = {
            "PATH": f"{bindir}:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "HOME": str(self.home),
            "LC_ALL": "C",
            "FAKE_DOCKER_STATE": str(self.state_file),
            "FAKE_DOCKER_LOG": str(self.log),
        }

    def run_launcher(self, containers=None, missing_images=(), fail=(), lag=None, env=None, script=LAUNCHER):
        self.log.unlink(missing_ok=True)
        state = {
            "containers": containers or {},
            "missing_images": list(missing_images),
            "fail": list(fail),
            "lag": dict(lag or {}),
        }
        self.state_file.write_text(json.dumps(state), encoding="utf-8")
        full_env = dict(self.env)
        full_env.update(env or {})
        proc = subprocess.run(
            ["sh", str(script)],
            cwd=str(ROOT),
            env=full_env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        calls = []
        if self.log.exists():
            calls = [
                json.loads(line)
                for line in self.log.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        final_state = json.loads(self.state_file.read_text(encoding="utf-8"))
        return proc, calls, final_state

    @staticmethod
    def calls_to(calls, verb):
        return [c for c in calls if c and c[0] == verb]

    def assert_no_force_rm(self, calls):
        for call in self.calls_to(calls, "rm"):
            self.assertNotIn("-f", call)
            self.assertNotIn("--force", call)

    def assert_only_validation_calls(self, calls):
        self.assertEqual([c for c in calls if c[0] in ("stop", "rm", "run")], [])

    def test_running_other_container_aborts_before_touching_target(self):
        for other in GUARDED:
            if other == DEFAULT_NAME:
                continue
            with self.subTest(other=other):
                proc, calls, state = self.run_launcher(
                    containers={DEFAULT_NAME: {"running": True}, other: {"running": True}}
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn(f"{other} is running", proc.stderr)
                self.assertIn(f"docker stop {other}", proc.stderr)
                self.assert_only_validation_calls(calls)
                self.assertEqual(self.calls_to(calls, "image"), [])
                self.assertTrue(state["containers"][DEFAULT_NAME]["running"])

    def test_stopped_other_container_does_not_block(self):
        proc, calls, _ = self.run_launcher(
            containers={DEFAULT_NAME: {"running": True}, "strata-glm5": {"running": False}}
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(len(self.calls_to(calls, "run")), 1)

    def test_renamed_target_skips_itself_but_still_guards_default(self):
        target = "dsv41-custom"
        proc, calls, _ = self.run_launcher(
            containers={target: {"running": True}}, env={"STRATA_CONTAINER": target}
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self.calls_to(calls, "stop"), [["stop", "-t", "60", target]])
        self.assertEqual(self.calls_to(calls, "rm"), [["rm", target]])

        proc, calls, state = self.run_launcher(
            containers={target: {"running": True}, DEFAULT_NAME: {"running": True}},
            env={"STRATA_CONTAINER": target},
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn(f"{DEFAULT_NAME} is running", proc.stderr)
        self.assert_only_validation_calls(calls)
        self.assertTrue(state["containers"][target]["running"])

    def test_missing_image_aborts_before_stopping_existing_container(self):
        image = "example.invalid/strata:missing-test"
        proc, calls, state = self.run_launcher(
            containers={DEFAULT_NAME: {"running": True}},
            missing_images=[image],
            env={"IMAGE": image},
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn(f"Missing {image}", proc.stderr)
        self.assertIn("Build deploy/mi50/Dockerfile.dsv41-perf first", proc.stderr)
        self.assertIn(["image", "inspect", image], calls)
        self.assert_only_validation_calls(calls)
        self.assertTrue(state["containers"][DEFAULT_NAME]["running"])

    def test_running_container_stopped_with_timeout_then_removed_before_run(self):
        proc, calls, state = self.run_launcher(containers={DEFAULT_NAME: {"running": True}})
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self.calls_to(calls, "stop"), [["stop", "-t", "60", DEFAULT_NAME]])
        self.assertEqual(self.calls_to(calls, "rm"), [["rm", DEFAULT_NAME]])
        self.assertEqual(len(self.calls_to(calls, "run")), 1)
        self.assert_no_force_rm(calls)
        verbs = [c[0] for c in calls if c[0] in ("image", "stop", "rm", "run")]
        self.assertEqual(verbs, ["image", "stop", "rm", "run"])
        self.assertTrue(state["containers"][DEFAULT_NAME]["running"])

    def test_stopped_container_is_removed_and_recreated(self):
        proc, calls, state = self.run_launcher(containers={DEFAULT_NAME: {"running": False}})
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self.calls_to(calls, "stop"), [["stop", "-t", "60", DEFAULT_NAME]])
        self.assertEqual(self.calls_to(calls, "rm"), [["rm", DEFAULT_NAME]])
        self.assertEqual(len(self.calls_to(calls, "run")), 1)
        self.assert_no_force_rm(calls)
        self.assertTrue(state["containers"][DEFAULT_NAME]["running"])

    def test_absent_container_skips_stop_and_rm(self):
        proc, calls, state = self.run_launcher()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self.calls_to(calls, "stop"), [])
        self.assertEqual(self.calls_to(calls, "rm"), [])
        run = self.calls_to(calls, "run")
        self.assertEqual(len(run), 1)
        self.assertEqual(run[0][run[0].index("--name") + 1], DEFAULT_NAME)
        self.assertIn(f"started {DEFAULT_NAME}", proc.stdout)
        self.assertEqual(state["containers"][DEFAULT_NAME]["running"], True)

    def test_stop_failure_aborts_before_rm_and_run(self):
        proc, calls, state = self.run_launcher(
            containers={DEFAULT_NAME: {"running": True}}, fail=["stop"]
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(self.calls_to(calls, "rm"), [])
        self.assertEqual(self.calls_to(calls, "run"), [])
        self.assertTrue(state["containers"][DEFAULT_NAME]["running"])
        self.assertNotIn("started ", proc.stdout)

    def test_rm_failure_aborts_before_run(self):
        proc, calls, state = self.run_launcher(
            containers={DEFAULT_NAME: {"running": True}}, fail=["rm"]
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(len(self.calls_to(calls, "rm")), 1)
        self.assertEqual(self.calls_to(calls, "run"), [])
        self.assertFalse(state["containers"][DEFAULT_NAME]["running"])
        self.assertNotIn("started ", proc.stdout)

    def test_run_failure_exits_nonzero_without_started_message(self):
        proc, calls, _ = self.run_launcher(fail=["run"])
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(len(self.calls_to(calls, "run")), 1)
        self.assertNotIn("started ", proc.stdout)

    def test_wait_loop_polls_lagging_removal_before_run(self):
        proc, calls, _ = self.run_launcher(
            containers={DEFAULT_NAME: {"running": True}}, lag={DEFAULT_NAME: 1}
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        after_rm = calls[calls.index(["rm", DEFAULT_NAME]) + 1:]
        polls = [c for c in after_rm if c == ["inspect", DEFAULT_NAME]]
        self.assertGreaterEqual(len(polls), 2)
        self.assertEqual(after_rm[-1][0], "run")

    def test_default_launch_run_timeout_settings_and_no_stray_args(self):
        proc, calls, _ = self.run_launcher()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        run = self.calls_to(calls, "run")[0]
        self.assertEqual(run[run.index("--stop-timeout") + 1], "60")
        self.assertEqual(run[run.index("--restart") + 1], "unless-stopped")
        self.assertIn(f"{self.home}/strata-data:/data", run)
        self.assertNotIn("", run)
        self.assertNotIn("SYS_RAWIO", run)
        cfg_args = [a for a in run if a.startswith("GLM5_CONFIG=")]
        self.assertEqual(len(cfg_args), 1)
        self.assertGreater(len(cfg_args[0]), len("GLM5_CONFIG="))
        inspected = [c[2] for c in calls if c[0] == "image" and len(c) >= 3 and c[1] == "inspect"]
        self.assertEqual(len(inspected), 1)
        self.assertEqual(run[-1], inspected[0])

    def test_engram_shared_tmpfs(self):
        # Feed the production path check synthetic stat and mountinfo data.
        # The real /run, mount table and Docker daemon stay untouched.
        source = "/run/strata-mi50-egwarm17"
        bind = source + ":/run/strata-egwarm:rw"
        mount = (f"71 20 0:44 / {source} rw,nosuid,nodev,noexec,relatime shared:42 "
                 "- tmpfs tmpfs rw,size=1064960k,mode=700,inode64,noswap")
        parent, directory = "directory:0:0:755", "directory:0:0:700"
        launcher = LAUNCHER.read_text(encoding="utf-8")
        self.assertEqual(launcher.count("/proc/self/mountinfo"), 1)
        script = self.home / "run.sh"
        fixture = self.home / "mountinfo"
        script.write_text(
            'stat() { case "$3" in /run) echo "$PARENT" ;; ' + source
            + ') echo "$DIR_STAT" ;; *) return 1 ;; esac; }\n'
            + launcher.replace("/proc/self/mountinfo", '"$HOME/mountinfo"'),
            encoding="utf-8",
        )
        variants = [
            ("valid", mount, parent, directory),
            ("parent symlink", mount, "symbolic link:0:0:755", directory),
            ("other owner", mount, parent, "directory:1:0:700"),
            ("symlink", mount, parent, "symbolic link:0:0:700"),
            ("public", mount, parent, "directory:0:0:755"),
            ("absent", "", parent, ""),
            ("plain directory", "", parent, directory),
            ("nested", mount + "\n" + mount.replace(source, source + "/sub"), parent, directory),
            ("readonly bind", mount.replace(" rw,", " ro,"), parent, directory),
            ("readonly fs", mount.replace("rw,size", "ro,size"), parent, directory),
            ("duplicate", mount + "\n" + mount, parent, directory),
        ]
        for flag in ("noswap", "nosuid", "nodev", "noexec", "size=1064960k", "tmpfs", " / "):
            variants.append((flag, mount.replace(flag, flag + "x"), parent, directory))
        for label, mounts, owner, mode in variants:
            with self.subTest(case=label):
                fixture.write_text(mounts + "\n", encoding="utf-8")
                proc, calls, _ = self.run_launcher(env={"PARENT": owner, "DIR_STAT": mode}, script=script)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                run, = self.calls_to(calls, "run")
                self.assertEqual(run.count(bind), int(label == "valid"))
                if label == "valid":
                    self.assertEqual(run[run.index(bind)-1], "-v")
                self.assertEqual(run[run.index("--tmpfs")+1],
                                 "/root/.cache/comgr:rw,nosuid,nodev,size=128m,mode=0700")

    def test_env_forwarding_extra_args_and_mflashkv_device(self):
        name = "dsv41-envtest"
        image = "registry.example/strata-dsv41:override"
        cfg = str(self.home / "custom dsv41.json")
        extra = "-e FOO=bar -e BAZ=qux"
        dev = "/dev/mflashkv_target"
        proc, calls, state = self.run_launcher(
            containers={name: {"running": True}},
            env={
                "STRATA_CONTAINER": name,
                "IMAGE": image,
                "DSV41_CONFIG": cfg,
                "STRATA_EXTRA_ENV": extra,
                "MFLASHKV_TARGET_DEV": dev,
            },
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self.calls_to(calls, "stop"), [["stop", "-t", "60", name]])
        self.assertEqual(self.calls_to(calls, "rm"), [["rm", name]])
        self.assertIn(["image", "inspect", image], calls)
        run = self.calls_to(calls, "run")[0]
        self.assertEqual(run[run.index("--name") + 1], name)
        self.assertEqual(run[-1], image)
        self.assertIn(f"{self.home}/strata-data:/data", run)
        cfg_arg = f"GLM5_CONFIG={cfg}"
        self.assertIn(cfg_arg, run)
        self.assertEqual(run[run.index(cfg_arg) - 1], "-e")
        for token in ("FOO=bar", "BAZ=qux"):
            self.assertEqual(run[run.index(token) - 1], "-e")
        self.assertIn(f"--device={dev}", run)
        self.assertEqual(run[run.index("SYS_RAWIO") - 1], "--cap-add")
        self.assertTrue(state["containers"][name]["running"])


if __name__ == "__main__":
    unittest.main()

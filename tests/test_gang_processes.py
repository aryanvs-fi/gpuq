"""Run independent GPUQ supervisors against two local queues and one rendezvous."""

import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

# Only substitute device and host discovery. Linux exercises real process cleanup.
WORKER = """
import gpuq, sys
gpuq.ROOT = gpuq.Path(sys.argv.pop(1))
gpuq.socket.gethostname = lambda: gpuq.ROOT.name
gpuq.inventory = lambda: ["GPU-0"]
gpuq.busy_devices = lambda ids: set(ids) if (gpuq.ROOT / "busy").exists() else set()
gpuq.POLL = .02
if (gpuq.ROOT.parent / 'aged').exists():
    gpuq.BACKFILL = 0
gpuq.GRACE = .1
if sys.platform != "linux":
    # macOS has no Linux procfs, and these fixtures have no grandchildren.
    def drain(child):
        if child.poll() is None:
            child.terminate()
        child.wait(3)
    gpuq.drain = drain
    gpuq.subreaper = lambda: None
    gpuq.identity = lambda pid: str(pid)
sys.exit(gpuq.main())
"""


class GangProcesses(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def start(self, host, name, script="pass", tries=3):
        cmd = [
            sys.executable,
            "-c",
            WORKER,
            str(self.root / host),
            "run",
            "--name",
            name,
        ]
        if name != "local":
            cmd += [
                "--gang",
                str(self.root / name),
                "--gang-size",
                "2",
                "--gang-wait",
                "2",
                "--gang-tries",
                str(tries),
            ]
        marker = self.root / f"{name}.{host}"
        child = f"import time, pathlib; pathlib.Path({str(marker)!r}).touch(); {script}"
        env = os.environ.copy()
        env.pop("GPUQ_JOB", None)
        p = subprocess.Popen(cmd + ["--", sys.executable, "-c", child], env=env)

        def cleanup():
            if p.poll() is None:
                p.terminate()
                p.wait(5)

        self.addCleanup(cleanup)
        return p

    def snapshot(self, host):
        path = self.root / host / "queue.db"
        if not path.exists():
            return {}
        db = sqlite3.connect(path)
        try:
            return dict(db.execute("SELECT name,state FROM jobs"))
        except sqlite3.OperationalError:
            return {}
        finally:
            db.close()

    def until(self, ready):
        end = time.monotonic() + 5
        while not ready():
            if time.monotonic() > end:
                self.fail(f"Timed out: {self.snapshot('a')} {self.snapshot('b')}")
            time.sleep(0.02)

    def test_aged_opposite_arrival_order(self):
        (self.root / "aged").touch()
        self.test_opposite_arrival_order()

    def test_opposite_arrival_order(self):
        x = self.start("a", "red", "time.sleep(.1)")
        y = self.start("b", "blue", "time.sleep(.1)")
        self.until(
            lambda: (
                self.snapshot("a") == {"red": "waiting"}
                and self.snapshot("b") == {"blue": "waiting"}
            )
        )
        self.assertEqual(self.start("a", "local").wait(3), 0)
        peers = [self.start("b", "red"), self.start("a", "blue")]
        for p in [x, y, *peers]:
            self.assertEqual(p.wait(6), 0)
        for h in "ab":
            self.assertEqual(self.snapshot(h), {})
            for n in ["red", "blue"]:
                self.assertTrue((self.root / f"{n}.{h}").exists())

    def test_peer_loss_while_blocked(self):
        local = self.start("b", "local", "time.sleep(15)")
        self.until(lambda: (self.root / "local.b").exists())
        a = self.start("a", "red")
        b = self.start("b", "red")
        self.until(lambda: self.snapshot("b").get("red") == "waiting")
        self.assertEqual(self.start("a", "local").wait(2), 0)
        self.assertEqual(self.snapshot("a").get("red"), "waiting")
        b.kill()
        b.wait(3)
        self.assertEqual(a.wait(4), 130)
        self.assertFalse((self.root / "red.a").exists())
        self.assertEqual(self.snapshot("a"), {})
        self.assertIsNone(local.poll())

    def test_retry_limit_releases_gpu(self):
        (self.root / "b").mkdir(mode=0o700)
        (self.root / "b" / "busy").touch()
        a = self.start("a", "red", tries=2)
        b = self.start("b", "red", tries=2)
        self.until(lambda: self.snapshot("a").get("red") == "gathering")
        local = self.start("a", "local")
        self.assertEqual(local.wait(5), 0)
        self.assertEqual(a.wait(6), 130)
        self.assertEqual(b.wait(3), 130)
        self.assertEqual(self.snapshot("a"), {})
        self.assertFalse((self.root / "red.a").exists())

    def test_running_failure_stops_other_worker(self):
        a = self.start("a", "red", "time.sleep(15)")
        b = self.start("b", "red", "time.sleep(.4); raise SystemExit(17)")
        self.assertEqual(b.wait(5), 17)
        self.assertTrue((self.root / "red.a").exists())
        self.assertEqual(a.wait(4), 130)
        for h in "ab":
            self.assertEqual(self.snapshot(h), {})

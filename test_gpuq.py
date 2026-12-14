import concurrent.futures
import contextlib
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import gpuq

real_identity = gpuq.identity
IDS = [f"GPU-{n}" for n in range(8)]


class Queue(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enter_patch(patch.object(gpuq, "ROOT", self.root))
        self.enter_patch(patch.object(gpuq, "identity", return_value="test"))
        self.enter_patch(patch.object(gpuq, "POLL", 0.01))
        self.db = gpuq.connect()
        self.addCleanup(self.db.close)

    def enter_patch(self, p):
        p.start()
        self.addCleanup(p.stop)

    def submit(self, n):
        from argparse import Namespace

        return gpuq.enqueue(
            self.db, Namespace(gpus=n, name="test", clock="unlocked", watchdog=None)
        )

    def test_contention(self):
        keys = [self.submit(n) for n in (4, 4, 8, 1, 1, 2, 4)]

        def allocate(key):
            with contextlib.closing(gpuq.connect()) as db:
                return gpuq.reserve(db, key, IDS)

        with (
            patch.object(gpuq, "busy_devices", return_value=[]),
            concurrent.futures.ThreadPoolExecutor(7) as pool,
        ):
            tasks = [pool.submit(allocate, k) for k in reversed(keys)][::-1]
            try:
                a, b = [t.result(5) for t in tasks[:2]]
                self.assertEqual(set(a + b), set(IDS))
                self.db.execute("DELETE FROM jobs WHERE id=?", (keys[0],))
                time.sleep(0.08)
                self.assertFalse(any(t.done() for t in tasks[2:]))
                self.db.execute("DELETE FROM jobs WHERE id=?", (keys[1],))
                self.assertEqual(tasks[2].result(5), IDS)
                self.db.execute("DELETE FROM jobs WHERE id=?", (keys[2],))
                self.assertEqual([g for t in tasks[3:] for g in t.result(5)], IDS)
            finally:
                self.db.execute("UPDATE jobs SET cancel=1")

    def test_dead_owner(self):
        key = self.submit(2)
        self.submit(8)
        with patch.object(gpuq, "busy_devices", return_value=IDS[:1]):
            self.assertEqual(gpuq.reserve(self.db, key, IDS), IDS[1:3])
        with (
            patch.object(gpuq, "identity", real_identity),
            patch.object(
                Path,
                "read_text",
                side_effect=["boot", PermissionError, "boot", PermissionError],
            ),
        ):
            gpuq.sweep(self.db)
            self.assertEqual(
                [j["state"] for j in gpuq.rows(self.db)], ["starting", "queued"]
            )
        with patch.object(gpuq, "identity", return_value=None):
            gpuq.sweep(self.db)
        self.assertEqual(len(gpuq.rows(self.db)), 1)
        self.assertEqual(gpuq.job(self.db, key)["state"], "held")
        self.assertEqual(
            gpuq.candidates(self.db, self.submit(1), IDS), IDS[:1] + IDS[3:]
        )

    def test_partial_clock_reset(self):
        with patch.object(
            gpuq,
            "smi",
            side_effect=[
                RuntimeError("driver failed"),
                "Warning: persistence mode disabled",
            ],
        ) as driver:
            with self.assertRaisesRegex(RuntimeError, "GPU-0"):
                gpuq.clocks(IDS[:2], "unlocked")
            self.assertEqual(driver.call_count, 2)

    def test_missing_identity(self):
        with (
            patch.object(gpuq, "identity", return_value=None),
            self.assertRaisesRegex(RuntimeError, "identity"),
        ):
            self.submit(1)
        self.assertEqual(gpuq.rows(self.db), [])

    def test_recovery_rejects_unknown_clients(self):
        key = self.submit(1)
        self.db.execute("UPDATE jobs SET state='held', devices='GPU-0'")
        with (
            patch.object(gpuq, "inventory", return_value=IDS),
            patch.object(gpuq, "smi", return_value="[N/A]"),
            patch.object(gpuq, "clocks") as clocks,
        ):
            with self.assertRaisesRegex(RuntimeError, "identify"):
                gpuq.recover(self.db, key)
            clocks.assert_not_called()
        self.assertEqual(gpuq.job(self.db, key)["devices"], "GPU-0")

    @unittest.skipUnless(sys.platform == "linux", "Linux process supervision")
    def test_supervision(self):
        # Real process trees and SQLite, fake driver CLI only.
        smi = self.root / "nvidia-smi"
        smi.write_text("""#!/bin/sh
case "$1" in
  --query-gpu=uuid) printf 'GPU-0\\nGPU-1\\n' ;;
  --query-compute-apps=*) exit 0 ;;
  -i) echo "$2 $3" >> "$QROOT/clocks"
      if test -e "$QROOT/fail"; then exit 1; fi ;;
  *) exit 2 ;;
esac
""")
        smi.chmod(0o700)
        env = dict(
            os.environ, PATH=f"{self.root}:{os.environ['PATH']}", QROOT=str(self.root)
        )
        env.pop("GPUQ_JOB", None)
        cmd = [
            sys.executable,
            "-c",
            "import gpuq,sys,os; gpuq.ROOT=gpuq.Path(os.environ['QROOT']); gpuq.GRACE=0.2; sys.exit(gpuq.main())",
        ]

        def cli(*args):
            return subprocess.run(
                cmd + list(args), env=env, timeout=10, check=False
            ).returncode

        self.assertEqual(
            cli(
                "run",
                "-g",
                "2",
                "--clock",
                "1200",
                "--",
                "sh",
                "-c",
                'test "$CUDA_VISIBLE_DEVICES" = GPU-0,GPU-1 && exit 17',
            ),
            17,
        )
        self.assertEqual(
            (self.root / "clocks").read_text().splitlines(),
            [
                f"GPU-{i} {x}"
                for x in ("-rgc", "--lock-gpu-clocks=1200,1200", "-rgc")
                for i in (0, 1)
            ],
        )
        self.assertEqual(cli("run", "--watchdog", "1", "--", "sleep", "20"), 124)
        with subprocess.Popen(
            cmd
            + [
                "run",
                "--",
                "sh",
                "-c",
                "setsid sh -c 'echo $$ > \"$QROOT/pid\"; exec sleep 20' & wait",
            ],
            env=env,
        ) as proc:
            for _ in range(100):
                if (self.root / "pid").exists() and (
                    self.root / "pid"
                ).read_text().strip():
                    break
                time.sleep(0.05)
            pid = int((self.root / "pid").read_text())
            key = gpuq.rows(self.db)[0]["id"]
            self.assertEqual(cli("cancel", str(key)), 0)
            self.assertEqual(proc.wait(timeout=5), 130)
            self.assertFalse(Path(f"/proc/{pid}").exists())
        self.assertEqual(gpuq.rows(self.db), [])
        (self.root / "fail").touch()
        self.assertNotEqual(cli("run", "--clock", "1500", "--", "true"), 0)
        self.assertEqual(gpuq.rows(self.db), [])
        self.assertEqual(cli("run", "--", "true"), 0)
        (self.root / "fail").unlink()
        self.assertNotEqual(
            cli("run", "--clock", "unlocked", "--", "sh", "-c", 'touch "$QROOT/fail"'),
            0,
        )
        held = gpuq.rows(self.db)[0]
        self.assertEqual(held["state"], "held")
        (self.root / "fail").unlink()
        self.assertEqual(cli("recover", str(held["id"]), "--workers-gone"), 0)
        self.assertEqual(gpuq.rows(self.db), [])

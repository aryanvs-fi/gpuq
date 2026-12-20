import os
import subprocess
import sys
import time
import unittest
from pathlib import Path

import gpuq
from tests.support import QueueCase


class Supervision(QueueCase):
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

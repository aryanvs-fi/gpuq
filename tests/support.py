import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import gpuq

real_identity = gpuq.identity
IDS = [f"GPU-{n}" for n in range(8)]


class QueueCase(unittest.TestCase):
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

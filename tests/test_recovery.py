from pathlib import Path
from unittest.mock import patch

import gpuq
from tests.support import IDS, QueueCase, real_identity


class Recovery(QueueCase):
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

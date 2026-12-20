import concurrent.futures
import contextlib
import time
from unittest.mock import patch

import gpuq
from tests.support import IDS, QueueCase


class Scheduling(QueueCase):
    @patch.object(gpuq, "BACKFILL", 0)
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

    def test_backfill_and_cutoff(self):
        with patch.object(gpuq, "busy_devices", return_value=set()):
            active, large, *small = [self.submit(n) for n in [1, 8] + [1] * 8]
            self.assertEqual(gpuq.try_reserve(self.db, active, IDS), IDS[:1])
            for i in reversed(range(7)):
                self.assertEqual(gpuq.try_reserve(self.db, small[i], IDS), [IDS[i + 1]])
            self.assertIsNone(gpuq.try_reserve(self.db, small[-1], IDS))
            self.db.execute("DELETE FROM jobs WHERE id=?", (small[0],))
            self.db.execute("UPDATE jobs SET beat=beat-600 WHERE id=?", (large,))
            self.assertIsNone(gpuq.try_reserve(self.db, small[-1], IDS))
            self.db.execute("DELETE FROM jobs WHERE devices!=''")
            self.assertIsNone(gpuq.try_reserve(self.db, small[-1], IDS))
            self.assertEqual(gpuq.try_reserve(self.db, large, IDS), IDS)

    def test_external_client_and_older_groups(self):
        huge, first, second = [self.submit(n) for n in (8, 4, 3)]
        with patch.object(gpuq, "busy_devices", return_value={IDS[2]}):
            self.assertEqual(gpuq.try_reserve(self.db, second, IDS), IDS[5:])
            self.assertEqual(gpuq.try_reserve(self.db, first, IDS), IDS[:2] + IDS[3:5])
            self.assertIsNone(gpuq.try_reserve(self.db, huge, IDS))

    def test_crashed_gatherer_only_releases_untouched_devices(self):
        a, b = self.submit(4), self.submit(4)
        with patch.object(gpuq, "busy_devices", return_value=[]):
            gpuq.try_reserve(self.db, a, IDS, "gathering")
            gpuq.try_reserve(self.db, b, IDS)
        with patch.object(gpuq, "identity", return_value=None):
            gpuq.sweep(self.db)
        self.assertEqual(
            [(r["id"], r["state"]) for r in gpuq.rows(self.db)], [(b, "held")]
        )

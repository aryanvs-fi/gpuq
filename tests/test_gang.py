import os
from unittest.mock import patch

import gpuq
from tests.support import IDS, QueueCase


class Gang(QueueCase):
    def member(self, name, size=2):
        from argparse import Namespace

        args = Namespace(
            gang=self.root / "group", gang_size=size, gang_wait=0.15, gang_tries=2
        )
        with patch.object(gpuq.socket, "gethostname", return_value=name):
            return gpuq.Gang(args)

    def test_missing_member_never_reserves(self):
        with self.member("a") as a, patch.object(gpuq, "busy_devices") as driver:
            with self.assertRaisesRegex(RuntimeError, "Missing gang"):
                a.reserve(self.db, self.submit(8), IDS)
            driver.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "closed"), self.member("b"):
            self.fail()

    def test_no_stale_ready_after_supervisor_loss(self):
        with self.member("a") as a:
            with self.assertRaisesRegex(RuntimeError, "Duplicate"), self.member("a"):
                self.fail()
            with (
                self.assertRaisesRegex(RuntimeError, "size mismatch"),
                self.member("b", 3),
            ):
                self.fail()
            b = self.member("b").__enter__()
            self.ready(a, b)
            self.assertEqual(b.poll(1, "reserved")[0], "queue")
            b.guard.close()  # SIGKILL leaves the file but releases its lock
            self.assertEqual(a.poll(1, "reserved")[0], "cancel")

    def ready(self, a, b, attempt=1):
        self.assertEqual(a.poll(attempt, "available")[0], "probe")
        self.assertEqual(b.poll(attempt, "available")[0], "queue")

    def test_retry_invalidates_late_arrivals(self):
        with self.member("a") as a, self.member("b") as b:
            self.ready(a, b)
            self.assertEqual(a.poll(1, "reserved"), ("queue", 1))
            self.assertEqual(a.poll(1, expired=True), ("probe", 2))
            self.assertEqual(b.poll(1, "reserved"), ("probe", 2))
            self.ready(a, b, 2)
            self.assertEqual(a.poll(2, "reserved"), ("queue", 2))
            self.assertEqual(a.poll(2, expired=True)[0], "cancel")
            self.assertEqual(b.poll(2, "reserved")[0], "cancel")

    def test_both_barriers_and_exit(self):
        with self.member("a") as a, self.member("b") as b:
            self.ready(a, b)
            self.assertEqual(a.poll(1, "reserved")[0], "queue")
            self.assertEqual(b.poll(1, "reserved")[0], "prepare")
            self.assertEqual(a.poll(1, expired=True)[0], "prepare")
            self.assertEqual(a.poll(1, "armed")[0], "prepare")
            self.assertEqual(b.poll(1, "armed")[0], "go")
            self.assertTrue(a.live())
            b.finish(0)
            self.assertTrue(a.live())
            a.finish(0)

    def test_failure_cancels_peers(self):
        with self.member("a") as a, self.member("b") as b:
            self.ready(a, b)
            a.poll(1, "reserved")
            b.poll(1, "reserved")
            a.poll(1, "armed")
            b.finish(1)
            self.assertEqual(a.poll(1, "armed")[0], "cancel")

    def test_gang_failure_before_drain(self):
        from argparse import Namespace

        with self.member("a") as a, self.member("b") as b:
            self.ready(a, b)
            a.poll(1, "reserved")
            b.poll(1, "reserved")
            b.poll(1, "armed")
            a.current = 1
            key = self.submit(1)
            with (
                patch.object(gpuq.subprocess, "Popen") as start,
                patch.object(gpuq, "drain") as drain,
            ):
                start.return_value.poll.return_value = 17
                start.return_value.returncode = 17

                def check_peer(_):
                    self.assertEqual(b.poll(None)[0], "cancel")
                    self.assertEqual(gpuq.job(self.db, key)["state"], "running")

                drain.side_effect = check_peer
                args = Namespace(clock="inherit", command=["worker"])
                self.assertEqual(gpuq.launch(self.db, key, IDS[:1], args, a), 17)
                drain.assert_called_once()

    def test_clock_cleanup_failure_cancels_peers(self):
        from argparse import Namespace

        args = Namespace(clock="unlocked", name="test", watchdog=None, gpus=1)
        with self.member("b") as b:
            with (
                self.assertRaisesRegex(RuntimeError, "reset failed"),
                self.member("a") as a,
            ):
                self.ready(a, b)
                a.poll(1, "reserved")
                b.poll(1, "reserved")
                a.poll(1, "armed")
                b.poll(1, "armed")

                def reserve(db, key, ids):
                    db.execute(
                        "UPDATE jobs SET devices='GPU-0',state='starting' WHERE id=?",
                        (key,),
                    )
                    return ids[:1]

                with (
                    patch.object(a, "reserve", reserve),
                    patch.object(gpuq, "launch", return_value=0),
                    patch.object(
                        gpuq, "clocks", side_effect=[None, RuntimeError("reset failed")]
                    ),
                    patch.object(os, "waitpid", side_effect=ChildProcessError),
                ):
                    gpuq.execute(self.db, args, IDS, a)
            self.assertFalse(b.live())
            self.assertEqual(gpuq.rows(self.db)[0]["state"], "held")

    def test_aged_gang_stops_backfill_after_probe(self):
        with self.member("a") as a, self.member("b"):
            key = self.submit(8)
            self.db.execute(
                "UPDATE jobs SET state='waiting',beat=beat-601 WHERE id=?", (key,)
            )
            small = self.submit(1)

            def turnover(db, group, ids, state):
                self.assertEqual(gpuq.candidates(db, small, ids[1:]), [])
                return []

            with patch.object(gpuq, "try_reserve", side_effect=turnover) as claim:
                self.assertEqual(a.reserve(self.db, key, IDS), [])
                claim.assert_called_once()

    def test_later_host_protects_capacity_across_retries(self):
        with self.member("a") as a, self.member("b") as b:
            key = self.submit(6)
            self.db.execute(
                "UPDATE jobs SET state='waiting',beat=beat-601 WHERE id=?", (key,)
            )
            small = self.submit(2)
            refill = self.submit(1)
            leader = self.submit(6)
            self.db.execute("UPDATE jobs SET note='gang' WHERE id=?", (leader,))
            incoming = self.submit(6)
            self.db.execute(
                "UPDATE jobs SET note='gang follower' WHERE id=?", (incoming,)
            )
            self.ready(a, b)

            def observe(_):
                # B sees the new round before A reserves. Only two spare
                # devices may go to locals, even during the retry pause.
                self.assertFalse(b.eligible)
                self.assertEqual(len(gpuq.candidates(self.db, small, IDS)), 2)
                self.assertEqual(gpuq.candidates(self.db, refill, IDS), [])
                self.assertEqual(gpuq.candidates(self.db, leader, IDS), [])
                self.assertEqual(gpuq.candidates(self.db, incoming, IDS), IDS[2:])
                if b.current == 1 and a.poll(None)[1] == 1:
                    a.poll(1, "reserved")
                    a.poll(1, expired=True)
                elif b.current == 2:
                    self.db.execute("UPDATE jobs SET cancel=1 WHERE id=?", (key,))

            with patch.object(gpuq.time, "sleep", side_effect=observe) as pause:
                self.assertEqual(b.reserve(self.db, key, IDS), [])
                self.assertGreaterEqual(pause.call_count, 2)
            self.assertEqual(gpuq.candidates(self.db, refill, IDS), IDS[2:])

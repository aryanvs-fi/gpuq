#!/usr/bin/env python3
"""A cooperative queue for trusted Linux workers sharing NVIDIA GPUs."""

import argparse
import contextlib
import ctypes
import fcntl
import json
import os
import signal
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/var/tmp/gpuq")
POLL = 0.25
GRACE = 5
BACKFILL = 600
STOP = False


def smi(*args, pass_fds=()):
    p = subprocess.run(
        ["nvidia-smi", *args],
        capture_output=True,
        text=True,
        timeout=20,
        pass_fds=pass_fds,
        check=False,
        start_new_session=True,
    )
    if p.returncode:
        raise RuntimeError((p.stderr or p.stdout or "nvidia-smi failed").strip())
    return p.stdout.strip()


def busy_devices(ids):
    busy = set(
        smi("--query-compute-apps=gpu_uuid", "--format=csv,noheader").splitlines()
    )
    if not busy.issubset(ids):
        raise RuntimeError("Cannot identify active GPU processes")
    return busy


def inventory():
    ids = smi("--query-gpu=uuid", "--format=csv,noheader").splitlines()
    if (
        not ids
        or len(set(ids)) != len(ids)
        or not all(i.startswith("GPU-") for i in ids)
    ):
        raise RuntimeError("Expected distinct full NVIDIA GPUs")
    return ids


def clocks(ids, mode):
    errors = []
    for gpu in ids:
        try:
            # The helper inherits this lock. If its supervisor dies, a
            # recovery cannot finish until the old driver call exits.
            with (ROOT / f"{gpu}.clock").open("a") as guard:
                fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
                result = smi(
                    "-i",
                    gpu,
                    "-rgc"
                    if mode == "unlocked"
                    else f"--lock-gpu-clocks={mode},{mode}",
                    pass_fds=(guard.fileno(),),
                )
            if any(
                s in result.lower()
                for s in ("not supported", "permission", "failed", "error")
            ):
                raise RuntimeError(result)
        except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
            if mode != "unlocked":
                raise
            errors.append(f"{gpu} {exc}")
    if errors:
        raise RuntimeError("Clock reset failed on " + ", ".join(errors))


def identity(pid):
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] not in ("Z", "X"):
            return boot + ":" + fields[19]
    except (FileNotFoundError, ProcessLookupError):
        pass
    return None


def owner():
    value = identity(os.getpid())
    if not value:
        raise RuntimeError("Cannot establish supervisor identity")
    return value


@contextlib.contextmanager
def transaction(db):
    db.execute("BEGIN IMMEDIATE")
    with db:
        yield


def connect():
    ROOT.mkdir(mode=0o700, exist_ok=True)
    if (
        ROOT.is_symlink()
        or ROOT.stat().st_uid != os.geteuid()
        or ROOT.stat().st_mode & 0o077
    ):
        raise RuntimeError(f"{ROOT} must be private and owned by the queue user")
    db = sqlite3.connect(ROOT / "queue.db", timeout=30, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE IF NOT EXISTS jobs(
        id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, pid INTEGER, owner TEXT,
        count INTEGER, clock TEXT, state TEXT, devices TEXT DEFAULT '',
        cancel INTEGER DEFAULT 0, beat REAL, started REAL, watchdog INTEGER,
        note TEXT DEFAULT '')""")
    return db


def rows(db):
    return db.execute("SELECT * FROM jobs ORDER BY id").fetchall()


def sweep(db):
    for j in rows(db):
        try:
            if j["state"] == "held" or identity(j["pid"]) == j["owner"]:
                continue
        except PermissionError:
            # A restricted view of procfs cannot prove a supervisor died.
            continue
        if j["devices"] and j["state"] != "gathering":
            db.execute(
                "UPDATE jobs SET state='held',note='supervisor lost' WHERE id=?",
                (j["id"],),
            )
        else:
            db.execute("DELETE FROM jobs WHERE id=?", (j["id"],))


def job(db, key):
    row = db.execute("SELECT * FROM jobs WHERE id=?", (key,)).fetchone()
    if row is None:
        raise RuntimeError(f"No active job {key}")
    return row


def enqueue(db, args, state="queued"):
    with transaction(db):
        return db.execute(
            """INSERT INTO jobs(name,pid,owner,count,clock,state,beat,watchdog)
            VALUES(?,?,?,?,?,?,?,?)""",
            (
                args.name or Path(args.command[0]).name,
                os.getpid(),
                owner(),
                args.gpus,
                args.clock,
                state,
                time.monotonic(),
                args.watchdog,
            ),
        ).lastrowid


def candidates(db, key, ids):
    return plan(rows(db), key, ids)


def plan(snapshot, key, ids):
    taken = {g for row in snapshot for g in row["devices"].split()}
    free = [g for g in ids if g not in taken]
    now = time.monotonic()
    protected = 0
    for row in snapshot:
        if row["cancel"]:
            continue
        aged = now - row["beat"] >= BACKFILL
        if row["state"] == "waiting" and row["note"] == "gang" and aged:
            # Stop local refills even between rounds on later hosts. A gang
            # already acquiring in hostname order must still be able to pass
            # a waiting one, or opposite local arrival orders could deadlock.
            protected += row["count"]
            continue
        if row["state"] != "queued":
            continue
        follower = row["note"] == "gang follower"
        capacity = len(free) if follower else max(0, len(free) - protected)
        if row["id"] == key:
            return free[:capacity]
        if row["count"] <= capacity:
            del free[: row["count"]]
        elif aged:
            if follower or not protected:
                return []
            protected = len(free)
    return []


def try_reserve(db, key, ids, state="starting"):
    with transaction(db):
        sweep(db)
        j = job(db, key)
        if j["cancel"] or STOP:
            return []
        # Only poll the driver if some possible idle count would admit
        # this job. Outside clients may block an otherwise eligible elder.
        snapshot = rows(db)
        occupied = {g for row in snapshot for g in row["devices"].split()}
        free = [g for g in ids if g not in occupied]
        if not any(
            len(plan(snapshot, key, free[:n])) >= j["count"]
            for n in range(len(free), j["count"] - 1, -1)
        ):
            return None
    busy = busy_devices(ids)
    with transaction(db):
        free = candidates(db, key, [g for g in ids if g not in busy])
        if job(db, key)["cancel"] or STOP:
            return []
        if len(free) < j["count"]:
            return None
        chosen = free[: j["count"]]
        db.execute(
            "UPDATE jobs SET state=?,devices=? WHERE id=?",
            (state, " ".join(chosen), key),
        )
        return chosen


def reserve(db, key, ids):
    while not STOP:
        chosen = try_reserve(db, key, ids)
        if chosen is not None:
            return chosen
        time.sleep(POLL)
    return []


class Gang:
    """A single-use rendezvous on shared storage with coherent flock and rename."""

    def __init__(self, args):
        self.folder = args.gang
        self.size = args.gang_size
        self.wait = args.gang_wait
        self.tries = args.gang_tries
        self.host = socket.gethostname()
        self.path = self.folder / "state.json"
        self.finished = False

    @contextlib.contextmanager
    def update(self):
        # Never take this lock across SQLite, driver calls, sleeps or launch.
        with (self.folder / "lock").open("a") as lock:
            deadline = time.monotonic() + self.wait
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Gang lock timed out")
                    time.sleep(0.01)
            state = (
                json.loads(self.path.read_text())
                if self.path.exists()
                else {"size": self.size, "round": 1, "members": {}, "phase": "joining"}
            )
            old = json.dumps(state)
            yield state
            data = json.dumps(state)
            if data != old:
                tmp = self.folder / "state.tmp"
                tmp.write_text(data)
                tmp.replace(self.path)

    def __enter__(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        self.guard = None
        try:
            with self.update() as state:
                members = state["members"]
                if state["size"] != self.size or state["phase"] != "joining":
                    raise RuntimeError(
                        "Gang closed or size mismatch. Use a fresh directory"
                    )
                if self.host in members:
                    raise RuntimeError("Duplicate gang host")
                slot = len(members)
                self.guard = (self.folder / f"member.{slot}").open("x")
                fcntl.flock(self.guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
                members[self.host] = [slot, "waiting"]
                if len(members) == self.size:
                    state["phase"] = "probe"
            return self
        except BaseException:
            if self.guard:
                self.guard.close()
            raise

    def __exit__(self, *_):
        try:
            if not self.finished:
                self.finish(130)
        finally:
            self.guard.close()

    def finish(self, rc):
        with self.update() as state:
            if rc:
                state["phase"] = "cancel"
            state["members"][self.host][1] = "done"
        self.finished = True

    def poll(self, current, status=None, expired=False):
        with self.update() as state:
            members = state["members"]
            for name, (slot, stage) in members.items():
                if name == self.host or stage == "done":
                    continue
                # A marker alone survives SIGKILL. A live supervisor holds
                # this lock until it has recorded its exit.
                with (self.folder / f"member.{slot}").open("r+") as f:
                    try:
                        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    state["phase"] = "cancel"
                    break
            if current == state["round"] and state["phase"] != "cancel":
                if state["phase"] == "probe":
                    if status in ("available", "waiting"):
                        members[self.host][1] = status
                    if expired or all(m[1] == "available" for m in members.values()):
                        state["phase"] = "queue"
                elif (
                    expired
                    and status not in ("available", "waiting")
                    and state["phase"] == "queue"
                ):
                    if current >= self.tries:
                        state["phase"] = "cancel"
                    else:
                        state["phase"] = "probe"
                        state["round"] += 1
                        for member in members.values():
                            member[1] = "waiting"
                elif status in ("armed", "reserved"):
                    expected = {"reserved": "queue", "armed": "prepare"}[status]
                    if state["phase"] == expected:
                        members[self.host][1] = status
                        if all(m[1] == status for m in members.values()):
                            state["phase"] = "prepare" if status == "reserved" else "go"
            # Acquire in a global order, even if local job IDs disagree.
            # Later hosts stay outside the local queue until their turn.
            self.follower = self.host != min(members)
            self.eligible = all(
                name >= self.host or member[1] == "reserved"
                for name, member in members.items()
            )
            return state["phase"], state["round"]

    def live(self):
        return self.poll(None)[0] == "go"

    def arm(self, db, key):
        deadline = time.monotonic() + self.wait
        while not STOP and not job(db, key)["cancel"]:
            phase, _ = self.poll(self.current, "armed")
            if phase != "prepare":
                return phase == "go"
            if time.monotonic() >= deadline:
                raise RuntimeError("Gang clock preparation timed out")
            time.sleep(POLL)
        return False

    def reserve(self, db, key, ids):
        deadline = time.monotonic() + self.wait
        self.current = None
        chosen = None
        queued = False
        offer = None
        while not STOP and not job(db, key)["cancel"]:
            phase, attempt = self.poll(
                self.current,
                "reserved" if chosen else offer,
                (bool(chosen) or offer is not None) and time.monotonic() >= deadline,
            )
            if phase == "cancel":
                print(
                    "Gang canceled, lost a peer or exhausted retries", file=sys.stderr
                )
                return []
            if phase != "probe":
                offer = None
            if phase == "joining":
                if time.monotonic() >= deadline:
                    raise RuntimeError("Missing gang members")
            elif attempt != self.current:
                db.execute(
                    "UPDATE jobs SET state='waiting',devices='',note='gang' WHERE id=?",
                    (key,),
                )
                if self.current is not None:
                    print(
                        f"gpuq {key} released for gang retry {attempt}", file=sys.stderr
                    )
                    time.sleep(min(1, self.wait / 4))
                self.current = attempt
                chosen = None
                queued = False
                offer = None
                deadline = job(db, key)["beat"] + BACKFILL
            elif phase == "probe":
                # Advisory only. Keep every GPU usable while a peer is full.
                with transaction(db):
                    sweep(db)
                    used = {g for row in rows(db) for g in row["devices"].split()}
                    fits = len(set(ids) - used) >= job(db, key)["count"]
                offer = "available" if fits else "waiting"
            elif phase == "prepare":
                db.execute("UPDATE jobs SET state='starting' WHERE id=?", (key,))
                return chosen
            elif not chosen and self.eligible:
                if not queued:
                    db.execute(
                        "UPDATE jobs SET state='queued',note=? WHERE id=?",
                        ("gang follower" if self.follower else "gang", key),
                    )
                    queued = True
                chosen = try_reserve(db, key, ids, "gathering")
                if chosen == []:
                    return []
                if chosen:
                    deadline = time.monotonic() + self.wait
                    continue
            time.sleep(POLL)
        return []


def subreaper():
    # Adopt orphaned workers, including children that call setsid().
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        raise RuntimeError("Requires Linux pidfds and Python 3.10+")
    if ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise RuntimeError("Cannot adopt orphaned workers")
    Path("/proc/thread-self/children").read_text()
    os.close(os.pidfd_open(os.getpid()))


def drain(child):
    # After signaling the group, reap and signal adopted children until ECHILD.
    deadline = time.monotonic() + GRACE
    notified = {}
    # The unreaped session leader pins the PGID until waitpid below.
    leader = child.pid if child.returncode is None else None
    if leader:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGTERM)
            notified[child.pid] = deadline
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid:
            if pid == leader:
                leader = None
            notified.pop(pid, None)
            continue
        now = time.monotonic()
        if leader and now >= deadline:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(leader, signal.SIGKILL)
            leader = None
        for child_id in Path("/proc/thread-self/children").read_text().split():
            pid = int(child_id)
            # Give a newly adopted session its own grace period. Bound the
            # extension so a process that keeps forking cannot defer KILL.
            force = now >= notified.get(pid, deadline + GRACE)
            if pid in notified and not force:
                continue
            try:
                fd = os.pidfd_open(pid)
                try:
                    signal.pidfd_send_signal(
                        fd, signal.SIGKILL if force else signal.SIGTERM
                    )
                finally:
                    os.close(fd)
                notified[pid] = min(now + GRACE, deadline + GRACE)
            except ProcessLookupError:
                pass
        time.sleep(0.05)


def launch(db, key, ids, args, gang=None):
    if args.clock.isdigit():
        clocks(ids, args.clock)
    if gang and not gang.arm(db, key):
        return 130
    with transaction(db):
        if STOP or job(db, key)["cancel"]:
            return 130
        now = time.monotonic()
        db.execute(
            "UPDATE jobs SET state='running',started=?,beat=? WHERE id=?",
            (now, now, key),
        )
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(ids), GPUQ_JOB=str(key))
    print(
        f"gpuq {key} running on {env['CUDA_VISIBLE_DEVICES']}",
        file=sys.stderr,
        flush=True,
    )
    child = subprocess.Popen(args.command, env=env, start_new_session=True)
    try:
        while child.poll() is None:
            now = time.monotonic()
            j = job(db, key)
            if STOP or j["cancel"] or (gang and not gang.live()):
                return 130
            if j["watchdog"] and now - j["beat"] >= j["watchdog"]:
                print(f"gpuq {key} missed progress heartbeat", file=sys.stderr)
                return 124
            time.sleep(POLL)
        return child.returncode if child.returncode >= 0 else 128 - child.returncode
    finally:
        # A stuck descendant can delay local cleanup indefinitely. Let
        # peers start draining as soon as the command fails or is canceled.
        try:
            if gang and child.returncode != 0:
                gang.finish(130)
        finally:
            drain(child)
            child.poll()


def run(db, args):
    if "GPUQ_JOB" in os.environ:
        raise RuntimeError(
            "Nested reservations can deadlock. Request all GPUs together."
        )
    subreaper()
    ids = inventory()
    if args.gpus > len(ids):
        raise RuntimeError(f"Only {len(ids)} GPUs on this node")
    if args.gang:
        with Gang(args) as gang:
            return execute(db, args, ids, gang)
    return execute(db, args, ids)


def execute(db, args, ids, gang=None):
    key = enqueue(db, args, "waiting" if gang else "queued")
    try:
        print(f"gpuq {key} queued", file=sys.stderr, flush=True)
        chosen = gang.reserve(db, key, ids) if gang else reserve(db, key, ids)
        if not chosen:
            return 130
        manage = args.clock != "inherit"
        if manage:
            # Establish reset capability before attempting a lock. At this
            # point we have neither set a lock nor started a workload.
            try:
                clocks(chosen, "unlocked")
            except (RuntimeError, OSError, subprocess.SubprocessError):
                db.execute("DELETE FROM jobs WHERE id=?", (key,))
                raise
        try:
            rc = launch(db, key, chosen, args, gang)
        finally:
            # Never reset devices while any worker might still be alive.
            try:
                os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                if manage:
                    clocks(chosen, "unlocked")
                db.execute("DELETE FROM jobs WHERE id=?", (key,))
            else:
                raise RuntimeError("Worker cleanup incomplete, reservation held")
        if gang and not gang.finished:
            gang.finish(rc)
        return rc
    finally:
        # No clocks or children exist in gathering.
        # Any exception during cleanup leaves a durable reservation.
        with transaction(db):
            db.execute(
                "DELETE FROM jobs WHERE id=? AND (devices='' OR state='gathering')",
                (key,),
            )
            db.execute(
                "UPDATE jobs SET state='held',note='cleanup failed' WHERE id=?", (key,)
            )


def recover(db, key):
    with transaction(db):
        sweep(db)
        j = job(db, key)
        if j["state"] != "held":
            raise RuntimeError("Only held jobs can be recovered")
        db.execute(
            "UPDATE jobs SET state='cleaning',pid=?,owner=? WHERE id=?",
            (os.getpid(), owner(), key),
        )
    ids = j["devices"].split()
    available = inventory()
    if not set(ids) <= set(available) or busy_devices(available) & set(ids):
        raise RuntimeError("GPUs missing or busy")
    if j["clock"] != "inherit":
        clocks(ids, "unlocked")
    db.execute("DELETE FROM jobs WHERE id=?", (key,))


def control(db, args):
    with transaction(db):
        sweep(db)
        if args.action == "status":
            snapshot = rows(db)
        elif args.action == "beat":
            key = os.environ.get("GPUQ_JOB")
            if not key or job(db, key)["state"] != "running":
                raise RuntimeError("Call beat inside a running job")
            db.execute("UPDATE jobs SET beat=? WHERE id=?", (time.monotonic(), key))
        elif args.action == "cancel":
            if job(db, args.id)["state"] == "held":
                raise RuntimeError("Inspect the workers before using recover")
            db.execute("UPDATE jobs SET cancel=1 WHERE id=?", (args.id,))

    if args.action == "status":
        print("ID STATE GPUS CLOCK AGE BEAT NAME DEVICES")
        for j in snapshot:
            now = time.monotonic()
            active = j["started"] and j["state"] != "held"
            age = f"{int(now - j['started'])}s" if active else "-"
            if j["state"] in ("waiting", "queued", "gathering"):
                age = f"{int(now - j['beat'])}s"
            beat = f"{int(now - j['beat'])}s" if j["watchdog"] and active else "-"
            state = "canceling" if j["cancel"] and j["state"] != "held" else j["state"]
            print(
                j["id"],
                state,
                j["count"],
                j["clock"],
                age,
                beat,
                j["name"],
                ",".join(g[:12] for g in j["devices"].split()),
                j["note"],
            )


def positive(value):
    number = int(value)
    if not 0 < number <= 2**31 - 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def stop(*_):
    global STOP
    STOP = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    start = commands.add_parser("run")
    start.add_argument("-g", "--gpus", type=positive, default=1)
    start.add_argument("--name")
    start.add_argument(
        "--clock",
        default="inherit",
        type=lambda x: x if x in ("unlocked", "inherit") else str(positive(x)),
    )
    start.add_argument("--watchdog", type=positive, metavar="SECONDS")
    start.add_argument("--gang", type=Path, metavar="SHARED_DIR")
    start.add_argument("--gang-size", type=positive, metavar="NODES")
    start.add_argument("--gang-wait", type=positive, default=120, metavar="SECONDS")
    start.add_argument("--gang-tries", type=positive, default=10)
    start.add_argument("command", nargs=argparse.REMAINDER)
    commands.add_parser("status")
    commands.add_parser("beat")
    commands.add_parser("cancel").add_argument("id", type=positive)
    repair = commands.add_parser("recover")
    repair.add_argument("id", type=positive)
    repair.add_argument("--workers-gone", action="store_true", required=True)
    args = parser.parse_args()
    if args.action == "run":
        if args.command[:1] == ["--"]:
            args.command.pop(0)
        if not args.command:
            parser.error("Expected a command after --")
        if (args.gang is None) != (args.gang_size is None):
            parser.error("--gang and --gang-size go together")
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, stop)
    with contextlib.closing(connect()) as db:
        if args.action == "run":
            return run(db, args)
        if args.action == "recover":
            return recover(db, args.id)
        return control(db, args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, sqlite3.Error, subprocess.SubprocessError) as exc:
        sys.exit(f"gpuq: {exc}")

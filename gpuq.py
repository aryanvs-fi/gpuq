#!/usr/bin/env python3
"""A single-host queue for trusted Linux workers sharing NVIDIA GPUs."""

import argparse
import contextlib
import ctypes
import fcntl
import os
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/var/tmp/gpuq")
POLL = 0.25
GRACE = 5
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
        if j["devices"]:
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


def enqueue(db, args):
    with transaction(db):
        return db.execute(
            """INSERT INTO jobs(name,pid,owner,count,clock,state,beat,watchdog)
            VALUES(?,?,?,?,?,'queued',?,?)""",
            (
                args.name or Path(args.command[0]).name,
                os.getpid(),
                owner(),
                args.gpus,
                args.clock,
                time.monotonic(),
                args.watchdog,
            ),
        ).lastrowid


def candidates(db, key, ids):
    available = dict.fromkeys(ids)
    first = None
    for j in rows(db):
        if j["state"] == "queued" and not j["cancel"] and first is None:
            first = j["id"]
        for gpu in j["devices"].split():
            available.pop(gpu, None)
    return list(available) if first == key else []


def reserve(db, key, ids):
    # Only the head polls the driver. Never hold the writer lock during I/O.
    while not STOP:
        with transaction(db):
            sweep(db)
            j = job(db, key)
            if j["cancel"]:
                return []
            ready = len(candidates(db, key, ids)) >= j["count"]
        if ready:
            busy = busy_devices(ids)
            with transaction(db):
                available = [g for g in candidates(db, key, ids) if g not in busy]
                if (
                    len(available) >= j["count"]
                    and not job(db, key)["cancel"]
                    and not STOP
                ):
                    chosen = available[: j["count"]]
                    db.execute(
                        "UPDATE jobs SET state='starting',devices=? WHERE id=?",
                        (" ".join(chosen), key),
                    )
                    return chosen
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


def launch(db, key, ids, args):
    if args.clock.isdigit():
        clocks(ids, args.clock)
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
            if STOP or j["cancel"]:
                return 130
            if j["watchdog"] and now - j["beat"] >= j["watchdog"]:
                print(f"gpuq {key} missed progress heartbeat", file=sys.stderr)
                return 124
            time.sleep(POLL)
        return child.returncode if child.returncode >= 0 else 128 - child.returncode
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
    key = enqueue(db, args)
    try:
        print(f"gpuq {key} queued", file=sys.stderr, flush=True)
        chosen = reserve(db, key, ids)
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
            return launch(db, key, chosen, args)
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
    finally:
        # Any exception during cleanup leaves a durable reservation.
        with transaction(db):
            db.execute("DELETE FROM jobs WHERE id=? AND devices=''", (key,))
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

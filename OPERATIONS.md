# Operating gpuq

Jobs run in a new session without a controlling terminal. Use Linux with Python 3.10+, pidfds, procfs, full NVIDIA GPUs and nvidia-smi. Explicit clock modes require driver permission. They first reset clocks to verify access and fail before launch if denied. Default jobs leave clocks untouched. Use a dedicated node with unlocked clocks at handoff. Use supported graphics clock values in MHz. A clock request is a driver setting, not a guarantee against power or thermal throttling.

Each node schedules independently. Connect to the chosen node and run there. All agents on that node must share one trusted Unix user, PID namespace, GPU inventory and local /var/tmp/gpuq directory. Keep the queue database in place. Do not put it on a network filesystem or run competing schedulers in other containers. Jobs cannot span nodes.

## Ownership

Each command supervises its own workload. SQLite serializes whole-group reservations by GPU UUID. Only the oldest waiting request can acquire devices, so smaller jobs cannot continually bypass a large job. A stopped queue head can block the line. Cancel it by ID. Avoid nested submissions and dependencies on other queued jobs.

The queue skips devices with visible compute clients. The driver check cannot prevent an outside process from starting later. GPU visibility is cooperative. Never override the mask, launch through a separate service, or change clocks outside gpuq. Use device cgroups for untrusted workloads. Allocate separate rendezvous ports for simultaneous distributed jobs.

## Progress

No runtime limit applies. Use `gpuq run --watchdog 600 -- python train.py` to require a progress signal at least every 600 seconds, including startup. Call `gpuq beat` from the job after useful progress, for example a completed step. A background timer would hide a deadlock. The watchdog exits with 124. Without it, inspect the logs and use `gpuq cancel ID` for a stuck job.

Cancellation sends TERM and escalates to KILL after five seconds. Detached descendants adopted late can receive up to five extra seconds. The supervisor waits for descendants, including detached workers, before resetting clocks. Uninterruptible processes can delay cleanup. Keep the supervisor alive until it finishes. Use tmux if you need to disconnect.

## Recovery

A dead waiter is removed automatically. Lost supervisors and failed cleanup leave devices held. Check `gpuq status`, inspect the process tree and GPU clients, stop any surviving workers from that job and fix driver errors. Only then run `gpuq recover ID --workers-gone`. An empty nvidia-smi listing alone cannot rule out a worker that has yet to initialize CUDA. Recovery checks for active compute clients and resets managed clocks before releasing the reservation.

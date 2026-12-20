# Operating gpuq

Jobs run in a new session without a controlling terminal. Use Linux with Python 3.10+, pidfds, procfs, full NVIDIA GPUs and nvidia-smi. Explicit clock modes require driver permission. They first reset clocks to verify access and fail before launch if denied. Default jobs leave clocks untouched. Use a dedicated node with unlocked clocks at handoff. Use supported graphics clock values in MHz. A clock request is a driver setting, not a guarantee against power or thermal throttling.

Each node schedules independently. Connect to the chosen node and run there. All agents on that node must share one trusted Unix user, PID namespace, GPU inventory and local /var/tmp/gpuq directory. Keep the queue database in place. Do not put it on a network filesystem or run competing schedulers in other containers. Use a gang to coordinate across nodes.

## Ownership

Each command supervises its own workload. SQLite serializes whole-group reservations by GPU UUID. The scheduler walks requests in order, setting aside capacity for each older request that fits. A queued request can be bypassed for 600 seconds from submission. After that, no newer job can pass it while it is queued. After 600 seconds, a registered gang also protects its requested capacity from newer single-node jobs on later hosts, including between retries. Only gangs already holding GPUs on an earlier host can use that capacity to avoid a circular wait. Already running jobs keep their GPUs until they finish. This bounds bypass time, not start time. A stopped queue head can block the line. Cancel it by ID. Avoid nested submissions and dependencies on other queued jobs.

The queue skips devices with visible compute clients. The driver check cannot prevent an outside process from starting later. GPU visibility is cooperative. Never override the mask, launch through a separate service, or change clocks outside gpuq. Use device cgroups for untrusted workloads. Allocate separate rendezvous ports for simultaneous distributed jobs.

## Multi-node jobs

Use one supervisor per distinct hostname and a **new, private, empty directory per launch** on a shared POSIX filesystem. All nodes must see the same directory, coherent cross-host `flock` locks and atomic rename. Avoid object stores and mounts with local-only locks. Never delete or reuse a live rendezvous. Keep each SQLite queue on its own node. Upgrade every participating node first.

Run the README command on each host with the same size, directory and timing settings. Set ranks, ports and training rendezvous in your launcher. The gang coordinates reservations only. Each host can request a different GPU count.

1. Members wait up to `--gang-wait` (120 seconds by default) for all supervisors to join without reserving GPUs. Duplicate hosts and closed groups are rejected.
2. Members check local queue capacity without holding GPUs. When all have room, or after 10 minutes to prevent indefinite bypass, they begin acquisition. The driver and queue are checked again at reservation time.
3. Hosts enter their local queues in hostname order to avoid circular waits. While no GPUs are reserved, normal queue waits have no limit. Once the first member reserves, the others have one wait interval to gather. On timeout all members release, retain their IDs and retry after a short pause. Retries preserve the original submission time. After `--gang-tries` (10 attempts by default) the group fails.
4. All hosts must reserve before changing clocks. All must finish clock setup before launch. A peer failing after this barrier can still leave another command running briefly. Cancellation, a nonzero exit or loss of a member lock stops remaining supervisors on their next check. Successful early exits are allowed. Use the progress watchdog for a live but hung worker. A filesystem outage or a suspended supervisor can delay detection and cleanup. Failure to acquire the shared state lock within the wait interval aborts the local command.

A dead supervisor in `gathering` has touched neither clocks nor workers. Its local reservation is removed automatically. After clock setup can begin, the normal held-device recovery rules apply. Leave the directory intact until all launchers exit.

## Progress

No runtime limit applies. Use `gpuq run --watchdog 600 -- python train.py` to require a progress signal at least every 600 seconds, including startup. Call `gpuq beat` from the job after useful progress, for example a completed step. A background timer would hide a deadlock. The watchdog exits with 124. Without it, inspect the logs and use `gpuq cancel ID` for a stuck job.

Cancellation sends TERM and escalates to KILL after five seconds. Detached descendants adopted late can receive up to five extra seconds. The supervisor waits for descendants, including detached workers, before resetting clocks. Uninterruptible processes can delay cleanup. Keep the supervisor alive until it finishes. Use tmux if you need to disconnect.

## Recovery

A dead waiter is removed automatically. Lost supervisors and failed cleanup leave devices held. Check `gpuq status`, inspect the process tree and GPU clients, stop any surviving workers from that job and fix driver errors. Only then run `gpuq recover ID --workers-gone`. An empty nvidia-smi listing alone cannot rule out a worker that has yet to initialize CUDA. Recovery checks for active compute clients and resets managed clocks before releasing the reservation.

## Testing

From the repository root, run `python3 -m unittest discover -s tests -v`. The tests simulate GPU inventory and use temporary queue directories. Linux runs the full process supervision suite. The gang tests use separate local subprocesses, so validate locking on the actual shared mount before deploying.

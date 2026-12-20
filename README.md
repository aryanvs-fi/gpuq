# gpuq

Run a command on the next available GPUs. Install once on each Linux node.

```sh
install -m 755 gpuq.py /usr/local/bin/gpuq
gpuq run -g 4 -- python train.py
gpuq run -g 4 --clock 1500 -- python bench.py
gpuq status
gpuq cancel 12
```

Run non-interactive workloads in separate shells. Each job gets all its GPUs together. Smaller jobs can pass a blocked request for its first 10 minutes. Jobs inherit clocks by default. Use `--clock unlocked` or a MHz value to manage clocks and reset them on exit.

Every agent must use gpuq on the same host and respect `CUDA_VISIBLE_DEVICES`. Use local device numbers starting at zero. Keep the command in the foreground.

For distributed jobs, run one command per node with the same fresh directory on shared storage. [Check filesystem requirements first](docs/operations.md#multi-node-jobs).

```sh
gpuq run -g 8 --gang /shared/gangs/run-7 --gang-size 4 -- ./train.sh
```

[Requirements, hang detection and recovery](docs/operations.md)

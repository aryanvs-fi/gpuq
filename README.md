# gpuq

Run a command on the next available GPUs. Install once on each Linux node.

```sh
install -m 755 gpuq.py /usr/local/bin/gpuq
gpuq run -g 4 -- python train.py
gpuq run -g 4 --clock 1500 -- python bench.py
gpuq status
gpuq cancel 12
```

Run non-interactive workloads in separate shells. Requests start in order as whole groups. Two four-GPU jobs fit on an eight-GPU node. Jobs inherit clocks by default. Use `--clock unlocked` or a MHz value to manage clocks and reset them on exit.

Every agent must use gpuq on the same host and respect `CUDA_VISIBLE_DEVICES`. Use local device numbers starting at zero. Keep the command in the foreground.

[Requirements, hang detection and recovery](OPERATIONS.md)

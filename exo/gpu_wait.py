"""Wait until the shared GPU has >= min_free_mb free. Never touches other processes."""
import subprocess
import time


def free_mb():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True)
    return int(out.strip().splitlines()[0])


def wait_gpu(min_free_mb=3072, poll_s=60):
    while True:
        f = free_mb()
        if f >= min_free_mb:
            print(f"[gpu_wait] free={f}MB >= {min_free_mb}MB, starting", flush=True)
            return f
        print(f"[gpu_wait] free={f}MB < {min_free_mb}MB, waiting {poll_s}s", flush=True)
        time.sleep(poll_s)

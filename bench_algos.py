"""
Correctness checks and timing sweeps for the algorithms in algorithms.py.

  python bench_algos.py check                    # test every algorithm with 2, 4, 8 ranks
  python bench_algos.py check --algos ring binomial_tree
  python bench_algos.py run                      # timing sweep -> results.csv
  python bench_algos.py run --max-size 16MB --reps 5   # shorter sweep
  python plots.py                                # four plots from results.csv

Sizes are the message size m: the total gathered data for AllGather (each rank starts
with m/n bytes) and the full message for Broadcast. Data is float32 (4 bytes/element).
Completion time of one run = the time of the SLOWEST rank; the CSV stores the median
over --reps runs, after --warmup untimed runs.
"""
import argparse
import csv
import os
import socket
import statistics
import sys
import time
from datetime import timedelta

# One math-library thread per rank. These must be set before torch is imported:
# otherwise every rank starts one thread per core (64 on a large machine), which can
# exceed a shared machine's per-user limit and fail with "pthread_create failed".
# The rank processes inherit these settings.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import algorithms as A

FUNCS = {**{("allgather", k): f for k, f in A.ALLGATHER.items()},
         **{("broadcast", k): f for k, f in A.BROADCAST.items()}}
CSV_FIELDS = ["collective", "algorithm", "ranks", "size_bytes", "actual_bytes",
              "median_s", "min_s", "reps"]
TIMEOUT_S = 60  # a deadlocked send/recv turns into an error after this long


# ---------------------------------------------------------------- helpers

def parse_size(text):
    text = text.strip().upper()
    for unit, mult in (("GB", 2**30), ("MB", 2**20), ("KB", 2**10), ("B", 1)):
        if text.endswith(unit):
            return int(float(text[: -len(unit)]) * mult)
    return int(text)


def fmt_size(b):
    for unit, mult in (("GB", 2**30), ("MB", 2**20), ("KB", 2**10)):
        if b >= mult and b % mult == 0:
            return f"{b // mult}{unit}"
    return f"{b}B"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def bcast_expected(numel):
    return torch.arange(numel, dtype=torch.float32) % 1009


def make_input(coll, rank, n, m):
    """Returns (tensor to pass in, actual message size in bytes)."""
    if coll == "allgather":
        elems = max(1, m // (4 * n))
        return torch.full((elems,), float(rank)), 4 * elems * n
    elems = max(1, m // 4)
    buf = bcast_expected(elems) if rank == 0 else torch.zeros(elems)
    return buf, 4 * elems


def is_correct(coll, x, result, n):
    if coll == "allgather":
        if not isinstance(result, torch.Tensor) or result.shape != (n, x.numel()):
            return False
        want = torch.arange(n, dtype=torch.float32).unsqueeze(1).expand(n, x.numel())
        return torch.equal(result, want)
    return torch.equal(x, bcast_expected(x.numel()))  # broadcast fills x in place


def all_ranks_true(flag):
    t = torch.tensor([1 if flag else 0])
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return bool(t.item())


# ---------------------------------------------------------------- one process

def worker(rank, n, port, mode, algos, sizes, reps, warmup, out_path):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=n,
                            timeout=timedelta(seconds=TIMEOUT_S))
    torch.set_num_threads(1)  # leave the CPU cores to the ranks themselves
    try:
        for coll, name in algos:
            if name in A.POWER_OF_TWO_ONLY and n & (n - 1):
                if rank == 0:
                    print(f"  {coll:9s} {name:18s} n={n:<3d} skipped (needs a power of 2)")
                continue
            fn = FUNCS[(coll, name)]
            for m in sizes:
                times, ok, actual = [], True, m
                for i in range(warmup + reps if mode == "run" else 1):
                    x, actual = make_input(coll, rank, n, m)
                    dist.barrier()
                    t0 = time.perf_counter()
                    try:
                        result = fn(x, rank, n)
                    except NotImplementedError:
                        result = NotImplemented
                    dt = time.perf_counter() - t0
                    if result is NotImplemented:
                        break
                    if i == 0:
                        ok = all_ranks_true(is_correct(coll, x, result, n))
                    slowest = torch.tensor([dt], dtype=torch.float64)
                    dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
                    if i >= warmup:
                        times.append(slowest.item())
                if result is NotImplemented:
                    if rank == 0:
                        print(f"  {coll:9s} {name:18s} n={n:<3d} not implemented yet")
                    break
                if rank == 0:
                    status = "PASS" if ok else "FAIL (wrong data)"
                    line = f"  {coll:9s} {name:18s} n={n:<3d} m={fmt_size(m):>6s}  {status}"
                    if mode == "run":
                        med = statistics.median(times)
                        line += f"  median {med * 1e3:9.3f} ms"
                        with open(out_path, "a", newline="") as f:
                            csv.writer(f).writerow([coll, name, n, m, actual, med,
                                                    min(times), len(times)])
                    print(line, flush=True)
    finally:
        dist.destroy_process_group()


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["check", "run"])
    p.add_argument("--algos", nargs="*", help="algorithm names (default: all)")
    p.add_argument("--ranks", nargs="*", type=int, default=[2, 4, 8])
    p.add_argument("--min-size", default="1KB")
    p.add_argument("--max-size", default="64MB")
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--out", default="results.csv")
    args = p.parse_args()

    algos = [k for k in FUNCS if args.algos is None or k[1] in args.algos]
    unknown = set(args.algos or []) - {k[1] for k in FUNCS}
    if unknown or not algos:
        sys.exit(f"Unknown algorithm(s): {sorted(unknown)}. Choose from {[k[1] for k in FUNCS]}")

    if args.mode == "check":
        sizes = [parse_size(s) for s in ("1KB", "64KB", "1MB")]
    else:
        lo, hi = parse_size(args.min_size), parse_size(args.max_size)
        sizes, m = [], lo
        while m <= hi:
            sizes.append(m)
            m *= 4  # 1KB, 4KB, 16KB, ... 64MB
        with open(args.out, "w", newline="") as f:
            csv.writer(f).writerow(CSV_FIELDS)

    # Hide PyTorch's harmless C++ connection warnings; errors are still shown.
    os.environ.setdefault("TORCH_CPP_LOG_LEVEL", "ERROR")
    # Make gloo talk over the loopback interface (avoids hostname problems on laptops).
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    elif sys.platform.startswith("linux"):
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    elif sys.platform == "win32":
        os.environ.setdefault("USE_LIBUV", "0")

    cores = os.cpu_count() or 1
    crashed = []
    for n in args.ranks:
        note = f"  (more ranks than your {cores} cores: timings will be noisy)" if n > cores else ""
        print(f"--- {n} ranks{note}", flush=True)
        # One group of processes per algorithm, so a crash only loses that algorithm's
        # remaining sizes; results already printed are already saved in the CSV.
        for algo in algos:
            try:
                mp.spawn(worker, nprocs=n, join=True,
                         args=(n, free_port(), args.mode, [algo], sizes,
                               args.reps, args.warmup, args.out))
            except Exception as e:
                crashed.append(f"{algo[1]} with {n} ranks")
                print(f"  {algo[0]:9s} {algo[1]:18s} n={n:<3d} CRASHED ({type(e).__name__}); "
                      f"sizes after the last one listed are missing. Continuing.", flush=True)
    if crashed:
        print(f"\nCrashed: {', '.join(crashed)}. The real error is in the traceback above.\n"
              f"- 'Timed out': some rank waited {TIMEOUT_S} s for a message nobody sent. "
              f"Check that every send has a matching receive (same partner, step and size).\n"
              f"- 'Unexpected opcode' (macOS): a bug in gloo's macOS transport with large "
              f"messages, not in your code. Rerun with a smaller --max-size.")
    if args.mode == "run":
        print(f"\nSaved {args.out}. Next: python plots.py")
    sys.exit(1 if crashed else 0)


if __name__ == "__main__":
    main()
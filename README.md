# Homework 5 - Collective Communication Algorithms

## The collectives

| Collective | Before | After |
|---|---|---|
| **AllGather** | Rank *i* has block *i* | Every rank has all *n* blocks |
| **Broadcast** | The root (rank 0) has the full message | Every rank has the full message |

## Algorithms

| Collective | Algorithm | Function | Steps | Cost (α-β model) |
|---|---|---|---|---|
| AllGather | Ring | `allgather_ring` | n − 1 | (n−1)α + ((n−1)/n)·mβ |
| AllGather | Recursive doubling (distance halving) | `allgather_recursive_doubling` | log₂ n | log₂ n·α + ((n−1)/n)·mβ |
| AllGather | Swing | `allgather_swing` | log₂ n | log₂ n·α + ((n−1)/n)·mβ |
| Broadcast | Binary tree | `bcast_binary_tree` | ≈ 2·log₂ n | ≈ 2·log₂ n·(α + mβ) |
| Broadcast | Binomial tree | `bcast_binomial_tree` | ⌈log₂ n⌉ | ⌈log₂ n⌉·(α + mβ) |

- *n* = number of ranks
- *m* = message size: the total gathered data for AllGather, the full message for Broadcast
- α = fixed cost per message (latency)
- β = time per byte (1 / bandwidth)

Recursive doubling and Swing require *n* to be a power of 2.

## Files

| File | Purpose |
|---|---|
| `algorithms.py` | The five algorithms |
| ` bench_algos.py` | Correctness checks and timing sweeps |
| `plot.py` | Plots from `results.csv` |

## Setup

```
conda create -n cs422 python=3.12 -y
conda activate cs422
pip install torch --index-url https://download.pytorch.org/whl/cpu   # on macOS: pip install torch
pip install matplotlib
```

## Usage

```
python  bench_algos.py check                          # correctness test with 2, 4 and 8 ranks
python  bench_algos.py check --algos swing            # test a single algorithm
python  bench_algos.py run                            # timing sweep, 1 KB to 64 MB -> results.csv
python  bench_algos.py run --max-size 16MB --reps 5   # shorter sweep
python plots.py                                       # writes the four plots
```

Each data point is the median of several runs. The time of one run is the time of the slowest rank, because a collective is complete only when every rank has finished.
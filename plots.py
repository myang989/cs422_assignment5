"""
Four plots from results.csv (made by `python bench_algos.py run`):

  allgather_vs_size.png   allgather_vs_ranks.png
  broadcast_vs_size.png   broadcast_vs_ranks.png

  python plots.py                          # defaults: largest rank count; smallest and largest size
  python plots.py --ranks 8 --sizes 4KB 16MB

The "vs ranks" plots have two panels, a small and a large message, because the
alpha-beta model predicts different behaviour in the two regimes.
"""
import argparse
import csv
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogFormatter, NullLocator

from bench_algos import fmt_size, parse_size

MARKERS = ["o", "s", "^", "D", "v"]
PLAIN = FuncFormatter(lambda v, _: f"{v:g}")  # 0.5, 2, 10 instead of 5x10^-1


def plain_log_y(ax):
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(PLAIN)
    # label in-between ticks only when the axis covers less than about one power of 10
    ax.yaxis.set_minor_formatter(LogFormatter(labelOnlyBase=False, minor_thresholds=(1, 0.4)))


def load(path):
    data = defaultdict(dict)  # (collective, algorithm) -> {(ranks, size): median seconds}
    with open(path) as f:
        for row in csv.DictReader(f):
            key = (row["collective"], row["algorithm"])
            data[key][(int(row["ranks"]), int(row["size_bytes"]))] = float(row["median_s"])
    return data


def plot_vs_size(data, coll, n, fname):
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    sizes_seen = set()
    for i, ((c, algo), pts) in enumerate(sorted(data.items())):
        if c != coll:
            continue
        xs = sorted(s for (r, s) in pts if r == n)
        if not xs:
            continue
        sizes_seen.update(xs)
        ax.plot(xs, [pts[(n, s)] * 1e3 for s in xs], marker=MARKERS[i % 5], label=algo)
    ticks = sorted(sizes_seen)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks, [fmt_size(t) for t in ticks], rotation=45)
    ax.xaxis.set_minor_locator(NullLocator())
    plain_log_y(ax)
    ax.set_xlabel("Message size m")
    ax.set_ylabel("Completion time (ms, log scale)")
    ax.set_title(f"{coll.capitalize()}: time vs message size ({n} ranks)")
    ax.grid(True, which="major", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    print("wrote", fname)


def plot_vs_ranks(data, coll, sizes, fname):
    fig, axes = plt.subplots(1, len(sizes), figsize=(5.5 * len(sizes), 4.5), squeeze=False)
    for ax, m in zip(axes[0], sizes):
        ranks_seen = set()
        for i, ((c, algo), pts) in enumerate(sorted(data.items())):
            if c != coll:
                continue
            xs = sorted(r for (r, s) in pts if s == m)
            if not xs:
                continue
            ranks_seen.update(xs)
            ax.plot(xs, [pts[(r, m)] * 1e3 for r in xs], marker=MARKERS[i % 5], label=algo)
        ax.set_xticks(sorted(ranks_seen))
        plain_log_y(ax)
        ax.set_xlabel("Number of ranks n")
        ax.set_ylabel("Completion time (ms, log scale)")
        ax.set_title(f"m = {fmt_size(m)}")
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.suptitle(f"{coll.capitalize()}: time vs number of ranks")
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    print("wrote", fname)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="results.csv")
    p.add_argument("--ranks", type=int, help="rank count for the vs-size plots")
    p.add_argument("--sizes", nargs="*", help="message sizes for the vs-ranks plots")
    args = p.parse_args()

    data = load(args.csv)
    all_ranks = sorted({r for pts in data.values() for (r, s) in pts})
    all_sizes = sorted({s for pts in data.values() for (r, s) in pts})
    n = args.ranks or all_ranks[-1]
    sizes = [parse_size(s) for s in args.sizes] if args.sizes else sorted({all_sizes[0], all_sizes[-1]})

    for coll in ("allgather", "broadcast"):
        if any(c == coll for c, _ in data):
            plot_vs_size(data, coll, n, f"{coll}_vs_size.png")
            plot_vs_ranks(data, coll, sizes, f"{coll}_vs_ranks.png")


if __name__ == "__main__":
    main()
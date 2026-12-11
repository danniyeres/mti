"""Lab 3.2 — Five-dimensional Monte Carlo integration with independent streams.

Run with: mpiexec -n 8 python3 lab09_mc_integral.py
Each process generates samples in batches to bound working memory. One
Allreduce combines sum(f), sum(f**2), and the sample count.
"""

import math

import numpy as np
from mpi4py import MPI

from mpi_lab_utils import print_identity


SAMPLES_PER_RANK = 2_500_000
BATCH_SIZE = 100_000
Z_99 = 2.5758293035489004


def integrand(points):
    x1, x2, x3, x4, x5 = points.T
    return np.exp(-(x1*x1 + x2*x2 + x3*x3 + x4*x4 + x5*x5)) * \
        np.cos(x1*x2 + x3 - x4*x5)


def main():
    comm = MPI.COMM_WORLD
    if comm.Get_size() != 8:
        raise RuntimeError("lab09_mc_integral.py requires exactly 8 ranks")
    seed = print_identity(comm)
    rank, size = comm.Get_rank(), comm.Get_size()
    streams = np.random.SeedSequence(seed).spawn(size)
    rng = np.random.default_rng(streams[rank])
    total = 0.0
    total_sq = 0.0
    remaining = SAMPLES_PER_RANK
    while remaining:
        count = min(BATCH_SIZE, remaining)
        values = integrand(rng.random((count, 5)))
        total += float(np.sum(values, dtype=np.float64))
        total_sq += float(np.dot(values, values))
        remaining -= count

    local_stats = np.asarray(
        [total, total_sq, float(SAMPLES_PER_RANK)], dtype=np.float64
    )
    global_stats = np.empty_like(local_stats)
    comm.Allreduce(local_stats, global_stats, op=MPI.SUM)
    if rank == 0:
        n = int(global_stats[2])
        mean = global_stats[0] / n
        variance = (global_stats[1] - global_stats[0] ** 2 / n) / (n - 1)
        standard_error = math.sqrt(max(variance, 0.0) / n)
        margin = Z_99 * standard_error
        print("SeedSequence spawn keys: " +
              ", ".join(str(sequence.spawn_key) for sequence in streams))
        print(f"sample count={n}")
        print(f"integral estimate={mean:.12g}")
        print(f"pooled sample variance={variance:.12g}")
        print(f"99% confidence interval=({mean - margin:.12g}, "
              f"{mean + margin:.12g})")


if __name__ == "__main__":
    main()

"""Lab 3.1 — A commutative custom operation for the top-K unique merge.

Run with: mpiexec -n 6 python3 lab08_custom_op.py
"""

import numpy as np
from mpi4py import MPI

from mpi_lab_utils import print_identity


K = 12


def top_k_merge(left, right):
    """Return the K largest unique values, sorted ascending and padded."""
    values = np.concatenate((left, right))
    values = values[np.isfinite(values)]
    unique = np.unique(values)
    selected = unique[-K:]
    result = np.full(K, -np.inf, dtype=np.float64)
    result[-len(selected):] = selected
    return result


def mpi_top_k(invec, inoutvec, datatype):
    left = np.frombuffer(invec, dtype=np.float64, count=K)
    right = np.frombuffer(inoutvec, dtype=np.float64, count=K)
    right[:] = top_k_merge(left, right)


def main():
    comm = MPI.COMM_WORLD
    seed = print_identity(comm)
    rank, size = comm.Get_rank(), comm.Get_size()
    if size != 6:
        raise RuntimeError("lab08_custom_op.py requires exactly 6 ranks")

    values = np.random.default_rng(seed + rank * 7919).random(50_000)
    unique = np.unique(values)
    local_top = np.full(K, -np.inf, dtype=np.float64)
    local_top[-K:] = unique[-K:]
    reduced = np.empty(K, dtype=np.float64) if rank == 0 else None
    op = MPI.Op.Create(mpi_top_k, commute=True)
    try:
        comm.Reduce([local_top, MPI.DOUBLE],
                    [reduced, MPI.DOUBLE] if rank == 0 else None,
                    op=op, root=0)
    finally:
        op.Free()

    all_values = comm.gather(values, root=0)
    if rank == 0:
        reference = np.unique(np.concatenate(all_values))[-K:]
        result = reduced[np.isfinite(reduced)]
        if not np.array_equal(result, reference):
            raise AssertionError("custom reduction differs from central top-K")
        print(f"verified top {K} unique values: {result.tolist()}")
        print("custom MPI.Op freed before MPI finalization")


if __name__ == "__main__":
    main()

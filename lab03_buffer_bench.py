"""Lab 1.3 — Pickle object collectives versus the direct buffer protocol.

Run with: mpiexec -n 4 python3 lab03_buffer_bench.py
The full matrix is about 128 MiB per rank. Timings report the slowest rank's
elapsed time per iteration; results vary with MPI runtime and hardware.
"""

import numpy as np
from mpi4py import MPI

from mpi_lab_utils import print_identity


def timed_collective(comm, operation, warmups=2, iterations=15):
    samples = []
    for iteration in range(warmups + iterations):
        comm.Barrier()
        start = MPI.Wtime()
        operation()
        elapsed = MPI.Wtime() - start
        slowest = comm.allreduce(elapsed, op=MPI.MAX)
        if iteration >= warmups:
            samples.append(slowest)
    return float(np.mean(samples))


def main():
    comm = MPI.COMM_WORLD
    if comm.Get_size() != 4:
        raise RuntimeError("lab03_buffer_bench.py requires exactly 4 ranks")
    seed = print_identity(comm)
    rank = comm.Get_rank()
    shape = (4096, 4096)
    matrix = (
        np.random.default_rng(seed).random(shape, dtype=np.float64)
        if rank == 0 else np.empty(shape, dtype=np.float64)
    )

    def object_bcast():
        nonlocal matrix
        matrix = comm.bcast(matrix if rank == 0 else None, root=0)

    object_time = timed_collective(comm, object_bcast)
    buffer_time = timed_collective(comm, lambda: comm.Bcast(matrix, root=0))

    sliced = matrix[:, ::2]
    if sliced.flags.c_contiguous:
        raise AssertionError("column slice unexpectedly became contiguous")
    try:
        comm.Bcast(sliced, root=0)
        direct_result = "unexpected success"
    except (ValueError, TypeError, BufferError) as error:
        direct_result = f"{type(error).__name__}: {error}"
    contiguous = np.ascontiguousarray(sliced)
    comm.Bcast(contiguous, root=0)
    comm.Barrier()
    if rank == 0:
        print(f"seed S={seed}")
        print("method                 mean slowest-rank time (s)")
        print(f"lowercase bcast         {object_time:.6f}")
        print(f"uppercase Bcast         {buffer_time:.6f}")
        print(f"direct non-contiguous Bcast: {direct_result}")
        print(
            "A C-order column slice has non-unit strides and is not a "
            "contiguous MPI buffer; ascontiguousarray creates a packed copy."
        )


if __name__ == "__main__":
    main()

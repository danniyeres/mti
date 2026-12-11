"""Lab 2.2 — Correct Scatterv/Gatherv counts, displacements, and dtypes.

Run each requested size, e.g.:
    mpiexec -n 3 python3 lab06_scatterv_repair.py
    mpiexec -n 5 python3 lab06_scatterv_repair.py
    mpiexec -n 7 python3 lab06_scatterv_repair.py
"""

import numpy as np
from mpi4py import MPI

from mpi_lab_utils import print_identity


def main():
    comm = MPI.COMM_WORLD
    seed = print_identity(comm)
    rank, size = comm.Get_rank(), comm.Get_size()
    length = 1000 + (seed % 313)
    quotient, remainder = divmod(length, size)
    counts = np.asarray(
        [quotient + (worker < remainder) for worker in range(size)],
        dtype=np.int32,
    )
    displacements = np.zeros(size, dtype=np.int32)
    if size > 1:
        displacements[1:] = np.cumsum(counts[:-1], dtype=np.int32)
    local = np.empty(int(counts[rank]), dtype=np.float64)
    global_arr = (
        np.arange(length, dtype=np.float64) if rank == 0 else None
    )
    comm.Scatterv(
        [global_arr, counts, displacements, MPI.DOUBLE], local, root=0
    )
    local = np.sin(local) + rank
    out = np.empty(length, dtype=np.float64) if rank == 0 else None
    comm.Gatherv([local, MPI.DOUBLE], [out, counts, displacements, MPI.DOUBLE],
                 root=0)
    if rank == 0:
        expected = np.empty(length, dtype=np.float64)
        for worker in range(size):
            start = int(displacements[worker])
            end = start + int(counts[worker])
            expected[start:end] = np.sin(np.arange(start, end)) + worker
        if not np.array_equal(out, expected):
            raise AssertionError("Scatterv/Gatherv differs from serial reference")
        print(f"L={length} P={size} counts={counts.tolist()}")
        print(f"displacements={displacements.tolist()}")
        print("serial reference verified with exact element-wise equality")


if __name__ == "__main__":
    main()

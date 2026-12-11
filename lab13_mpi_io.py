"""Lab 4.3 — Collective MPI-IO to one contiguous shared binary file.

Run with: mpiexec -n 4 python3 lab13_mpi_io.py
The verified output file is removed by Rank 0 after reading it back.
"""

from pathlib import Path

import numpy as np
from mpi4py import MPI

from mpi_lab_utils import print_identity


FILENAME = "output_S.bin"
ELEMENTS_PER_RANK = 25_000


def main():
    comm = MPI.COMM_WORLD
    if comm.Get_size() != 4:
        raise RuntimeError("lab13_mpi_io.py requires exactly 4 ranks")
    seed = print_identity(comm)
    rank, size = comm.Get_rank(), comm.Get_size()
    local = seed + rank * 100_000 + np.arange(ELEMENTS_PER_RANK,
                                               dtype=np.int64)
    fh = MPI.File.Open(
        comm, FILENAME, MPI.MODE_CREATE | MPI.MODE_WRONLY
    )
    try:
        fh.Set_view(
            disp=rank * ELEMENTS_PER_RANK * np.dtype(np.int64).itemsize,
            etype=MPI.INT64_T,
            filetype=MPI.INT64_T,
        )
        fh.Write_all(local)
    finally:
        fh.Close()

    comm.Barrier()
    if rank == 0:
        result = np.fromfile(FILENAME, dtype=np.int64)
        expected = np.concatenate([
            seed + worker * 100_000 + np.arange(ELEMENTS_PER_RANK,
                                                 dtype=np.int64)
            for worker in range(size)
        ])
        if result.size != size * ELEMENTS_PER_RANK:
            raise AssertionError(f"unexpected file length: {result.size}")
        if not np.array_equal(result, expected) or not np.all(result[1:] > result[:-1]):
            raise AssertionError("binary file layout or ordering is invalid")
        print(
            f"verified {result.size} contiguous int64 values "
            f"({result.nbytes} bytes) in {FILENAME}"
        )
        Path(FILENAME).unlink()
        print("removed verified binary artifact")
    comm.Barrier()


if __name__ == "__main__":
    main()

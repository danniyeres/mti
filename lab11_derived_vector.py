"""Lab 4.1 — Send a strided matrix column with an MPI vector datatype.

Run with: mpiexec -n 2 python3 lab11_derived_vector.py
"""

import numpy as np
from mpi4py import MPI

from mpi_lab_utils import print_identity


def main():
    comm = MPI.COMM_WORLD
    seed = print_identity(comm)
    rank = comm.Get_rank()
    if comm.Get_size() != 2:
        raise RuntimeError("lab11_derived_vector.py requires exactly 2 ranks")
    matrix = (
        np.random.default_rng(seed).random((1000, 1000), dtype=np.float64)
        if rank == 0 else None
    )
    column_index = seed % 1000
    column_type = MPI.DOUBLE.Create_vector(1000, 1, 1000)
    column_type.Commit()
    try:
        if rank == 0:
            comm.Send([matrix, 1, column_type], dest=1, tag=21)
        else:
            received = np.empty(1000, dtype=np.float64)
            comm.Recv(received, source=0, tag=21)
        # Rank 1 cannot access rank 0's matrix. Send the reference comparison
        # result back so Rank 0 can compare directly against its strided view.
        if rank == 1:
            comm.Send(received, dest=0, tag=22)
        else:
            received = np.empty(1000, dtype=np.float64)
            comm.Recv(received, source=1, tag=22)
            expected_view = matrix[:, column_index]
            if not np.array_equal(
                expected_view.view(np.uint64), received.view(np.uint64)
            ):
                raise AssertionError("derived-type column differs bit-for-bit")
            print(
                f"column {column_index} transferred and matched bit-for-bit; "
                "Rank 0 used a strided view, not a copied slice"
            )
    finally:
        column_type.Free()


if __name__ == "__main__":
    main()

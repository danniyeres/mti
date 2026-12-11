"""Lab 1.4 — Nonblocking ring transfer with independent work overlap.

Run with: mpiexec -n 8 python3 lab04_ring_overlap.py
"""

import numpy as np
from mpi4py import MPI

from mpi_lab_utils import print_identity


def exchange(comm, token, incoming, next_rank, previous_rank, overlap, work):
    recvbuf = np.empty_like(token)
    if overlap:
        requests = [
            comm.Irecv(recvbuf, source=previous_rank, tag=41),
            comm.Isend(token, dest=next_rank, tag=41),
        ]
        _ = work @ incoming
        MPI.Request.Waitall(requests)
    else:
        requests = [
            comm.Irecv(recvbuf, source=previous_rank, tag=41),
            comm.Isend(token, dest=next_rank, tag=41),
        ]
        MPI.Request.Waitall(requests)
        _ = work @ incoming
    return recvbuf


def run(comm, seed, overlap):
    rank, size = comm.Get_rank(), comm.Get_size()
    token = np.full(2_000_000, (seed % 97) + rank * 0.5, dtype=np.float64)
    original = token.copy()
    work = np.full((256, 256), 1.0 + rank * 0.001, dtype=np.float64)
    vector = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    next_rank, previous_rank = (rank + 1) % size, (rank - 1) % size
    comm.Barrier()
    start = MPI.Wtime()
    for _ in range(size):
        token = exchange(
            comm, token, vector, next_rank, previous_rank, overlap, work
        )
    elapsed = MPI.Wtime() - start
    slowest = comm.allreduce(elapsed, op=MPI.MAX)
    if not np.allclose(token, original, rtol=0.0, atol=0.0):
        raise AssertionError(f"rank {rank}: ring did not return its original data")
    return slowest


def main():
    comm = MPI.COMM_WORLD
    if comm.Get_size() != 8:
        raise RuntimeError("lab04_ring_overlap.py requires exactly 8 ranks")
    seed = print_identity(comm)
    overlapped = run(comm, seed, True)
    serialized = run(comm, seed, False)
    if comm.Get_rank() == 0:
        print(f"overlapped ring time: {overlapped:.6f}s")
        print(f"serialized ring time: {serialized:.6f}s")
        print(f"serialized/overlapped ratio: {serialized / overlapped:.3f}")


if __name__ == "__main__":
    main()

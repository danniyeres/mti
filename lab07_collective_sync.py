"""Lab 2.3 — Diagnose local early exit and synchronize convergence globally.

Run with: mpiexec -n 4 python3 lab07_collective_sync.py
The faulty rank-local break is analyzed without leaving a live deadlocked MPI
job. The safe loop uses a collective logical OR so every rank exits together
when at least one local residual meets the stated threshold.
"""

import math
import sys

from mpi4py import MPI

from mpi_lab_utils import print_identity


def main():
    comm = MPI.COMM_WORLD
    seed = print_identity(comm)
    rank, size = comm.Get_rank(), comm.Get_size()
    if size != 4:
        raise RuntimeError("lab07_collective_sync.py requires exactly 4 ranks")

    if "--reproduce-fault" in sys.argv:
        for iteration in range(1, 500):
            residual = abs(math.sin(seed + rank * iteration))
            if residual < 0.05:
                print(
                    f"faulty rank-local exit: rank={rank} "
                    f"iteration={iteration}; peers may remain in allreduce",
                    flush=True,
                )
                break
            comm.allreduce(residual, op=MPI.MAX)
        return

    local_exit = next(
        (iteration for iteration in range(1, 500)
         if abs(math.sin(seed + rank * iteration)) < 0.05),
        None,
    )
    exits = comm.allgather(local_exit)
    if rank == 0:
        first_rank = min(
            (worker for worker, iteration in enumerate(exits)
             if iteration is not None),
            key=lambda worker: exits[worker],
            default=None,
        )
        if first_rank is None:
            print("faulty protocol: no rank exits within 499 iterations")
        else:
            first_iteration = exits[first_rank]
            remaining = [
                worker for worker, iteration in enumerate(exits)
                if worker != first_rank and
                (iteration is None or iteration > first_iteration)
            ]
            print(
                f"faulty protocol would diverge at iteration {first_iteration}: "
                f"rank {first_rank} exits while ranks {remaining} continue "
                "toward allreduce"
            )

    synchronized_iteration = None
    synchronized_max = None
    for iteration in range(1, 500):
        residual = abs(math.sin(seed + rank * iteration))
        local_done = residual < 0.05
        if comm.allreduce(local_done, op=MPI.LOR):
            synchronized_iteration = iteration
            synchronized_max = comm.allreduce(residual, op=MPI.MAX)
            break
    if synchronized_iteration is None:
        raise RuntimeError("no rank met the stopping condition in 499 iterations")
    if rank == 0:
        print(
            f"synchronized stop at iteration {synchronized_iteration}; "
            f"global max residual={synchronized_max:.17g}"
        )


if __name__ == "__main__":
    main()

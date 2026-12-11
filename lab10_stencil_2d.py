"""Lab 3.3 — Periodic 2-D halo exchange and conservative five-point stencil.

Run with 6 or 9 ranks, e.g.:
    mpiexec -n 6 python3 lab10_stencil_2d.py
"""

import numpy as np
from mpi4py import MPI

from mpi_lab_utils import print_identity


def global_mass(comm, interior):
    local = float(np.sum(interior, dtype=np.float64))
    return comm.allreduce(local, op=MPI.SUM)


def main():
    world = MPI.COMM_WORLD
    seed = print_identity(world)
    size = world.Get_size()
    if size not in (6, 9):
        raise RuntimeError("lab10_stencil_2d.py requires 6 or 9 ranks")
    cart = world.Create_cart(MPI.Compute_dims(size, 2), periods=[True, True],
                             reorder=True)
    rank = cart.Get_rank()
    row_coord, col_coord = cart.Get_coords(rank)
    grid = np.zeros((66, 66), dtype=np.float64)
    grid[1:-1, 1:-1] = (seed % 50) + rank * 3.14
    initial_mass = global_mass(cart, grid[1:-1, 1:-1])
    print(
        f"cart rank={rank} coords=({row_coord},{col_coord}) "
        f"mass0={initial_mass:.17g}",
        flush=True,
    )

    north, south = cart.Shift(0, 1)
    west, east = cart.Shift(1, 1)
    print(
        f"cart rank={rank} neighbors north={north} south={south} "
        f"west={west} east={east}",
        flush=True,
    )
    for iteration in range(1, 251):
        interior = grid[1:-1, 1:-1]
        cart.Sendrecv(interior[0, :], dest=north, sendtag=10,
                      recvbuf=grid[0, 1:-1], source=north, recvtag=11)
        cart.Sendrecv(interior[-1, :], dest=south, sendtag=11,
                      recvbuf=grid[-1, 1:-1], source=south, recvtag=10)
        cart.Sendrecv(interior[:, 0], dest=west, sendtag=12,
                      recvbuf=grid[1:-1, 0], source=west, recvtag=13)
        cart.Sendrecv(interior[:, -1], dest=east, sendtag=13,
                      recvbuf=grid[1:-1, -1], source=east, recvtag=12)
        updated = 0.2 * (
            interior + grid[:-2, 1:-1] + grid[2:, 1:-1]
            + grid[1:-1, :-2] + grid[1:-1, 2:]
        )
        grid[1:-1, 1:-1] = updated
        if iteration in (125, 250):
            mass = global_mass(cart, grid[1:-1, 1:-1])
            drift = abs(mass - initial_mass)
            if drift >= 1e-9:
                raise AssertionError(
                    f"mass drift {drift:.3g} at iteration {iteration}"
                )
            if rank == 0:
                print(
                    f"iteration={iteration} mass={mass:.17g} "
                    f"absolute drift={drift:.3g}"
                )
    cart.Free()


if __name__ == "__main__":
    main()

"""Lab 4.2 — Split communicators, prefix scans, and root intercommunicator.

Run with: mpiexec -n 8 python3 lab12_comm_split.py
"""

import numpy as np
from mpi4py import MPI

from mpi_lab_utils import print_identity


def main():
    world = MPI.COMM_WORLD
    seed = print_identity(world)
    rank = world.Get_rank()
    color = rank % 2
    sub_comm = world.Split(color=color, key=rank)
    sub_rank = sub_comm.Get_rank()
    shm_comm = world.Split_type(MPI.COMM_TYPE_SHARED, key=rank)
    shm_rank = shm_comm.Get_rank()

    local_vector = np.random.default_rng(seed + rank).random(500)
    prefix = np.empty_like(local_vector)
    sub_comm.Exscan(local_vector, prefix, op=MPI.SUM)
    if sub_rank == 0:
        prefix.fill(0.0)
    prefix_checksum = float(np.sum(prefix))
    group_total = np.empty_like(local_vector) if sub_rank == 0 else None
    sub_comm.Reduce(local_vector, group_total, op=MPI.SUM, root=0)

    remote_world_leader = 1 if color == 0 else 0
    inter_comm = sub_comm.Create_intercomm(
        local_leader=0, peer_comm=world, remote_leader=remote_world_leader,
        tag=57,
    )
    if sub_rank == 0:
        local_sum = np.asarray([np.sum(group_total)], dtype=np.float64)
        remote_sum = np.empty_like(local_sum)
        inter_comm.Sendrecv(
            local_sum, dest=0, sendtag=58,
            recvbuf=remote_sum, source=0, recvtag=58,
        )
        combined = float(local_sum[0] + remote_sum[0])
    else:
        combined = None
    combined = sub_comm.bcast(combined, root=0)
    mapping = world.gather(
        (rank, color, sub_rank, shm_rank, prefix_checksum, combined), root=0
    )
    if rank == 0:
        print(
            "world_rank color sub_rank shm_rank exscan-prefix-sum "
            "inter-group-checksum"
        )
        for item in sorted(mapping):
            print(f"{item[0]:>10} {item[1]:>5} {item[2]:>8} "
                  f"{item[3]:>8} {item[4]:.12g} {item[5]:.12g}")
    inter_comm.Free()
    shm_comm.Free()
    sub_comm.Free()


if __name__ == "__main__":
    main()

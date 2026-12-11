"""Shared machine-bound seeding and rank identity helpers for the MPI labs."""

import getpass
import hashlib
import os
import socket


def print_identity(comm):
    """Print per-rank machine identity and return Rank 0's shared seed."""
    rank = comm.Get_rank()
    username = getpass.getuser()
    hostname = socket.gethostname()
    local_seed = int(
        hashlib.sha256(f"{username}@{hostname}".encode()).hexdigest()[:8], 16
    )
    print(
        f"identity rank={rank}/{comm.Get_size()} user={username} "
        f"host={hostname} seed={local_seed} pid={os.getpid()} "
        f"ppid={os.getppid()}",
        flush=True,
    )
    return comm.bcast(local_seed if rank == 0 else None, root=0)

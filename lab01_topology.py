"""Lab 1.1 — MPI process identity, oversubscription, and CPU affinity.

Run twice, for example:
    mpiexec -n 6 python3 lab01_topology.py
    mpiexec --bind-to core -n 6 python3 lab01_topology.py

The MPI launcher is normally the direct parent of each worker process (or an
MPI runtime proxy may be), so PPIDs need not form a rank-to-rank tree. Affinity
is set by the launcher/runtime and may be identical for all ranks without
binding, or restricted to separate cores when binding is enabled. The exact
parent PIDs and affinity sets depend on the local MPI runtime and hardware;
capture both runs here when submitting:

Captured output (unfilled: it must come from the target machine):
    [paste normal and bound command output here]
"""

import os
import socket

from mpi4py import MPI

from mpi_lab_utils import print_identity


def affinity_mask():
    if hasattr(os, "sched_getaffinity"):
        return sorted(os.sched_getaffinity(0))
    try:
        import psutil
    except ImportError:
        return ["unavailable (install psutil on this platform)"]
    try:
        return sorted(psutil.Process().cpu_affinity())
    except (AttributeError, NotImplementedError):
        return ["unavailable on this OS"]


def main():
    comm = MPI.COMM_WORLD
    if comm.Get_size() != 6:
        raise RuntimeError("lab01_topology.py requires exactly 6 ranks")
    seed = print_identity(comm)
    record = {
        "rank": comm.Get_rank(),
        "pid": os.getpid(),
        "ppid": os.getppid(),
        "processor": MPI.Get_processor_name() or socket.gethostname(),
        "affinity": affinity_mask(),
    }
    records = comm.gather(record, root=0)
    if comm.Get_rank() == 0:
        print(f"shared seed S={seed}")
        print(f"{'rank':>4} {'pid':>8} {'ppid':>8} {'processor':<24} affinity")
        for item in sorted(records, key=lambda value: value["rank"]):
            print(
                f"{item['rank']:>4} {item['pid']:>8} {item['ppid']:>8} "
                f"{item['processor']:<24} {item['affinity']}"
            )


if __name__ == "__main__":
    main()

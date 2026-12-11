"""Lab 1.2 — Detect a blocking-send deadlock boundary and verify Sendrecv.

Run this file with Python (not mpiexec); it launches isolated two-rank probes:
    python3 lab02_eager_probe.py

Each probe has a two-second watchdog. A timeout kills the entire launcher
process group so a deadlocked MPI job cannot remain behind. The scan starts
with N=2**k, k=4..20, then binary-searches the integer N interval to report
the smallest observed deadlocking array size in that interval. MPI eager
thresholds and whether sends deadlock are implementation-specific.
"""

import hashlib
import os
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

from mpi_lab_utils import print_identity


COMM = MPI.COMM_WORLD


def run_probe(n, mode):
    from mpi_lab_utils import print_identity as identity

    seed = identity(COMM)
    rank = COMM.Get_rank()
    peer = 1 - rank
    sendbuf = np.arange(n, dtype=np.int64) + np.int64(seed + rank)
    if mode == "send":
        COMM.Send(sendbuf, dest=peer, tag=10)
        recvbuf = np.empty_like(sendbuf)
        COMM.Recv(recvbuf, source=peer, tag=10)
    else:
        recvbuf = np.empty_like(sendbuf)
        COMM.Sendrecv(sendbuf, dest=peer, sendtag=10, recvbuf=recvbuf,
                      source=peer, recvtag=10)
        expected = np.arange(n, dtype=np.int64) + np.int64(seed + peer)
        if not np.array_equal(recvbuf, expected):
            raise RuntimeError(f"rank {rank}: Sendrecv data mismatch")
        digest = hashlib.sha256(recvbuf.tobytes()).hexdigest()
        print(f"rank={rank} received_sha256={digest}", flush=True)


def launch_probe(n, mode, timeout_seconds=2.0):
    launcher = os.environ.get("MPIEXEC") or "mpiexec"
    script = str(Path(__file__).resolve())
    env = os.environ.copy()
    env["LAB02_N"] = str(n)
    env["LAB02_MODE"] = mode
    process = subprocess.Popen(
        [launcher, "-n", "2", sys.executable, script, "--worker"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        output, _ = process.communicate(timeout=timeout_seconds)
        if process.returncode == 0:
            return "completed", output
        return "failed", output
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            output, _ = process.communicate(timeout=0.5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            output, _ = process.communicate()
        return "timeout", output


def driver():
    powers = [2**k for k in range(4, 21)]
    last_safe = None
    first_hang = None
    print("Probe results (N int64 elements, watchdog=2s):", flush=True)
    for n in powers:
        status, output = launch_probe(n, "send")
        print(
            f"  N={n}: "
            f"{'completed' if status == 'completed' else 'timed out/deadlocked'}",
            flush=True,
        )
        if status == "failed":
            raise RuntimeError(f"MPI probe failed at N={n}:\n{output}")
        if status == "timeout":
            first_hang = n
            break
        last_safe = n

    if first_hang is None:
        print("No deadlock observed through N=2**20.", flush=True)
        return
    if last_safe is None:
        print(
            f"Smallest tested deadlock: N={first_hang}, "
            f"{first_hang * np.dtype(np.int64).itemsize} bytes.",
            flush=True,
        )
        boundary = first_hang
    else:
        lo, hi = last_safe + 1, first_hang
        while lo < hi:
            mid = (lo + hi) // 2
            status, output = launch_probe(mid, "send")
            if status == "failed":
                raise RuntimeError(f"MPI probe failed at N={mid}:\n{output}")
            print(f"  binary search N={mid}: "
                  f"{'completed' if status == 'completed' else 'timed out/deadlocked'}",
                  flush=True)
            if status == "completed":
                lo = mid + 1
            else:
                hi = mid
        boundary = lo
        print(
            f"Smallest observed deadlock: N={boundary}, "
            f"{boundary * np.dtype(np.int64).itemsize} bytes "
            f"(bracketed by successful/deadlocking probes).",
            flush=True,
        )

    status, output = launch_probe(boundary, "sendrecv")
    print("Sendrecv integrity run:", flush=True)
    print(output, end="", flush=True)
    if status != "completed":
        raise RuntimeError("Sendrecv integrity run failed or timed out:\n" + output)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        if COMM.Get_size() != 2:
            raise RuntimeError("internal probe mode requires exactly 2 MPI ranks")
        n = int(os.environ["LAB02_N"])
        run_probe(n, os.environ["LAB02_MODE"])
    elif COMM.Get_size() != 1:
        if COMM.Get_rank() == 0:
            print(
                "Run this driver directly with python3 lab02_eager_probe.py; "
                "it launches timed two-rank probes itself.",
                flush=True,
            )
    else:
        driver()


if __name__ == "__main__":
    main()

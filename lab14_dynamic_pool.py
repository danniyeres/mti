"""Lab 4.4 — Dynamic master/worker task pool with poison-pill termination.

Run with: mpiexec -n 6 python3 lab14_dynamic_pool.py
"""

import math
import time

from mpi4py import MPI

from mpi_lab_utils import print_identity


TAG_WORK = 1
TAG_STOP = 2
TAG_RESULT = 3
TASK_COUNT = 64


def factor_or_prime(number):
    if number % 2 == 0:
        return (2, number // 2)
    limit = math.isqrt(number)
    divisor = 3
    while divisor <= limit:
        if number % divisor == 0:
            return (divisor, number // divisor)
        divisor += 2
    return (number, 1)


def make_tasks(seed):
    base = 10**12 + (seed % 10**6)
    return [(task_id, base + task_id * 9973)
            for task_id in range(TASK_COUNT)]


def main():
    comm = MPI.COMM_WORLD
    seed = print_identity(comm)
    rank, size = comm.Get_rank(), comm.Get_size()
    if size != 6:
        raise RuntimeError("lab14_dynamic_pool.py requires exactly 6 ranks")

    if rank != 0:
        while True:
            status = MPI.Status()
            task = comm.recv(source=0, tag=MPI.ANY_TAG, status=status)
            if status.Get_tag() == TAG_STOP:
                break
            task_id, number = task
            start = time.perf_counter()
            result = factor_or_prime(number)
            elapsed = time.perf_counter() - start
            comm.send((task_id, result, elapsed), dest=0, tag=TAG_RESULT)
        return

    tasks = make_tasks(seed)
    serial_start = time.perf_counter()
    for _, number in tasks:
        factor_or_prime(number)
    serial_time = time.perf_counter() - serial_start

    results = {}
    worker_times = {worker: 0.0 for worker in range(1, size)}
    worker_counts = {worker: 0 for worker in range(1, size)}
    next_task = 0
    for worker in range(1, size):
        task = tasks[next_task]
        comm.send(task, dest=worker, tag=TAG_WORK)
        next_task += 1
    parallel_start = time.perf_counter()
    while len(results) < TASK_COUNT:
        status = MPI.Status()
        comm.probe(source=MPI.ANY_SOURCE, tag=TAG_RESULT, status=status)
        worker = status.Get_source()
        task_id, result, elapsed = comm.recv(
            source=worker, tag=TAG_RESULT
        )
        results[task_id] = result
        worker_times[worker] += elapsed
        worker_counts[worker] += 1
        if next_task < TASK_COUNT:
            comm.send(tasks[next_task], dest=worker, tag=TAG_WORK)
            next_task += 1
        else:
            comm.send(None, dest=worker, tag=TAG_STOP)
    parallel_time = time.perf_counter() - parallel_start
    if len(results) != TASK_COUNT:
        raise AssertionError("not all scheduled tasks returned")
    print("worker tasks busy_cpu_seconds")
    for worker in range(1, size):
        print(
            f"{worker:>6} {worker_counts[worker]:>5} "
            f"{worker_times[worker]:.6f}"
        )
    print(f"serial baseline={serial_time:.6f}s")
    print(f"dynamic pool elapsed={parallel_time:.6f}s")
    print(f"speedup={serial_time / parallel_time:.3f}x")


if __name__ == "__main__":
    main()

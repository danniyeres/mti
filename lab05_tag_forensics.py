"""Lab 2.1 — Measure cross-worker tag reordering and reconstruct phases.

Run with: mpiexec -n 5 python3 lab05_tag_forensics.py
"""

from mpi4py import MPI

from mpi_lab_utils import print_identity


WORKERS = 4
TRIALS = 20


def main():
    comm = MPI.COMM_WORLD
    seed = print_identity(comm)
    rank = comm.Get_rank()
    if comm.Get_size() != WORKERS + 1:
        raise RuntimeError("lab05_tag_forensics.py requires exactly 5 ranks")

    if rank == 0:
        out_of_order_trials = 0
        examples = []
        arrivals_by_trial = {trial: [] for trial in range(TRIALS)}
        for _ in range(TRIALS * WORKERS * 2):
            status = MPI.Status()
            trial, value = comm.recv(
                source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=status
            )
            arrivals_by_trial[trial].append(
                (status.Get_source(), status.Get_tag(), value)
            )
        comm.Barrier()
        for trial, arrivals in arrivals_by_trial.items():
            phase2 = [source for source, tag, _ in arrivals if tag == 2]
            phase1 = [source for source, tag, _ in arrivals if tag == 1]
            # A phase-2 result preceding another worker's phase-1 result is
            # the cross-worker order inversion the faulty step pairing hides.
            events = [(source, tag) for source, tag, _ in arrivals]
            if len(phase1) != WORKERS or len(phase2) != WORKERS:
                raise AssertionError(f"trial {trial}: unexpected phase counts")
            inversion = any(
                first_tag == 2 and later_tag == 1 and first_source != later_source
                for index, (first_source, first_tag) in enumerate(events)
                for later_source, later_tag in events[index + 1:]
            )
            out_of_order_trials += int(inversion)
            if inversion and len(examples) < 3:
                examples.append(events)
        print(
            f"faulty any-tag receive: {out_of_order_trials}/{TRIALS} "
            "trials had a cross-worker phase inversion"
        )
        for example in examples:
            print(f"  arrival sequence (source, phase): {example}")

        print("strict phase reconstruction:")
        reconstructed = {}
        for phase in (1, 2):
            reconstructed[phase] = {}
            for _ in range(WORKERS):
                status = MPI.Status()
                comm.probe(source=MPI.ANY_SOURCE, tag=phase, status=status)
                source = status.Get_source()
                trial, value = comm.recv(source=source, tag=phase)
                reconstructed[phase][source] = (trial, value)
        for phase in (1, 2):
            print(
                f"  phase {phase}: "
                + ", ".join(
                    f"worker {worker}={reconstructed[phase][worker][1]}"
                    for worker in range(1, WORKERS + 1)
                )
            )
        print(f"shared seed S={seed}")
    else:
        for trial in range(TRIALS):
            # Rank-dependent delay varies arrival order without changing data.
            for phase in (1, 2):
                if phase == 1:
                    import time
                    time.sleep(((rank * 7 + trial * 3) % 5) * 0.0002)
                comm.send(
                    (trial, seed + rank * 100 + phase),
                    dest=0, tag=phase,
                )
        comm.Barrier()
        for phase in (1, 2):
            comm.send(
                (TRIALS, seed + rank * 100 + phase), dest=0, tag=phase
            )


if __name__ == "__main__":
    main()

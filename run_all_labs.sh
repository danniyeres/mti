#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

run() {
    printf '\n>>>'
    printf ' %q' "$@"
    printf '\n'
    "$@"
}

run_after_lab05() {
    run mpiexec -np 3 python3 -u lab06_scatterv_repair.py
    run mpiexec -np 5 python3 -u lab06_scatterv_repair.py
    run mpiexec -np 7 python3 -u lab06_scatterv_repair.py
    run mpiexec -np 4 python3 -u lab07_collective_sync.py
    run mpiexec -np 6 python3 -u lab08_custom_op.py
    run mpiexec -np 8 python3 -u lab09_mc_integral.py
    run mpiexec -np 6 python3 -u lab10_stencil_2d.py
    run mpiexec -np 2 python3 -u lab11_derived_vector.py
    run mpiexec -np 8 python3 -u lab12_comm_split.py
    run mpiexec -np 4 python3 -u lab13_mpi_io.py
    run mpiexec -np 6 python3 -u lab14_dynamic_pool.py
}

run_remaining() {
    run mpiexec -np 4 python3 -u lab03_buffer_bench.py
    run mpiexec -np 8 python3 -u lab04_ring_overlap.py
    run mpiexec -np 5 python3 -u lab05_tag_forensics.py
    run_after_lab05
}

run_from_lab05() {
    run mpiexec -np 5 python3 -u lab05_tag_forensics.py
    run_after_lab05
}

if [[ "${1:-}" == "--from-lab03" ]]; then
    run_remaining
    printf '\nAll remaining labs completed successfully.\n'
    exit 0
elif [[ "${1:-}" == "--from-lab05" ]]; then
    run_from_lab05
    printf '\nAll remaining labs completed successfully.\n'
    exit 0
elif [[ $# -ne 0 ]]; then
    printf 'Usage: bash run_all_labs.sh [--from-lab03|--from-lab05]\n' >&2
    exit 2
fi

run mpiexec -np 6 python3 -u lab01_topology.py
if [[ "$(uname -s)" == "Darwin" ]]; then
    printf '\nSkipping --bind-to core comparison: macOS does not support CPU binding.\n'
else
    run mpiexec --bind-to core -np 6 python3 -u lab01_topology.py
fi
run python3 -u lab02_eager_probe.py
run_remaining

printf '\nAll labs completed successfully.\n'

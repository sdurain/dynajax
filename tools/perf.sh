#!/usr/bin/env bash
# The performance harness: what an agent runs before and after a change that touches a computing time (the plan
# docs/plans/2026-11-28-performance.md, the decision docs/decisions/2026-11-28-performance-harness.md). From the root
# of the checkout (the worktree of the task: it imports its own dyna_jax):
#
#   tools/perf.sh --quick                      every case at its two smallest sizes, CPU and GPU (under 10 min a device)
#   tools/perf.sh --full                       every case at every size (about 1 h 30)
#   tools/perf.sh --quick --devices cpu        the CPU only (also gpu)
#   tools/perf.sh --quick --against <campaign> against that campaign, not the latest of main
#   tools/perf.sh --cases superlu_factor --sizes 0.05,0.04,8,16      a task's own case at its target sizes
#   tools/perf.sh --quick --check-seconds 2400                       with the duration of tools/check.sh, reported
#   tools/perf.sh --cases compile_cache --devices cpu                the first calls of the analyses without JAX's
#                                                                    compilation cache, on an empty one, on a warm one
#
# It runs bench/suite.py, which holds the bench lock (flock on ~/.cache/dyna_jax/perf.lock: one bench at a time on
# the machine, a second one waits and says so), measures on one socket (the least busy, or PERF_SOCKET=0|1: the CPUs
# of the socket as taskset -c, the load noted, a wait of up to 10 min while more than 8 of its CPUs are busy), asks
# nvidia-smi before each GPU measure (XLA_PYTHON_CLIENT_PREALLOCATE=false), runs every measure without JAX's
# persistent compilation cache (first_s cold, as the baseline; the case compile_cache alone measures it, in folders
# of its own, not in yours: --full only, about 30 min; decision docs/decisions/2026-11-28-compile-cache.md), and
# writes the campaign in
# bench/results/suite/; then bench/compare.py compares it with the latest campaign of main per device (or
# --against) and prints the targets of the plan. Exit status 1 when a measure is slower (above 1.25 times and 0.05 s),
# its result changed or its status regressed (compare.py), 2 for a wrong option, 3 when --lock-wait expired.
# Other options are passed to bench/suite.py (--cases, --variants, --sizes, --repeats, --repeat-s, --budget, --out,
# --lock-wait, --socket, --no-wait).
set -u
root="$(git rev-parse --show-toplevel)" || exit 2
mode=()
against=auto
devices=cpu,gpu
rest=()
while [ $# -gt 0 ]; do
  case "$1" in
    --quick) mode=(--quick) ;;
    --full) mode=() ;;
    --devices) devices="$2"; shift ;;
    --against) against="$2"; [ "$2" = auto ] || against="$(realpath -m "$2")"; shift ;;   # paths from here
    --out) rest+=("$1" "$(realpath -m "$2")"); shift ;;
    --cases|--variants|--sizes|--repeats|--repeat-s|--budget|--lock-wait|--check-seconds|--socket)
      rest+=("$1" "$2"); shift ;;
    --no-wait) rest+=("$1") ;;
    -h|--help) awk 'NR > 1 && !/^#/ {exit} NR > 1 {print}' "$0"; exit 0 ;;
    *) echo "unknown option $1 (tools/perf.sh --help)" >&2; exit 2 ;;
  esac
  shift
done
cd "$root" || exit 2
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1
PY="${PYTHON:-$HOME/venv-dyna-jax/bin/python}"
exec "$PY" -u bench/suite.py "${mode[@]}" --devices "$devices" --compare "$against" "${rest[@]}"

#!/usr/bin/env bash
# Every gate of a change, in the order a reviewer reads them, on a snapshot of HEAD. Run it from the checkout (the
# main clone or a worktree) before asking for an integration:
#
#   tools/check.sh             imports, pyflakes, API audit, import contracts, tests (without --slow): ~10 min
#   tools/check.sh --full      the same with the slow tests and the real data: ~30 min
#   tools/check.sh --gpu       the tests on the GPU (also DYNA_JAX_GPU=1); combines with --full
#   tools/check.sh --jobs N    the tests in N processes (pytest-xdist); also --jobs=N; N an integer >= 1 or auto
#   tools/check.sh --no-compile-cache   without JAX's persistent compilation cache (to measure, to debug)
#   tools/check.sh --status [--full] [--gpu]   the receipts of HEAD; exit 0 when one is green with at least these flags
#   tools/check.sh --changed   only the test files that name what the branch changed (tools/checks.py): no receipt
#   tools/check.sh --worktree  the checkout as it is, uncommitted work included: no snapshot, no receipt
#   tools/check.sh [...] -- ARGS   only the tests that these arguments of pytest select (files, -k ...): no receipt
#
# The snapshot (decision docs/decisions/2026-12-03-check-receipts.md). The check tests HEAD, not the folder: every
# gate runs in a detached worktree of HEAD, ${TMPDIR:-/tmp}/dyna_jax-check.<pid>.<random>/tree, removed when the check
# ends (also on Ctrl-C, SIGTERM or SIGHUP, and after the watchdog stopped the tests; one left by a check killed by
# SIGKILL is removed by the next check, tools/checks.py prune). The tests run in the background: SIGTERM or SIGHUP to
# check.sh stops them at once (SIGTERM to the watchdog, which stops its tree); a Ctrl-C reaches them too, and they end
# with their summary; a SIGINT to check.sh alone stops them CHECK_STOP_SECONDS later (20; for the tests) if they have
# not ended by then. An edit or a commit in the checkout during the run
# changes nothing in it; uncommitted work is said ("not tested: commit it first"). JAX's compilation cache stays the
# one the checkouts share. --worktree tests the folder itself, as before.
#
# The receipt. A whole run of a snapshot (neither --changed nor -- ARGS) leaves its receipt in
# <git-common-dir>/dyna_jax-checks/<tree of HEAD>.json, the same from every worktree (tools/checks.py): the commit,
# the branch, the flags, the result, the duration, the counts of the tests (passed, skipped, failed, known failures),
# the failed tests and the reasons of the skips; while it runs, "running" with the pid of check.sh (tools/locks.py
# lists those).
#
# The real data. --full needs HYTWIN_USECASES, HYTWIN_REPO, HYTWIN_PINDISC and HYTWIN_PINDISC_REFERENCE (case 48 of
# tests/test_cea.py, T02.5), four folders (tests/conftest.py says what each holds). check.sh first reads the lines
# NAME=value of ~/.config/dyna_jax/env ($DYNA_JAX_ENV_FILE otherwise; a leading ~ expanded, quotes removed, # for a
# comment on its own line or after a space) without overwriting a variable already set; --full then stops at once
# (exit 2) when one of the four is not a folder, turns a relative one into an absolute path (from the checkout: the
# tests run in the snapshot), and a test skipped for lack of its real data fails (DYNA_JAX_REAL_DATA=1,
# tests/conftest.py).
#
# The known failures of the GPU mode (tests/known_failures.toml, their reason and the task that saw them): under --gpu
# tests/conftest.py marks each xfail, not strict: the check is green with them alone, red on any other failure, and
# its summary counts those that still fail and those fixed.
#
# --jobs auto (the default) takes min(8, nproc / 4 rounded to the nearest) processes, at least 1; --jobs 1 runs the
# tests in series in one process, as before. With --gpu the default is 1 (each process opens its own CUDA context on
# the shared GPU); an explicit --jobs N with --gpu is accepted. In several processes a test module runs whole in one
# process, and the tests marked gpu or render run in series in one process (tests/conftest.py; decision
# docs/decisions/2026-11-28-parallel-check.md). Without pytest-xdist in $PYTHON, auto runs in series and says so,
# an explicit N > 1 is refused. CHECK_DRY_RUN=1 prints the test command (without the JUnit report of the receipt)
# and runs nothing (tests/test_check_tools.py).
#
# The tests keep the programs that JAX compiles in ~/.cache/dyna_jax/jax-compilation-cache and read them back in the
# next test module and the next run: tests/conftest.py sets it (JAX_COMPILATION_CACHE_DIR, its threshold, the guard of
# its size; decision docs/decisions/2026-11-28-compile-cache.md); --no-compile-cache exports
# JAX_ENABLE_COMPILATION_CACHE=false, which turns it off and leaves the folder as it is.
#
# JAX runs on the CPU unless --gpu or DYNA_JAX_GPU=1 is given, and never preallocates the GPU memory:
# the GPU is shared by the sessions and the app's server (docs/decisions/2026-11-20-gpu.md).
#
# The tests never hang (decision docs/decisions/2026-11-30-check-watchdog.md). In several processes a process of tests
# that dies is not replaced (--max-worker-restart 0: a replacement could wait without end): the run ends within
# minutes, failed, and its summary names the test, the process, the cause (node down) and the number of tests not run
# (tests/conftest.py). pytest runs under tools/watchdog.py, which relays its output (its stderr merged into its stdout,
# in their order): when pytest writes nothing for CHECK_IDLE_MINUTES (default 15, 30 with --gpu) while its processes
# use less than 1 s of CPU per minute, or nothing for three times that (45 min at least) whatever the CPU, the
# watchdog says so, sends
# SIGINT to pytest for its summary, stops its tree 2 min later if need be, and the gate fails ("tests: stalled"); a
# pytest killed by a signal is said so ("pytest died: signal 6", the gate "tests: ended by signal 6").
# CHECK_IDLE_SECONDS, in seconds, is for the tests of the watchdog.
#
# Exit status 0 only when every gate passes, 2 on a usage error (or missing real data, or no snapshot), 128 + n when
# the signal n stopped the check.
#
# bash reads a script as it runs it, from where it stands in the file: the whole script is one group { ... }, read
# before it starts, so that an edit of this file during a check changes nothing of the run (a check of 03/12 read the
# new text after a SIGTERM and ran its tests again).
{
set -u
cd "$(git rev-parse --show-toplevel)" || exit 2
checkout=$PWD
# the variables of the machine (the real data), before anything reads the environment
envfile=${DYNA_JAX_ENV_FILE:-$HOME/.config/dyna_jax/env}
if [ -f "$envfile" ]; then
  number=0
  while IFS= read -r line || [ -n "$line" ]; do
    number=$(( number + 1 ))
    line=${line%$'\r'}
    trimmed=${line#"${line%%[![:space:]]*}"}
    case "$trimmed" in ''|'#'*) continue ;; esac
    name=${trimmed%%=*}
    if [ "$name" = "$trimmed" ] || [[ ! "$name" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]]; then
      echo "$envfile, line $number: expected NAME=value, not: $line" >&2
      exit 2
    fi
    value=${trimmed#*=}
    case "$value" in
      \"*\"*|\'*\'*) quote=${value:0:1}; value=${value:1}; value=${value%%"$quote"*} ;;   # its end: a comment
      *) value=${value%%[[:space:]]#*}; value=${value%"${value##*[![:space:]]}"} ;;  # a comment, trailing blanks
    esac
    case "$value" in '~') value=$HOME ;; '~/'*) value=$HOME/${value:2} ;; esac
    [ -n "${!name+set}" ] || export "$name=$value"
  done < "$envfile"
fi
full=0
gpu=0
jobs=auto
snapshot=1
status_only=0
changed=0
cache=1
partial=0
selection=()
expected="expected --full, --gpu, --jobs N (an integer >= 1 or auto), --no-compile-cache, --status, --changed,"
expected+=" --worktree, -- ARGS"
while [ $# -gt 0 ]; do
  case "$1" in
    --full) full=1 ;;
    --gpu) export DYNA_JAX_GPU=1 ;;
    --jobs) [ $# -ge 2 ] || { echo "--jobs needs a value: $expected" >&2; exit 2; }
            jobs=$2; shift ;;
    --jobs=*) jobs=${1#--jobs=} ;;
    --no-compile-cache) export JAX_ENABLE_COMPILATION_CACHE=false; cache=0 ;;
    --status) status_only=1 ;;
    --changed) changed=1; partial=1 ;;
    --worktree) snapshot=0 ;;
    --) shift
        [ $# -gt 0 ] || { echo "-- needs the arguments of pytest that select the tests" >&2; exit 2; }
        selection=("$@"); partial=1
        break ;;
    *) echo "unknown option $1: $expected" >&2; exit 2 ;;
  esac
  shift
done
[ "${DYNA_JAX_GPU:-}" = "1" ] && gpu=1
if [ $changed -eq 1 ] && [ ${#selection[@]} -gt 0 ]; then
  echo "--changed and -- ARGS both choose the tests: give one of them" >&2
  exit 2
fi
case "$jobs" in
  auto) ;;
  ''|*[!0-9]*|0*) echo "--jobs $jobs: expected an integer >= 1 or auto" >&2; exit 2 ;;
esac
for name in CHECK_IDLE_MINUTES CHECK_IDLE_SECONDS CHECK_STOP_SECONDS; do
  case "${!name:-1}" in                                       # unset or empty: the default
    ''|*[!0-9]*|0*|???????*) echo "$name=${!name}: expected an integer from 1 to 999999" >&2; exit 2 ;;
  esac
done
PY="${PYTHON:-$HOME/venv-dyna-jax/bin/python}"
BIN="$(dirname "$PY")"
if [ $status_only -eq 1 ]; then
  options=()
  [ $full -eq 1 ] && options+=(--full)
  [ $gpu -eq 1 ] && options+=(--gpu)
  exec "$PY" tools/checks.py status "${options[@]}"
fi

if [ $full -eq 1 ]; then
  missing=()
  for name in HYTWIN_USECASES HYTWIN_REPO HYTWIN_PINDISC HYTWIN_PINDISC_REFERENCE; do
    if [ -z "${!name:-}" ]; then
      missing+=("  $name is not set")
    elif [ ! -d "${!name}" ]; then
      missing+=("  $name=${!name} is not a folder")
    else
      export "$name=$(cd "${!name}" && pwd)"             # absolute: the tests run in the snapshot
    fi
  done
  if [ ${#missing[@]} -gt 0 ]; then
    printf '%s\n' "--full runs the tests on the real data:" "${missing[@]}" \
      "write the four folders in $envfile, one line NAME=value each (a leading ~ expanded; tests/conftest.py" \
      "says what each holds), or export them" >&2
    exit 2
  fi
  export DYNA_JAX_REAL_DATA=1
fi

if [ "$gpu" = "1" ]; then
  export JAX_PLATFORMS=cuda,cpu         # the GPU by default, the CPU still there; fails without a GPU
else
  export JAX_PLATFORMS=cpu
fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1
failed=()

if [ "$jobs" = auto ]; then
  if [ "$gpu" = "1" ]; then
    processes=1
  else
    processes=$(( ($(nproc) + 2) / 4 ))
    [ $processes -gt 8 ] && processes=8
    [ $processes -lt 1 ] && processes=1
  fi
else
  processes=$jobs
fi
if [ $processes -gt 1 ] && ! "$PY" -c "import xdist" 2> /dev/null; then
  if [ "$jobs" = auto ]; then
    echo "pytest-xdist is not installed in $PY: the tests run in series (--jobs 1)"
    processes=1
  else
    echo "pytest-xdist is not installed in $PY: pip install pytest-xdist==3.8.0 (extra dev of pyproject.toml)," \
      "or --jobs 1" >&2
    exit 2
  fi
fi
tests=("$PY" -m pytest -q -p no:cacheprovider)
[ $full -eq 1 ] && tests+=(--slow)
[ $processes -gt 1 ] && tests+=(-n "$processes" --dist loadgroup --max-worker-restart 0)
tests+=(--durations=30)                                       # the 30 slowest tests, at the end
if [ -n "${CHECK_IDLE_SECONDS:-}" ]; then
  idle=$CHECK_IDLE_SECONDS
elif [ -n "${CHECK_IDLE_MINUTES:-}" ]; then
  idle=$(( CHECK_IDLE_MINUTES * 60 ))
elif [ "$gpu" = "1" ]; then
  idle=1800                                                   # a GPU test may wait for the shared GPU
else
  idle=900
fi
silence=$(( idle * 3 ))                                       # whatever the CPU: above the longest silent test
[ $silence -lt 2700 ] && silence=2700                         # (15 min alone, 30/11)

watched() {    # the tests under the watchdog of the folder tested, with these more arguments of pytest
  run=("$PY" "$PWD/tools/watchdog.py" --idle "$idle" --max-silence "$silence" -- "${tests[@]}" "$@")
}
choose() {     # --changed: the test files that name what the branch changed, in the folder tested
  [ $changed -eq 1 ] || return 0
  local listing
  if [ $snapshot -eq 1 ]; then
    listing=$("$PY" tools/checks.py changed) || return 1
  else
    listing=$("$PY" tools/checks.py changed --worktree) || return 1
  fi
  [ -z "$listing" ] || mapfile -t selection <<< "$listing"
}
real_data() {
  [ $full -eq 0 ] || for name in HYTWIN_USECASES HYTWIN_REPO HYTWIN_PINDISC HYTWIN_PINDISC_REFERENCE; do
    echo "$name=${!name}"
  done
}
if [ "${CHECK_DRY_RUN:-}" = "1" ]; then
  choose || exit 2
  real_data
  [ $snapshot -eq 0 ] || echo "the snapshot of HEAD $(git rev-parse --short HEAD) would be tested" \
    "(a detached worktree under ${TMPDIR:-/tmp})"
  watched "${selection[@]}"
  printf '%q ' "${run[@]}"; echo
  exit 0
fi

step() { printf '\n== %s\n' "$1"; }
snapdir=""
receipt=""
child=""
commit=""
listed() {     # the first ten lines of $1, and how many more
  local count
  count=$(printf '%s\n' "$1" | wc -l)
  printf '%s\n' "$1" | head -10
  [ "$count" -le 10 ] || echo "... and $(( count - 10 )) more"
}
untested() {   # what of the checkout the snapshot does not hold: uncommitted work, a HEAD that moved
  local dirty now
  dirty=$(git -C "$checkout" status --porcelain)
  if [ -n "$dirty" ]; then
    echo "not tested: the uncommitted work of $checkout (commit it first):"
    listed "$dirty"
  fi
  now=$(git -C "$checkout" rev-parse HEAD)
  [ -z "$commit" ] || [ "$now" = "$commit" ] || echo "not tested: HEAD of $checkout moved during the check" \
    "(${commit:0:7} tested, ${now:0:7} now)"
}
cleanup() {    # remove the snapshot (once)
  [ -n "$snapdir" ] || return 0
  cd "$checkout" || return 0
  if ! git worktree remove --force "$snapdir/tree" > /dev/null 2>&1; then
    rm -rf "$snapdir/tree"
    git worktree prune
  fi
  rm -rf "$snapdir"
  snapdir=""
}
conclude() {   # the receipt of the run (its status, the signal that stopped it or nothing), then the snapshot removed
  if [ -n "$receipt" ]; then
    "$PY" tools/checks.py end --id "$receipt" --commit "$commit" --status "$1" --signal "$2" \
      --junit "$snapdir/junit.xml" --failed "${failed[@]}" || echo "the receipt could not be written" >&2
    receipt=""
  fi
  [ -z "$snapdir" ] || untested
  cleanup
}
timer=""
stop() {       # a signal: the tests stop with it, else exit now
  local number=$2
  if [ -n "$child" ]; then
    stopped="$1 $number"
    if [ "$1" != INT ]; then
      kill -TERM "$child" 2> /dev/null                        # the watchdog stops the tree of the tests
    elif [ -z "$timer" ]; then                                # a Ctrl-C reached them too: their summary; if not,
      ( sleep "${CHECK_STOP_SECONDS:-20}"; kill -TERM "$child" 2> /dev/null ) &       # they are stopped later
      timer=$!
    fi
    return
  fi
  conclude $(( 128 + number )) "$1"
  exit $(( 128 + number ))
}
stopped=""
trap 'stop INT 2' INT
trap 'stop TERM 15' TERM
trap 'stop HUP 1' HUP
trap cleanup EXIT

if [ $snapshot -eq 1 ]; then
  commit=$(git rev-parse HEAD)
  branch=$(git symbolic-ref -q --short HEAD)
  snapdir=$(mktemp -d "${TMPDIR:-/tmp}/dyna_jax-check.$$.XXXXXX") || exit 2
  if ! git worktree add --detach --quiet "$snapdir/tree" "$commit"; then
    echo "no snapshot of HEAD in $snapdir: check the folder, or tools/check.sh --worktree" >&2
    exit 2
  fi
  cd "$snapdir/tree" || exit 2
  step "snapshot of HEAD $(git rev-parse --short HEAD) (${branch:-detached}) in $PWD"
  untested
  "$PY" tools/checks.py prune || echo "the snapshots of checks that died were not pruned" >&2
  if [ $partial -eq 0 ]; then
    options=(--commit "$commit" --branch "$branch" --checkout "$checkout" --pid $$ --jobs "$processes")
    [ $full -eq 1 ] && options+=(--full)
    [ $gpu -eq 1 ] && options+=(--gpu)
    [ $cache -eq 0 ] && options+=(--no-compile-cache)
    receipt=$("$PY" tools/checks.py begin "${options[@]}") || { echo "no receipt for this run" >&2; receipt=""; }
    [ -z "$receipt" ] || tests+=(--junitxml="$snapdir/junit.xml")
  fi
fi
if [ $full -eq 1 ]; then
  step "real data"
  real_data
fi

step "dyna_jax is imported from the folder tested"
where=$("$PY" -c "import dyna_jax, pathlib; print(pathlib.Path(dyna_jax.__file__).resolve().parents[1])")
if [ "$where" != "$PWD" ]; then
  echo "dyna_jax comes from $where, not from $PWD: run from the root of this checkout" >&2
  failed+=("import location")
fi

step "pyflakes"
"$BIN/pyflakes" dyna_jax tests tools meshes oracle bench verification || failed+=("pyflakes")

step "API audit (one public entry per operation)"
"$PY" tools/audit_api.py --strict > /dev/null || failed+=("API audit")

if [ -d docs/decisions ]; then                                # not in the public repository
  step "generated indexes (docs/api-audit/README.md, docs/decisions/README.md)"
  "$PY" tools/audit_api.py --check-index || failed+=("index of the API audit")
  "$PY" tools/decisions_index.py --check || failed+=("index of the decisions")
fi

step "import contracts (.importlinter, docs/architecture.md)"
contracts=$("$BIN/lint-imports" --no-cache 2>&1); status=$?
echo "$contracts" | tail -4
[ $status -eq 0 ] || failed+=("import contracts")

step "tests (JAX_PLATFORMS=$JAX_PLATFORMS)"
if [ $processes -gt 1 ]; then
  echo "$processes processes (pytest-xdist; --jobs 1 for one)"
else
  echo "1 process"
fi
label=tests
[ $full -eq 1 ] && label="tests --slow"
choose || failed+=("the tests of the diff")
if [ $changed -eq 1 ] && [ ${#selection[@]} -eq 0 ]; then
  echo "--changed: no test file names what the branch changed; no test run"
  status=0
else
  [ ${#selection[@]} -eq 0 ] || echo "only: ${selection[*]}"
  watched "${selection[@]}"
  "${run[@]}" &                            # in the background: a signal to check.sh is handled at once (stop)
  child=$!
  status=""
  while [ -z "$status" ]; do
    wait "$child"; code=$?
    kill -0 "$child" 2> /dev/null && continue                 # a trap interrupted the wait: the tests go on
    if [ -n "$stopped" ] && [ $code -gt 128 ]; then           # the trap, or the tests ended meanwhile: their status
      wait "$child"; again=$?
      [ $again -eq 127 ] || code=$again
    fi
    status=$code
  done
  child=""
  [ -z "$timer" ] || kill "$timer" 2> /dev/null
fi
case $status in
  0) ;;
  124) failed+=("$label: stalled") ;;                         # tools/watchdog.py stopped it
  *) if [ $status -gt 128 ]; then                          # pytest, or the watchdog itself, killed
       failed+=("$label: ended by signal $(( status - 128 ))")
     else
       failed+=("$label")
     fi ;;
esac

if [ -n "$stopped" ]; then
  set -- $stopped
  printf '\nstopped by SIG%s\n' "$1" >&2
  conclude $(( 128 + $2 )) "$1"
  exit $(( 128 + $2 ))
fi
if [ ${#failed[@]} -eq 0 ]; then
  printf '\nall gates passed (%d min %02d s)\n' $(( SECONDS / 60 )) $(( SECONDS % 60 ))
  conclude 0 ""
else
  printf '\nfailed: %s (%d min %02d s)\n' "${failed[*]}" $(( SECONDS / 60 )) $(( SECONDS % 60 )) >&2
  conclude 1 ""
  exit 1
fi
exit
}

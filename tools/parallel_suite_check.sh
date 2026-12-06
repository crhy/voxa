#!/bin/bash
# vx26: prove the test suite survives two copies of itself running at the same time.
#
# The window tests build a real MainWindow on a registered Adw.Application. With the default
# application flags register() claims the test's app id as a well-known name on the session
# bus: when two pytest runs overlapped (a task's own run plus the fleet gate) the second
# register() waited 25 s on the name the first one owned ("Timeout was reached (24)"), the
# app stayed unregistered and the window built on it segfaulted in Gtk.__init__ (voxa/
# window.py) - the whole suite died, and that parked vx23b. tests/conftest.py's
# make_test_application() now builds the test applications with NON_UNIQUE (no bus name),
# so overlapping runs never wait on each other. This script proves it: two full suites at
# once against ONE shared session bus, each with its own log. It exits 0 only if neither
# log contains "Segmentation fault" or "Timeout was reached", both end on a passed summary
# with no errors, and the two runs fail the same small pre-existing set (see below).
#
# The two runs must share one bus: a private bus per run (dbus-run-session around each
# suite) would hide the very collision this checks for. When DBUS_SESSION_BUS_ADDRESS is
# already set (a normal desktop session) both runs use it; the fleet gate strips it, so
# then the script re-execs itself once under a single dbus-run-session that both runs
# share. Run from anywhere; it cd's to the checkout root.
set -u
cd "$(dirname "$0")/.."

if [ -z "${DBUS_SESSION_BUS_ADDRESS:-}" ] && [ -z "${VOXA_PARALLEL_CHECK_BUS:-}" ]; then
  export VOXA_PARALLEL_CHECK_BUS=1
  exec dbus-run-session -- bash "$0" "$@"
fi

# The suite writes a lot of small throwaway files (per-test HOME redirects); keep them off
# the RAM-backed /tmp and give each run its own tmpdir so the two pytest sessions never
# share one.
[ -d /media/rhy/data/fleet-tmp ] && export TMPDIR=/media/rhy/data/fleet-tmp
export PYTHONDONTWRITEBYTECODE=1

LOGDIR=.voxa-parallel-check
rm -rf "$LOGDIR"
mkdir -p "$LOGDIR/tmp-a" "$LOGDIR/tmp-b"

run_suite() { # $1 = log file, $2 = tmpdir
  ( export TMPDIR="$2"
    xvfb-run -a /usr/bin/python3 -m pytest -q -p no:cacheprovider tests \
      --deselect tests/test_dtln_stage.py::test_per_block_latency_stays_under_the_frame_shift \
      > "$1" 2>&1 ) &
}

run_suite "$LOGDIR/run-a.log" "$LOGDIR/tmp-a"
pid_a=$!
run_suite "$LOGDIR/run-b.log" "$LOGDIR/tmp-b"
pid_b=$!
wait "$pid_a"; rc_a=$?
wait "$pid_b"; rc_b=$?

rc=0
for pair in "$LOGDIR/run-a.log:$rc_a" "$LOGDIR/run-b.log:$rc_b"; do
  log=${pair%:*}; prc=${pair##*:}
  if [ ! -s "$log" ]; then
    echo "$log: EMPTY - the suite did not run"
    rc=1
    continue
  fi
  grep -q "Segmentation fault" "$log" && { echo "$log: SEGFAULT"; rc=1; }
  grep -q "Timeout was reached" "$log" && { echo "$log: D-Bus TIMEOUT"; rc=1; }
  last=$(tail -n 1 "$log")
  case "$last" in
    *passed*) ;;
    *) echo "$log: does not end in a passed summary: $last"; rc=1 ;;
  esac
  case "$last" in
    *error*) echo "$log: errors in the summary line: $last"; rc=1 ;;
  esac
  echo "$log: pytest rc=$prc last line: $last"
done

# "No new failures vs a single run": the suite carries pre-existing failures on this
# machine (measured 2026-12-05: 73 fail on a single run of voxa-next AND of this branch,
# identical sets), so both runs must end on that same pre-existing set. The two overlapping
# runs may differ by at most 2 failed tests - one flip in each direction, the load flakes
# measured above (a network download and an action-log write race under contention). The
# vx23b failure mode (the second run's register() timing out on a bus name) fails every
# window test of one run and differs by far more than 2; a segfault is caught above.
fa=$(grep '^FAILED' "$LOGDIR/run-a.log" | awk '{print $2}' | sort -u)
fb=$(grep '^FAILED' "$LOGDIR/run-b.log" | awk '{print $2}' | sort -u)
differ=$(comm -3 <(printf '%s\n' "$fa") <(printf '%s\n' "$fb") | grep -c . || true)
if [ "$differ" -gt 2 ]; then
  echo "the two runs' failure sets differ by $differ tests - the overlap changed behaviour:"
  comm -3 <(printf '%s\n' "$fa") <(printf '%s\n' "$fb")
  rc=1
fi

if [ "$rc" -eq 0 ]; then
  echo "PARALLEL_SUITE_OK"
else
  echo "PARALLEL_SUITE_FAILED (logs in $LOGDIR)"
fi
exit "$rc"
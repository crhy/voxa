#!/bin/sh
# Poll the public relays for new Voxa problem reports and collect them.
#
# Runs every 15 minutes from cron/sysvinit (see install.sh). Reads the maintainer
# nsec from a 0600 file, keeps a local index (state/seen.txt) of every report code
# it has collected, and - only when config.json enables it - sends a plain-text
# summary of each NEW report by e-mail or webhook. Forwarding is OFF by default:
# the server stays quiet and only collects. Reports land in ~/voxa-reports/<code>/.
set -eu

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO=$(dirname "$(dirname "$HERE")")
STATE="$HERE/state"
mkdir -p "$STATE"

KEY="${VOXA_REPORTS_KEY:-$HOME/.config/voxa-reports/key}"
OUT="${VOXA_REPORTS_OUT:-$HOME/voxa-reports}"
PY="${VOXA_REPORTS_PY:-$HERE/venv/bin/python}"
[ -x "$PY" ] || PY=python3

SINCE_FILE="$STATE/since.txt"
SEEN_FILE="$STATE/seen.txt"
touch "$SEEN_FILE"

# First run reaches back 30 days; later runs only look at DMs newer than the last poll.
if [ -s "$SINCE_FILE" ]; then
	SINCE=$(cat "$SINCE_FILE")
else
	SINCE=$(date -u -d '30 days ago' '+%Y-%m-%dT%H:%M:%SZ' 2>/dev/null || date -u -v-30d '+%Y-%m-%dT%H:%M:%SZ')
fi

if [ ! -r "$KEY" ]; then
	echo "voxa-reports-server: no maintainer key at $KEY (expected a 0600 file); nothing to poll." >&2
	exit 1
fi

# Collect: the tool is idempotent per report code, so re-running never duplicates.
# Any extra poll.sh arguments are passed through to the collector (e.g. --relays).
"$PY" "$REPO/tools/voxa-reports.py" --key "$KEY" --out "$OUT" --since "$SINCE" "$@"

# Record this run's time as the cutoff for the next one.
date -u '+%Y-%m-%dT%H:%M:%SZ' > "$SINCE_FILE"

# Anything in OUT whose code is not in the local index is a NEW report: index it
# and forward a plain-text summary if config.json enables forwarding (off by default).
for code in $(ls -1 "$OUT" 2>/dev/null | sort); do
	if ! grep -qxF "$code" "$SEEN_FILE" 2>/dev/null; then
		printf '%s\n' "$code" >> "$SEEN_FILE"
		"$PY" "$HERE/forward.py" --report-dir "$OUT/$code" || true
	fi
done
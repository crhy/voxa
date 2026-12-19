#!/bin/sh
# One-shot install of the Voxa problem-report collector on the always-on server.
#
# Creates a private venv with the pinned delivery libraries (the same versions
# requirements.txt and the Flatpak manifest pin) and wires the 15-minute cron
# job. The maintainer nsec is read from ~/.config/voxa-reports/key (a 0600
# file, never in the repo) - put it there before the first poll or the poll
# exits with a clear message. Run this on the separate collector host, never
# on a developer workstation (rhY 2026-12: "not BigBoy").
set -eu

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

python3 -m venv "$HERE/venv"
"$HERE/venv/bin/pip" install --no-input --disable-pip-version-check "nostr-sdk>=0.45,<0.46" "pycryptodome>=4.8,<5"

mkdir -p "$HOME/.config/voxa-reports" "$HERE/state"
chmod 700 "$HOME/.config/voxa-reports"
if [ -f "$HOME/.config/voxa-reports/key" ]; then
	chmod 600 "$HOME/.config/voxa-reports/key"
else
	echo "Put the maintainer nsec1... in $HOME/.config/voxa-reports/key, then chmod 600 it." >&2
fi

chmod +x "$HERE/poll.sh" "$HERE/forward.py"

# cron: poll every 15 minutes. Any previous Voxa entry is replaced, never duplicated.
(
	crontab -l 2>/dev/null | grep -v 'voxa-reports-server/poll\.sh' || true
	echo '*/15 * * * * '"$HERE"'/poll.sh >> '"$HERE"'/state/poll.log 2>&1'
) | crontab -

echo "Installed: poll.sh runs every 15 minutes; reports land in \$HOME/voxa-reports/<code>/."
echo "Forwarding stays off until tools/voxa-reports-server/config.json says otherwise."
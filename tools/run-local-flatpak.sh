#!/bin/sh
# Run this checkout with the installed Voxa Flatpak's dependencies and settings.
set -eu

repo_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)
flatpak_bin=${VOXA_FLATPAK_BIN:-/usr/bin/flatpak}

if ! "$flatpak_bin" info io.github.crhy.voxa >/dev/null 2>&1; then
    echo "Install the Voxa Flatpak before running this checkout." >&2
    exit 1
fi

echo "Starting Voxa from $repo_dir" >&2
exec "$flatpak_bin" run \
    --command=sh \
    --filesystem="$repo_dir:ro" \
    --cwd="$repo_dir" \
    --env="PYTHONPATH=$repo_dir" \
    --env=PYTHONDONTWRITEBYTECODE=1 \
    io.github.crhy.voxa -eu -c '
        # Keep runtime setup aligned with packaging/flatpak/voxa.
        : "${GSK_RENDERER:=gl}"
        export GSK_RENDERER
        if [ "${XDG_SESSION_TYPE:-}" = x11 ] || {
            [ -n "${DISPLAY:-}" ] && [ -z "${WAYLAND_DISPLAY:-}" ];
        }; then
            case ",${GSK_DEBUG:-}," in
                *,full-redraw,*) ;;
                *) GSK_DEBUG="${GSK_DEBUG:+$GSK_DEBUG,}full-redraw" ;;
            esac
            export GSK_DEBUG
        fi
        export PATH="/app/lib/nvml${PATH:+:$PATH}"
        export LD_LIBRARY_PATH="/app/lib/nvml:/app/lib/cuda${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        exec python3 -m voxa "$@"
    ' voxa-local-test "$@"

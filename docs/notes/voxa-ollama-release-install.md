---
name: voxa-ollama-release-install
description: vx23 + vx23b - the Ollama install button authenticates the official GitHub release against the SHA-256 that release publishes, installs into a user-owned prefix (~/.local outside the Flatpak, the app's own data folder inside it), and never asks for a password; the update path and the refused cases are tested against a fake HTTP server.
metadata:
    pinned: false
---

crhy/voxa#132 task vx23 replaced the install the Preferences button runs. The
old path (fetch `ollama.com/install.sh`, match it against `PINNED_SCRIPT_DIGESTS`,
pipe the verified bytes to `pkexec sh -s`) is **no longer wired to anything**:
`voxa/preferences_mixin.py` now calls `voxa/installer.py::install_ollama_release`.

The rule carried over from [[voxa-verify-before-root]] — **no network response
is ever passed directly to a root shell** — is now satisfied structurally: on
this path there is no privileged process at all.

What the button does (task: "most users do NOT run Strata - one GPU free for
Voxa, big brain = Claude or ChatGPT"):

1. **Architecture first.** `host_arch()` maps `x86_64`/`aarch64` to Ollama's
   published assets (`ollama-linux-amd64.tar.zst`, `-arm64`, `.tgz` fallback);
   any other machine refuses before the big asset download starts.
2. **The release names its own files.** GitHub's `/releases/latest` redirect
   gives the tag; the release's `sha256sum.txt` asset lists `sha256  name`
   lines. The asset Voxa is about to install must appear in that file — an
   asset nobody published is never downloaded.
3. **Verified, fail closed.** The download is hashed with SHA-256 while it
   streams; a digest that differs from the published one (or an archive with
   no `bin/ollama`, or entries that try to escape the staging folder —
   `tarfile filter="data"`) raises `InstallerError` and the staging folder is
   deleted. Nothing verified is ever moved until everything checks out.
   `.tar.zst` decompresses with Python 3.14's stdlib `compression.zstd`, or a
   `zstd` command, or the refusal says so.
4. **User prefix, no password.** Outside the Flatpak the verified folder becomes
   `~/.local/lib/voxa/ollama/<tag>/` and `~/.local/bin/ollama` becomes a
   symlink to it; inside it (vx23b) the prefix is the app's own data folder and
   the layout is `$XDG_DATA_HOME/ollama/<tag>/` plus a `current` symlink. One
   `os.replace` each, so an update lands atomically and the old link keeps
   working until the new one is in place. A re-install over an existing version
   replaces it and drops the superseded release folder.
5. **No service step is needed, so none is taken.** Voxa starts and stops the
   server itself (`voxa/server.py` runs `ollama serve`,
   `BackendCapabilities.managed=True`), and Spaced is sysvinit-only, so no
   systemd unit is created or named. pkexec stays where it belongs: only the
   legacy pinned-digest path (`install_ollama`) could ever touch it, and the
   button no longer calls it.
6. **One click inside the Flatpak too** (vx23b). The shipped form is the
   Flatpak, and most of its users have no Ollama yet. Inside the sandbox
   `install_ollama_release` installs into the app's own data folder
   (`~/.var/app/io.github.crhy.voxa/data/ollama/<tag>/`), which the sandbox
   can write and the host sees at the **same absolute path** — no new
   `--filesystem` permission. `voxa/server.py` resolves the program with
   `voxa/installer.py::ollama_program`: the host's `ollama` on PATH first
   (checked through the existing `flatpak-spawn --host` channel), else the
   installed one at `.../ollama/current/bin/ollama`, and the GPU runners in
   `lib/ollama` sit beside `bin/` as in the archive. The Preferences subtitle
   says where the install lands, and the status/model check finds the new
   binary without restarting Voxa.

`tests/test_release_install_vx23.py` runs all of this against a fake HTTP
server on 127.0.0.1 serving a miniature release: good checksum installs, bad
checksum refuses (and leaves nothing behind), no network says so, unsupported
arch refuses before downloading, a tar that tries to escape the prefix is
rejected, and an update over an existing install replaces it.

Still open for #132: the versioned Spaced host helper (privileged installs stay
Spaced's job), GPU-variant asset choice (rocm/mlx/jetpack assets), and the
flatpak-to-host capability protocol. The legacy `install_ollama` and
`PINNED_SCRIPT_DIGESTS` remain only as the reviewed-digest route their tests
cover; nothing in the app calls them. Related: [[voxa-verify-before-root]],
[[voxa-flatpak-host-access-approved]].

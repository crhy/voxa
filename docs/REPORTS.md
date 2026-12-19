# Report a problem (task vrep1)

Voxa is easy to run on an unusual machine, which means its logs are the most
useful thing a maintainer can read - and the most private thing a user has.
So the report is OPT-IN, ANONYMISED, PREVIEWED, and sent end-to-end encrypted
over Nostr: no account, no login, no server we run. The privacy promise the
dialog shows verbatim:

> Your report is encrypted so only the Voxa developers can read it. It does
> not include your name, and nothing is sent unless you press Send.

Both sides live in this repo: the app half is `voxa/report.py` (build) and
`voxa/reportsend.py` (encrypt + deliver) behind the Help menu item and the
voice command; the maintainer half is `tools/voxa-reports.py` plus
`tools/voxa-reports-server/` (collect on an always-on host).

## The user side

**Help menu → "Report a problem…"** or the voice command **"Voxa, send a
problem report"** opens the same dialog. The voice command only opens it - it
never sends anything by itself. The dialog offers:

- a short form for what went wrong,
- **Logs from the last** 10 / 30 / 120 minutes (default 30),
- a checkbox **"Include what was said (helps with hearing problems)"** - OFF
  by default: without it every transcript becomes `<speech: N words>`,
- a **preview of every file exactly as it will be sent**, and
- **Send report** (one click, no login) and **Save report** (the local zip).

Nothing leaves the machine unless Send is pressed. A failed send says plainly
what happened and the report stays on the machine - Save report always works.

### What the report carries

- `report.txt` - the report code (`VXR-7K3P-QM`) and the description.
- `system.json` - Voxa version + commit, Flatpak runtime, distro (os-release
  NAME/VERSION only), kernel, CPU model + cores, RAM, every GPU (vendor,
  model, driver, VRAM), the chosen brain/engine and whether it is loaded, the
  STT model + device, the TTS voice, echo-cancel mode, audio devices, session
  type and desktop.
- `performance.json` - the last measured turns' stage timings and a 10-second
  idle CPU/RAM/GPU sample.
- `logs/` - `barge.log`, `actions.jsonl` and the app log (when one exists)
  for the chosen window.

Before anything is written the **anonymiser** replaces: the home path with
`~`, the user name with `<user>`, the hostname with `<host>`, IP and MAC
addresses, e-mail addresses, anything matching a key/token/secret/password
assignment, and every value the secrets store ever held. Transcripts and her
replies are replaced by `<speech: N words>` unless the checkbox is on. The zip
is capped at 5 MB; over the cap the oldest log lines are trimmed first (the
preview says so) and the system/performance facts are never touched.

### How it is sent

Every send uses a **fresh throwaway Nostr keypair**, so reports are anonymous
and unlinkable to each other or to the machine:

1. the zip is encrypted with AES-256-GCM under a fresh random 32-byte key;
2. the ciphertext is uploaded to the public **Blossom** blob servers listed in
   `voxa/data/report_servers.json` (BUD-02/11, signed with the throwaway key);
3. ONE **NIP-17/NIP-44** encrypted direct message goes to the maintainers'
   npub over the public relays from the same file, carrying the report code,
   a short summary, the blob URLs + sha256s, and the blob key.

Success means at least 2 relays and 1 blob server accepted. The recipients
live in `voxa/data/report_recipients.json` - **empty on purpose** until a real
maintainer npub is provisioned and round-trip verified from the collector
host; until then Send stays disabled with an accurate explanation and only
the local preview and Save paths work. A test key never ships there.

## The maintainer side: the collector

`tools/voxa-reports.py` is the other half. Given the maintainer nsec it
fetches the DMs from the relays, downloads each blob, verifies its sha256,
decrypts it with the key the DM carries, and saves every report to
`~/voxa-reports/<code>/`. It is idempotent (an already-collected code is
skipped) and takes `--since` to only look at DMs newer than a point in time.
It reads the key from `~/.config/voxa-reports/key` - a 0600 file, never in
the repo - and it belongs on a **separate always-on server**, not a developer
workstation (rhY, 2026-12: "put it on a different server, not BigBoy").

```sh
# One report, by hand, on the collector host:
tools/voxa-reports.py --key ~/.config/voxa-reports/key --since 2026-12-01
```

### Installing the collector server

`tools/voxa-reports-server/` is a self-contained install. On the collector
host, as the maintainer user:

```sh
sh tools/voxa-reports-server/install.sh
# then: put the maintainer nsec1... in ~/.config/voxa-reports/key (chmod 600)
```

`install.sh` creates a private venv with the pinned delivery libraries
(`nostr-sdk`, `pycryptodome` - the same versions `requirements.txt` and the
Flatpak manifest pin) and adds a cron job that runs `poll.sh` every 15
minutes. Any scheduler that runs `poll.sh` on that cadence works the same
(sysvinit wrapper included). `poll.sh`:

- polls the relays with the 0600 nsec and collects new reports into
  `~/voxa-reports/<code>/` (extra arguments are passed through to the
  collector, e.g. `poll.sh --relays ws://...`),
- keeps a **local index** in `tools/voxa-reports-server/state/` (the codes
  seen in `seen.txt`, the `--since` cutoff in `since.txt`),
- forwards a plain-text summary of each NEW report **only when configured**:
  `config.json` ships with `"email": null, "webhook": null` - set `"email"`
  to an address (delivered through a local SMTP agent) or `"webhook"` to an
  HTTPS URL (POSTed as `{"text": ...}`) to be notified. The forwarded summary
  is the plain-text `report.txt` the collector wrote - never the encrypted
  blob, never anything the reporter did not opt into.

## Production provisioning status

Pending, by design: no real maintainer recipient is provisioned yet, so
`report_recipients.json` ships empty, Send is disabled with the explanation
above, and delivery is recorded as pending. Once the maintainer npub exists
and a report has round-tripped app → relays/Blossom → collector host, add the
npub to `report_recipients.json` - nothing else changes.
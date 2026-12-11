# Spaced Linux + Voxa — YouTube tour: filming script and coverage matrix

A source-backed filming script for a YouTube promotional walkthrough of **Spaced Linux**
operated and narrated by **Voxa**: every installed theme, dictation, basic web/search, and a
YouTube video actually playing in VLC as the final scene.

Nothing here is uploaded, published or released by this document. It records what to film,
what is verified, and what still needs implementation.

## 1. Sources and revisions (recorded 2026-12-10)

| Source | Revision / value | What it backs |
|---|---|---|
| voxa checkout (`strata/vdemo01-voxa-spaced-tour-script`) | `653f18b9`, base `origin/strata/vaudit05-voxa-media-lifecycle` = same commit (ancestor verified) | All Voxa tools, intents, spoken lines cited below |
| voxa `docs/CAPABILITIES.md`, `docs/VOICE_COMMANDS.md`, `docs/ROADMAP.md`, `CHANGELOG.md` | last updated 2026-12-02; version "Unreleased" after 0.1.10 (2026-11-26) | Feature statuses, command phrases |
| spaced checkout (`/home/rhy/strata-fleet/repos/spaced`) | `563c4ca` ("CHANGELOG: the live session picks the test page at boot (#455)"), `VERSION` = **12.26** | Theme architecture, Compiz, GPU Manager, delivery docs |
| spaced `README.md` | "Spaced Linux 12.26 is the current release" | 12.26 release claims |
| spaced `CHANGELOG.md` | "## 12.26 - **not yet released**" | The two Spaced sources disagree about 12.26's release status; this script records both and never claims an installed feature from a "not yet released" section |
| Host `/etc/os-release` (read-only query) | Spaced Linux **11.26.4**, `BUILD_ID 11.26.4-2` | What is actually installed on the filming machine |
| Host theme catalog `/usr/share/spaced-themes/themes.json` | **14 entries** enumerated 2026-12-10 (see §5) | Theme tour — re-enumerate at rehearsal, never hardcode |
| Audit report `/Voxa/docs/audits/2026-12-10-performance-reliability.md` | 2026-12-10, findings A01–A10 | Known defects that bound what can be claimed on camera |

**Base-branch status (honest record):** the fleet ran `vaudit02`–`vaudit05` on 2026-12-10 with
`rc=0: no changes` (fleet `status.txt`), and `vaudit01` is parked/failed. The audit fixes
(A01 backend lifecycle, A02 dictation ownership, A06 media lifecycle, A08 theme completion) are
**not in this lineage**. Scenes below mark every cue those findings touch as *needs rehearsal* or
*needs implementation*, and §11 gives the acceptance cases for the queued follow-up tasks
(`vdemo02-voxa-theme-tour-controls`, `vdemo03-voxa-filming-controls-and-vlc`).

## 2. How to read this script

- **SAY TO VOXA:** a line spoken to the assistant on camera. Leave a beat for her reply.
- **OPERATOR:** a keyboard/mouse/terminal action by the human (never voiced by Voxa).
- **NARRATION:** the human's voice-over. Factual, enthusiastic, concise. No invented benchmarks.
- **Expected result:** what must be visible/audible for the take to pass.
- **Status marks:** `available` = shipped and checked against code/docs on this host;
  `optional` = chapter or B-roll, not in the main cut; `unverified` = needs a live rehearsal
  before it may be claimed on camera; `needs implementation` = the cue exists in documentation
  but the controlling code is not built yet (queued task named).
- Voxa's spoken replies depend on the chosen character and TTS voice. The lines below are the
  **expected tool results** from the code (`voxa/agent/tools/*`), not guaranteed verbatim TTS.

## 3. Ground rules for filming

1. **No install, update or reboot is a filming step.** Opening Spaced Update, Welcome, Bazaar or
   GPU Manager and *showing* them is fine; completing an install, an OS update or a restart is
   not. Voice cues `install_app` / `uninstall_app` / `update_system` exist and work in
   documentation, but this cut narrates them instead of running them.
2. **Isolated display for unattended rehearsal.** Theme switches, dictation typing and VLC
   playback change the desktop. Rehearse unattended only on a separate X session or a VM
   (`dbus-run-session` + a private `XDG_RUNTIME_DIR`), never on rhY's active desktop while
   nobody watches. A live rehearsal with rhY present is still required for: the theme tour
   completion behaviour (A08), dictation typing into the right window (A02), and the VLC finale
   picture/sound (A06). Record it in the take log.
3. **Quiet machine for live audio.** Before any spoken scene: `uptime` load < 3 and
   `pactl list sink-inputs` shows nothing else playing. Never lower or mute rhY's volume
   (`docs/notes/voxatest-never-lower-volume.md`). Tell rhY before any run that plays sound or
   records the mic (`docs/notes/voxa-tell-before-live-audio-tests.md`).
4. **Clean up every take.** Close the windows the take opened (Pluma, VLC, browser tabs),
   delete the scratch document, restore the recorded starting theme (§4), set Voxa to PAUSE.
5. **Keep model/GPU settings unchanged.** Do not switch Voxa's backend, brain or GPU preferences
   for the camera. The default small brain stays Spaced 0.8b from the pinned release; the Strata
   engine at 127.0.0.1:8080 is not benchmarked or reconfigured inside filming.
6. **No duplicate backends, no new refusal behaviour.** Reuse the shipped tools and intents
   named below. Voxa has no guardrails by design (core tenet, rhY 2026-11-26): do not add
   confirm prompts or voice-blocked actions to make the cut "safer".

## 4. Setup and reset (one-time, before filming — not filming steps)

### Setup

1. **Install Voxa.** The host has no Voxa Flatpak installed (`flatpak list` shows none; the
   config dir `~/.var/app/io.github.crhy.voxa` remains from earlier installs). Install the
   release bundle per `README.md`:
   `flatpak install --user Voxa-<version>-x86_64.flatpak` then `flatpak run io.github.crhy.voxa`,
   or run from source (`.venv/bin/python voxa.py`). Record the version actually filmed.
2. **Install the VLC Flatpak** (finale prerequisite): `flatpak install -y flathub org.videolan.VLC`.
   Voxa matches the installed variant — the Flatpak first (the filmed, shipped path), then a native
   `vlc` binary (`voxa/agent/player.py`, `vlc_variant`) — so a native-only install also works, but
   the Flatpak is what gets filmed. An explicit "in vlc" request additionally verifies playback
   within a bounded MPRIS wait (vdemo03). Verify with `flatpak list | grep org.videolan.VLC`.
3. **Choose the finale YouTube URL.** rhY picks one video before filming (license-safe, stable,
   loads fast). It stays a placeholder `YOUTUBE_URL` in the script — the cue works with any
   URL because `play_video` resolves the address with yt-dlp (`voxa/agent/ytdlp.py:76`,
   `resolve(query_or_url)`).
4. **Record the starting theme** (read-only): `gsettings get org.mate.interface gtk-theme`.
   Reset target for cleanup: **Spaced Linux Dark** (the shipped default).
5. **Voxa state:** wake word chosen, a character picked, **ACTIVE** on, backend healthy (dot +
   word beside the backend selector). First-run welcome picks a Whisper model that fits the
   machine (#94) — let it, do not force one.
6. **Re-enumerate the theme catalog at rehearsal** (runtime, never a fixed list):

   ```bash
   python3 -c "import json; [print(t['name']) for t in json.load(open('/usr/share/spaced-themes/themes.json'))['themes']]"
   ```

   14 entries on 2026-12-10: Spaced Linux Dark, Spaced Linux Light, Mac OS X, Windows 3.11,
   Windows XP, Windows 7 Light, Windows 7 Dark, Ubuntu, Linux Mint, Windows 11 Light,
   Windows 11 Dark, GeoWorks, Android, Hyprland. **If the day-of count differs, film the
   count the catalog reports.**

### Reset after each take

- Close Pluma, VLC and any browser tab Voxa opened; delete the scratch document from
  `~/Documents` (note its name in the take log).
- Restore the recorded starting theme: `SAY TO VOXA: "change to the Spaced Linux Dark theme"`,
  or set the recorded `gsettings` value back by hand.
- Voxa → **PAUSE** (or OFFLINE between setups).

## 5. Coverage matrix

Every documented Spaced desktop feature, its source, its state on the installed host
(11.26.4-2, queried 2026-12-10), and how the cut covers it. `installed` means a read-only host
query confirmed it; `12.26 claim` means the spaced source/CHANGELOG describes it but the host
does not have it — narration must say so on camera or carry the caption from §1.

| # | Feature | Source | On this host (11.26.4-2) | Coverage | Status |
|---|---|---|---|---|---|
| 1 | 14 coordinated themes | spaced `docs/MATE-theming.md`; `/usr/share/spaced-themes/themes.json` | installed: 14 entries enumerated (§4.6) | Scene 3, visible | available; paced tour with observable completion shipped (vdemo02, `theme_tour`) |
| 2 | Wallpaper / icons / panel / dock coordination per theme | `docs/MATE-theming.md` §3, `docs/matepanel.md` | installed: `spaced-switch-theme`, `cairo-dock-core` 3.5.1; `spaced-wallpapers` 2026.10-2 (12.26 needs 2026.12-1 for Hyprland/Sun wallpapers — check the Hyprland wallpaper at rehearsal, it may fall back) | Scene 3, visible | available |
| 3 | Compiz cube + zoom by voice | voxa `voxa/agent/tools/compiz.py`; spaced `docs/COMPIZ.md` | installed: compiz 0.8.18+spaced11.26.3, compizconfig-settings-manager | Scene 4, visible | available 🧪 (tests pass; live desktop check needed) |
| 4 | Workspaces (4 horizontal + 1 vertical profile) | `docs/COMPIZ.md` | installed | Scene 4, narration + operator keys (no voice tool exists) | optional/narration |
| 5 | Welcome first-run app | `spaced-welcome` deb 0.1.23 + Flatpak `io.github.crhy.SpacedWelcome` 0.1.13; `spaced-welcome.desktop` | installed | Scene 5, visible (show only) | available |
| 6 | SpacedBazaar + signed `spaced-github` catalog + Flathub | Flatpak `io.github.crhy.SpacedBazaar` 0.1.16; spaced `docs/APPLICATION-DELIVERY.md` | installed | Scene 5, visible (show only) | available |
| 7 | APT + Flatpak delivery model | spaced `README.md`, `docs/APPLICATION-DELIVERY.md` | installed (system) | Scene 5, narration | available |
| 8 | Spaced Update UI (system + Flatpak, OS Release tab) | updater `APP_VERSION 0.2.3` at `/usr/lib/spaced-linux/spaced-update.py`; `spaced-update.desktop` | installed | Scene 6, visible (show only — no update run) | available |
| 9 | Update restore point (Timeshift before every upgrade) | 12.26 CHANGELOG #449 | `timeshift` 26.11.1-1 binary installed, but the shipped updater predates the integration | Scene 6, narration | unverified / 12.26 claim |
| 10 | Boot fallback notice ("update did not boot") | 12.26 CHANGELOG #449 item 3 | not installed | Scene 6, narration | 12.26 claim |
| 11 | GPU Manager: pick the desktop GPU, 3-minute trial guard, auto-revert | 11.26.4 CHANGELOG #426; `/usr/local/bin/spaced-gpu-manager` (from `spaced-mate-default-settings` 11.26.4-2); `spaced-gpu-driver-manager.desktop` | installed | Scene 6, visible (show inventory only) | available |
| 12 | GPU Manager multi-role (AI & compute → `CUDA_VISIBLE_DEVICES`, Games → render offload; "Move my screen" fix) | 12.26 CHANGELOG #426/#439 | **not installed**: the host manager has no `CUDA_VISIBLE_DEVICES` handling | Chapter B, narration | 12.26 claim |
| 13 | Spaced-branded printer test page, Letter/A4 choice | 12.26 CHANGELOG #441/#455 | **not installed**: no `default-testpage.pdf.distrib` diversion, no `spaced-testpage-live`; only the plain cups `default-testpage.pdf` | Scene 6, narration | 12.26 claim — do not film the cups default as Spaced's |
| 14 | NVIDIA recovery (transactional installer, rollback, console recovery) | `docs/NVIDIA-RECOVERY.md`; `spaced-nvidia-installer` installed | installed | Chapter C, visible (show only) | available |
| 15 | Installer (Calamares) + live USB try-before-install | spaced `README.md` "Try it and install it", `docs/BOOTING.md` | **not on an installed host**: no `calamares` package, no `/usr/local/bin/install-spaced-linux` | Chapter A, narration + B-roll from a live USB/VM | optional; cannot be run here |
| 16 | Voxa dictation: mode, spoken punctuation, "scratch that" correction | voxa `voxa/agent/spoken_text.py` (`_PHRASES`, `_STOP`, `_UNDO`), `docs/VOICE_COMMANDS.md` | Voxa tooling in repo; app not installed yet (§4.1) | Scene 7, visible | 🧪 + A02 open (vaudit02 landed no changes) → **needs rehearsal** |
| 17 | Voxa website open / web search / read / click / go back | voxa `voxa/agent/tools/browser.py`, `web.py`; CAPABILITIES evidence (open_site 3/3, web_search 2/2, read_page+click_on+search_web 4/4) | — | Scene 8, visible | available ✅ |
| 18 | Voxa plays a YouTube URL in VLC | voxa `media.py:play_video` → `ytdlp.resolve(url)` → `VlcPlayer` | **VLC not installed** (§4.2 installs it); A06 addressed for explicit "in vlc" requests (vdemo03): variant matching + bounded MPRIS verification, failures reported | Scene 9, visible | needs setup + **needs rehearsal**; live picture/sound check stays manual |
| 19 | Screenshots (B-roll) | voxa `voxa/agent/tools/screenshot.py` | — | optional B-roll | 🧪 |

The changelog was checked beyond this example list: other 12.26 items (X-server CVE rebuild,
`spaced-mirrors` #451, Audacious PipeWire login fix, tray-gap fix, versionless Flatpak updates,
`make release` one-command #450, HiDPI window frames #445, Hyprland glass/blur rules #445) are
build-time or not installed; none is filmed. Installed-line items already shipped in 11.26.4/4-1/4-2
(portal guard, one polkit prompt per update run, cross-remote Flatpak updates, benchmark harness
#424, `spaced-init-gen` #431, sound-device naming #429) need no camera time.

## 6. Main cut (~11:40)

One take per scene. Screen recorded at 1080p; room microphone recorded separately so the
operator's voice and Voxa's are both clean.

The demo runner (`demo_session`, vdemo03) walks these same scenes as chapters: each chapter
narrates its line and invokes only the registered tools below, advancing on narration completion
rather than fixed sleeps. "start the demo" paces by hand (next/back/repeat), "start the demo by
itself" runs the cut on its own; "rehearse the demo" estimates the narration and tour durations
before filming, and the `cues` action exports the measured per-chapter timings for the editing
pass. The scene headings below remain the authority for the cut; the runner's chapters mirror them.

### Scene 1 — Cold open (0:00–0:25)

- **OPERATOR:** fade in on the default desktop (Spaced Linux Dark).
- **NARRATION:** "This is Spaced Linux. And this is Voxa — for the next eleven minutes she
  drives the whole desktop. Nothing on this machine is a cloud service."
  *(Honesty: say "nothing on this machine is a cloud service" only for what is on screen —
  local recognition, local model, local files. Web answers and the online TTS voice do use the
  network; see §9.)*
- **Expected result:** clean desktop, Voxa window visible, ACTIVE.
- **Caption:** `Spaced Linux · Voxa — a voice-driven tour`.
- **Transition:** cut to desktop pass.

### Scene 2 — What Spaced Linux is (0:25–1:05)

- **OPERATOR:** open the Brisk Menu, Caja, one settings window; slow pan across the desktop.
- **NARRATION:** "A complete desktop built on Devuan, MATE and Compiz. It starts with sysvinit —
  there is no systemd anywhere in it. System packages come from a signed APT repository; desktop
  apps come from Flatpak."
- **Expected result:** menu, file manager and a settings window open cleanly.
- **Caption chips:** `Devuan · sysvinit · MATE · Compiz · Flatpak-first`.
- **Source:** spaced `README.md`, `AGENTS.md`.
- **Transition:** push into the theme selector.

### Scene 3 — Theme tour: all 14 themes (1:05–4:40)

- **NARRATION (intro):** "One choice coordinates the whole desktop — the GTK theme, the icons,
  the window frames, the cursor, the wallpaper, the panel layout and the dock. Fourteen looks,
  from Windows 3.11 to Hyprland. The count on screen is the catalog on this machine; we re-check
  it every time we film."
- **OPERATOR (once, terminal, read-only):** run the §4.6 enumeration command; the printed list
  is the tour order and the on-screen count.
- **Start the tour:**
  - **SAY TO VOXA:** `"start the theme tour"` (route: `_TOUR_START` → `theme_tour`,
    `voxa/agent/intents.py:327`, `voxa/agent/tools/themetour.py`).
  - **Expected audible:** "The theme tour: <N> themes. <first theme line>." — the first theme is
    applied and confirmed before the line is spoken; `<N>` is the runtime catalog count.
- **Per theme (×13 more, ~13 s each):**
  - **SAY TO VOXA:** `"next theme"` (route: `_TOUR_NEXT` → `theme_tour`, `intents.py:334`).
  - **Expected audible:** "<Name> — <one fact line>." (`_NARRATION` in `themetour.py`), spoken
    only after the Spaced switcher has exited cleanly and the desktop's GTK theme key confirms
    the switch (`themetour.py`, `_switch`). A switch that fails, hangs or cannot start is
    reported as a failure and stops the tour — never narrated as done.
  - **Expected result:** wallpaper, icons, frames, panel edge/size and dock change together.
    macOS and Android move the panel to the top and start Cairo Dock at the bottom; Ubuntu uses
    a 72 px left panel; the rest keep the 30 px bottom panel (spaced `AGENTS.md`,
    `docs/matepanel.md`).
  - **Caption:** `<Name>` + one fact line for highlight themes (e.g. "Windows XP — nostalgic,
    still fast"; "Hyprland — a theme preset in spaced-switch-theme, not a Wayland session").
- **Optional hands-off variant:** `"start the theme tour and move on every 15 seconds"` advances
  by itself; `"pause the theme tour"` / `"resume the theme tour"` hold and pick the tour up;
  each theme is narrated as it lands. `"previous theme"` steps back.
- **Tour order (from the 2026-12-10 catalog):** Spaced Linux Dark, Spaced Linux Light, Mac OS X,
  Windows 3.11, Windows XP, Windows 7 Light, Windows 7 Dark, Ubuntu, Linux Mint, Windows 11
  Light, Windows 11 Dark, GeoWorks, Android, Hyprland. The tour walks the catalog in this order;
  the recorded starting theme goes back at the end in Scene 10's reset.
- **Ending and recovery:** `"stop the theme tour"` ends the tour and puts the theme recorded at
  tour start back ("Back to the theme you started with."); `"restore my theme"` does the same
  without ending anything else. If a take is interrupted, re-issue `"start the theme tour"` —
  it re-records the snapshot and starts from the first catalog entry.
- **Status:** `available` — paced tour with observable completion shipped by vdemo02
  (`theme_tour`; acceptance §11, tests `tests/test_demo_theme_tour.py`). A live rehearsal with
  rhY present is still required (§2).
- **Transition:** cube rotation out of the current theme.

### Scene 4 — Compiz: cube, zoom, workspaces (4:40–5:40)

- **SAY TO VOXA:** `"rotate cube right"` → cube turns one face (uses the user's Compiz binding,
  default `Ctrl+Alt+Right`; `voxa/agent/tools/compiz.py:26`).
- **SAY TO VOXA:** `"rotate cube left"` → turns back.
- **SAY TO VOXA:** `"spin cube"` … then `"stop spinning the cube"` → slow spin, then stop.
  *(Say the full phrase: a bare "stop" routes to the media player, `_STOP` → `media_control`,
  not to the spin. `intents.py:611` `_CUBE_SPIN_STOP` matches "stop spinning" / "stop the cube".)*
- **SAY TO VOXA:** `"zoom in"` → "Zooming in." … `"zoom in more"` … `"zoom out"` …
  `"reset zoom"` → "Back to normal size." (`compiz.py:289–294`).
- **NARRATION (workspaces):** "The cube's faces are the workspaces — four across, one below.
  Workspace navigation itself is a keyboard thing here; the cube is the voice-driven part."
  *(No voice workspace tool exists in `compiz.py`'s action list; do not claim one.)*
- **Expected result:** cube faces rotate, desktop zooms, spin stops and returns.
- **Status:** `available` 🧪 (built, tests pass; live desktop check needed).
- **Transition:** cut to the menu.

### Scene 5 — Welcome, Bazaar, catalog (5:40–6:45)

- **OPERATOR:** open **Spaced Linux Welcome** from the menu (`spaced-welcome.desktop`).
- **NARRATION:** "First run: Welcome offers the apps worth installing, or just the ones you
  want. It also brings in SpacedBazaar afterwards."
- **OPERATOR:** open **Spaced Bazaar** (Flatpak `io.github.crhy.SpacedBazaar`). Browse the
  signed Spaced catalog and Flathub. **Show, do not install.**
- **NARRATION:** "System packages come from the signed APT repository. Apps come from Flatpak —
  Bazaar is one window for both, and Voxa can drive it by voice when you want her to."
  *(The `install_app`/`uninstall_app` tools exist — `voxa/agent/tools/appstore.py:182` — and the
  spoken flow is documented 🧪 in CAPABILITIES, but per §3.1 this cut narrates it instead of
  running an install on camera.)*
- **Expected result:** Welcome and Bazaar windows open; catalog visible.
- **Caption:** `APT + Flatpak · signed Spaced catalog`.
- **Status:** `available` (installed: Welcome 0.1.23/0.1.13, Bazaar 0.1.16).
- **Transition:** cut to Spaced Update.

### Scene 6 — Update, recovery, GPU Manager (6:45–7:45)

- **OPERATOR:** open **Spaced Update** (`spaced-update.desktop`). Show the OS Release tab
  (installed vs latest), Check for Updates, and the separate system/Flatpak steps.
  **Do not press Install / Update System.**
- **NARRATION:** "One window for the system and every app. A GPU change is a trial: after the
  reboot you confirm it within three minutes, and if you do not, a boot service puts the old
  configuration back by itself — a card that shows no picture never strands you."
  *(Installed 11.26.4 behaviour, CHANGELOG #426. The 12.26 additions — a Timeshift restore point
  before every upgrade and the automatic boot fallback — get the caption `in 12.26; this machine
  runs 11.26.4-2` and are not claimed as installed.)*
- **OPERATOR:** open **GPU Manager** (`spaced-gpu-manager`). Show the inventory and the
  "Use for Desktop" choice. **Do not apply, do not reboot.**
- **NARRATION (printer test page, honest):** "The 12.26 release also ships a Spaced-branded
  printer test page with a Letter/A4 choice. This machine runs 11.26.4, so that one is a
  changelog item today, not a feature on screen."
- **Expected result:** Update, GPU Manager windows open; no transaction started.
- **Status:** updater/GPU-Manager UI `available`; restore point + boot fallback `unverified`
  (12.26 claims); printer test page `not installed` (12.26 claim).
- **Transition:** cut to Pluma.

### Scene 7 — Dictation into a fresh scratch document (7:45–9:10)

- **SAY TO VOXA:** `"open Pluma"` → Pluma opens (`open_app`, `voxa/agent/tools/applications.py:85`).
- **SAY TO VOXA:** `"new document"` → a fresh empty document (`_NEW_DOC` → `file_dialog`
  action=new, `intents.py:3305`; the app's own New shortcut).
- **SAY TO VOXA:** `"start dictation"` → caption reads **Dictating** (`is_start_dictation`,
  `intents.py:1857`; phrase list at `intents.py:1823`).
- **Dictate (operator speaks, Voxa types):**
  1. `"This desktop was typed by voice period"` → text appears with the period.
  2. `"It runs on your own hardware comma and stays fast"` → comma typed (`spoken_text.py:20–32`
     `_PHRASES`: period, comma, colon, semicolon, question mark, exclamation mark, new line,
     new paragraph, quotes).
  3. `"new line"` then a deliberately fumbled sentence, then `"scratch that"` → the last
     dictated sentence is removed (`spoken_text.py:36` `_UNDO`), demonstrating correction.
  4. Redo the sentence correctly.
- **SAY TO VOXA:** `"stop dictation"` (`_STOP` in `spoken_text.py:34`: "stop dictating",
  "stop dictation", "end dictation", "that's all").
- **Optional:** `"clean up the text"` → `cleanup_text` fixes spelling/grammar in the document
  (CAPABILITIES 🧪).
- **SAY TO VOXA:** `"save file"` → she asks "What should I save the file as?" → say
  `"Spaced tour demo"` → saved (`file_dialog` action=save, `intents.py:3300`).
- **Expected result:** every spoken word typed into the fresh document; punctuation lands; the
  fumbled sentence disappears on "scratch that"; the file saves.
- **Status:** 🧪 built, tests pass — **needs rehearsal**: audit A02 (typing can act on the wrong
  window and after stop; vaudit02 landed no changes). Recovery cue: if text lands anywhere else,
  say "stop dictation", close the document, close Pluma, and redo the take; note the defect in
  the take log and keep the A02 label on camera claims.
- **Transition:** cut to the browser.

### Scene 8 — The website, a search, and reading a real result (9:10–10:15)

- **SAY TO VOXA:** `"open spacedlinux dot com"` → the project website opens in the browser Voxa
  controls (`_SPOKEN_URL`/`_URL` → `open_url`, `intents.py:3038–3046`,
  `voxa/agent/tools/browser.py:137`). Typed form `"open spacedlinux.com"` routes the same way.
- **Expected audible:** "Opened the website." / "Opened <title>." (`web.py:51–52`).
- **NARRATION:** "She drives her own browser — the same window she reads, clicks and searches in."
- **SAY TO VOXA:** `"search the web for Spaced Linux"` → `web_search` (`_SEARCH_WEB`,
  `intents.py:352` → `browser.py:267`), answered from the results with the source.
- **SAY TO VOXA:** `"read this page"` → `read_page` (`intents.py:1495` → "Here's what's on the
  page.", `web.py:64`).
- **SAY TO VOXA:** `"click on <a visible result>"` → `click_on` (`intents.py:1498` →
  "Clicked <text>.", `web.py:87`); then `"go back"` → `go_back` (`intents.py:1528`).
- **Optional (planned, a few seconds slower):** `"Search Wikipedia for Linux"` — the local model
  plans it and `search_web` opens the results in her browser (CAPABILITIES ✅, evidence 4/4 with
  read_page/click_on; planner-routed, so allow a beat).
- **Expected result:** site opens, a search runs, a real result is read and clicked, and back
  works — all on camera, no pre-filled pages.
- **Status:** `available` ✅ (action-log evidence: open_site/open_url 3/3, web_search 2/2,
  read_page+click_on+search_web 4/4, CAPABILITIES "Evidence").
- **Transition:** hold on the site, then cut to the finale setup.

### Scene 9 — Finale: a YouTube URL playing in VLC (10:15–11:10)

- **PREREQUISITE (setup, §4.2):** the VLC Flatpak is installed (a native `vlc` also works; the
  Flatpak is what gets filmed). An explicit "in vlc" request never degrades to the browser: with
  no VLC installed the cue fails explicitly (`media.py:116–118`) and the scene must not claim VLC.
- **OPERATOR:** the finale URL is rhY's choice, filled into `YOUTUBE_URL` before filming (or set
  `VOXA_DEMO_YOUTUBE_URL` and run the demo runner, §10).
- **SAY TO VOXA:** `"watch YOUTUBE_URL in vlc"` → `_WATCH_VLC` → `play_video {player: vlc}`
  (`intents.py:2187–2189`) → yt-dlp resolves the URL (`ytdlp.py:76`) → `VlcPlayer(variant).play`
  launches the matched VLC (`player.py:246–293`) → a bounded MPRIS wait confirms playback began
  (`player.py:200–222`, `media.py:109–131`).
  *(Do not say "play YOUTUBE_URL" — that routes to `play_music`, audio-only with a local-music
  search first. "play the video YOUTUBE_URL in vlc" routes the same way. Without "in vlc" the
  request keeps the old VLC-or-browser behaviour, so always say "in vlc" for this scene.)*
- **Expected audible:** "Playing <title>." — said only after playback is observed
  (`media.py:131`). Failure lines, each honest: "VLC isn't installed, so I can't play that in
  VLC." / "I couldn't resolve YOUTUBE_URL for VLC: <reason>." / "I couldn't start VLC." /
  "VLC started, but playback didn't begin."
- **Expected result:** VLC opens with the chosen video playing picture and sound.
- **Verification limits (A06, addressed for the explicit path):** the bounded MPRIS observation
  proves the player reports playing within `PLAYBACK_VERIFY_SECONDS` (20 s); it cannot prove
  picture and sound are correct. The final picture/sound check stays a manual pre-publish step
  (audit §"Filming capabilities", item 6). Recovery cue: if the cue fails, check
  `flatpak list | grep org.videolan.VLC`, re-run the cue once, and if it still fails, fall back to
  the narrated browser result and label the take.
- **Status:** `needs rehearsal` (A06 closed for the explicit path by **vdemo03**; acceptance in §11).
- **Transition:** let the video play ~15 s, then cut to the close.

### Scene 10 — Close (11:10–11:40)

- **OPERATOR:** clean desktop; website on screen: spacedlinux.com, then voxaai.me.
- **NARRATION:** "Spaced Linux and Voxa. Download them at spacedlinux.com. The tour you just saw
  ran on this machine: fourteen themes, a document typed by voice, a real search, and that video
  in VLC — driven by sayings, not clicks."
- **SAY TO VOXA:** `"Voxa, pause"` → caption **Paused**.
- **Cut to black.** End card: download links, Discord/Telegram.
- **Reset (§4):** restore the recorded theme, close what was opened, delete the scratch file.

## 7. Optional longer chapters (self-contained, for the long cut)

| Chapter | Length | Content | Source | Status |
|---|---|---|---|---|
| A — Install and live USB | ~2:30 | Boot menu, "Start Spaced Linux", live session (user/`1`, root `spaced`, passwordless sudo on the stick only), Calamares steps, rescue tools that stay on the stick (GParted, TestDisk, ddrescue, smartctl) | spaced `README.md` "Try it and install it", `docs/BOOTING.md` | optional; **B-roll from a live USB/VM only** — no install on the filming host |
| B — GPU Manager deep dive | ~1:30 | Inventory, "Use for Desktop", 3-minute trial guard, revert via `spaced-gpu-helper`; then the 12.26 roles (AI & compute → `CUDA_VISIBLE_DEVICES` at login, Games → render offload) and the #439 "Move my screen" fix | `docs/GPU-MANAGER.md`, 12.26 CHANGELOG #426/#439 | installed part available (show only); roles **not installed** — caption `in 12.26` |
| C — Recovery and NVIDIA | ~1:30 | Transactional driver installer, automatic rollback, pre-reboot verification, console recovery commands | `docs/NVIDIA-RECOVERY.md` | available (show only; no driver transaction) |
| D — Voxa: local AI and privacy | ~2:00 | Backends (Ollama / llama.cpp / Strata), default small brain Spaced 0.8b, Faster Whisper on-device, secrets in the system keyring (value never spoken or logged), local action log, wake word, 22 characters, hearing over her own speakers | voxa `README.md`, `docs/CAPABILITIES.md`, `docs/ARCHITECTURE.md` | available 🧪; no benchmarks claimed |
| E — For advanced users | ~1:00 | Plain-text configuration, reproducible live-build, fork-and-rebuild, sysvinit scripts, `spaced-mirrors` (12.26) | spaced `README.md`, `docs/APPLICATION-DELIVERY.md`, `docs/MIRRORS.md` | narration; `spaced-mirrors` **not installed** (12.26 claim) |

## 8. YouTube title / description / chapter template

**Title candidates** (pick one; no invented claims):

1. `Spaced Linux — the whole desktop, driven by voice`
2. `I let a local voice assistant run my Linux desktop for 12 minutes`
3. `Spaced Linux + Voxa: 14 themes, voice dictation, and a YouTube finale`

**Description template:**

```text
Spaced Linux is a systemd-free desktop built on Devuan, MATE and Compiz, with Voxa — a local-first
voice assistant — driving the tour: every installed theme, dictation into a fresh document, a real
web search, and a YouTube video playing in VLC at the end.

Filmed on Spaced Linux <installed version, e.g. 11.26.4-2> with Voxa <version filmed>.
Items marked "in 12.26" in the video are release/source claims, not features on this machine.

Download: https://spacedlinux.com  ·  Voxa: https://voxaai.me
Releases: https://github.com/crhy/spaced/releases · https://github.com/crhy/voxa/releases
Community: Discord / Telegram (links from the README)

Chapters:
0:00 Cold open
0:25 What Spaced Linux is
1:05 Theme tour — all <N> themes
4:40 Compiz cube and zoom
5:40 Welcome, Bazaar, APT + Flatpak
6:45 Update, recovery, GPU Manager
7:45 Dictation by voice
9:10 Website, search, reading a result
10:15 YouTube in VLC — the finale
11:10 Close

Local-first, not local-only: speech recognition, the AI model and your files stay on the machine;
web answers and the online speech voice use the network.
```

**Chapter rule:** the theme-chapter count and order come from the runtime enumeration (§4.6) on
the filming day, never from this document's list.

## 9. Music-free narration option

- Default: a quiet music bed under the operator narration, stopped by `"Voxa, stop the music"`
  in the cold open (also demos hearing over playing audio).
- **Music-free variant:** no bed at all — Voxa's TTS plus the operator's voice only. Every scene
  works unchanged; the cold-open stop cue is dropped.
- Voice honesty (from the shipped script's own checks, `spaced docs/VIDEO-SPACED-VOXA-SCRIPT.md`):
  the spoken voice is fetched from an online service (Edge TTS) unless switched to the offline
  eSpeak NG voice. For any "nothing left this room" line, either use the offline voice for that
  line or qualify it ("nothing you said was sent to an AI company" is not true of web answers —
  say what is true on screen).

## 10. Capability checklist: current vs missing (registry/intent references)

**Already shipped (verified against the registry on 2026-12-10, 265 tools registered):**

| Capability | Tool / code |
|---|---|
| Theme switch by voice | `change_theme` — `voxa/agent/tools/desktoptheme.py:17` (runtime catalog read from `/usr/share/spaced-themes/themes.json`) |
| Paced theme tour: every installed theme, next/previous/pause/resume/stop, observable completion, serialization, snapshot restore | `theme_tour` — `voxa/agent/tools/themetour.py` (runtime catalog; switcher observed: exit code + GTK key confirmation; vdemo02) |
| Cube / zoom / spin | `compiz_control` — `voxa/agent/tools/compiz.py` (actions: cube_right, cube_left, spin, spin_stop, zoom_in, zoom_in_more, zoom_out, zoom_reset, zoom_left, zoom_right) |
| Dictation mode, punctuation, correction | `is_start_dictation` (`intents.py:1857`), `_PHRASES`/`_STOP`/`_UNDO` (`voxa/agent/spoken_text.py:20–37`) |
| New/save document | `file_dialog` new/save (`intents.py:3300–3307`) |
| Open site / URL | `open_site`, `open_url` (`voxa/agent/tools/browser.py:123/137`) |
| Web search, read, click, back | `web_search` (`browser.py:267`), `search_web`/`read_page`/`click_on`/`go_back`/`browse` (`voxa/agent/tools/web.py:167–260`) |
| YouTube play/search, channel, media control | `play_video` — with `player=vlc`: variant matching + bounded MPRIS playback verification, failures reported (vdemo03, `media.py:109–131`); `play_music`, `play_latest`, `set_youtube_channel`, `media_control`, `now_playing` (`voxa/agent/tools/media.py`); `play_youtube`, `search_youtube` (`browser.py:244/252`) |
| Narration chapter engine for this cut | `demo_session` — `voxa/agent/tools/demosession.py` (vdemo03): chapters advance on narration completion, not fixed sleeps; start/next/back/pause/resume/stop/repeat/restore; rehearsal mode; cue-timing export; restore runs at the end |
| Spoken capability check + read-only health preflight | `desktop_capabilities` and `demo_health` — `voxa/agent/tools/demohealth.py` (vdemo04): the registry as it is now, with available/unavailable/unverified per check; the preflight reuses vdemo03's cue probes (`demosession.tool_problems`) plus session/brain/voice/VLC/yt-dlp checks; every check is bounded and cached, nothing is launched, downloaded or switched |
| Action receipts and redacted timing records | `demo_health` what_happened/report (vdemo04): the last action-log record with elapsed time, cancellation and observed outcome — never retried; the rehearsal report redacts dictated text, credentials and URLs by default |
| Update / install by voice (not filmed) | `update_system` (`voxa/agent/tools/sysupdate.py:132`), `install_app`/`uninstall_app` (`voxa/agent/tools/appstore.py:182`) |
| Screenshot, apps, windows, volume, timers | `take_screenshot`, `open_app`/`close_app`/`minimize_all`/`list_open_windows`, `system_volume`, `set_timer`/`tell_time` |

**Missing for this cut (each names the queued task that owns it):**

| Gap | Evidence | Owner |
|---|---|---|
| Dictation target ownership and stop ordering | A02 — vaudit02 ran `rc=0: no changes`; live typing risk remains | unqueued fix; rehearsal discipline until then |
| Backend lifecycle ownership (start/stop races) | A01 — vaudit01 parked/failed | unqueued; avoid backend switches while filming |
| Voice workspace navigation | no workspace action in `compiz.py`; cube covers faces only | not queued — narration only |
| Spin-stop phrase ambiguity | bare "stop" → `media_control` stop (`_STOP`), not `spin_stop` (`intents.py:611`) | script workaround: say "stop spinning the cube"; CAPABILITIES' "'spin cube' … 'stop'" row should be corrected |

The two vdemo03 gaps above shipped: the narration chapter engine is `demo_session`
(`voxa/agent/tools/demosession.py` — chapters advance on narration completion, next/back/repeat,
pause/resume/stop, rehearsal mode, cue-timing export, restore at the end), and VLC variant
matching + bounded playback verification is `vlc_variant` + `MprisPlayer.wait_until_playing`
(`voxa/agent/player.py`) with the explicit path in `media.py:_play_video_in_vlc`. The default
play_video path (no "in vlc") still reports at launch and keeps its browser fallback.

## 11. Acceptance cases for the next two tasks

**vdemo02-voxa-theme-tour-controls** (A08 + the all-theme tour):

1. The tour enumerates the catalog at runtime from `/usr/share/spaced-themes/themes.json`; a test
   with a fixture catalog of any length (not 14) passes, and no hardcoded theme list exists in the
   tour code.
2. Controls: start / next / previous / pause / stop. Steps are serialized — a second command
   cannot overlap a running switch (panel, wallpaper, dock work).
3. Completion is observable: the result distinguishes "switched" from "switcher launched"; a fake
   failed switcher launch must return `ok=false` with an explicit failure line (the A08 repro).
4. Stop/restore returns to the theme recorded at tour start, and a later user change is never
   overwritten by the tour.
5. All tests run on fakes or an isolated display; none touches rhY's active desktop settings.

**vdemo03-voxa-filming-controls-and-vlc** (narration, chapters, verified finale):

1. Chapters advance when narration audio completes, not on fixed sleeps; next/back/repeat and
   pause/resume/stop work; rehearsal mode renders the whole cut with timings and no desktop side
   effects; restoration runs at the end.
2. VLC selection matches the installed variant (native or Flatpak); with neither installed the
   tool fails explicitly — a VLC scene never silently degrades to the browser without saying so.
3. After `play_video`, playback is verified within a bounded deadline (player state / MPRIS
   metadata); a fake failed spawn must not return `ok=true` (the A06 repro).
4. The finale cue `"watch <user-chosen URL>"` is exercised end-to-end on an isolated display with
   a fixture URL; the live picture/sound check is documented as still required before publish.
5. Narration output carries no invented benchmarks; every capability label matches
   `docs/CAPABILITIES.md` status or is marked unverified.

## 12. Command proofread table

Every voice cue in the cut, checked against the router and registry on 2026-12-10
(`voxa/agent/intents.py`, `voxa/agent/tools/*`, registry built with `default_registry()`,
265 tools). The focused regression test `tests/test_demo_script_registry.py` re-checks the
block below against the registry on every run, so a renamed or removed tool breaks the test
until the script is corrected.

```demo-tools
change_theme
theme_tour
demo_session
desktop_capabilities
demo_health
compiz_control
open_app
close_app
minimize_all
list_open_windows
file_dialog
cleanup_text
open_site
open_url
web_search
search_web
browse
read_page
click_on
go_back
play_video
play_music
play_latest
set_youtube_channel
play_youtube
search_youtube
media_control
now_playing
install_app
uninstall_app
update_system
take_screenshot
system_volume
set_timer
tell_time
voxa_help
system_health
```

| Cue (as spoken) | Route | Tool | Expected result line | Verified |
|---|---|---|---|---|
| "change to the Windows XP theme" | `_CHANGE_THEME` (`intents.py:320`) | `change_theme` | "Switching to Windows XP." | yes — catalog name matches; registry has tool |
| "start the theme tour" / "start the theme tour and move on every 15 seconds" | `_TOUR_START` (`intents.py:327`) | `theme_tour` | "The theme tour: <N> themes. <first line>." (dwell advances by itself) | yes — runtime catalog; registry has tool |
| "next theme" / "previous theme" | `_TOUR_NEXT` / `_TOUR_PREVIOUS` (`intents.py:334–342`) | `theme_tour` | "<Name> — <fact line>." after observed completion | yes — serialized switch, honest failure line |
| "pause the theme tour" / "resume the theme tour" | `_TOUR_PAUSE` / `_TOUR_RESUME` (`intents.py:343–344`) | `theme_tour` | "Tour paused." / "Tour resumed." | yes |
| "stop the theme tour" / "restore my theme" | `_TOUR_STOP` / `_TOUR_RESTORE` (`intents.py:345`, `359`) | `theme_tour` | "Back to the theme you started with." | yes — snapshot restore; a later user change is left alone |
| "what theme is on" / "list the themes" | `_TOUR_CURRENT` / `_TOUR_LIST` (`intents.py:354`, `348`) | `theme_tour` | names the current theme / lists the catalog | yes |
| "rotate cube right" / "rotate cube left" | `_CUBE_RIGHT`/`_CUBE_LEFT` (`intents.py:608–609`) | `compiz_control` | cube turns (no line) | yes |
| "spin cube" | `_CUBE_SPIN` (`intents.py:610`) | `compiz_control` spin | slow spin | yes |
| "stop spinning the cube" | `_CUBE_SPIN_STOP` (`intents.py:611`) | `compiz_control` spin_stop | "The cube is not spinning." when idle | yes — bare "stop" would hit `_STOP` → `media_control`; use the full phrase |
| "zoom in" / "zoom in more" / "zoom out" / "reset zoom" / "zoom left" / "zoom right" | `intents.py:3092–3104` | `compiz_control` | "Zooming in." / "Back to normal size." | yes |
| "open Pluma" | app-open rule | `open_app` | app opens | yes |
| "new document" | `_NEW_DOC` (`intents.py:698`) | `file_dialog` new | fresh document | yes |
| "start dictation" / "stop dictation" | phrase list (`intents.py:1823`), `_STOP` (`spoken_text.py:34`) | dictation mode | caption Dictating | yes |
| "period" / "comma" / "new line" while dictating | `_PHRASES` (`spoken_text.py:20–32`) | dictation | punctuation typed | yes |
| "scratch that" | `_UNDO` (`spoken_text.py:36`) | dictation | last sentence removed | yes |
| "save file" | save rule (`intents.py:3300`) | `file_dialog` save | "What should I save the file as?" | yes |
| "open spacedlinux dot com" / "open spacedlinux.com" | `_SPOKEN_URL`/`_URL` (`intents.py:3038–3046`) | `open_url` | "Opened the website." | yes |
| "search the web for Spaced Linux" | `_SEARCH_WEB` (`intents.py:352`) | `web_search` | answer with source | yes |
| "read this page" | `_READ_PAGE` (`intents.py:1495`) | `read_page` | "Here's what's on the page." | yes |
| "click on History" | `_CLICK` (`intents.py:1498`) | `click_on` | "Clicked History." | yes |
| "go back" | `_GO_BACK` (`intents.py:1528`) | `go_back` | page returns | yes |
| "watch YOUTUBE_URL in vlc" | `_WATCH_VLC` (`intents.py:407`, checked at `2187`) | `play_video {player: vlc}` | "Playing <title>." only after observed playback; honest failure lines otherwise (`media.py:109–131`) | yes — vdemo03: variant matching, bounded MPRIS verification, no browser swap; live picture/sound check stays manual |
| "watch YOUTUBE_URL" / "play the video YOUTUBE_URL" | `_WATCH_ANY` / `_PLAY_THE_VIDEO` | `play_video` | "Playing <title>." at launch | yes — resolve accepts URLs (`ytdlp.py:76`); VLC Flatpak required (§4.2); the default path still reports at launch — use "in vlc" for verified playback |
| "start the demo" / "start the demo by itself" | `_DEMO_START` (`intents.py:368`, checked at `2164`) | `demo_session {action: start, auto}` | "The demo: 10 chapters, running by itself. Starting with Cold open." / the first chapter's line | yes — vdemo03 |
| "next scene" / "go back a scene" / "repeat the scene" | `_DEMO_NEXT` / `_DEMO_BACK` / `_DEMO_REPEAT` (`intents.py:372–384`) | `demo_session` | the next/previous/current chapter's line | yes — vdemo03; a chapter whose work has not settled is not left behind |
| "pause the demo" / "resume the demo" | `_DEMO_PAUSE` / `_DEMO_RESUME` (`intents.py:377–378`) | `demo_session` | "Demo paused." / "Demo resumed." | yes — vdemo03; controls stay responsive during narration |
| "stop the demo" / "restore the demo" | `_DEMO_STOP` / `_DEMO_RESTORE` (`intents.py:379`, `385`) | `demo_session` | "Demo stopped." + the theme tour's restore line when the tour started | yes — vdemo03 |
| "rehearse the demo" | `_DEMO_REHEARSE` (`intents.py:386`) | `demo_session {action: rehearse}` | "Rehearsal only — nothing has been touched. 10 chapters, about …" + missing dependencies | yes — vdemo03; read-only, no desktop side effects |
| "what can you do on this desktop" / "what are you able to do on this machine" | `_CAPABILITY_HERE` (vdemo04) | `desktop_capabilities` | "On this desktop I have N tools: M available right now." + named gaps | yes — vdemo04; every registered tool gets a line, blocked ones say the fix; bare "what can you do" still goes to the fixed `voxa_help` overview |
| "check the demo setup" / "demo health" / "is the demo setup ready" / "check the demo setup again" / "clear the checks" | `_HEALTH_CHECK`, `_HEALTH_RECHECK`, `_CLEAR_CHECKS` (vdemo04) | `demo_health {action: check/check+refresh/invalidate}` | "Demo setup checked, read-only — nothing was touched. X of Y checks are available." + per-check status + fixes; "The cached checks are cleared…" for invalidate | yes — vdemo04; reuses vdemo03's cue preflight; bounded and cached; nothing launched |
| "what happened" / "what did you just do" | `_WHAT_HAPPENED` (vdemo04) | `demo_health {action: what_happened}` | "The last thing I did: '…' — <outcome>. It took <elapsed>. Nothing was retried." | yes — vdemo04; reads the existing action log only, never retries |
| "show the rehearsal report" / "cue report" / "rehearsal timings" | `_REHEARSAL_REPORT` (vdemo04) | `demo_health {action: report}` | "Here is the redacted rehearsal report: …" + chapter/cue timings JSON | yes — vdemo04; dictated text, credentials and URLs redacted by default; optional `path` writes the JSON to a file |
| "pause the music" / "resume" | `_PLAY_PAUSE` | `media_control` | player pauses/resumes | yes |
| "Voxa, pause" | window-level | — | caption Paused | yes |
| "install GIMP" / "update Spaced Linux" | `_INSTALL_APP` / `_UPDATE_SYSTEM` | `install_app` / `update_system` | (narrated only — §3.1 forbids running them on camera) | yes, routes exist; not filmed |

## 13. Limitations and unverified items (read before claiming on camera)

1. **Installed vs 12.26.** The host runs 11.26.4-2. Everything from the CHANGELOG's "12.26 - not
   yet released" section (Hyprland glass/blur rules, branded test page, GPU roles, restore points,
   boot fallback, `spaced-mirrors`, wallpapers 2026.12-1) is a source/release claim. The spaced
   README meanwhile calls 12.26 the current release; the script captions both facts rather than
   picking one.
2. **Hyprland is a theme preset**, applied by `spaced-switch-theme` — not a Wayland session
   switch. Its wallpaper may fall back on this host (`spaced-wallpapers` 2026.10-2 installed;
   12.26 needs 2026.12-1). Re-enumerate at rehearsal.
3. **A06 (playback) is addressed for explicit VLC requests** (vdemo03): `play_video` with
   `player=vlc` matches the installed variant, verifies playback within a bounded MPRIS wait and
   reports every failure honestly. The default path (no "in vlc") still reports at launch. The
   finale needs a live picture/sound check by rhY before publish either way — MPRIS proves the
   player is playing, not that picture and sound are correct.
4. **A02 (dictation ownership) is open**: typing acts on the focused window with no per-session
   target check; a wrong-window take is possible. Rehearse; keep the label if it happens.
5. **A01 (backend lifecycle) failed its gate** (parked): do not switch Voxa's backend on camera;
   start her once, healthy, before recording.
6. **A08 (theme completion) is addressed for the tour**: `theme_tour` narrates a theme only after
   the switcher exited cleanly and the GTK theme key confirms it, and reports failed/hung/
   unstartable switches as failures. `change_theme` still says "Switching" without proof — verify
   its takes by eye or `gsettings get org.mate.interface gtk-theme`.
7. **Voxa is not installed on the host yet** (§4.1) and **VLC is not installed** (§4.2); both are
   setup steps, not filming steps.
8. **No benchmark numbers** appear anywhere in this script. Voxa's speed/quality claims stay at
   the documented statuses (🧪/✅) in `docs/CAPABILITIES.md`.
9. **Email/calendar tasks are out of scope** for this cut (already queued elsewhere); no cues for
   them appear above.
10. **The health preflight verifies presence, not performance** (vdemo04): "check the demo setup"
    confirms the theme catalog, switcher, xdotool, brain/voice files, VLC, yt-dlp and the display
    session exist, and says how to fix each gap. It deliberately does not probe network
    reachability, model-server liveness or live picture/sound — those stay unverified in the
    report and must be checked on camera by eye, as §6's scenes already require.
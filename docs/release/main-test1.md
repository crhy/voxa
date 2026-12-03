# Voxa main test build (test1) — local Flatpaks for hands-on testing (not a release)

This is a **local test build of `origin/main`** for rhY to drive by hand. It is **not** a
release: the version is still `0.1.10` (no bump, no tag, nothing pushed to Flathub or the
GitHub Pages update repo). It never auto-updates and never overwrites the published 0.1.10.
Install it to try everything that has merged since the 0.1.10 release, then tell rhY what to
fix before any release is prepared.

- Built from commit **`df17df1`** (branch `strata/vt01-voxa-test-build`, reset onto
  `origin/main` `f31a954`). APP_VERSION `0.1.10`.
- Two bundles: the app (`io.github.crhy.voxa`) and the companion test harness
  (`io.github.crhy.voxatest`). Install one or both.

## What is new since 0.1.10 (grouped by feature)

Everything below merged onto main after the 0.1.10 release commit and is in these bundles.

### Two brains: instant answers on the little brain, deep ones on the strong brain (#116, vb01–vb06)

- A rules router (`voxa/agent/brains.py`) picks the brain per heard question: commands, quick
  lookups and small talk answer on the small brain as before; "explain", "compare", "in
  detail", long multi-question turns and follow-ups stream from an OpenAI-compatible big brain,
  sentence by sentence, into the same speech path so Voxa starts speaking at the first sentence.
- If the big brain has not said anything after **0.8 s** a short bridge line is spoken while it
  keeps thinking and streaming; if it is still thinking at **8 s**, one "Still working on it." A big
  brain that sends nothing at all within **2.5 s** (off or down) hands the turn back to the small
  brain with no extra words. Which brain answered each turn lands in the opt-in turn log
  (`Settings.turn_log`).
- The big brain can **think out loud but never shows the scratchpad** (vb06): reasoning deltas
  keep the request alive but never reach the answer text or speech. The wait for the first
  *content* delta is capped at **45 s**, after which the small brain answers. All-thinking-and-
  no-content hands the turn back rather than speaking silence.
- The **big brain reviews the little brain** (vb04): after each spoken small-brain answer, and
  only when the big brain is on, Voxa asks it "is that right?" and, at the next quiet moment
  (never mid-reply), speaks a "Correction: …" line on real disagreements; disagreements append
  to `~/.local/state/voxa/review_cases.jsonl` as training data.
- **Measured on the real models, clean run with the fleet paused** (2026-12-03, bare models, no Voxa
  tools in the loop): small 19/40 correct at 0.21 s median first token; big 31/40 at 4.4 s (p90 8.7 s,
  thinking on, reasoning starts ~0.9 s); routed 25/40 at 1.13 s. The router sent all 20 easy questions
  to the small brain and all 20 hard ones to the big brain; routed loses only on easy questions the
  small brain answers without its tools (calculator, weather, lookup), which vb07 measures and fixes.

**Pointing Voxa at the big-brain server** (Strata serves OpenAI-compatible `/v1`). In the app's
settings (or the config JSON under `~/.var/app/io.github.crhy.voxa/config/`):

- `big_brain_enabled`: `true` (default on)
- `big_brain_url`: `http://127.0.0.1:8080/v1` (default; the local Strata server)
- `big_brain_model`: the model name that server serves
- `big_brain_first_token_s`: `2.5` — the wait before the small brain takes the turn back
- `big_brain_thinking`: `true` — ask for reasoning, never spoken
- `big_brain_max_think_s`: `45` — cap on waiting for the first content delta

### The default small brain is now Spaced 0.8b (vd01, vd02b, vd03b — #117)

- The llama.cpp default model, the first-run welcome download and the free-reply system prompt
  are now **Spaced 0.8b**, fetched from the crhy/spaced-0.8b GitHub release (size + sha256
  pinned, resume as before). If that download fails the welcome quietly falls back to the Qwen
  small brain, asking nothing; an existing user on the old default switches over once Spaced
  downloads; any brain picked by hand is kept.
- The model travels over a **BitTorrent swarm** (vd02b): aria2 fetches from the release's swarm
  (web seed = the GitHub asset, works with zero peers), verifies the sha256, then seeds back at
  a capped 2 MB/s while Voxa runs — never on a metered connection. `p2p_seed` (on) and
  `p2p_upload_kbps` (2048) control it.
- **Factbase** (vd03b): the pinned `spaced-facts-12.26.db` and a notes store are vendored so
  lookups run offline. rhY's own fact files (`~/factbase`) are used exactly as written.

### Web search: never blind (v16b, v17, v08 — #130)

- The search backend cascades across engines in a ~4 s budget; blocked pages are failures, not
  "found nothing". DDG needs the browser UA on the POST; Bing/Brave/Mojeek/Startpage/lite are
  handled; a wikipedia full-text fallback answers when opensearch ranks by title. Questions are
  answered by wttr.in / CoinGecko / the clock and relevance-checked pages only.

### Hearing: never hears herself (v17, #72) and first-word latency (vs01, #69)

- v17 keeps the hearing-thread gate with the misheard-echo check and the echo-energy floor, so
  mid-reply she no longer hears and answers herself.
- vs01 transcribes the pending turn *during* the pause (issue #69) — one partial pause pass at a
  time — cutting first-word latency (bench note: baseline 698 ms → 420 ms after).

### Spending, statements, rides (unreleased CHANGELOG)

- Import a bank statement you already have (CSV/text/PDF) into the spending log; compare months
  of spending; a keepable spending report written to Voxa Drafts; merchant corrections stick.
- Read a ride quote by voice (Lyft/Uber/taxi price + arrival estimate, pre-filled).

### Housekeeping in this build

- Competitor capability matrix (`docs/COMPETITOR_MATRIX.md`, vc01) gated by `tools/check_matrix.py`.
- **This task's fix (df17df1):** the llama.cpp model picker lists brains again. The default-brain
  rework had moved `_apply_model_combo` inside the Ollama branch, so after a model-list refresh
  the llama.cpp picker came back empty (`test_model_picker_lists_models_with_the_backend_named`
  failed on main though it passed on the vu01 base). The picker now refreshes for every backend.

## Tests in this build

- Python suite (GTK, `xvfb-run`): **5780 passed, 3 skipped** (`/Voxa/.venv/bin/python3 -m pytest
  -q -p no:cacheprovider tests`). Same run on the base `strata/vu01-voxa-unified-base`: 5479
  passed, 3 skipped. `voxa-no-new-failures.sh origin/strata/vu01-voxa-unified-base` → **NO_NEW_FAILURES**.
- `tools/release_check.py`: **OK** — `release metadata OK: version 0.1.10`.
- Both bundles import cleanly (`flatpak build-import-bundle`) and carry the DTLN echo weights
  (`dtln_aec_512_*.onnx`), the `smart-turn-v3.1-cpu.onnx` endpoint model, and the two-brains /
  factbase / p2p code.

## sha256 of the bundles

```
be32b26409f967342d1c54c570435f644806d7f6e2840d0bb1299ba21ca4f2af  /home/rhy/Voxa-main-test1.flatpak
72f09c0a91efe9d3b9265304aace8ece17de5ba650b471949f5fc8c81deafb1d  /home/rhy/VoxaTest-main-test1.flatpak
```

## Install these bundles

```
flatpak install --user --bundle /home/rhy/Voxa-main-test1.flatpak
flatpak install --user --bundle /home/rhy/VoxaTest-main-test1.flatpak
```

Each shares its app id with the Flathub app, so installing the main bundle takes the place of
your published 0.1.10 for the desktop entry. They are one-off local installs: they will not
update themselves from a remote.

## Going back to 0.1.10

```
flatpak uninstall --user io.github.crhy.voxa
flatpak install --user --bundle /home/rhy/Voxa-0.1.10-x86_64.flatpak
```

That restores **0.1.10** from the same local bundle it was installed from on this machine
(origin `voxa2-origin`; it was never a Flathub install here). Your Voxa settings and saved
hearing profiles under `~/.var/app/io.github.crhy.voxa/` are left in place; for a clean slate,
remove that folder too. Remove the test harness with
`flatpak uninstall --user io.github.crhy.voxatest`.

## Hands-on test checklist

Try these by voice (mic on, wake word first). Easy first, then hard. Say what you expect; tick
it off.

- [ ] "Hello Voxa" / wake word — she wakes and answers a simple greeting in under a second (small brain).
- [ ] "What time is it?" — the clock answers correctly, instantly (small brain, no web).
- [ ] "What's the weather in Paris?" — web search cascade answers Paris, not your default city.
- [ ] "Who won the World Series last year?" — web search returns a real answer, never "found nothing".
- [ ] "How much is a dollar worth today?" — CoinGecko/forex answer; relevance-checked, not a block page.
- [ ] "Set a timer for 5 minutes." — the timer tool really runs (check the action log via VoxaTest).
- [ ] "Add milk to my groceries." — the grocery/list tool runs and persists.
- [ ] "Read me my calendar for tomorrow." — it reads real events from your calendar.
- [ ] "Import the statement from March." (a CSV/PDF you have) — it reads your file and adds the rows, no double-count if repeated.
- [ ] "Compare this month with last month." — month-over-month per-category summary is spoken.
- [ ] "Report on my spending." — a document opens in Voxa Drafts in LibreOffice with a spoken summary.
- [ ] "Get me a Lyft to the airport." — the ride page opens pre-filled and reads the price/arrival back.
- [ ] Hard/easy router: "What is the capital of France?" stays on the small brain (fast).
- [ ] Hard router: "Explain the difference between a hot and a warm restart in detail." — routes to the **big brain**, streams, bridge line appears if it stalls.
- [ ] Turn the big brain **off** (Settings) and ask a deep question — the small brain answers, no extra words, no stall.
- [ ] Big brain **on** but pointed at a dead URL — it hands the turn back to the small brain within ~2.5 s.
- [ ] Deep question with thinking on — reasoning is never spoken aloud; only the content answer is.
- [ ] Speak while she is answering (barge-in) — she hears you and stops; a replay of her own voice does not interrupt her.
- [ ] A single sentence with a pause mid-way — the pause pass transcribes the pending turn (first-word latency lower than 0.1.10).
- [ ] Two back-to-back follow-up questions ("…and what about…?") — follow-up stays routed to the big brain.
- [ ] The model picker: open Settings, backend llama.cpp — Spaced 0.8b and the installed brains list; "Spaced 0.8b (not installed)" only when it is not downloaded.
- [ ] First run with no model — the welcome downloads Spaced 0.8b on its own and reaches "You're all set" without opening the model screen.
- [ ] P2P: confirm the Spaced model seeds back after download (Settings p2p_seed on), and stops on a metered connection.
- [ ] A correction: let the small brain answer a deep question, big brain on — if it disagrees, a "Correction: …" line lands at the next quiet moment, not over you.
- [ ] Factbase: ask something that leans on your `~/factbase` notes — it uses them as written.
- [ ] Nothing auto-confirms: she does what you asked with no "are you sure" (no guardrails).

## Caveats

- These bundles were **not** run with `flatpak run` or tested on a live desktop here (no mic or
  speakers opened, per the task rules). The Flathub/GitHub-Pages CI build remains authoritative.
- Built with the local librsvg workaround for the host's broken gdk-pixbuf SVG loader (see the
  build notes); the committed icon files are unchanged.

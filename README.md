# Voxa

<p align="center">
  <img src="icons/io.github.crhy.voxa-512.png" alt="Voxa app icon" width="200"><br>
  <strong>Local-first voice assistant for Linux</strong>
</p>

**Voxa is a local-first voice assistant for Linux that can listen, converse, and carry out desktop tasks using local AI.**

Voxa combines on-device speech recognition, selectable local AI backends, spoken replies, task state, and desktop-oriented capabilities in a native GTK 4 / libadwaita application. It is being developed as a major assistant component for **Spaced Linux**, while remaining useful on other Linux desktops.

**Website:** [voxaai.me](https://voxaai.me)

![Voxa ready to listen, with Hiroshi as the assistant](docs/screenshots/voxa-hiroshi.png)

![Choosing one of Voxa's 22 characters](docs/screenshots/characters.png)

## Highlights

- **Talk to your computer.** Say the wake word (yours to choose) and ask. After Voxa answers, keep talking during
  the follow-up window without repeating her name. One of 22 characters speaks the answer with synchronized lips.
- **She hears you over your own speakers.** Music and video sound is removed before she listens, so commands get
  through with something playing; saying “Voxa, stop” interrupts her, and her own voice does not.
- **Commands run instantly.** Opening apps, playing music, dictation, timers and system questions are handled by
  rules, with no model in the loop. Longer requests are planned by the local model.
- **Answers come from the web, with the source.** Anything current is looked up first and answered from the results.
- **Works in other programs.** Dictates into the window in front, cleans up text, saves files by voice, and presses
  real buttons in other applications.
- **Local AI** through **Ollama**, **llama.cpp** or **Strata**, chosen from the interface, with a model suggested
  for your hardware and a speech model picked to fit the machine on first run.
- **On-device hearing and speaking.** Faster Whisper writes down what you say; Kokoro-82M speaks the replies, on the
  processor. Each of the 22 characters has a voice of their own. No sound and no reply is sent to a speech service;
  eSpeak NG is the fallback.
- **Honest state.** Ready, Listening, Thinking, Speaking or Paused is always on screen, with explicit
  **ACTIVE / PAUSE / OFFLINE** controls.
- **Part of Spaced Linux.** “Update Spaced Linux” and “Install GIMP” drive Spaced Update and Spaced Bazaar.
- **[What Voxa can do](docs/CAPABILITIES.md)** is the full, living list: a phrase to try for every feature and its
  current status. It doubles as the test checklist.
- **Flatpak-first distribution** with CI validation; on Spaced Linux, updates arrive through Spaced Bazaar and
  Spaced Update.

## Voice commands

Single commands run instantly without a model; chained requests are planned by the local model.

| Say | What happens |
|---|---|
| “Open LibreOffice” / “Close Brutal Chess” | Opens or closes the app; names are matched by sound |
| “Minimize all apps” / “Maximize yourself” | Shows the desktop; maximizes Voxa's own window |
| “Play Dirty Old Town by the Pogues” / “Play Bob's Ska Radio” | Plays in VLC, or tunes an internet radio station |
| “Start dictation” … “stop dictation” | Types what you say into the window in front |
| “Clean up the text” | Fixes spelling, grammar and clarity in the text or selection |
| “Save file” | Asks “What should I save the file as?”, types the name and saves |
| “What is Tesla's stock price?” / “What is the British pound in USD?” | Speaks the current quote or latest reference exchange rate |
| “What is the price of Bitcoin?” | Speaks the price your own exchange reports, once its key is set up in Preferences |
| “Walking directions to the library” / “Nearest pharmacy” | Opens maps for it |
| “Open air ships dot com” / “Open my email” | Opens the website |
| “Set a timer for five minutes” / “Remind me at three to call Bob” | Spoken when it fires |
| “Update Spaced Linux” / “Install GIMP” | Drives Spaced Update or Spaced Bazaar, then checks the result |
| “Press Install in Spaced Bazaar” / “Read this window” | Presses real buttons and reads other programs' windows |
| “Voxa, stop” / “Voxa, pause” | Interrupts her reply; pauses listening until you say her name |

See [docs/CAPABILITIES.md](docs/CAPABILITIES.md) for everything, and
[docs/VOICE_COMMANDS.md](docs/VOICE_COMMANDS.md) for the command reference.

## Local-first, not local-only

Core Voxa functionality can run locally: Faster Whisper handles speech recognition, llama.cpp or Ollama can provide inference, Kokoro speaks every reply on the processor, and configuration remains local.

Optional features may use the network. Model installation requires downloads, web features access the internet, and future communication integrations may contact external services.

## Interface philosophy

Voxa is intentionally **voice-first**. The production interface centers the assistant, its current work and local-AI state instead of becoming a dense chat client.

It emphasizes:

- a centered assistant presence;
- compact task/activity information;
- visible backend and model selection;
- clear **ACTIVE** and **OFFLINE** controls;
- voice as the primary interaction method;
- minimal visual clutter.

The original transcript/dictation interface remains available from the application menu.

## Install

Download a Flatpak bundle from [GitHub Releases](https://github.com/crhy/voxa/releases):

```bash
flatpak install --user Voxa-<version>-x86_64.flatpak
flatpak run io.github.crhy.voxa
```

Release/update details are in [docs/RELEASING.md](docs/RELEASING.md).

## Local AI

Voxa supports local inference through **llama.cpp** and **Ollama**.

For Ollama, Preferences includes installation and model-management controls: the
install button downloads the official release, verifies its published SHA-256 and
installs it without an administrator password. To set Ollama up without Voxa,
install it from your distribution's package manager or from
https://ollama.com/download, then pull a model:

```bash
ollama pull qwen2.5:0.5b
```

For llama.cpp, run a compatible local server and select the llama.cpp backend in Voxa.

## Run from source

Voxa requires Python 3.11+, GTK 4, libadwaita, GStreamer and Python GObject bindings.

```bash
git clone https://github.com/crhy/voxa.git
cd voxa
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python voxa.py
```

Installed entry points are `voxa`, `voxa-backup`, and `voxatest`.

## VoxaTest

VoxaTest is the end-to-end voice harness shipped with the source package. It can
generate cases with the configured local model, speak them to a running Voxa
instance, capture and transcribe Voxa's reply, grade it, and write JSON/text
reports. It follows Voxa's selected llama.cpp or Ollama backend unless the
`VOXATEST_BACKEND`, `VOXATEST_MODEL`, or `VOXATEST_URL` environment variables
override it.

```bash
voxatest generate --count 25
voxatest run --limit 5
```

The default cases are installed with the package. Running the full harness
requires working speaker/microphone routing and a separately running Voxa
instance; unit tests use a simulated audio pipeline.

### Fast capability audit

The deterministic command audit checks every shipped phrase without playing
audio or performing desktop actions. It repeats the 384-case corpus ten times
by default, so one invocation performs 3,840 checks and verifies a minimum rate
of 1,000 checks per hour:

    .venv/bin/python -m voxatest commands --capability-report docs/VOXATEST_CAPABILITY_AUDIT.md

The Markdown and JSON reports in the report directory show the result for each
capability category, each failure, the measured checks per hour, and any
wishlist phrases that are not handled yet. Use --repeat 100 for 38,400 checks.
Exit code 2 means the requested throughput was missed; change the gate with
--min-checks-per-hour.

This fast audit proves that text reaches the expected registered tool with
valid arguments. It does not exercise the microphone, speech recognition,
model backend, network, or target application. Use voxatest run for that
slower spoken end-to-end coverage and compare the result with
[the capability checklist](docs/CAPABILITIES.md).

### VoxaTest desktop app

[Download the VoxaTest for x86_64 Linux](https://github.com/crhy/voxa/releases/tag/v0.1.15).
If the signed Spaced catalog has no VoxaTest package, download both the Flatpak
and its SHA-256 file from the release. In the download directory, run

```bash
sha256sum -c VoxaTest-0.1.15-x86_64.flatpak.sha256 &&
  flatpak install --user ./VoxaTest-0.1.15-x86_64.flatpak
```

VoxaTest runs beside Voxa, speaks prompts and listens to replies. Start it with

```bash
flatpak run io.github.crhy.voxatest
```

Its reports are written to `~/Documents/VoxaTest/reports/`, including the
stable `~/Documents/VoxaTest/VOXATEST_FAILURES.md` file that can later be
copied into a branch and pushed.

![Voxa listening beside a completed VoxaTest run](docs/screenshots/voxa-and-voxatest-passed.png)

### Running a full unattended test pass

A complete pass exercises all 30 focused, independent shipped cases with no one at the microphone:

1. Start the llama.cpp (or Ollama) server that both apps use.
2. Start Voxa with simulated actions and switch on Conversation mode
   (`Ctrl+Shift+R`):

   ```bash
   VOXA_SIMULATE_ACTIONS=1 python3 voxa.py
   # or: flatpak run --env=VOXA_SIMULATE_ACTIONS=1 io.github.crhy.voxa
   ```

3. Start VoxaTest — the desktop app (`flatpak run io.github.crhy.voxatest`),
   or the CLI, which runs all 30 installed cases:

   ```bash
   .venv/bin/python -m voxatest run
   ```

For each case VoxaTest speaks the prompt with the wake word, waits for the
whole reply, grades it, and writes its JSON/text reports after every case, so
a run that stops early still has usable output.

| Knob | Effect |
| --- | --- |
| `--limit` | Number of cases to run |
| `--start-at` | 1-based index of the first case (resume point) |
| `--retries` | Retry a case when the microphone heard no reply |
| `--end-silence` | Seconds of silence that end a spoken reply |
| `--deadline-seconds` | Stop the run after this many seconds (0 means no limit) |
| `--max-silent` | Stop the run after this many consecutive cases with no reply (0 disables) |

Environment variables: `VOXATEST_BACKEND`, `VOXATEST_MODEL`, `VOXATEST_URL`,
`VOXATEST_WAKE_WORD`, `VOXATEST_END_SILENCE`, `VOXATEST_REPLY_WAIT`,
`VOXATEST_RETRIES`, `VOXATEST_RUN_DEADLINE`, `VOXATEST_MAX_SILENT`, `VOXATEST_REPORTS_DIR`,
`VOXATEST_FAILURE_REPORT`, and `VOXATEST_VOXA_CONFIG` (path to Voxa's `config.json` to inherit its backend, model and wake word; without it
VoxaTest uses the most recently modified of `~/.config/voxa/config.json` and the Voxa Flatpak's config).

Press `Ctrl+C` in the terminal, or the Stop button in the desktop app, to end
a run early; a partial report is written and the run can be resumed later with
`--start-at N`.

Reports land in `~/.local/state/voxatest/reports/` plus `./VOXATEST_FAILURES.md`
for a source install, and in `~/Documents/VoxaTest/reports/` plus
`~/Documents/VoxaTest/VOXATEST_FAILURES.md` for the Flatpak. Exit codes: `0`
all cases passed, `1` some failed, `2` the grading backend was unreachable,
`3` Voxa stopped answering, `130` interrupted.

### Recording VoxaTest failures

VoxaTest writes its complete timestamped run artifacts outside the repository and also maintains a concise, Git-friendly snapshot containing only the latest failures:

```bash
.venv/bin/python -m voxatest run --cases voxatest/data/test_cases_smoke.json
git add VOXATEST_FAILURES.md
```

The snapshot defaults to `VOXATEST_FAILURES.md` in the working directory. Use `--failure-report path/to/file.md` or the `VOXATEST_FAILURE_REPORT` environment variable to choose another location. A successful run replaces the snapshot with a clear zero-failures result, while the full JSON and text reports remain available for diagnostics.

### Comprehension: what Voxa heard, and which layer failed

Every spoken case already records what Voxa heard from her own action log, and every run report now
scores it in a `Comprehension` section of the text, Markdown and JSON reports:

* `hearing_word_accuracy` - `1 - WER(what was said, what Voxa heard)`, on the hearing bench's own
  text normalisation (lower-case, punctuation dropped, numbers spelled out), with the wake word
  removed from both sides, because VoxaTest is the one that speaks it;
* `routed_tool_accuracy` - the share of the cases naming an expected tool in which that tool ran;
* `layer_counts` - how many cases failed at `not_heard` (no action-log record), `misheard` (a word
  missed), `misrouted` (heard right, wrong tool) or `misanswered` (routed right, the reply failed),
  and how many were `ok`;
* `confusions` - the top 30 said-word to heard-word pairs of the run: the words Voxa's ear swaps.

Re-score a report that is already written, and assert conditions on it, with no microphone involved:

```bash
.venv/bin/python -m voxatest comprehension --report ~/.local/state/voxatest/reports/run_....json
.venv/bin/python -m voxatest check run_....json "hearing_word_accuracy>=0.95" "layer_counts.misheard<=2"
```

`check` exits `1` when any condition fails, is missing, or is null, exactly like `voxa.bench check`.

### Offline audio: measuring comprehension without speakers or a microphone

`voxatest run --offline-audio` measures the same two numbers with no sound at all, so the hearing
pipeline can be measured on any machine, including one with no microphone and no network:

```bash
.venv/bin/python -m voxatest run --offline-audio --cases voxatest/data/test_cases_smoke.json \
    --json-report .voxa-bench/vt-smoke.json
.venv/bin/python -m voxatest check .voxa-bench/vt-smoke.json "hearing_word_accuracy>=0.9"
```

Each prompt is rendered to 16 kHz audio through Voxa's own voices (Kokoro, then eSpeak NG - the engine that produced each case is recorded in the report),
cached under `/home/rhy/voxa-bench-data/voxatest/`, and pushed through the same hearing pipeline the
hearing bench runs (`voxa/bench/runner.py`: canceller, reference mask, Silero detector, the
conversation controller, barge-in, own-speech, segmentation and endpoint, faster-whisper pinned the
bench's way) and then through Voxa's deterministic command router. No LLM, no speakers, no
microphone. `heard` and the routed tool are filled from that run and scored by the Comprehension
section above; reply grading is skipped and marked n/a, because nothing is spoken.

* `--variants clean,quiet,noisy,music,fast,slow,voice2` - level `-15 dB`, babble (real speech from
  the bench's user-voice cache) or music at `10 dB` SNR, speaking rate `0.85`/`1.2`, a second TTS
  voice. `--seed N` makes the noise byte-identical between runs.
* `--wake-mode separate` (the default) says "Voxa." in one breath and asks in the next, the flow the
  conversation controller is built around; `--wake-mode single` measures the one-breath prompt the
  live harness speaks today, wake word included.
* The exit code says the measurement ran. The verdict on the numbers is `voxatest check`, exactly as
  `voxa.bench check` is the verdict on a bench run.

It measures the pipeline and the router. It cannot measure the room: the microphone, the speakers,
Voxa's own voice as echo and the desktop side effects stay in the live suite.

### The hearing suite: turn-taking while Voxa is speaking

`voxatest/data/test_cases_hearing.json` (68 cases, `voxatest/hearing.py`) measures the cells of the
full-duplex matrix: barge-ins at the onset, the first syllable, the middle, the last word and immediately
after a cancellation; short answers to her questions; the user repeating her exact words; "stop" said while
she is saying "stop"; deliberate pauses of 0.5 to 1.5 s; a complete command followed by an added clause;
quiet speech down to `-15 dB`; back-channels that must not stop her; and replies she must get through
alone. Each case names the decision it tests (`expect: yield | keep | answer`), and the run reports
`interrupt_recall`, `keep_accuracy`, `stop_latency_p50_ms`, `stop_latency_p95_ms`, `premature_rate`,
`self_interrupt_count` and `request_word_retention`, each with its counts and split by cell, by overlap
and by expectation:

```bash
.venv/bin/python -m voxatest run --offline-audio --cases voxatest/data/test_cases_hearing.json \
    --json-report .voxa-bench/vt-hear.json
.venv/bin/python -m voxatest check .voxa-bench/vt-hear.json "request_word_retention>=0.9" "self_interrupt_count<=0"
```

Offline, the overlap is BUILT: her reply and the user's words are rendered, the room is applied, the echo
is mixed with the bench's own delay and RT60, and the result goes through the same pipeline the hearing
bench runs. Voxa is speaking in every one of these cases, so the echo stages that run are the product's
own (`--echo-mode voxa`, the default here); `--echo-mode off` measures the same cells with the speaker path
uncancelled. Live, the harness makes her read the reply, watches the microphone level, and speaks the
barge-in at the moment measured from the start of her reply; live stop latency is read acoustically and
labelled `"measured": "live"`, because the harness has no tap of her output stream.

### The soak: hours of her own voice, and every self-trigger counted

`voxatest soak` (live: it speaks through the speakers, rhY runs it) plays a long, varied stream of Voxa
replies with nobody talking - including her wake word, "stop", "cancel", "offline", "wait" and quoted user
commands - and counts every self-trigger from Voxa's own logs: a command created out of her voice from
the action log, and every yield, interrupt, duck or stop of her own playback from her barge-in trace.
It reports events per hour with the **one-sided 95% Poisson upper bound**, so a clean run states what it
proves: zero events in 100 hours is an upper bound of 0.03 events/hour, not proof of zero risk forever.

```bash
.venv/bin/python -m voxatest soak --hours 100 --plan      # the plan and the bound a clean run proves, no sound
.venv/bin/python -m voxatest soak --hours 100 --yes       # the live run (tell rhY first: it plays sound for hours)
.venv/bin/python -m voxatest check REPORT.json "self_event_count<=0"
```

`--plan` and the bare command make no sound at all: the live run needs `--yes`, and it refuses to start
when `voxatest doctor` reports a FAIL. The counting rules are the hearing bench's own (`tts-stop`,
`yield`, `INTERRUPT`, `offline-interrupt`, `duck`; a microphone `pause` event is not a self-pause), and
the bound is computed in pure Python by bisection on the Poisson CDF.

### Before a live run: `voxatest doctor`

```bash
.venv/bin/python -m voxatest doctor            # probes the sound server: PASS / WARN / FAIL lines
.venv/bin/python -m voxatest doctor --dry-run  # asks nothing of the hardware: the config and the plan
```

It checks the wake word, Voxa's echo mode, the fixture isolation, the reference mode (is the test voice
out of Voxa's echo reference?), the microphone/output pair, a drift estimate for this speaker/microphone
pair from Voxa's saved hearing profile, the action log, and the soak plan. A WARN means the run is valid
and its numbers must be read with that in mind; a FAIL (a monitor chosen as the microphone, the test
voice inside the reference) makes the command exit 1 and the soak refuse to start.

### Fixture isolation: the test voice is never Voxa's echo

VoxaTest's playback carries `application.name=voxatest` and `media.role=voxatest` (`voxatest/isolation.py`,
set through `SpeechService(stream_tag=...)`), and `voxa/reference.py` picks the narrowest echo reference
the machine offers: Voxa's own rendered samples, else the per-stream monitor of her own playback stream
(`alsa_output...input<N>.monitor`, which skips every foreign stream), else the whole-sink monitor - and
when the test voice is on that sink and cannot be excluded, it logs a WARNING and says the run's hearing
numbers are not valid. Voxa's own playback is never tagged: it is exactly what the reference must contain.

## Keyboard shortcuts

| Shortcut | Action |
| --- | --- |
| `Ctrl+R` | Start or stop dictation |
| `Ctrl+Shift+R` | Start or stop conversation mode |
| `Ctrl+Enter` | Ask AI |
| `Ctrl+Shift+C` | Copy transcript |
| `Ctrl+Shift+V` | Copy AI response |
| `Ctrl+L` | Clear |
| `Ctrl+,` | Preferences |
| `Ctrl+Q` | Quit |

## Configuration

Settings are stored in `$XDG_CONFIG_HOME/voxa/config.json`. Backup and restore are documented in [docs/BACKUP.md](docs/BACKUP.md).

## Architecture

The production UI is driven by an `AssistantModel` and `AssistantController`. Audio, transcription, speech, inference and desktop capabilities sit behind that orchestration instead of making widgets responsible for application behavior.

See **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** for the current component map, architectural rules, backend direction, security model and planned agent/capability system.

## Agent direction

Voxa is evolving toward this deterministic pipeline:

```text
voice
  -> transcription
  -> intent / planning
  -> structured capability request
  -> schema validation
  -> permission policy
  -> task execution
  -> structured result
  -> spoken response
```

The model may propose work, but model output should never be equivalent to unrestricted desktop or shell authority. Consequential actions should pass through deterministic validation, policy and confirmation.

## Development priorities

The next architectural foundation is:

1. normalized local-AI backend interface;
2. structured capability registry;
3. argument/schema validation;
4. deterministic permission policy;
5. confirmation UI for consequential actions;
6. task lifecycle and cancellation;
7. a small initial set of safe desktop tools.

## Building

CI validates compilation, linting, unit tests, GTK/window tests, AppStream metadata, the desktop file, the Flatpak manifest and generated bundle/OSTree behavior.

See [docs/RELEASING.md](docs/RELEASING.md) for release mechanics.

## Contributing

Issues and pull requests are welcome. Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) before major architectural work.

New code should preserve these principles: state-driven UI, non-blocking GTK behavior, interchangeable AI backends, stale-result rejection, deterministic permissions for side effects, and graceful fallback for optional features.

## Acknowledgements

- [Faster Whisper](https://github.com/SYSTRAN/faster-whisper)
- [Ollama](https://ollama.com/)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) and [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx)
- [eSpeak NG](https://github.com/espeak-ng/espeak-ng)
- GTK 4, libadwaita and GStreamer

## License

[rhY License 1.0](LICENSE), the same as Spaced Linux: do whatever you want with Voxa, but if you share it, or anything
built from it, you must share your complete source under the same terms. The GNU GPL, version 3 or later, is the fallback.
Parts that come from other projects keep their own licenses: see [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

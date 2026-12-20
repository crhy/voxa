# Voxa performance and reliability audit — 2026-12-10

Status: findings reproduced on an isolated snapshot; final verification against the completed Strata task is pending. Repairs are queued, not implemented by this audit.

## Scope and evidence

The user requested a Spaced Linux promotional filming script, missing Voxa capabilities, and a detailed code audit after Strata's current GPU-preference task. The fleet has a persistent between-task hold (`HOLD` plus `HOLD.keep`). Ten dependent jobs are inserted directly after that task; existing subsequent jobs retain their order.

Audited snapshot: `1bfe910c3293e2c2f9d3ed7bfdc762378b717c97`, detached at `/home/rhy/strata-fleet/out/voxa-audit-2026-12-10`. This is the active development lineage, including the preceding silent-reply work; it is not the older `/Voxa` checkout. Source references below are relative to this snapshot. Review covers backend ownership, query cancellation, speech/hearing workers, dictation, media, theme switching, and validation. It is not a claim that every module is defect-free.

The adjacent [reproduction script](reproduce-2026-12-10.py) exercises production methods with injected process, network, typing and playback boundaries. It does not launch engines, record a microphone, change the desktop, or play sound. Its output describes defects; successful execution is **not** a passing regression test for correct behavior. The player check uses a real, non-playing GStreamer element. Artificial delays/barriers make races reproducible; they do not measure their frequency in ordinary use.

An independent focused run of eleven existing suites passed: **138 passed in 6.38 seconds**. See [test output](2026-12-10-focused-tests.log). These existing tests do not cover the reproduced failures. Full-suite evidence and the completed-task revision will be recorded below once Strata finishes. No real audio latency, FPS, GPU-memory, or long-duration memory benchmark was performed.

## Findings

### A01 — High: backend start/stop does not have one lifecycle owner

Source: `voxa/server.py:237`, especially 255–283 and 298–307; stop at 324–354.

`start()` checks the owned process under a lock, releases the lock for reachability/engine work, then reacquires it without rechecking ownership or a lifecycle generation. Two concurrent starts can both launch and the second overwrites the first process handle. A stop during the probe can return before a late start launches. Stop also clears the handle before waiting and publishes idle after waiting, so an old stop can overwrite newer health state.

**Reproduced:** two simultaneous starts produced two fake processes; stopping during a blocked probe still allowed one later launch. Potential effects include competing engines, lost ownership, port conflicts, unnecessary RAM/VRAM use, and misleading health. The impact is inferred from the ownership loss; no real duplicate GPU engine was launched.

**Repair:** serialize lifecycle transitions with explicit operation ownership, invalidate pending starts on stop/reconfigure/quit, and guard health publication. Keep slow probes and waits off the GTK thread and avoid holding a health lock across them. Preserve the new GPU-selection behavior. Queue: `vaudit01-voxa-backend-lifecycle`.

### A02 — High: dictation can type before its target is ready and after stop

Source: `voxa/window.py:4045` and 4084; `voxa/livedictation.py:124`–151.

The partial-text callback starts before the requested destination is focused; focus happens in a separate thread. Typing acts on the focused window without a per-operation destination check. A late focus worker is not invalidated by stopping or starting another session. `LiveDictationSession.close()` intentionally drains queued corrections, but queued work does not carry a generation or verified target. The single-worker executor also accepts an unbounded backlog of partial updates.

**Reproduced:** queued `beta` text executed after `close()` returned. Draining the final correction is intentional; the defect is combining that drain with unverified mutable focus and no cancellation ownership. The early/wrong-window path is established by code inspection, not a live desktop test. Slow typing can accumulate obsolete partial updates; undo/send ordering also needs a shared worker contract.

**Repair:** buffer recognition while verifying a target, bind typing and corrections to that session/target, coalesce obsolete partials, and distinguish bounded graceful completion from cancellation. Stop, focus changes, undo and send must have deterministic ordering. Queue: `vaudit02-voxa-dictation-target-and-stop`.

### A03 — High: streaming speech has uncancellable waits and unbounded buffering

Source: `voxa/speech.py:1264`–1376.

The local producer feeds an unbounded Python queue. The consumer blocks in `incoming.get()` before checking cancellation, both for the first chunk and later chunks. The source callback has no cancellation/deadline parameter. Downstream GStreamer byte limits do not bound this upstream queue.

**Reproduced:** with a stalled source, the consumer remained blocked after cancellation and exited only after the fixture released the source. Repeated stalled requests can retain workers. A fast producer and slow output can retain increasing PCM data; 24 kHz mono 16-bit audio alone is approximately 48 kB per second, before object overhead. This is a structural capacity issue, not a measured production memory leak rate.

**Repair:** bounded byte-aware buffering, cancellation-aware producer/consumer waits, bounded source work, and cleanup on first-chunk stall, mid-stream stall, backpressure and replacement. Do not replace the problem with unlimited abandoned timeout threads. Queue: `vaudit03-voxa-speech-and-hearing-lifecycle`.

### A04 — Medium: hearing restart can revive an old worker

Source: `voxa/hearing.py:148`–178.

Stop waits at most two seconds, then discards the thread reference even if it is still alive. Start clears the same stop event and launches another worker. An old slow judgement can return into the newly cleared loop, leaving two consumers operating on shared controller state.

**Reproduced:** a blocked judgement followed by stop/start left two hearing threads alive. Existing sample-queue bounds are useful but do not prevent this lifecycle race.

**Repair:** per-run stop state/ownership, no restart while an unretired worker can mutate the next run, and bounded/cooperative judgement shutdown. Preserve reliable delivery of turn-control events. Queue: `vaudit03-voxa-speech-and-hearing-lifecycle`.

### A05 — High: stale queries can still change state or restart the backend

Source: `voxa/query_controller.py:708`, 821 and 990; recovery callback in `voxa/window.py:522`; backend recovery in `voxa/server.py:361`.

Website lookup stores its result and remembers a domain before checking the query generation. Memory-error recovery invokes the callback before checking cancellation/current generation. Finishing an action record clears shared pending state before verifying that it belongs to the finishing request. Backend recovery itself proceeds to `start()` after its wait without making cancellation an end-to-end contract.

**Reproduced:** an already-cancelled request invoked the recovery callback once, replaced the newer website with an old result, and remembered the old domain. Completing an old action discarded the newer pending record. Real recovery was faked.

**Repair:** check ownership before side effects and across waits, propagate cancellation into backend recovery, and only clear the matching action record. Checking the eventual UI callback is insufficient. Queue: `vaudit04-voxa-query-cancellation-and-deadlines`, coordinated with `vaudit01`.

### A06 — High: playback lifecycle and success reporting are unreliable

Source: `voxa/agent/player.py:220`, 335–381 and 455; `voxa/agent/tools/media.py` video handler.

Built-in stop references nonexistent `Gst.State.STOPPED`. Status calls `get_state()` without the required timeout and reads tuple item zero (state-change result), rather than the current state. Repeated play replaces the pipeline reference without explicitly retiring the previous pipeline. Delayed playback uses an unretained timer, so stop/replacement cannot cancel a pending start. Delayed launch errors only reach the log.

VLC installation detection accepts native or Flatpak availability, but playback always constructs a Flatpak command. The Boolean launch result is ignored and the tool reports success.

**Reproduced:** stop raised `AttributeError`; status raised `TypeError` against host GI/GStreamer. A fake failed VLC spawn still returned `ok=True` and “Playing Audit fixture.” Old-pipeline overlap and delayed-start cancellation are inspection findings, not live playback observations.

**Repair:** use NULL and bounded `get_state(timeout)[1]`, retire owned pipelines/watchers/render generations, own cancellable delayed actions, match the actual installed VLC variant, and propagate launch failures. The demo must additionally confirm matching VLC playback state/metadata; a process launch is not proof of visible video or sound. Queue: `vaudit05-voxa-media-lifecycle`, then `vdemo03-voxa-filming-controls-and-vlc`.

### A07 — Medium: tool timeouts are declarations, not enforced deadlines

Source: `voxa/agent/registry.py:21` and 66–71; several tool definitions override `timeout_seconds`, but the registry never consumes it.

**Reproduced:** a handler declared a 5 ms limit, slept approximately 50 ms and returned success. Individual handlers sometimes have their own bounded subprocess/network operations; this finding does not imply all tools lack timeouts. The advertised registry contract nevertheless provides no execution bound and cannot ensure cancellation prevents late actions.

**Repair:** enforce a documented cooperative deadline contract through underlying operations and a bounded execution model. Do not merely stop waiting while an unconstrained worker can still change the desktop. Queue: `vaudit04-voxa-query-cancellation-and-deadlines`.

### A08 — Medium: theme changes lack a trustworthy completion/restore contract

Source: `voxa/agent/tools/desktoptheme.py:17`–58.

The tool applies individual settings, then starts the full switcher asynchronously and ignores its launch result. It has no completion observation, serialization, snapshot/restore, or partial-failure recovery. Repeated tour commands can overlap panel, wallpaper and dock work. Its wording says “Switching,” but the success result still does not establish that the switcher started.

**Reproduced:** a fake failed switcher launch returned `ok=True`. Partial settings and overlapping full switches are inspection findings.

**Repair:** runtime list/current/next/previous, paced serialized switches with bounded completion, explicit failures, cancellation and restoration that respects subsequent user changes. Queue: `vdemo02-voxa-theme-tour-controls`.

### A09 — High: the existing validation gate can accept the wrong failures

Source: `/home/rhy/strata-fleet/tasks/vxr2-voxa-ollama-follows-gpu-pref.md` Gate; `/home/rhy/strata-fleet/bin/voxa-no-new-failures.sh`.

The current task's full-suite gate accepts a parsed failure count of at most three, rather than comparing failure identities against a completed baseline. A different set of three failures can pass. The pipeline also does not directly preserve the test process exit status, so completion/crash detection depends on parsed output. The shared helper compares names but similarly needs stronger baseline/completion validation. These are static control-flow findings; no deliberate crash was induced in the running fleet.

**Repair:** compare completed base/head runs using structured results, exact node IDs, collection, exit status, pinned revisions and identical environments. Reject timeout, signal, internal/collection error, missing/truncated results or incomplete baseline. Test synthetic failure cases. The fleet's outer Gate timeout is 1800 seconds, so the final task must run both full suites in its larger task budget and have Gate revalidate evidence bound to the unchanged commit, then rerun short integration tests. Queue: `vdemo05-voxa-demo-integration-and-validation`. Global fleet scripts remain unchanged.

### A10 — Medium: model warm-up can block GTK and suppress a retry

Source: `voxa/query_controller.py:733`–772; `voxa/window.py:2034` and 4733; Ollama `is_model_loaded()` in `voxa/ollama.py`.

The model-loaded probe runs synchronously before the worker is created. GTK call sites can therefore perform the `/api/ps` network probe on the UI thread; its configured two-second timeout is not an overall UI responsiveness guarantee. `warm_up_once()` records the model before the probe succeeds, so a transient unknown result can prevent another once-only attempt.

**Reproduced:** an injected slow loaded-status probe ran on the caller's thread and delayed return. Actual desktop freeze duration was not measured.

**Repair:** move all probe/network work off GTK, keep generation/cancellation ownership, and distinguish in-progress, successful and retryable warm-up state. Queue: `vaudit04-voxa-query-cancellation-and-deadlines`.

## Filming capabilities and suggested additions

Existing code and command documentation already cover named theme selection, Compiz cube/zoom, dictation/punctuation/correction, opening URLs, web search/page reading, media playback and routines. They should be reused and checked against the router. Some capabilities are marked experimental or only observed once in current documentation; those labels are not proof of readiness. The current capability document also contains contradictory email status entries, reinforcing the need to reconcile demo claims with actual code and rehearsal evidence.

Read-only host inventory found **14 theme entries**: `linux-dark`, `linux-light`, `macos`, `win311`, `winxp`, `win7`, `win7-aero-dark`, `ubuntu`, `mint`, `win11-light`, `win11-dark`, `geoworks`, `android`, `hyprland`. The walkthrough must enumerate the runtime catalog, not hardcode this snapshot. Hyprland here is a theme preset implemented by `spaced-switch-theme`; that name alone does not demonstrate a Wayland session.

The installed OS identifies as **11.26.4**, build **11.26.4-2**. Spaced source revision `563c4caeb81047f2df3019b7455dabcd59f5bb01` advertises **12.26**. The script task explicitly requires checking installed availability before narrating release-specific features. Its coverage matrix includes themes, Compiz/workspaces/accessibility, welcome/apps/catalog/APT/Flatpak, update/recovery UI, GPU manager, printer UI and installation/live-USB overview where supported; missing capabilities must be labelled or implemented. Filming must not install an OS, run upgrades or reboot as an unattended demonstration.

Useful additions, now queued, are:

1. A complete scene-by-scene script with exact operator cues, Voxa narration, expected screen results, timing, captions, recovery instructions, and YouTube title/description/chapter templates. Core scenes: every installed theme, scratch-document dictation with correction, website/search/read, and a configurable YouTube video playing in VLC as the finale.
2. A reversible theme tour with next/previous/pause/stop and observable completion.
3. Reusable narrated chapters with next/back/repeat, pause/resume/stop, rehearsal mode, and restoration. Narration completion must coordinate scene changes; fixed sleeps alone are insufficient.
4. Contextual spoken capability help and read-only preflight covering current dependency/health availability, with available/missing/unverified distinctions.
5. “What happened?” action receipts and local redacted timing records to make rehearsal failures explainable without logging dictated text, secrets or private URLs.
6. Native/Flatpak VLC selection and bounded verification that the requested video is playing. Final live picture/sound checks remain necessary; MPRIS metadata alone cannot prove that footage is suitable for publication.

## Queue and execution boundaries

Additional validation follow-up: Strata's `/tmp/vxr2/full2.log` reports **4 failed, 6470 passed, 22 skipped** in 592.91 seconds. Beyond its three reported baseline failures, `tests/test_window_tools.py::test_a_model_question_is_logged_as_unrouted` observed two action-log records while expecting one. An independent isolated run on the audited snapshot passed (1 test, 0.92 seconds). Inspection shows that the controller intentionally writes a pre-call record and a completion record, while the test waits only for the fake client to receive the request. This is consistent with a timing-sensitive test expectation; it does not establish that the model request itself executed twice. The query-reliability task must make the expected lifecycle explicit and test it deterministically, rather than repeatedly rerunning until green.

Queue positions 1041–1050 form one ancestor-preserving dependency chain after current position 1040:

| Position | Task | Purpose |
| --- | --- | --- |
| 1041 | `vaudit01-voxa-backend-lifecycle` | A01 ownership/races |
| 1042 | `vaudit02-voxa-dictation-target-and-stop` | A02 typing ownership |
| 1043 | `vaudit03-voxa-speech-and-hearing-lifecycle` | A03/A04 audio workers |
| 1044 | `vaudit04-voxa-query-cancellation-and-deadlines` | A05/A07/A10 stale work/deadlines/UI |
| 1045 | `vaudit05-voxa-media-lifecycle` | A06 playback |
| 1046 | `vdemo01-voxa-spaced-tour-script` | Script and feature matrix |
| 1047 | `vdemo02-voxa-theme-tour-controls` | A08 and all-theme tour |
| 1048 | `vdemo03-voxa-filming-controls-and-vlc` | Narration, chapters, verified finale |
| 1049 | `vdemo04-voxa-capability-and-health-help` | Help, preflight and receipts |
| 1050 | `vdemo05-voxa-demo-integration-and-validation` | A09 and integrated validation |

Task files are in `/home/rhy/strata-fleet/tasks/`. Each names its predecessor as Base and requires stopping if that branch failed or is missing, rather than silently starting from main. The original queue is backed up at `/home/rhy/strata-fleet/out/queue-before-voxa-audit-2026-12-10.txt`. All new work remains pending while the persistent fleet hold exists. The tasks require isolated tests and forbid changing the user's live desktop during unattended checks. No deployment, merge, upload, or automatic resumption is included.

## Final verification

Pending current-task completion and confirmation that the fleet is idle at the hold. The findings above have been reproduced on the pinned snapshot; they have not yet been fixed. After completion, recheck the final revision, rerun the short defect probes, record test evidence, and confirm queue position and hold before treating this report as final.

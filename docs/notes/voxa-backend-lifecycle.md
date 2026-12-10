# The AI server lifecycle has one owner (task vaudit01, audit A01)

`voxa/server.py` `AiServerManager` starts and stops Voxa's Ollama/llama.cpp
engines. Audit finding A01 (docs/audits/2026-12-10-performance-reliability.md)
found that start/stop had no single lifecycle owner: two concurrent starts could
both launch and the second overwrote the first process handle; a stop during the
reachability probe could return before a late start launched; and an old stop or
readiness wait could publish IDLE/UNAVAILABLE over a newer engine's health.

## The rule

Every `start()` and `stop()` claims a **generation** under `_lock` when it
enters (`_begin_lifecycle`). The generation counts up; only the newest claim is
current. An operation whose generation is no longer current may not spawn a
process and may not publish health (`_publish_locked` checks before writing).
So:

- Two concurrent starts: the later claim owns the engine, the earlier one finds
  its generation stale at the commit check and returns without spawning. At most
  one owned process, whatever the interleaving.
- A stop during a start's probe: the stop claims, the start's commit is stale,
  and no process is spawned after `stop()` returns.
- A stale stop (superseded by a newer start while it was terminating or
  unloading) takes nothing, kills nothing and publishes nothing: the newer
  engine keeps its handle, its ownership and its STARTING health.
- `wait_until_ready()` records the generation it observed and skips every
  publication (READY/FAILED/UNAVAILABLE) if a stop or newer start claimed
  during the wait.
- `recover_from_memory_error()` does not claim while it looks; it reads the
  generation and returns without starting when a newer operation claimed during
  the port wait, or when it was cancelled. A cancelled recovery moves nothing
  and starts nothing.
- `restart()` is `stop()` then `start()`; each half claims in turn, so a newer
  operation between them simply wins and the restart reports it did not own.

## Lock ordering

There is one lock, `_lock`, guarding `_process`, `_owned_backend`, `_log_thread`,
`_log_buffer`, `_log_path`, `_generation` and `_health`. It is never held across
anything slow:

- the reachability probe, the stray-engine placement (`_stray_engine_pid`),
  `_stop_foreign` and `_wait_for_port_free` all run outside it;
- `_command` (which reads the machine's cards with a hardware probe) moved out
  of the commit section for the same reason;
- `process.terminate()/wait()`, `_unload_ollama_model` (a network call) and the
  log-thread joins run outside it;
- only the atomic spawn (`_popen` plus the log sink) runs inside it, so a stop
  arriving during a spawn waits for the spawn and then reaps the child.

`health()` and `server_log_tail()` take `_lock` briefly and never wait on a
probe, a wait or a hardware read: GTK and the health readers stay responsive
while the brain moves. No lock is ever acquired while holding another, so there
is no ordering to deadlock on.

## State transitions

`BackendHealth.status` moves like this, each publication owned by its
generation:

- IDLE -> STARTING: a claimed start spawned the owned engine.
- STARTING -> READY: `wait_until_ready` saw the engine reachable, or a start
  found it already listening.
- STARTING/READY -> IDLE: `stop()` terminated the owned engine (and, for the
  engine Voxa started, unloaded its Ollama model first by the engine's name,
  even after a backend switch - task vxr2).
- any -> FAILED: no configured address, no model path, or the spawn failed.
- any -> UNAVAILABLE: a non-loopback target, an engine on another card that
  could not be moved, or a start that never became ready.

A publication from a stale generation is dropped, so an old stop or recovery can
never overwrite a newer generation's health or ownership. The GPU preference and
ownership behavior of task vxr2 are unchanged: the stray-engine placement,
`_may_move` (same user, not Voxa's own process) and the Strata backend's
adopt-never-move rule are untouched, and the Strata backend spawns nothing even
under a race.

## Remaining limitations

- Latest generation wins: a start that claims after a stop's claim supersedes
  that stop. The window serializes its own server actions, so this only matters
  for a recovery start racing an OFFLINE stop; the recovery still refuses to
  start when it was cancelled or superseded before its port wait ended.
- Two concurrent starts can both signal a stray engine on the wrong card before
  either commits (the second signal is a no-op on a process that is already
  going); exactly one engine is owned either way.
- `stop()`'s early stale-return (a newer claim between the stop's claim and its
  take) is not deterministically reachable through the public API; the tests
  cover the observable halves: no late spawn and no stale publication.
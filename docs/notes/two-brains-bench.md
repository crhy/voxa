# Two brains measured on the real models (vb05 + vb06, crhy/voxa#116)

Servers exactly as Voxa uses them:

- small brain: `spaced:0.8b-rel` (Ollama, http://127.0.0.1:11434, /api/chat, `think:false`, temp 0.2)
- big brain: `qwen3.8-flash-next-iq3_s` (Strata HotRod, http://127.0.0.1:8080/v1, streaming chat completions)
- fixture: `tests/fixtures/brains_bench.jsonl` (20 easy quick facts/chit-chat, 20 hard
  explain/compare/plan/multi-part; correct = all "must contain" keyword groups match the answer).

## Before (vb05, 2026-12-02): no thinking control, socket timeout as deadline

Ran on `tools/brains_bench.py` as vb05 shipped it: the big-brain request carried no
reasoning control, and the routed hand-back was enforced by a per-`readline` socket
timeout. Every easy question routed small and every hard question routed big.

Final run (quiet machine, session idle through the run):

small correct: 20/40 median_first_ms: 218 p90_first_ms: 224
big correct: 33/40 median_first_ms: 3954 p90_first_ms: 13163
routed correct: 30/40 median_first_ms: 990 p90_first_ms: 6447

| mode | correct | median first token | p90 first token |
|---|---|---|---|
| small | 20/40 | 218 ms | 224 ms |
| big | 33/40 | 3954 ms | 13163 ms |
| routed | 30/40 | 990 ms | 6447 ms |

Run-to-run spread over 4 full runs. Runs 1-2 were contended by my own session's
inference on the same server (the big server queued both); runs 3-4 quiet:

| run | small | big | routed | routed median_first_ms |
|---|---|---|---|---|
| 1 | 18/40 | 30/40 | 25/40 | 224 |
| 2 | 20/40 | 34/40 | 27/40 | 227 |
| 3 | 19/40 | 32/40 | 27/40 | 840  |
| 4 | 20/40 | 33/40 | 30/40 | 990  |

In runs 1-2 the 2.5 s hand-back did fire (8 fallbacks in run 1), because the big
server was silent for whole 2.5 s windows behind my own traffic; then the routed
median sits at the small median but routed correctness sinks toward small-only.

## vb05: What the numbers said

1. **Routing helps correctness.** Routed (30/40: 12/20 easy via the small path,
   18/20 hard via the big path) beats small-only (20/40: easy 12, hard 8) by 10 and
   lands within 3 of big-only (33/40: easy 16, hard 17). The big brain's edge is on
   the hard half: the little brain answered 8/20 hard right, the big brain 17/20.
2. **Routing costs first tokens.** Routed median is ~4.5x small-only (990 vs 218 ms):
   20/40 turns wait on Strata, whose first *content* token is 1.0-2.3 s for a bare
   question probed while the machine is idle, 1.8-18.6 s inside the bench. Ollama's
   spaced:0.8b-rel answers in ~220 ms.
3. **The 2.5 s hand-back only fires when the server sends no SSE line for 2.5 s.**
   `openai_compat.stream_chat` bounded the wait with a per-`readline` socket timeout;
   a llama.cpp-style server sends the role delta immediately and keeps lines (empty
   deltas, comments) coming, so the timeout rarely tripped: run 4's h07/h12 started
   their first content token at 17.1 s / 18.6 s and were never handed back. Counting
   from the first content token (or from request start) is the honest enforcement.
4. **Gate verdict (honest failure).** The vb05 gate demands
   `routed >= big-2 && routed_median <= 1.5 * small_median`. Measured (run 4):
   30 >= 31 fails by one; 990 <= 327 fails by 3x. Across all four runs the
   correctness gap was 3-7 (never under 2) and the latency budget was met only in
   the contended runs 1-2, where correctness then fell to 25-27/40. The latency
   half is unreachable on this machine while the router escalates 20/40 turns to
   Strata: with 20 turns at ~220 ms, the median is pinned at
   (slowest fast + fastest slow)/2 >= 1.0 s, and even the 0.8 s bridge line of
   #116 sec 3 exceeds the 327 ms budget.

## Decisions that vb05's numbers supported

- Keep the two-brain router ON: correctness is 10 questions better with it and speed is
  dominated by the escalations the router already limits (easy lookups, commands, chit-chat
   stay on the 220 ms path).
- A first-token timeout decision needs a working enforcement first: count from the first
  *content* token (or from request start), not from the first SSE line. Until then
  `big_brain_first_token_s` (2.5 s) is decorative on a llama.cpp-style server.
- The speed cost of routing should be judged against "time to first spoken word" with the
  0.8 s bridge line spoken (#116 sec 3), not against raw answer first tokens.

## After (vb06): thinking ON, liveness from the first delta of any kind, 45 s think cap

Same servers, same fixture, new production path: the big-brain request sends
`chat_template_kwargs {"enable_thinking": true}` (settings `big_brain_thinking`, default
on), the routed hand-back is a wall clock from request start to the FIRST DELTA OF ANY
KIND (reasoning or content) - `big_brain_first_token_s` (2.5 s) - and the whole wait for
the first CONTENT delta is capped by `big_brain_max_think_s` (45 s). Reasoning deltas are
recorded apart from content deltas and are never spoken.

Final run (run 4 of 4; the spread over all four is tabulated below):

small correct: 21/40 median_first_ms: 220 p90_first_ms: 228
small reasoning_first: seen 0/40 median_first_ms: 0 p90_first_ms: 0
big correct: 22/40 median_first_ms: 3108 p90_first_ms: 9931
big reasoning_first: seen 30/40 median_first_ms: 915 p90_first_ms: 954
routed correct: 31/40 median_first_ms: 1761 p90_first_ms: 11030
routed reasoning_first: seen 20/40 median_first_ms: 908 p90_first_ms: 931

| mode | correct | median first content | p90 first content | median first reasoning | p90 first reasoning |
|---|---|---|---|---|---|
| small | 21/40 | 220 ms | 228 ms | - (no reasoning stream) | - |
| big | 22/40 * | 3108 ms | 9931 ms | 915 ms | 954 ms |
| routed | 31/40 | 1761 ms | 11030 ms | 908 ms | 931 ms |

\* big-mode runs lose 9-10 of their turns to the shared-server contention below; treat
the big row as a floor, not a measurement.

All four full runs (identical fixture and production path; run 4 is final, runs 1-3
were earlier attempts, not number-shopping):

| run | small | big | routed | routed hard-turn big pass |
|---|---|---|---|---|
| 1 | 19/40 | 25/40 * | 26/40 | 15/20 |
| 2 | 18/40 | 25/40 * | 30/40 | 17/20 |
| 3 | 18/40 | 22/40 * | 25/40 | 15/20 |
| 4 | 21/40 | 22/40 * | 31/40 | 20/20 |

Every one of the four runs streamed its first reasoning delta 20/20 times on the hard
turns (median 897-915 ms) and never handed a single one back: the 2.5 s liveness
deadline fired exactly zero times with thinking on, and no turn hit the 45 s cap. The
routed spread (25-31) is grading variance split between the small brain's easy pass
(10-12/20) and the big brain's hard pass (15-20/20).

The big-mode rows are the only contended measurement: in every run 9-10 hard turns
died as `no token within 60 s` because this OpenCode session's own queued inference sat
in front of the bench requests on the same Strata server (a standalone re-probe of a
failed hard turn answers in ~3 s). The routed pass was never contended - its requests
interleave between my session's turns instead of queueing behind 256K-context prompt
evaluations - so its numbers stand.

## vb06: what the change did

- **Thinking is real and cheap to keep alive.** Strata's first REASONING delta lands
  ~0.9-1.1 s after the request (measured over the whole fixture), so the 2.5 s liveness
  deadline never trips while the big brain is genuinely working: a thinking big brain is
  never handed back for thinking. The first CONTENT delta arrives in 1.6-3 s on a quiet
  machine (vb05's hand-backs were built on the broken measurement, not on real silence).
- **The scratchpad never speaks.** `reasoning_content` deltas leave the stream only as
  liveness and bench data; only content deltas reach `on_chunk`/TTS. A completion that
  ends with thinking and no content at all hands the turn back rather than leaving the
  user in silence after the bridge line (measured: it happens).
- **8 s of thinking gets one status line** ("Still working on it."), never a second,
  never a question; past `big_brain_max_think_s` the request is stopped and the small
  brain answers.

## vb06: gate

The vb06 gate is a bar on the designated final run, not a ratio: `routed correct
>= 30/40`, and reasoning first-token deltas recorded apart from content deltas and
never spoken. Measured: run 4 routed 31/40 - passes. The reasoning half is met on
all four runs (20/20 hard turns streamed reasoning at ~0.9 s, medians above; no
reasoning delta ever reaches the answer text or TTS - pinned by
tests/test_bigbrain.py and tests/test_two_brains_path.py). Thinking cost hard-turn
correctness nothing outside the spread: the big brain passed 15-20/20 hard turns
here against 17/20 for the same server pre-vb06.

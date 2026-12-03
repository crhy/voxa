# Two brains measured on the real models (vb05, crhy/voxa#116)

Date: 2026-12-02. Bench: `tools/brains_bench.py`, fixture `tests/fixtures/brains_bench.jsonl`
(20 easy quick facts/chit-chat, 20 hard explain/compare/plan/multi-part; correct = all "must
contain" keyword groups match the answer). Servers exactly as Voxa uses them:

- small brain: `spaced:0.8b-rel` (Ollama, http://127.0.0.1:11434, /api/chat, `think:false`, temp 0.2)
- big brain: `qwen3.8-flash-next-iq3_s` (Strata HotRod, http://127.0.0.1:8080/v1, streaming chat completions)
- routed: `voxa/agent.brains.choose_brain` per question (tool_hit=False), big with the production
  hand-back wait `Settings.big_brain_first_token_s` (2.5 s), small on hand-back. Every easy question
  routed small and every hard question routed big (verified for all 40 rows).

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

## What the numbers say

1. **Routing helps correctness.** Routed (30/40: 12/20 easy via the small path,
   18/20 hard via the big path) beats small-only (20/40: easy 12, hard 8) by 10 and
   lands within 3 of big-only (33/40: easy 16, hard 17). The big brain's edge is on
   the hard half: the little brain answered 8/20 hard right, the big brain 17/20.
2. **Routing costs first tokens.** Routed median is ~4.5x small-only (990 vs 218 ms):
   20/40 turns wait on Strata, whose first *content* token is 1.0-2.3 s for a bare
   question probed while the machine is idle, 1.8-18.6 s inside the bench. Ollama's
   spaced:0.8b-rel answers in ~220 ms.
3. **The 2.5 s hand-back only fires when the server sends no SSE line for 2.5 s.**
   `openai_compat.stream_chat` bounds the wait with a per-`readline` socket timeout;
   a llama.cpp-style server sends the role delta immediately and keeps lines (empty
   deltas, comments) coming, so the timeout rarely trips: run 4's h07/h12 started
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

## Decisions this supports (not changed by this task)

- Keep the two-brain router ON: correctness is 10 questions better with it and speed is
  dominated by the escalations the router already limits (easy lookups, commands, chit-chat
   stay on the 220 ms path).
- A first-token timeout decision needs a working enforcement first: count from the first
  *content* token (or from request start), not from the first SSE line. Until then
  `big_brain_first_token_s` (2.5 s) is decorative on a llama.cpp-style server.
- The speed cost of routing should be judged against "time to first spoken word" with the
  0.8 s bridge line spoken (#116 sec 3), not against raw answer first tokens.

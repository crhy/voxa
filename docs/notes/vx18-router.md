# vx18 — prepare a fine-tuned small router for Voxa

## Target setup (why)

Most users have no Strata: one GPU stays free for Voxa itself and the big brain is
Claude/ChatGPT. Voxa's routing of every utterance is exactly the narrow
classification a LoRA is good at (the video rhY watched: r16/alpha32/1 epoch/
batch 16 on 5,000 labelled rows lifted Qwen3.5-2B from 20.4% to 69.8%). Today's
routing is regexes: `voxa/agent/intents.py` `route()`, the brain router
(`voxa/agent/brains.py` `choose_brain`, vb01/vb01b) and `query_controller`.
vb01 scored 12/24 on fresh phrasings, and live logs misroute - e.g.
"OpenThorntonTechs.com" was answered as chat (logged route `model`).

## The label set Voxa routes to today (step 1)

Pipeline order in `window.py::_on_prompt` -> `query_controller`; the coarse
destinations, with the tool names behind each:

- `tool` - a recognised command straight to a named tool, never to the model:
  `intents.route()` / `route_spoken()`; 235 names in `ROUTED_TOOLS`
  (open_app, set_timer, calculate, remember_fact, market, media_control,
  browse/read_page/click_on, calendar_*, expense_*, home_*, play_*, tell_time,
  local_weather, local_news, look_up, say_in_language, ...).
- `dictation` - `is_start_dictation` phrases, and spoken text that belongs to an
  open dictation session (`_external_dictation`; logged `dictation`).
- `browser` - `planner.looks_like_browser_task`: a page/site/web hint (or a named
  domain) plus an action beyond opening it (find/click/fill/book/download...);
  runs the page-aware browser agent (logged `browser`).
- `plan` - `planner.looks_like_command`: starts with an action verb (or is a
  compound) with no tool hit; the model plans a 1-6 step tool sequence (logged `plan`).
- `search` - a chat question whose answer must be looked up live:
  `brains.needs_lookup` or the `offer_to_search` probe forces web augmentation
  (logged `search` from the search record).
- `small` - the little brain answers: `choose_brain` says small - chit-chat,
  definitions/spelling, short closed lookups (math, who/when/where, how-many).
- `big` - the big brain answers: `choose_brain` says big - open-ended how-to,
  advice, causes, history, creation, long or multi-question turns.

(`false_claim` rows are a post-hoc review label over an answer, not a routing
destination, so they are not in the corpus.)

## The corpus

`data/router/{train,eval}.jsonl` (3,213 / 180 rows, chat format), sources, counts
and licence in `data/router/README.md`; builder `tools/router_make_dataset.py`.
Real utterances from the flatpak action log are relabelled by the definitions
above (148 of 264 changed) - the logged route is never trusted; the generator
adds ASR-style noise ("Vloksa", wake-word mis-hearings, run-ons, spoken domains).
The vb01b holdout (60 rows) went into eval only. Note: the holdout now lives in
the repo's `data/router/eval.jsonl`; publishing it further stays rhY/Claude's call.

## Baselines (step 4)

`python3 tools/router_eval.py --mode voxa --eval data/router/eval.jsonl`
(180 rows; current router, 2026-12-04):

    overall 0.767
    tool      n=22  acc=0.818      dictation n=15  acc=0.000
    search    n= 4  acc=1.000      browser   n= 2  acc=1.000
    small     n=53  acc=0.623      plan      n= 4  acc=1.000
    big       n=80  acc=0.963
    latency   p50=0.261 ms  p95=0.526 ms

The 0.62 on `small` and the 0.00 on `dictation` are exactly what the fine-tune
must beat: the regex brain router bails open-ended lookups up to big, and the
current router cannot see dictation content without session context (a model
sees the same text the dictation path does, so it can learn the shape).

(ii) untuned Qwen3.5-0.8B/2B through Ollama: **not run in this task** - the
Ollama server was not running on this machine and the models are not pulled;
Claude runs `--mode ollama:qwen3.5:0.8b` (200-row subset is fine) alongside
training. (iii) the fine-tuned adapters: score with `--mode run:<loader>` once
`tools/router_train.sh` has produced them.

## Training (step 3)

`tools/router_train.sh [0.8b|2b]` - Unsloth LoRA, r=16 alpha=32 dropout=0.05,
lr 2e-4, 1 epoch, batch 16, warmup 0.05, full-precision base with LoRA on all
attention + MLP projections (spaced-0.8b plan.md Stage 2 conventions), writing
adapters to `/media/rhy/data/voxa-router/`. **Deliberately not run here**: it
needs the GPU and the fleet runs on the contended Strata server - Claude runs
it with Strata stopped, then merges and quantises per the same Stage 2 chain.

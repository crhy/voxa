# Voxa router corpus (vx18)

`train.jsonl` and `eval.jsonl` are the chat-format corpus for fine-tuning a
small utterance router: system prompt, the user's utterance, and exactly one
label — `tool`, `search`, `small`, `big`, `dictation`, `browser` or `plan`.
The label definitions are in `docs/notes/vx18-router.md`; the builder is
`tools/router_make_dataset.py` (deterministic, seed 20261204).

## Sources (kept separate; `source` field on every row)

| source   | rows (train / eval) | what it is |
|----------|---------------------|------------|
| real     | 146 / 120           | rhY's own utterances from the Voxa flatpak action log, `heard` + route taken. The logged route is **not** trusted: every row is relabelled by the label definitions (`label_voxa` pipeline + explicit overrides for regex mis-hearings); 148 of 264 unique rows changed, marked with `"relabelled": true`. Only the utterance text is kept. |
| holdout  | — / 60              | the vb01b brain-route holdout (`tasks/data/brain_route_holdout.jsonl`), labels `small`/`big`. Never trained on. |
| generated| 3067 / —            | paraphrases per label from `tools/router_make_dataset.py` templates, plus ASR-style noise: wake-word mis-hearings ("Vloksa", "Bazaar", "Voxup"), lower-case runs, run-on fillers, and domain names spoken oddly ("open thornontechs dot com"). |

## Counts per label

| label     | train | eval |
|-----------|-------|------|
| tool      |   579 |   22 |
| search    |   443 |    4 |
| small     |   543 |   53 |
| big       |   623 |   80 |
| dictation |   410 |   15 |
| browser   |   320 |    2 |
| plan      |   295 |    4 |
| total     |  3213 |  180 |

## Privacy

Only utterance text ships: args, replies, timings and any personal detail from
the action log are dropped, and anything matching an email, phone or street
address pattern is filtered out (`_PII` in the builder).

## Licence

rhY License 1.0 (same as the rest of crhy/voxa). The real rows are rhY's own spoken
utterances and the generated rows are template expansions from this repo, so
both carry the repo's licence; the base models' own licences (Apache 2.0
for Qwen3.5) apply to any fine-tune built on this corpus.

Note: the 60 holdout rows are published in this folder. Releasing them outside
the repo (and the fine-tuned adapters built from this corpus) stays a call
made by rhY/Claude, not by a fleet task.

# vx17 research: a designed local voice for every Voxa character (2026-12-05)

Every roster character except Aoife (whose voice is Maggie, vx16) now has a **designed**
local voice: weighted blends of Kokoro-82M style embeddings, never a clone. No real
person's audio ever enters a model; the only model inputs are the style embeddings that
ship with Kokoro-82M (Apache-2.0). Grace's shipped voice stays rhY's pick ("kokoro 5
heart emma", `voice-server/voices/grace.*` is never overwritten).

## The design pipeline: tools/design_voices.py

One entry per character (`CHARACTERS`) with 2-3 candidate blends and one design
description (the prompt): an **adult** of 21-26, the character's **English accent**,
warm and friendly, and the word "sexy" — the house rules from vx16. Each candidate:

1. renders the same 3 test sentences (tools/maggie_samples.py) with
   `kokoro-onnx` (model `onnx-community/Kokoro-82M-v1.0-ONNX`, revision 1939ad2),
2. gets its edges trimmed and long mid-sentence breaths compressed
   (`trim_silence`/`compress_silence` — af_nicole and friends take half-second
   pauses that trip the 0.7 s internal-silence bar),
3. is screened by tools/voice_screen.py **gender-aware** (vx17): adult female F0
   165-255 Hz, adult male 85-155 Hz, WER < 5 %, English, no clipping, no internal
   silence > 0.7 s, LUFS in band,
4. writes provenance beside the WAV: prompt, seed, blend, model+revision, screen
   report — deterministic regeneration (fixed blend + fixed ONNX = fixed audio).

Candidate 1 becomes `voice-server/voices/<id>.wav` + `<id>.json` (the voice the local
server serves as `local:<id>`); candidates 1-3 stay in
`/media/rhy/data/voxa-voice/samples/<id>-<n>.wav` for rhY to pick from. Charlotte's
first design was a Qwen3-TTS render the app cannot run, so she spoke as Maggie until
0.1.15 gave her a Kokoro blend of her own — see Distinctness below.

Regenerate everything (CPU, ~40 min):

    HF_HOME=/media/rhy/data/voxa-voice/cache/hf \
    /media/rhy/data/voxa-voice/venv-runtime/bin/python tools/design_voices.py \
        --character all --merge-voices /media/rhy/data/voxa-voice/deploy/models/kokoro/voices.bin

## Distinctness: tools/voice_distances.py

The bar: every shipped pair must sound as clearly different as Maggie vs Grace. The
task suggested the Whisper encoder mean first — measured, it cannot separate voices on
this same-text corpus (every pair < 0.01). ECAPA-TDNN
(`speechbrain/spkrec-ecapa-voxceleb`, Apache-2.0, CPU) cosine distance does:

- threshold = d(maggie, grace) = **0.3863**,
- first pass found three offenders: Etienne/Juan 0.035 (both "Alex" — pm_alex/em_alex
  are the same speaker), Layla/Valentina 0.070 (both "Dora"), Charlotte/Maggie 0.374 —
  fixed by shipping blends instead of single embeddings (Etienne `omega-fable`,
  Layla `alpha-nova-nezumi`, Valentina `dora-alpha`);
- Kokoro's female pool is saturated: only the Dora and jf_alpha regions stay far from
  the shipped men, and jf_alpha/jf_tebukuro fail the female F0 band (339 Hz). Three
  women (Charlotte, Layla, Valentina) cannot all be Kokoro blends and stay pairwise
  distinct — a search over the whole two-voice blend space (tools/search_voice_candidates.py,
  2 440 candidates) plus a joint solver over their top blends maxes at worst-pair 0.12.
  So Valentina keeps `dora-alpha` (fits her Spanish accent), Layla ships
  `alpha-nova-nezumi`, and Charlotte waited for a wider search (2027-01-01): a **negative** weight moves a
  blend away from a voice, and `bf_lily` 1.4, `bf_emma` -0.4 lands clear of Maggie, who
  is mostly `bf_emma`. Every shipped pair clears the bar;
- final matrix: docs/notes/vx17-distances.json — 22 voices, 231 pairs, PASS.

## Screen notes (what failed and why)

- `af_nicole` alone F0 152 (female band); `af_sky` alone F0 158; `jf_alpha`/`jf_tebukuro`
  F0 339 and WER > 5 %; `am_adam` WER 6.1 %; `hm_omega`/`hm_psi` alone WER 8.2 % —
  Arjun ships `psi-adam-50-50` (WER 0).
- `am_eric` alone F0 155.6 — just over the male 155 Hz bar; Klaus ships `eric-lewis`.
- `bf_alice` alone WER 12 % ("Maggie" -> "Mickey"); `bf_alice` 1.4,
  `bf_emma` -0.4 measures 37 %, so Charlotte ships the `bf_lily` blend (WER 0).
- Japanese `jf_nezumi` trails a long breath: fixed by `trim_silence`, not by a weaker bar.

## Wiring

- `voxa/ui/preferences_constants.py`: every character gets a "… (local)" voice row
  ("Grace — US female (local)" style); Maggie's row stays first.
- `voxa/preferences_mixin.py`: picking a character selects `local:<id>` (Aoife ->
  `local:maggie`).
- `voxa/speech.py`: `espeak_voice()` gives each local voice an eSpeak NG stand-in of the
  same gender, for a computer where Kokoro cannot run. The online voices this note first
  described as the fallback were removed in 0.1.15.
- tests: tests/test_vx17_character_voices.py (roster coverage, descriptions, blends,
  fake-model generate/install, rhY's pick never overwritten, silence compression,
  gender bands, fallback map, preferences rows).

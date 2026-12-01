"""Dump differing wake/over pairs for one mic, with and without correct_names."""
import sys

sys.path.insert(0, "/home/rhy/strata-fleet/repos/voxa")
sys.path.insert(0, "/home/rhy/strata-fleet/repos/voxa/tools")
import json

import hearing_wer as hw
from voxa import conversation
from voxa.vocabulary import build_hint, refresh_app_names
from voxa import spellings

mic = sys.argv[1]
hint = build_hint(refresh_app_names(), "voxa", people=spellings.names())
c = hw.make_controller("tiny", "turbo", "Voxa", hint, beam=5, pad_ms=800)
man = json.load(open(f"/home/rhy/strata-fleet/repos/voxa/.voxa-bench/hearing-corpus/{mic}/manifest.json"))
for clip in man:
    if clip["set"] not in ("wake", "over"):
        continue
    pcm = hw.read_pcm(hw.CORPUS / mic / clip["wav"])
    conversation.correct_names = lambda t, n: t
    _, off = hw.hear_command(c, pcm, hint)
    conversation.correct_names = __import__("voxa.apps", fromlist=["correct_names"]).correct_names
    _, on = hw.hear_command(c, pcm, hint)
    a, b, d = hw.normalise(clip["text"]), hw.normalise(off), hw.normalise(on)
    if a != b or a != d:
        print(f"{clip['set']} {clip['id']}\n   exp: {' '.join(a)[:70]}\n   off: {' '.join(b)[:70]}\n   on:  {' '.join(d)[:70]}", flush=True)

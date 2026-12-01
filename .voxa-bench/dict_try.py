import sys, json, statistics
sys.path.insert(0, "/home/rhy/strata-fleet/repos/voxa")
sys.path.insert(0, "/home/rhy/strata-fleet/repos/voxa/tools")
import hearing_wer as hw
from voxa import spellings
from voxa.vocabulary import build_hint, refresh_app_names

names = refresh_app_names()
people = spellings.names()
hint = build_hint(names, "voxa", people=people)
proper = [n for n in names if n[:1].isupper() and not n.isupper()]
hot = ", ".join(proper[:40]) if True else ""

svc = None
def boot():
    global svc
    from voxa.transcription import WhisperService
    svc = WhisperService()
    svc.beam_size = int(__import__("os").environ.get("DICT_BEAM", 5))
    hw._load_blocking(svc, sys.argv[1] if len(sys.argv) > 1 else "turbo")

boot()
man = json.load(open("/home/rhy/strata-fleet/repos/voxa/.voxa-bench/hearing-corpus/B/manifest.json"))
dicts = [c for c in man if c["set"] == "dict"]
p1 = [svc.transcribe(hw.read_pcm(hw.CORPUS / "B" / c["wav"]), "en", hint) for c in dicts]

def scorable(pairs): return hw.wer(pairs)

p_nohint = [svc.transcribe(hw.read_pcm(hw.CORPUS / "B" / c["wav"]), "en", "") for c in dicts]
variants = {
    "pass1": p1,
    "nohint": p_nohint,
    "pass2_prompt": [svc.transcribe(hw.read_pcm(hw.CORPUS / "B" / c["wav"]), "en", t) for c, t in zip(dicts, p1)],
    "pass2_hot": [svc.transcribe(hw.read_pcm(hw.CORPUS / "B" / c["wav"]), "en", hint, hotwords=hot) for c in dicts],
}
for k, texts in variants.items():
    w = scorable([(c["text"], t) for c, t in zip(dicts, texts)])
    print(k, f"{w:.1f}%")
for c, t in zip(dicts, variants["pass2_prompt"]):
    if hw.normalise(c["text"]) != hw.normalise(t):
        print("err", c["id"], "|", " ".join(hw.normalise(t))[:110])

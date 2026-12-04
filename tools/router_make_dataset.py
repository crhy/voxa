#!/usr/bin/env python3
"""Build the Voxa router fine-tune corpus: data/router/{train,eval}.jsonl.

Three sources, kept separate (see data/router/README.md):
  real     - rhY's own utterances from the flatpak action log, relabelled by the
             label definitions in docs/notes/vx18-router.md (the logged route is
             never trusted); the `relabelled` field marks every changed row.
  holdout  - the vb01b brain-route holdout (tasks/data/brain_route_holdout.jsonl),
             always eval, never trained on.
  gen      - generated paraphrases per label with ASR-style noise ("Vloksa",
             wake-word mis-hearings, run-ons, spoken domain names).

Each row is one json line in chat format:
  {"messages":[{"role":"system","content":SYSTEM},{"role":"user","content":...},
   {"role":"assistant","content":label}],"source":"real|holdout|gen",
   "relabelled":true?}

    python3 tools/router_make_dataset.py [--holdout PATH] [--actions PATH]

Split rule: eval = held-out real rows + every holdout row; train = the rest of
the real rows plus the generated rows. No normalised utterance appears in both.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import unicodedata
from collections import Counter
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from voxa.agent import brains, intents, planner  # noqa: E402

LABELS = ("tool", "search", "small", "big", "dictation", "browser", "plan")

SYSTEM = (
    "You are Voxa's utterance router. Read the spoken request and reply with "
    "exactly one label: " + ", ".join(LABELS) + ". No other text."
)

DEFAULT_ACTIONS = Path.home() / ".var/app/io.github.crhy.voxa/.local/state/voxa/actions.jsonl"
DEFAULT_HOLDOUT = Path("/home/rhy/strata-fleet/tasks/data/brain_route_holdout.jsonl")

# Personal data never ships in the corpus: anything like an email, a phone
# number, a street address or a dictated contact line is dropped.
_PII = re.compile(
    r"[\w.+-]+@[\w-]+\.[\w.-]+|\b(?:\+?\d[\d\s().-]{6,}\d)\b|"
    r"\b\d+\s+[A-Z][a-z]+\s+(?:street|st|avenue|ave|road|rdr|blvd)\b|"
    r"\bmy (?:email|address|phone number) is\b",
    re.IGNORECASE,
)

# Rows where the pipeline's own regexes mis-route garbage or a question that
# merely looks like a command (the ASR mis-hearing "open_app" on "would you run
# better ..." is the classic case). The label definitions win over the regexes.
_OVERRIDES = {
    "would you run better if you were": "small",
    "Would you run better if you are programmed in the Rust language": "small",
    "Would you run faster if you were in Rust": "small",
    "That's a fucks-er-your-bartle day": "small",
    "That's a look-ass lens of Zor": "small",
    "Tell that vice-deaf powder cook chicken": "small",
    "But what all that later": "small",
    "But get it": "small",
    "Google Apprentice": "small",
    "start to take": "small",
    "he wrote the playhandler": "small",
    "what are you doing? Open ThorntonTechs.com. What is the price of the British pound in Bitcoin": "browser",
    "what is the current price of Bitcoin": "tool",
    "what is the current price of Tesla": "tool",
    "how many Jews died in the Holocaust": "small",
    "How many Jews died in the Holocaust": "small",
    "how many Jews died in World War II": "small",
    "How many Jews died in World War II": "small",
    "That is definitely a good idea": "small",
    "OpenThorntonTechs.com": "tool",
    "OpenRYmusic.com": "tool",
    "OpenSpace Monitor": "tool",
    "multiply 7x8": "tool",
    "Multiply 7x8, dispatch, X. , divide 100x4. Divide 100x4, equals 25": "tool",
    "divide 100x4": "tool",
    "divide 100x4. Take 2 seconds": "tool",
    "Bazaar, subtract 10": "tool",
    "what is 5x fork": "small",
    "what is the square root of": "small",
    "what does": "small",
    "I'll play some Christmas music": "tool",
    "What is the chemical symbol for water": "small",
    "What is the chemical simple for water": "small",
    "Change to a different character": "tool",
}

# Live questions the regex router leaves on the little brain; by the label
# definitions they need the web. Matched case-insensitively as substrings.
_LIVE = (
    "who won",
    "win last night",
    "current president",
    "current prime minister",
    "current pm",
    "is it going to rain",
    "weather outside",
    "net worth",
    "trading at",
    "what is bitcoin doing",
)


def normalize(text: str) -> str:
    """Fold a spoken text to a comparable shape: no case, no punctuation, no wake noise."""
    t = unicodedata.normalize("NFKD", text).casefold()
    t = re.sub(r"[^a-z0-9]+", " ", t).strip()
    t = re.sub(
        r"\b(?:hey |okay |ok |please |can you |could you |"
        r"voxa |voxup |bazaar |boxer |boxa |axa |bottop |vichyx |bottop |vloksa |floxa )",
        " ",
        t,
    )
    return re.sub(r"\s+", " ", t).strip()


def label_voxa(text: str) -> str:
    """What the CURRENT Voxa router would do with one utterance, in pipeline order:
    dictation control, intents.route tool hit, browser task, command plan,
    forced web lookup, then the small/big brain choice."""
    h = text.strip()
    if intents.is_start_dictation(h):
        return "dictation"
    if intents.route(h) is not None:
        return "tool"
    if planner.looks_like_browser_task(h):
        return "browser"
    if planner.looks_like_command(h):
        return "plan"
    if any(k in h.casefold() for k in _LIVE) or brains.needs_lookup(h):
        return "search"
    return brains.choose_brain(h, tool_hit=False, last_brain=None)


def label_for(heard: str, logged_route: str) -> tuple[str, bool]:
    """Label one real utterance by the definitions; returns (label, relabelled)."""
    h = heard.strip()
    mapped = "small" if logged_route == "model" else logged_route
    if h in _OVERRIDES:
        label = _OVERRIDES[h]
    elif logged_route == "dictation":
        label = "dictation"
    else:
        label = label_voxa(h)
    return label, label != mapped


# ------------------------------------------------------------------ generation
# Each template has {slot} placeholders; the slot lists expand by product().

TOOL_T = [
    ("set a timer for {N} minutes", [("N", "2 3 5 8 10 12 15 20 25 30".split())]),
    ("set a timer for {N} seconds", [("N", "30 45 60 90".split())]),
    ("what is {a}x{b}", [("a", "2 3 4 5 6 7 8 9".split()), ("b", "3 4 5 6 7 8 9 12".split())]),
    ("what is {a} plus {b}", [("a", "12 25 47 100 250".split()), ("b", "8 17 46 50 24".split())]),
    ("what is {a} minus {b}", [("a", "20 50 100 144".split()), ("b", "3 7 12 25".split())]),
    ("what is {n} divided by {d}", [("n", "78 100 144 240 96".split()), ("d", "2 3 4 6 8".split())]),
    ("what is the square root of {n}", [("n", "144 25 49 169 625 81".split())]),
    ("multiply {a} by {b}", [("a", "7 8 9 11 12".split()), ("b", "3 6 7 8 9".split())]),
    ("what time is it", []), ("what's the time", []), ("tell me the time", []),
    ("what's the date", []), ("tell me today's date", []), ("what day is it", []),
    ("open {app}", [("app", "gimp firebox dolphin pluma blender the software center space monitor".split())]),
    ("close {app}", [("app", "gimp dolphin pluma blender space monitor".split())]),
    ("minimize {app}", [("app", "firefox the window blender".split())]),
    ("play some {style}", [("style", "jazz blues classical lo-fi reggae bossa folk".split())]),
    ("play {song} on youtube",
     [("song", "the green jacket christmas lounge focus music lo-fi beats study sounds".split())]),
    ("stop the music", []), ("pause", []), ("skip this track", []), ("resume the video", []),
    ("turn the volume up", []), ("set the volume to {n}", [("n", "20 40 60 80".split())]),
    ("remember that my favorite {thing} is {x}",
     [("thing", "color food band movie sport".split()),
      ("x", "blue teal green pizza sardines metal climbing kyoto".split())]),
    ("remember that my cat is named {name}",
     [("name", "mittens maddie pepper biscot pea garlic".split())]),
    ("add {item} to my {list} list",
     [("item", "milk stamps glue envelopes batteries dog food".split()),
      ("list", "shopping grocery hardware birthday".split())]),
    ("remind me to {act} at {time}",
     [("act", "call the plumber feed the cat take out the bins water the plants".split()),
      ("time", "nine ten noon six".split())]),
    ("take a note: {note}",
     [("note", "the garage key is under the mat fix the tap on tuesday order new cables".split())]),
    ("search for {q}", [("q", "pandas dataframe tutorial how to tie a bowline rome hotels near the colosseum".split())]),
    ("google {q}", [("q", "python enum dataclass the theory of relativity sourdough hydration".split())]),
    ("what is the price of {thing}",
     [("thing", "bitcoin ethereum tesla dogecoin apple solana".split())]),
    ("find me the cheapest flight to {place}",
     [("place", "lisbon tokyo prague santiago cairo reykjavik".split())]),
    ("where is my {file} file", [("file", "invoice thesis contract resume tax".split())]),
    ("read me a poem by {author}",
     [("author", "edgar allan poe shel silverstein maya angelou walter de la mare".split())]),
    ("translate {word} in {lang}",
     [("word", "hello thank you goodbye where is the station".split()),
      ("lang", "spanish french german japanese italian".split())]),
    ("take a screenshot", []), ("take a picture with the web cam", []),
    ("what's the weather", []), ("what's the weather like", []), ("will it rain today", []),
    ("add {a} and {b}", [("a", "21 34 88".split()), ("b", "9 16 40".split())]),
    ("delete the last note", []), ("read me my notes", []),
    ("open {domain} dot com",
     [("domain", "thornton techs rhyme music spaced linux voxa home example site".split())]),
    ("what is {country}'s capital",
     [("country", "france japan egypt brazil canada australia kenya peru".split())]),
]

SEARCH_T = [
    ("who is the current president of {country}",
     [("country", "germany brazil italy korea nigeria".split())]),
    ("who is the current prime minister of {country}",
     [("country", "canada japan spain india".split())]),
    ("who is the mayor of {city}", [("city", "rotterdam chicago cairo lisbon seattle".split())]),
    ("who won the {event}",
     [("event", "world cup super bowl the grand final the elections".split())]),
    ("did the {team} win last night",
     [("team", "arsenal city lakers celtics dodgers".split())]),
    ("what is bitcoin doing today", []),
    ("how is the market this morning", []),
    ("what is {person}'s net worth these days",
     [("person", "the rock taylor swift elon musk the queen".split())]),
    ("is {stock} up today", [("stock", "tesla nvidia apple boeing".split())]),
    ("what are the latest scores", []),
    ("what's on tv tonight", []),
    ("any news about the election", []),
    ("what is the exchange rate today", []),
    ("how much are flights to {place} right now",
     [("place", "tokyo milan bangkok oslo".split())]),
    ("is it a holiday in {country} today", [("country", "america france japan".split())]),
    ("who is winning the race in {place}", [("place", "iowa kentucky brazil peru".split())]),
    ("what's the temperature outside right now", []),
    ("give me the news", []), ("read me the headlines", []),
    ("what did the {team} do last night", [("team", "spurs heat bulls".split())]),
    ("check the {city} traffic report", [("city", "boston dublin mumbai paris".split())]),
    ("what time is sunrise tomorrow", []),
    ("is the {thing} open today", [("thing", "post office bank the library the pool".split())]),
]

SMALL_T = [
    ("what does {word} mean",
     [("word", "serendipity petrichor lugubrious ephemeral schadenfreude".split())]),
    ("how do you spell {word}",
     [("word", "necessary restaurant embarrass separate definitely colonel".split())]),
    ("what is the definition of {word}", [("word", "mitosis archipelago feudal quaternion".split())]),
    ("who is {person}",
     [("person", "napoleon bonaparte marie curie adam driver king henry the eighth".split())]),
    ("how many continents are there", []),
    ("how far is {a} from {b}",
     [("a", "london paris rome cairo".split()), ("b", "madrid berlin athens casablanca".split())]),
    ("how old was {person} when they died", [("person", "mozart confucius cleopatra".split())]),
    ("what is the capital of {country}",
     [("country", "australia canada egypt japan brazil morocco".split())]),
    ("what language do they speak in {country}", [("country", "peru kenya finland".split())]),
    ("tell me a joke", []), ("tell me another joke", []), ("any good jokes", []),
    ("hello", []), ("good morning", []), ("thanks", []), ("thank you", []),
    ("how are you", []), ("nice weather today", []), ("good night", []),
    ("what is two plus two", []), ("five times five", []),
    ("what is my name", []), ("what did i call you", []),
    ("what is your name", []), ("who are you", []),
    ("what day of the week was {date}",
     [("date", "july 4 1976 new year's eve 1999 the moon landing".split())]),
    ("how tall is {person}", [("person", "abraham lincoln the eiffel tower mount etna".split())]),
    ("what is the tallest mountain", []), ("what is the largest desert", []),
    ("how do you say hello in {lang}", [("lang", "swahili finnish korean".split())]),
    ("where was {person} born", [("person", "confucius che gibara ada lovelace".split())]),
]

BIG_T = [
    ("how do I {thing}",
     [("thing", "learn python get fit save for retirement stop procrastinating "
                "keep houseplants alive comfort a sad friend".split())]),
    ("how does {thing} work",
     [("thing", "a car engine compound interest the brain sleep wifi a combustion boiler".split())]),
    ("what would happen if {thing}",
     [("thing", "the moon disappeared everyone jumped at once you never slept "
                "bees vanished trees could talk".split())]),
    ("should I {thing}",
     [("thing", "buy a house or keep renting lease a car repaint the kitchen "
                "switch to a plant based diet study law".split())]),
    ("which is better, {a} or {b}",
     [("a", "coffee tea a gas car an ev a cat a dog a laptop a desktop".split()),
      ("b", "tea coffee an ev a gas car a dog a cat a desktop a laptop".split())]),
    ("tell me about {topic}",
     [("topic", "the roman empire the cold war jazz the space race ancient egypt "
                "the industrial revolution black holes".split())]),
    ("what happened in {year}", [("year", "1929 1789 1969 1918 2008".split())]),
    ("write me a {form} about {topic}",
     [("form", "poem haiku short story song limerick".split()),
      ("topic", "the sea rain my dog old maps thunder".split())]),
    ("give me a {thing}",
     [("thing", "morning routine study plan workout plan meal plan packing list".split())]),
    ("come up with {thing} for {event}",
     [("thing", "a birthday plan a theme a slogan a gift idea a game".split()),
      ("event", "my nephew's party the office quiz my anniversary halloween".split())]),
    ("teach me {thing}", [("thing", "chess knots linear algebra basic french sourdough".split())]),
    ("help me {thing}",
     [("thing", "write a eulogy plan a road trip negotiate a rent rise".split())]),
    ("what is the meaning of life", []),
    ("why is the sky blue", []), ("why do cats purr", []),
    ("what causes {thing}",
     [("thing", "northern lights earthquakes hiccups static electricity".split())]),
    ("is it worth {thing}",
     [("thing", "learning to code after 40 fixing this car renting in the city".split())]),
]

BROWSER_T = [
    ("find the price of {item} on amazon",
     [("item", "a desk lamp noise cancelling headphones a kettle an office chair".split())]),
    ("look up {thing} on wikipedia",
     [("thing", "habeas corpus the fall of rome photosynthesis nikola tesla".split())]),
    ("click on the sign up button on the website", []),
    ("fill the form on that page", []),
    ("download the pdf from that page", []),
    ("book a table on the site", []),
    ("compare prices on the website", []),
    ("check the reviews on this page", []),
    ("order {item} on amazon", [("item", "aa batteries a usb c cable cat litter".split())]),
    ("read the first result on the web page", []),
    ("search for {thing} on the site",
     [("thing", "the return policy the manual warranty claims".split())]),
    ("sign in on the website", []),
    ("add {item} to the basket on the site",
     [("item", "the blue one the 3 pack the hardback".split())]),
    ("check the stock on the amazon page", []),
    ("get the price on the amazon site", []),
]

PLAN_T = [
    ("open {app} and search for {thing}",
     [("app", "firefox the browser chrome".split()),
      ("thing", "cheap flights python docs the weather".split())]),
    ("move my invoices to a folder and zip it", []),
    ("organize my downloads and then empty the trash", []),
    ("take a screenshot and email it to {who}",
     [("who", "bob my brother the landlord sam".split())]),
    ("make a playlist and play it", []),
    ("open firebox and an app called {name}", [("name", "BIOS blender gimp".split())]),
    ("set a timer and play some jazz", []),
    ("find my passport and print it", []),
    ("read the document back to me", []),
    ("read the open libreoffice writer document out to me", []),
    ("put on the news and turn it up", []),
    ("screenshot the page and save it to my pictures", []),
    ("remember that my cat is named mittens and set a timer for 10 minutes", []),
]

DICT_T = [
    "start dictation", "start dictating", "take a dictation", "dictation mode", "dictate this",
    "stop dictation", "end dictation",
    # dictated content: test notes and narration, the shape the dictation path gets
    "It was about that time that I realized that dictation was flawless.",
    "My dictation was far from flawless, but it was improving.",
    "However, it was pretty good, and better than the old dictation used to be.",
    "So far nothing has showed up on the screen.",
    "For some reason, once it starts, it goes really quickly.",
    "The dictation seems almost perfect.",
    "I wonder why it lags so much when I first start talking.",
    "She is also switching back and forth from the small model to the big brain.",
    "Okay, so she is speaking well and answering questions from the fact base now.",
    "Time in between sentences felt long.",
    "Next comes up for the question that she is answering.",
    "Additionally, she is not getting data from the fact base.",
    "It should start dictating the second I start speaking.",
    "The user should not have to wait for it to load.",
    "Relatively easily, as it turned out.",
    "I think it might be time to release a new version.",
    "That only 270,000 people were counted in the record.",
    "This is the part of the show where I check dictation.",
    "Basically the experience is not very smooth.",
    "Clearly, she is not answering fast enough.",
    "Fairly from now on we will keep the fixture.",
    "So we have made some progress.",
    "And then it starts another sentence later, with a lot of pauses in her speech.",
    "When she boots, everything slows down.",
    "It takes too long to start dictating.",
    "She did not answer the bitcoin question either.",
    "We should run the whole fixture before the release.",
    "The first sentence arrives and then everything goes quiet.",
    "Nothing shows up until the second pass finishes.",
]

ASR_WAKE = ["voxa", "voxup", "bazaar", "boxer", "boxa", "axa", "bottop", "vloksa", "floxa", "vichyx"]


def _expand(base: str, slots: list[tuple[str, list[str]]]) -> list[str]:
    if not slots:
        return [base]
    names = [name for name, _ in slots]
    values = [words for _, words in slots]
    out = []
    for combo in product(*values):
        text = base
        for name, val in zip(names, combo, strict=False):
            text = text.replace("{" + name + "}", val)
        out.append(text)
    return out


def _capitalise(text: str) -> str:
    return text[0].upper() + text[1:]


def _gen_rows(label: str, target: int, templates: list, rng: random.Random) -> list[str]:
    """Expand templates, then pad up to target with ASR-noise variants of earlier rows."""
    texts: list[str] = []
    seen: set[str] = set()
    for tmpl, slots in templates:
        for text in _expand(tmpl, slots):
            text = _capitalise(text)
            if text and text not in seen:
                seen.add(text)
                texts.append(text)
    base = list(texts)
    tries = 0
    while len(texts) < target and tries < target * 60 and base:
        tries += 1
        cand = _noise(rng.choice(base), rng, label)
        if cand not in seen:
            seen.add(cand)
            texts.append(cand)
    return texts[:target]


def _noise(text: str, rng: random.Random, label: str) -> str:
    """ASR-style mess: wake-word mis-hearings, missing caps, run-ons, spoken domains."""
    kind = rng.randrange(6)
    wake = rng.choice(ASR_WAKE)
    if kind == 0:  # wake word mis-heard and glued in front
        return f"{wake.title()}, {text}"
    if kind == 1:  # all lower case, no final punctuation
        return text.rstrip("?.").lower()
    if kind == 2:  # run-on with a filler tail
        tail = rng.choice(["okay", "please", "you know", "right", "for me"])
        return f"{text.rstrip('?.')} {tail}."
    if kind == 3 and label in ("tool", "plan", "browser"):  # a domain name spoken oddly
        brand = re.sub(r"[^a-z0-9]", "", text.casefold())[:9] or "example"
        return f"open {brand} dot com"
    if kind == 4:  # a second mis-heard wake word after the request
        return f"{text} {rng.choice(ASR_WAKE)}"
    if kind == 5:  # a polite wrapper around the request
        return rng.choice(["can you ", "could you ", "hey, ", "okay so "]) + text
    return f"{wake} {text}"


def build(actions: Path, holdout: Path, seed: int = 20261204) -> dict:
    rng = random.Random(seed)
    real: list[dict] = []
    dropped_pii = 0
    for line in actions.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        heard = str(rec.get("heard", "")).strip()
        route = str(rec.get("route", ""))
        if not heard or route not in ("model", "search", "tool", "dictation", "plan", "browser"):
            continue
        if _PII.search(heard):
            dropped_pii += 1
            continue
        label, changed = label_for(heard, route)
        real.append({"text": heard, "label": label, "logged": route, "relabelled": changed})
    # dedupe real rows on normalised text
    uniq: dict[str, dict] = {}
    for row in real:
        uniq.setdefault(normalize(row["text"]), row)
    real_rows = list(uniq.values())

    holdout_rows = []
    for line in holdout.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        holdout_rows.append({"text": rec["text"], "label": rec["want"]})
    # a real row that repeats a holdout phrase belongs to eval, never to train
    hold_norm = {normalize(r["text"]) for r in holdout_rows}
    clash = [r for r in real_rows if normalize(r["text"]) in hold_norm]
    real_rows = [r for r in real_rows if normalize(r["text"]) not in hold_norm]

    rng.shuffle(real_rows)
    cut = max(1, int(len(real_rows) * 0.45))
    eval_real, train_real = real_rows[:cut] + clash, real_rows[cut:]

    targets = {"tool": 560, "search": 440, "small": 520, "big": 560, "dictation": 420,
               "browser": 320, "plan": 300}
    table = {"tool": TOOL_T, "search": SEARCH_T, "small": SMALL_T, "big": BIG_T,
             "dictation": [(t, []) for t in DICT_T],
             "browser": BROWSER_T, "plan": PLAN_T}
    gen_rows: list[dict] = []
    # generated rows must never clone an eval row (real or holdout); inside train,
    # noise variants of one base request may repeat after normalisation on purpose.
    eval_taken = {normalize(r["text"]) for r in eval_real} | {normalize(r["text"]) for r in holdout_rows}
    gen_seen: set[str] = set()
    for label, limit in targets.items():
        for text in _gen_rows(label, limit, table[label], rng):
            if text in gen_seen or normalize(text) in eval_taken:
                continue
            gen_seen.add(text)
            gen_rows.append({"text": text, "label": label})

    def chat(text: str, label: str, source: str, rel: bool | None = None) -> dict:
        row = {
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": text},
                {"role": "assistant", "content": label},
            ],
            "source": source,
        }
        if rel is not None:
            row["relabelled"] = rel
        return row

    train = [chat(r["text"], r["label"], "real", r["relabelled"]) for r in train_real]
    train += [chat(r["text"], r["label"], "gen") for r in gen_rows]
    evalr = [chat(r["text"], r["label"], "real", r["relabelled"]) for r in eval_real]
    evalr += [chat(r["text"], r["label"], "holdout") for r in holdout_rows]
    rng.shuffle(train)
    rng.shuffle(evalr)
    counts = Counter(r["messages"][-1]["content"] for r in train)
    return {
        "train": train, "eval": evalr, "dropped_pii": dropped_pii,
        "relabel_count": sum(1 for r in real_rows if r["relabelled"]),
        "real_total": len(real_rows), "train_label_counts": dict(sorted(counts.items())),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--actions", type=Path, default=DEFAULT_ACTIONS)
    ap.add_argument("--holdout", type=Path, default=DEFAULT_HOLDOUT)
    ap.add_argument("--out", type=Path, default=ROOT / "data/router")
    args = ap.parse_args()
    built = build(args.actions, args.holdout)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    for name in ("train", "eval"):
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            for row in built[name]:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("train rows:", len(built["train"]), "eval rows:", len(built["eval"]))
    print("relabelled real rows:", built["relabel_count"], "/", built["real_total"],
          "dropped (pii):", built["dropped_pii"])
    print("train labels:", built["train_label_counts"])
    counts = Counter(r["messages"][-1]["content"] for r in built["eval"])
    print("eval labels:", dict(sorted(counts.items())))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Record the v18 hearing corpus on both mics (issue #72, task v18).

VoxaTest-style prompts are spoken through the speakers with the app's own
fallback voice chain (the Google voice that stands in when Edge TTS is down),
while the chosen microphone records; the same texts run on both mics. The
clips and a manifest land in .voxa-bench/hearing-corpus/<mic>/ and everything
measured afterwards (tools/hearing_wer.py) is offline on that saved audio.

Sets:
  wake    60 clips  "Voxa, <command or question>" (clean room level)
  over    30 clips  the same while a Voxa-like reply talks over the prompt
  dict    30 clips  plain dictated sentences (no wake word), 10-25 words

Live audio rules: refuse to start while anything else plays through the
speakers (sink-inputs); never touch the system volume; measure the room's
noise floor first and stop if it is too loud. GStreamer needs the system
python (the app venv has no gi), so run this tool with /usr/bin/python3.

    /usr/bin/python3 tools/hearing_corpus.py --tts
    /usr/bin/python3 tools/hearing_corpus.py --record --mic A
    /usr/bin/python3 tools/hearing_corpus.py --record --mic B
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / ".voxa-bench" / "hearing-corpus"
TTS = CORPUS / "tts"

MIC_SOURCES = {
    # A = Galyimage webcam (Voxa's config mic), B = Blue Microphones (v14 names).
    "A": "alsa_input.usb-Image__Galyimage_Live_camera_HU12345679876543-02.analog-stereo",
    "B": "alsa_input.usb-Generic_Blue_Microphones_2111BAB03T18-00.analog-stereo",
}

# Set to a directory to read voices from a louder copy (mic A needs a boost
# to sit in the same band as mic B; the sink volume is never touched).
TTS_DIR = Path("")

# ---------------------------------------------------------------- prompts --

WAKE_COMMANDS = [
    "open Spaced Monitor",
    "close Spaced Monitor",
    "open Dolphin",
    "close off him",
    "open Pluma",
    "close LibreOffice Writer",
    "open Htop",
    "switch to the Brave browser",
    "switch to the desktop",
    "start dictating to Pluma",
    "stop dictating",
    "play the radio",
    "stop the music",
    "minimise everything",
    "change to Jack",
    "go offline",
    "open the file manager",
    "close the terminal window",
    "open MATE Calculator",
    "search for Blender",
    "set a timer for ten minutes",
    "what is twenty five times twelve",
    "what is the radius of a circle whose diameter is 45",
    "convert 3.5 miles to kilometres",
    "what is the base done",
    "what distribution is Spaced Linux based on",
    "who wrote the play about the two star-crossed lovers in Verona",
    "read me a poem by Edgar Allan Poe",
    "tell me everything you know about William Shakespeare",
    "how many Mongolians died in World War Two",
    "what is the current valuation of Ethereum",
    "what are the common health problems for men over fifty",
    "tell me about the SpaceX Starship",
    "what happened in Congress on March fourth nineteen eighty seven",
    "what time is it in Tokyo",
    "how long is the flight from Lisbon to Buenos Aires",
    "who is the mayor of Charleston",
    "what is the capital of Portugal",
    "translate hello my friend into Spanish",
    "spell Devuan",
    "look up property laws surrounding endangered species",
    "how much money did Larry Silverstein make after the World Trade Center attacks",
    "what character are you now",
    "remind me to buy seed on Tuesday",
    "wake me at six thirty tomorrow",
    "read my calendar for Friday the twelfth",
    "weather in San Diego please",
    "I thought we agreed the number was closer to two hundred seventy thousand",
    "men over fifty should sleep how many hours",
    "who played the doctor on Doctor Who",
    "open MATE Dictionary",
    "close Spaced RGB",
    "switch to window number two",
    "say my name is Rhy back to me",
    "what is the airspeed of an unladen swallow",
    "write a haiku about the sea",
    "add milk and two eggs to my shopping list",
    "open the Spaced Monitor again in a moment",
    "how do I make banana bread from scratch",
    "close everything and set the screen brightness to forty",
]

# (prompt, the reply being spoken over it)
TALK_OVERS = [
    ("open Spaced Monitor", "Sure, one moment while I check the running applications for you."),
    ("close off him", "That window was already closed, do you want me to start it again?"),
    ("what is the capital of Portugal", "The capital is Lisbon, the largest city of Portugal on the coast."),
    (
        "what are the common health problems for men over fifty",
        "Common worries are blood pressure, heart disease and diabetes, and men over fifty should see a doctor.",
    ),
    ("open Pluma", "Opening Pluma now, one moment."),
    ("change to Jack", "Changing the character now, I will look like Jack from the story."),
    (
        "what is the radius of a circle whose diameter is 45",
        "A circle with diameter forty five has radius twenty two and a half, half of the diameter.",
    ),
    ("close Spaced Monitor", "Closing the Spaced Monitor application, and its window too."),
    ("stop the music", "The music is stopped now, want me to play something else?"),
    (
        "how many Mongolians died in World War Two",
        "Estimates for Mongolian losses in the Second World War are comparatively small, only a few thousand.",
    ),
    ("open the file manager", "Opening the file manager, here is its window."),
    ("what is the base done", "Spaced Linux is based on Devuan, which itself took Debian up."),
    ("spell Devuan", "Devuan is spelled D e v u a n, the distribution named after the friend of Davian."),
    ("switch to the desktop", "There you go, everything is hidden behind the desktop now."),
    ("remind me to buy seed on Tuesday", "I will remind you to buy seed on Tuesday morning."),
    ("what time is it in Tokyo", "It is already tomorrow in Tokyo, they are ahead of us by fourteen hours."),
    ("convert 3.5 miles to kilometres", "Three and a half miles is five and six tenths kilometres exactly."),
    ("open Htop", "Opening Htop in a window, it will show all the running processes."),
    (
        "read me a poem by Edgar Allan Poe",
        "Here is The Raven by Edgar Allan Poe, once upon a midnight dreary, while I pondered.",
    ),
    (
        "what is the current valuation of Ethereum",
        "Ethereum trades around the last quote I found, but the value changes every minute.",
    ),
    ("close LibreOffice Writer", "LibreOffice Writer is closed, its document was saved."),
    (
        "how do I make banana bread from scratch",
        "For banana bread mash three very ripe bananas, add a cup of flour and half a cup of sugar.",
    ),
    ("go offline", "Going offline now, just say my name again when you need me."),
    (
        "who wrote the play about the two star crossed lovers in Verona",
        "That would be Romeo and Juliet by William Shakespeare, written around nineteen ninety nine.",
    ),
    ("open the Spaced Monitor again", "Opening the Spaced Monitor again, it shows the temperature and fan speeds."),
    (
        "what is the airspeed of an unladen swallow",
        "African or European swallow? That question is a classic from Monty Python and the Holy Grail.",
    ),
    ("search for Blender", "Searching now for Blender, the free 3D animation application I believe."),
    ("set a timer for ten minutes", "Timer set for ten minutes, I will let you know when it rings."),
    (
        "tell me about the SpaceX Starship",
        "Starship is the fully reusable heavy launch vehicle from SpaceX, the largest rocket ever flown.",
    ),
    (
        "how long is the flight from Lisbon to Buenos Aires",
        "A flight from Lisbon to Buenos Aires takes around twelve hours non stop, or more with a stop.",
    ),
]

DICTATION_SENTENCES = [
    "Please write down everything I say exactly as I say it, because the next few sentences are a dictation test.",
    "My name is Rhy, and my neighbour Mrs Calderon moved to number 42 Devuan Street on the fourth of May.",
    "The meeting moved to Friday the twelfth at ten fifteen a.m., and afterwards we lunch at the Globe.",
    "Open Spaced Monitor and check whether the graphics card is still running hot, please.",
    "Close Spaced Monitor when the temperature drops below fifty degrees, which never happens around here.",
    "Devuan is the distribution that keeps sysvinit, and Spaced Linux is built on top of Devuan.",
    "I typed four point five miles, that is seven point two kilometres, into the calculator and got it right.",
    "My favourite books are The Hobbit by Tolkien, Dune by Herbert, and Gullivers Travels by C J.",
    "Please open Pluma and type the title at the top, then save it under my home folder.",
    "Close Dolphin before the download finishes, or it will keep the whole folder busy.",
    "My brother Alfred served twenty six years, and his cousin served one hundred and seventy two days.",
    "The price was one thousand two hundred and fifty dollars, which is about nine hundred euros today.",
    "On Monday I will install Devuan on the old machine, and on Tuesday I will move the files back.",
    "He said, quote, the Spaced Update helper should never ask for a password twice, unquote.",
    "The doctor warned that men over fifty need to watch their blood pressure and sleep seven hours.",
    "Write a letter to Ms Tanaka at the Tokyo office and mention the price of ten dollars an hour.",
    "My telephone number is zero seven seven six two, one nine zero, eight, four, three.",
    "The flight from Lisbon to Buenos Aires departs at twenty two thirty five and lands at nine at night.",
    "In the Spaced Window Manager you switch windows with super and tab, and pin them with a right click.",
    "There were one hundred and eighty Mongolians in the parade, and ninety came from the north.",
    "The Ethereum price today is thirty one hundred and forty dollars, up four point two per cent.",
    "If you can read my dictation, then the test has worked, and the answer is yes it has.",
    "Larry told me that his uncle paid one hundred and sixty thousand for the old bookshop on Bridge Road.",
    "Please double space after every full stop and single space after every comma in what you write.",
    "The Blue Microphone is quieter than the webcam, which is why the webcam sits in the bin.",
    "Tell Captain Edwards that the shipment of twelve crates arrived late on the eighth of June.",
    "Open Htop to see the processes, close Htop when you have read what you need.",
    "We paid sixty five euros for the room, plus ten for the late checkout, and it was worth it.",
    "The answer to twenty five times twelve is three hundred, which is also the page count of the book.",
    "Thank you for listening so carefully, and for writing down every name and number exactly as I spoke it.",
]


# ---------------------------------------------------------------- speech --


def _google_voice(text: str, out: Path) -> None:
    """The app's own Google fallback voice (Edge TTS is refused on this clock)."""
    sys.path.insert(0, str(ROOT))
    from voxa.speech import _download_google_voice, _speakable_text

    mp3 = out.with_suffix(".mp3")
    _download_google_voice(_speakable_text(text), str(mp3), "en", "com")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3), "-ar", "48000", "-ac", "1",
         "-sample_fmt", "s16", str(out)],
        check=True,
    )
    mp3.unlink(missing_ok=True)


def _plan():
    """All TTS jobs and the recording plan: (set, index, spoken_text, target_text)."""
    for index, text in enumerate(WAKE_COMMANDS):
        yield "wake", index, f"Voxa, {text}", text
    for index, (prompt, _reply) in enumerate(TALK_OVERS):
        yield "over", index, f"Voxa, {prompt}", prompt
    for index, text in enumerate(DICTATION_SENTENCES):
        yield "dict", index, text, text


def ensure_tts() -> None:
    TTS.mkdir(parents=True, exist_ok=True)
    for set_name, index, spoken, _target in _plan():
        out = TTS / f"{set_name}-{index:02d}.wav"
        if out.exists() and out.stat().st_size > 1000:
            continue
        print(f"TTS {set_name}-{index:02d}: {spoken[:60]}")
        _google_voice(spoken, out)
        time.sleep(0.35)
    for index, (_prompt, reply) in enumerate(TALK_OVERS):
        out = TTS / f"reply-{index:02d}.wav"
        if out.exists() and out.stat().st_size > 1000:
            continue
        print(f"TTS reply-{index:02d}")
        _google_voice(reply, out)
        time.sleep(0.35)


# --------------------------------------------------------------- recording --


def _init_gst():
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    Gst.init(None)
    return Gst


def _record_to(source: str, out: Path, seconds: float) -> None:
    Gst = _init_gst()
    pipeline = Gst.parse_launch(
        f'pulsesrc device="{source}" ! audioconvert ! audioresample ! '
        "audio/x-raw,format=S16LE,channels=1,rate=16000 ! wavenc ! "
        f"filesink location={out}"
    )
    pipeline.set_state(Gst.State.PLAYING)
    time.sleep(0.4)
    start = time.monotonic()
    while time.monotonic() - start < seconds:
        time.sleep(0.2)
    pipeline.send_event(Gst.Event.new_eos())
    pipeline.get_bus().timed_pop_filtered(Gst.CLOCK_TIME_NONE, Gst.MessageType.EOS)
    time.sleep(0.3)
    pipeline.set_state(Gst.State.NULL)


def _rms_dbfs(path: Path, voice_only: bool = False) -> float:
    with wave.open(str(path)) as w:
        raw = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
    if voice_only:
        raw = raw[np.abs(raw) > 0.01]
        if raw.size == 0:
            return -70.0
    return float(20 * np.log10(np.mean(raw**2) ** 0.5 + 1e-12))


def _guard(mic: str) -> None:
    inputs = subprocess.run(["pactl", "list", "sink-inputs"], capture_output=True, text=True)
    if inputs.stdout.count("Sink input"):
        raise SystemExit("refusing: something already plays through the speakers (sink-inputs)")
    load = float(Path("/proc/loadavg").read_text().split()[0])
    if load > 3.0:
        print(f"note: load average {load}; acceptable only when it is Strata serving this task")
    default = subprocess.run(["pactl", "get-default-source"], capture_output=True, text=True).stdout.strip()
    print(f"saved default source: {default}")
    print(f"Voxa mic A: {MIC_SOURCES['A']}\nVoxa mic B: {MIC_SOURCES['B']}")


def _clip_duration(path: Path) -> float:
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def _speak_and_record(
    source: str, clip: Path, prompt_path: Path, reply_path: Path | None, prompt_volume: str = "65536"
) -> float:
    speech = _clip_duration(prompt_path)
    pre_roll, tail = 0.7, 0.9
    Gst = _init_gst()
    pipeline = Gst.parse_launch(
        f'pulsesrc device="{source}" ! audioconvert ! audioresample ! '
        "audio/x-raw,format=S16LE,channels=1,rate=16000 ! wavenc ! "
        f"filesink location={clip}"
    )
    pipeline.set_state(Gst.State.PLAYING)
    time.sleep(0.35)
    started = time.monotonic()
    reply_proc = None
    if reply_path is not None:
        reply = _clip_duration(reply_path)
        # The reply plays quieter than the prompt (room geometry: the user is
        # closer than the speakers) and runs across the whole prompt.
        reply_proc = subprocess.Popen(["paplay", "--volume=32768", str(reply_path)])
        time.sleep(max(0.6, reply - speech - 1.0))
    subprocess.run(["paplay", f"--volume={prompt_volume}", str(prompt_path)], check=True)
    if reply_proc is not None:
        reply_proc.wait()
    wanted = pre_roll + speech + tail
    if reply_path is not None:
        wanted = max(wanted, 1.0 + reply + 0.4)
    while time.monotonic() - started < wanted:
        time.sleep(0.1)
    pipeline.send_event(Gst.Event.new_eos())
    pipeline.get_bus().timed_pop_filtered(Gst.CLOCK_TIME_NONE, Gst.MessageType.EOS)
    time.sleep(0.3)
    pipeline.set_state(Gst.State.NULL)
    return time.monotonic() - started


def record_session(mic: str, limit: int = 0, prompt_volume: str = "98304") -> None:
    if mic not in MIC_SOURCES:
        raise SystemExit("mic must be A or B")
    source = MIC_SOURCES[mic]
    out_dir = CORPUS / mic
    out_dir.mkdir(parents=True, exist_ok=True)
    _guard(mic)
    noise = CORPUS / f"noise-{mic}.wav"
    _record_to(source, noise, 2.2)
    floor = _rms_dbfs(noise)
    print(f"noise floor ({mic}): {floor:.1f} dBFS")
    if floor > -45.0:
        raise SystemExit(f"room too loud ({floor:.1f} dBFS); stop and quieten it")

    manifest = []
    seen: dict[str, int] = {}
    for set_name, index, spoken, target in _plan():
        if limit and seen.get(set_name, 0) >= limit:
            continue
        seen[set_name] = seen.get(set_name, 0) + 1
        label = f"{set_name}-{index:02d}"
        clip = out_dir / f"{label}.wav"
        reply = TTS / f"reply-{index:02d}.wav" if set_name == "over" else None
        _speak_and_record(
            source, clip, TTS / f"{set_name}-{index:02d}.wav", reply, prompt_volume=prompt_volume
        )
        manifest.append(
            {
                "id": label,
                "set": set_name,
                "mic": mic,
                "text": target,
                "spoken": spoken,
                "wav": clip.name,
                "reply": TALK_OVERS[index][1] if set_name == "over" else "",
                "seconds": round(_clip_duration(clip), 2),
                "prompt_peak_dbfs": round(_rms_dbfs(clip, voice_only=True), 1),
            }
        )
        print(f"{mic} {label} {manifest[-1]['prompt_peak_dbfs']} dBFS {target[:40]}")
        time.sleep(0.8)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"corpus {mic}: {len(manifest)} clips -> {out_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tts", action="store_true", help="generate the voice files only")
    parser.add_argument("--record", action="store_true", help="record a session")
    parser.add_argument("--mic", choices=("A", "B"), help="microphone to record")
    parser.add_argument("--limit", type=int, default=0, help="record only the first N clips of each set")
    parser.add_argument("--tts-dir", default="", help="read voices from this directory instead of tts/")
    parser.add_argument(
        "--prompt-volume",
        default="98304",
        help="paplay volume for prompts (Pulse decimals, 65536 = 100%%)",
    )
    args = parser.parse_args()
    if args.tts_dir:
        globals()["TTS"] = Path(args.tts_dir).resolve()
    if args.tts:
        CORPUS.mkdir(parents=True, exist_ok=True)
        if not args.tts_dir:
            ensure_tts()
        return 0
    if args.record:
        if not args.mic:
            raise SystemExit("--mic A or B required")
        ensure_tts()
        record_session(args.mic, args.limit, args.prompt_volume)
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())

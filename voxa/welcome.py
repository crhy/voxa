"""First-boot welcome copy: greeting, the one missing piece, and what to say."""

import time

from . import miclevel, smallbrain, wakelabel

SMALLEST_MODEL = "qwen2.5:0.5b"
TUTORIAL_URL = ""  # filled in when the tutorial video exists; empty hides the link

# The welcome's microphone check (issue #76): one plain prompt, one plain verdict, no numbers.
MIC_PROMPT = "Say something, just talk normally. I will listen and set things up for you."
MIC_LISTENING = "I am listening — say something normally."
MIC_SKIP_LABEL = "Skip"
NO_MIC_NOTE = "I could not find a microphone to check, but that is fine."

HOW_TO = (
    "Press Active, then say Voxa, followed by what you need. "
    "For example: Voxa, what's the weather today? "
    "Say Voxa, pause, when you want me to wait."
)


def how_to() -> str:
    """HOW_TO with the user's own wake word."""
    return wakelabel.apply(HOW_TO)


def greeting(name: str) -> str:
    name = name or "Voxa"
    return (
        f"Hello, I'm {name}. It's lovely to meet you. "
        "I can answer questions, open your programs, play music, "
        "browse the web and type what you say."
    )


def next_step(backend: str, server_reachable: bool, model_count: int) -> str:
    if backend != "ollama":
        return "ready"
    if not server_reachable:
        return "install"
    if model_count == 0:
        return "model"
    return "ready"


def brain_step(model_ready: bool) -> str:
    """The step to show for the llama.cpp backend: the brain is there, or it is the one thing to fetch."""
    return "ready" if model_ready else "brain"


def mic_step(has_microphone: bool) -> str:
    """The step after the missing piece: check the microphone, or go straight to ready."""
    return "mic" if has_microphone else "ready"


def mic_texts() -> tuple[str, str, str]:
    """The mic-step copy for the dialog: headline, prompt, button label."""
    return ("Say something", MIC_PROMPT, MIC_SKIP_LABEL)


def mic_verdict_sentence(peak_dbfs: float) -> str:
    """One short sentence on the measured voice, in the meter's own words (no numbers)."""
    return {
        "green": "That was a little quiet, but I have set it up for you.",
        "yellow": "That sounded good, and I have set it up.",
        "red": "That was a little loud, so I have turned it down for you.",
    }[miclevel.zone_for_dbfs(peak_dbfs)]


def step_text(step: str) -> tuple[str, str, str]:
    if step == "install":
        return (
            "One thing first",
            "I think with a small AI program called Ollama, which runs on this computer, "
            "so nothing you say leaves it. I can install it for you now.",
            "Install Ollama",
        )
    if step == "model":
        return (
            "One thing first",
            f"I need a model to think with. The smallest one, {SMALLEST_MODEL}, "
            "runs on any computer and downloads in a minute.",
            "Download a model",
        )
    if step == "brain":
        return (
            "One thing first",
            "I think with a small AI brain that runs right here on this computer, so nothing you say leaves it. "
            "It is a one-time download of about 685 MB.",
            "Download Voxa's brain",
        )
    return ("You're all set", how_to(), "Get started")


def spoken(step: str, name: str) -> str:
    return greeting(name) + " " + step_text(step)[1]


def real_models(models: list[str]) -> list[str]:
    """The entries that are real model names: names never contain spaces, status sentences always do."""
    return [model for model in models if " " not in model]


def download_status(status: str, completed: int, total: int) -> str:
    """One line of progress copy for the welcome's own model download."""
    if total > 0:
        percent = max(0, min(100, int(100 * completed / total)))
        return f"Downloading {SMALLEST_MODEL}… {percent}%"
    if status:
        return f"Downloading {SMALLEST_MODEL}… {status}"
    return f"Downloading {SMALLEST_MODEL}…"


def brain_status(done: int, total: int) -> str:
    """One line of progress copy for the small-brain download."""
    if total > 0:
        percent = max(0, min(100, int(100 * done / total)))
        return f"Downloading my brain… {percent}%"
    return "Downloading my brain…"


def probe(
    backend: str,
    installed,
    list_models,
    attempts: int = 8,
    delay: float = 1.0,
    sleep=time.sleep,
) -> str:
    """The step to show, decided from the real state."""
    if backend != "ollama":
        return "ready"
    if not installed():
        return "install"
    for attempt in range(attempts):
        try:
            models = list_models()
        except Exception:
            if attempt + 1 < attempts:
                sleep(delay)
            continue
        # vdict0: the one missing piece on Ollama is the default brain itself —
        # present means ready; absent (whatever else is installed) means the
        # offer. A server that never answers keeps the plain model step.
        return "ready" if smallbrain.DEFAULT_OLLAMA_MODEL in models else "brain"
    return "model"

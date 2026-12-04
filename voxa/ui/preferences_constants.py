"""Constants shared by the window and the Preferences mixin."""

from __future__ import annotations

WHISPER_MODELS = ["tiny", "base", "small", "medium", "large-v3", "turbo"]

MODEL_WAIT_ATTEMPTS = 30
MODEL_WAIT_DELAY = 1.0

GPU_CHOICE_SUBTITLE = "Which card the local AI runs on; combining cards is left to the backend"
GPU_CHOICE_FIXED_LABELS = ["Automatic", "Processor only"]

APPEARANCE_VALUES = ["system", "light", "dark"]
APPEARANCE_LABELS = ["System", "Light", "Dark"]

WEB_SEARCH_VALUES = ["auto", "always", "never"]
WEB_SEARCH_LABELS = ["Automatically when needed", "Always search", "Never search"]

TTS_VOICES = [
    # vx16: Maggie is DESIGNED and fully local (voice-server/ + voxa/voiceinstall.py); her id
    # starts with "local:", which routes speech.py to the local voice server and its fallbacks.
    # The DEFAULT voice is untouched — rhY decides after listening (docs/notes/vx16-maggie.md).
    ("Maggie — Ireland female (local)", "local:maggie"),
    ("Aria — US female", "en-US-AriaNeural"),
    ("Jenny — US female", "en-US-JennyNeural"),
    ("Guy — US male", "en-US-GuyNeural"),
    ("Connor — Ireland male", "en-IE-ConnorNeural"),
    ("Emily — Ireland female", "en-IE-EmilyNeural"),
    ("Ryan — UK male", "en-GB-RyanNeural"),
    ("Sonia — UK female", "en-GB-SoniaNeural"),
    ("Jorge — Mexico male", "es-MX-JorgeNeural"),
    ("Dalia — Mexico female", "es-MX-DaliaNeural"),
    ("Henri — France male", "fr-FR-HenriNeural"),
    ("Denise — France female", "fr-FR-DeniseNeural"),
    ("Conrad — Germany male", "de-DE-ConradNeural"),
    ("Katja — Germany female", "de-DE-KatjaNeural"),
    ("Keita — Japan male", "ja-JP-KeitaNeural"),
    ("Nanami — Japan female", "ja-JP-NanamiNeural"),
    ("Christopher — US male", "en-US-ChristopherNeural"),
    ("Neerja — India female", "en-IN-NeerjaNeural"),
    ("Prabhat — India male", "en-IN-PrabhatNeural"),
    ("Ezinne — Nigeria female", "en-NG-EzinneNeural"),
    ("Abeo — Nigeria male", "en-NG-AbeoNeural"),
    ("Zariyah — Saudi Arabia female", "ar-SA-ZariyahNeural"),
    ("Hamed — Saudi Arabia male", "ar-SA-HamedNeural"),
]

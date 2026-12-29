"""Constants shared by the window and the Preferences mixin."""

from __future__ import annotations

WHISPER_MODELS = ["tiny", "base", "small", "medium", "large-v3", "turbo"]

MODEL_WAIT_ATTEMPTS = 30
MODEL_WAIT_DELAY = 1.0

GPU_CHOICE_SUBTITLE = "Voxa's High face, speech recognition, voice and small brain follow this card; a change applies at the next start of each model"
GPU_CHOICE_FIXED_LABELS = ["Automatic", "Processor only"]

APPEARANCE_VALUES = ["system", "light", "dark"]
APPEARANCE_LABELS = ["System", "Light", "Dark"]

WEB_SEARCH_VALUES = ["auto", "always", "never"]
WEB_SEARCH_LABELS = ["Automatically when needed", "Always search", "Never search"]

TTS_VOICES = [
    # vx16: Maggie is DESIGNED and fully local (voice-server/ + voxa/voiceinstall.py); ids start
    # with "local:", which routes speech.py to the local voice server and its fallbacks.
    # vx17: every roster character has a designed local voice (tools/design_voices.py,
    # docs/notes/vx17-character-voices.md); Aoife speaks as Maggie ("local:maggie"). The DEFAULT
    # voice is untouched — rhY decides after listening.
    ("Maggie — Ireland female (local)", "local:maggie"),
    ("Aiyana — Native America female (local)", "local:aiyana"),
    ("Amara — Nigeria female (local)", "local:amara"),
    ("Arjun — India male (local)", "local:arjun"),
    ("Camille — France female (local)", "local:camille"),
    ("Charlotte — Britain female (local)", "local:charlotte"),
    ("Chidi — Nigeria male (local)", "local:chidi"),
    ("Etienne — France male (local)", "local:etienne"),
    ("Grace — US female (local)", "local:grace"),
    ("Greta — Germany female (local)", "local:greta"),
    ("Hiroshi — Japan male (local)", "local:hiroshi"),
    ("Jack — US male (local)", "local:jack"),
    ("Juan — Mexico male (local)", "local:juan"),
    ("Klaus — Germany male (local)", "local:klaus"),
    ("Koda — Native America male (local)", "local:koda"),
    ("Layla — Arabia female (local)", "local:layla"),
    ("Oliver — Britain male (local)", "local:oliver"),
    ("Omar — Arabia male (local)", "local:omar"),
    ("Priya — India female (local)", "local:priya"),
    ("Sakura — Japan female (local)", "local:sakura"),
    ("Seamus — Ireland male (local)", "local:seamus"),
    ("Valentina — Mexico female (local)", "local:valentina"),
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

# crhy/voxa#137 (tasks vx01 and vc137): the big brains a user can pick, in the order
# the picker shows them, and the page each one makes its key on. Google's key page is
# the one its own documentation names (https://ai.google.dev/gemini-api/docs/api-key).
BIG_BRAIN_PROVIDER_VALUES = ["local", "claude", "openai", "gemini", "custom"]
BIG_BRAIN_PROVIDER_LABELS = ["Local server", "Claude", "ChatGPT", "Google Gemini", "My company's AI"]
BIG_BRAIN_KEY_PAGES = {
    "claude": "https://console.anthropic.com/settings/keys",
    "openai": "https://platform.openai.com/api-keys",
    "gemini": "https://aistudio.google.com/apikey",
}

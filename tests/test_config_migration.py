"""Every configuration shape Voxa (or Voice2Text AI before it) has shipped must keep loading.

Issue #7 section 23: a user upgrading must never have to delete their settings. Each fixture
below is the JSON a released version wrote; loading it must keep every saved value, leave users
of older versions on the Ollama backend they were using, and survive a save/load round trip.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from voxa.config import UNTOUCHED_EDGE_TTS_VOICES, ConfigStore, designed_local_voice

# What each released version actually wrote (fields as of that release).
RELEASED_SCHEMAS: dict[str, dict] = {
    # The first dictation app: only two keys.
    "voice2text-pre-0.4": {"selected_model": "qwen2.5:0.5b", "microphone_name": "Blue Yeti"},
    # Voice2Text AI 0.5.x, the native GTK rebuild, after conversation mode was added.
    "voice2text-0.5": {
        "microphone_id": "alsa_input.usb-Blue_Yeti",
        "microphone_name": "Blue Yeti",
        "whisper_model": "small",
        "ollama_model": "llama3.1:8b",
        "ollama_url": "http://127.0.0.1:11434",
        "language": "en",
        "tts_rate": 170,
        "tts_voice": "en-GB-SoniaNeural",
        "appearance": "dark",
        "auto_speak": False,
        "silence_ms": 800,
        "voice_threshold": 500,
        "max_segment_seconds": 8.0,
    },
    # Voxa 0.1.0 and 0.1.1 (the wake word is configurable).
    "voxa-0.1.1": {
        "microphone_id": "alsa_input.pci-0000_00_1f.3",
        "microphone_name": "Built-in Audio",
        "whisper_model": "medium",
        "ollama_model": "qwen3:14b",
        "ollama_url": "http://192.168.1.20:11434",
        "language": "en",
        "tts_rate": 200,
        "tts_voice": "en-US-AriaNeural",
        "appearance": "light",
        "auto_speak": True,
        "silence_ms": 1000,
        "voice_threshold": 420,
        "max_segment_seconds": 7.5,
        "wake_word": "computer",
    },
}


def _store(tmp_path: Path, payload: dict) -> ConfigStore:
    path = tmp_path / "voxa" / "config.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return ConfigStore(path)


@pytest.mark.parametrize("name", list(RELEASED_SCHEMAS))
def test_released_configs_keep_every_saved_value(tmp_path: Path, name: str) -> None:
    payload = RELEASED_SCHEMAS[name]
    loaded = _store(tmp_path, payload).load()

    expected = dict(payload)
    if "selected_model" in expected:  # renamed in 0.4
        expected["ollama_model"] = expected.pop("selected_model")
    if expected.get("tts_voice") in UNTOUCHED_EDGE_TTS_VOICES and "tts_voice_user_picked" not in payload:
        # vdict9 (#188): an untouched shipped Edge default migrates to the character's
        # designed local voice; every other saved value is kept as it was.
        expected["tts_voice"] = designed_local_voice(expected.get("character_id"))
    if expected.get("ollama_model") == "qwen2.5:0.5b":  # vdict0: the untouched old default moved on
        expected["ollama_model"] = "spaced:0.8b-facts"
    for key, value in expected.items():
        assert getattr(loaded, key) == value, f"{name}: {key} was not kept"


@pytest.mark.parametrize("name", list(RELEASED_SCHEMAS))
def test_users_of_older_versions_stay_on_ollama(tmp_path: Path, name: str) -> None:
    loaded = _store(tmp_path, RELEASED_SCHEMAS[name]).load()
    assert loaded.ai_backend == "ollama"  # the backend they were using; llama.cpp is opt-in for them
    assert loaded.llamacpp_url == "http://127.0.0.1:8781"


@pytest.mark.parametrize("name", list(RELEASED_SCHEMAS))
def test_released_configs_survive_a_save_and_reload(tmp_path: Path, name: str) -> None:
    store = _store(tmp_path, RELEASED_SCHEMAS[name])
    first = store.load()
    store.save(first)
    assert store.load() == first


def test_missing_fields_fall_back_to_defaults_not_to_a_reset(tmp_path: Path) -> None:
    loaded = _store(tmp_path, {"ollama_model": "llama3", "wake_word": "jarvis"}).load()
    assert loaded.ollama_model == "llama3" and loaded.wake_word == "jarvis"
    # vdict9 (#188): a fresh config's default voice is the local Kokoro voice.
    assert loaded.whisper_model == "base" and loaded.tts_voice == "local:maggie"


def test_an_explicit_edge_choice_is_never_migrated(tmp_path: Path) -> None:
    """vdict9 (#188): a user who deliberately picked a Microsoft voice carries the marker and
    keeps it across the upgrade - the local-voice migration only ever moves an untouched default."""
    payload = {"tts_voice": "en-US-AriaNeural", "tts_voice_user_picked": True}
    loaded = _store(tmp_path, payload).load()
    assert loaded.tts_voice == "en-US-AriaNeural"
    assert loaded.tts_voice_user_picked is True


def test_a_profile_that_picked_charlotte_moves_to_the_default_voice(tmp_path: Path) -> None:
    """vc188 (#188): "local:charlotte" shipped with an empty Kokoro blend and left the roster;
    a profile that picked her - marker set or not - moves to the default local voice."""
    loaded = _store(tmp_path / "picked",
                    {"tts_voice": "local:charlotte", "tts_voice_user_picked": True}).load()
    assert loaded.tts_voice == "local:maggie"

    loaded = _store(tmp_path / "untouched", {"tts_voice": "local:charlotte"}).load()
    assert loaded.tts_voice == "local:maggie"


def test_an_untouched_edge_default_migrates_to_the_characters_local_voice(tmp_path: Path) -> None:
    """vdict9 (#188): both shipped Edge defaults move to the character's designed local voice
    when the profile carries no voice-picked marker. The result is asserted by its literal
    value - the released-schema test above computes its expectation with the production
    mapping and so could not catch a broken one."""
    loaded = _store(tmp_path / "aria", {"tts_voice": "en-US-AriaNeural"}).load()
    assert loaded.tts_voice == "local:maggie"

    loaded = _store(tmp_path / "emily", {"tts_voice": "en-IE-EmilyNeural"}).load()
    assert loaded.tts_voice == "local:maggie"

    loaded = _store(tmp_path / "grace", {"tts_voice": "en-US-AriaNeural", "character_id": "grace"}).load()
    assert loaded.tts_voice == "local:grace"

    loaded = _store(tmp_path / "legacy", {"avatar": "grace", "tts_voice": "en-IE-EmilyNeural"}).load()
    assert loaded.tts_voice == "local:grace"


def test_a_config_from_a_newer_version_loads_and_ignores_unknown_keys(tmp_path: Path) -> None:
    payload = {**RELEASED_SCHEMAS["voxa-0.1.1"], "some_future_setting": {"nested": True}, "avatar": "porcelain-grace"}
    loaded = _store(tmp_path, payload).load()
    assert loaded.wake_word == "computer" and loaded.ollama_model == "qwen3:14b"
    assert loaded.character_id == ""
    assert not hasattr(loaded, "some_future_setting")


def test_legacy_avatar_key_maps_to_character_id(tmp_path: Path) -> None:
    loaded = _store(tmp_path, {"avatar": "Grace"}).load()
    assert loaded.character_id == "grace"


def test_a_new_install_defaults_to_llamacpp_and_the_spaced_brain(tmp_path: Path) -> None:
    path = tmp_path / "voxa" / "config.json"
    loaded = ConfigStore(path).load()
    assert loaded.ai_backend == "llamacpp"
    # Task vdict0 (#186): the default brain is Spaced 0.8b-facts, on Ollama by name.
    assert loaded.ollama_model == "spaced:0.8b-facts"


def test_read_only_load_leaves_legacy_files_alone(tmp_path: Path, monkeypatch) -> None:
    """VoxaTest reads Voxa's settings without ever touching the user's files."""
    monkeypatch.setenv("HOME", str(tmp_path))
    legacy = tmp_path / ".voice_config.json"
    legacy.write_text(json.dumps({"ollama_model": "llama3.1:8b"}), encoding="utf-8")

    loaded = ConfigStore().load(migrate=False)

    assert legacy.read_text(encoding="utf-8") == json.dumps({"ollama_model": "llama3.1:8b"})
    assert not (tmp_path / ".config" / "voxa" / "config.json").exists()
    assert loaded.ollama_model != "llama3.1:8b"  # defaults, not the legacy contents


def test_webrtc_echo_mode_from_0_1_8_migrates_to_todays_default(tmp_path: Path) -> None:
    """0.1.8 shipped echo_mode 'webrtc'; 0.1.9 moved it to 'dtln' (issue #130), and 0.1.15 moves
    an untouched default on to 'aec3' (#72). A profile that never picked an echo mode by hand
    carries no ``echo_mode_user_picked`` marker, so it follows the defaults all the way."""
    payload = {"ollama_model": "qwen3:14b", "echo_mode": "webrtc"}
    loaded = _store(tmp_path, payload).load()
    assert loaded.echo_mode == "aec3"
    assert loaded.echo_mode_user_picked is False


def test_an_untouched_dtln_default_moves_to_aec3(tmp_path: Path) -> None:
    """#72 (0.1.15): AEC3 with WebRTC's double-talk tuning is the bench's best; the old default follows."""
    loaded = _store(tmp_path, {"ollama_model": "qwen3:14b", "echo_mode": "dtln"}).load()
    assert loaded.echo_mode == "aec3"


def test_a_hand_picked_dtln_stays(tmp_path: Path) -> None:
    payload = {"ollama_model": "qwen3:14b", "echo_mode": "dtln", "echo_mode_user_picked": True}
    loaded = _store(tmp_path, payload).load()
    assert loaded.echo_mode == "dtln"


def test_explicitly_chosen_webrtc_is_never_migrated(tmp_path: Path) -> None:
    """A user who deliberately selected 'webrtc' carries the marker and keeps it across the upgrade."""
    payload = {"ollama_model": "qwen3:14b", "echo_mode": "webrtc", "echo_mode_user_picked": True}
    loaded = _store(tmp_path, payload).load()
    assert loaded.echo_mode == "webrtc"
    assert loaded.echo_mode_user_picked is True


def test_echo_mode_marker_survives_a_save_and_reload(tmp_path: Path) -> None:
    store = _store(tmp_path, {"ollama_model": "qwen3:14b", "echo_mode": "webrtc", "echo_mode_user_picked": True})
    first = store.load()
    store.save(first)
    reloaded = store.load()
    assert reloaded.echo_mode == "webrtc" and reloaded.echo_mode_user_picked is True


def test_untouched_qwen_default_migrates_to_the_spaced_brain(tmp_path: Path) -> None:
    """Task vdict0 (#186): the default brain is Spaced 0.8b.

    A profile that never picked a model by hand carries no ``ollama_model_user_picked``
    marker (the whisper_untouched contract of vdict1), so its stale "qwen2.5:0.5b"
    default moves to the new brain's name.
    """
    payload = {"ai_backend": "ollama", "ollama_model": "qwen2.5:0.5b"}
    loaded = _store(tmp_path, payload).load()
    assert loaded.ollama_model == "spaced:0.8b-facts"
    assert loaded.ollama_model_user_picked is False


def test_explicitly_chosen_qwen_is_never_migrated(tmp_path: Path) -> None:
    """A user who deliberately selected "qwen2.5:0.5b" carries the marker and keeps it."""
    payload = {"ai_backend": "ollama", "ollama_model": "qwen2.5:0.5b", "ollama_model_user_picked": True}
    loaded = _store(tmp_path, payload).load()
    assert loaded.ollama_model == "qwen2.5:0.5b"
    assert loaded.ollama_model_user_picked is True


def test_an_untouched_empty_brain_migrates_to_the_default_brain(tmp_path: Path) -> None:
    """The llama.cpp brain is a file on disk: an untouched config points at the
    default brain's pinned GGUF, which the welcome flow fetches (task vdict0)."""
    from voxa import smallbrain

    payload = {"ai_backend": "llamacpp", "llamacpp_model": ""}
    loaded = _store(tmp_path, payload).load()
    assert loaded.llamacpp_model == str(smallbrain.path_for(smallbrain.DEFAULT_BRAIN))
    assert loaded.llamacpp_model_user_picked is False


def test_an_explicitly_chosen_brain_is_never_migrated(tmp_path: Path) -> None:
    from voxa import smallbrain

    other = str(smallbrain.path_for(smallbrain.SMALL_BRAIN))
    payload = {"ai_backend": "llamacpp", "llamacpp_model": other, "llamacpp_model_user_picked": True}
    loaded = _store(tmp_path, payload).load()
    assert loaded.llamacpp_model == other
    assert loaded.llamacpp_model_user_picked is True


def test_model_picked_markers_survive_a_save_and_reload(tmp_path: Path) -> None:
    store = _store(tmp_path, {"ollama_model": "qwen2.5:0.5b", "ollama_model_user_picked": True})
    first = store.load()
    store.save(first)
    reloaded = store.load()
    assert reloaded.ollama_model == "qwen2.5:0.5b" and reloaded.ollama_model_user_picked is True

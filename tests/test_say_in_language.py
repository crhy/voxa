from voxa.agent import intents
from voxa.agent.tools import translate


def test_language_and_tidy():
    assert translate.language_name("Japanese.") == "Japanese"
    assert translate.language_name("spanish") == "Spanish"
    assert translate.language_name("klingon") is None
    assert translate.tidy('"¿Dónde está la estación?"\nExplanation: ...') == "¿Dónde está la estación?"
    assert translate.tidy("Translation: Guten Morgen") == "Guten Morgen"
    assert translate.tidy("") == ""


def test_tool(monkeypatch):
    asked, spoken = [], []
    monkeypatch.setattr(translate, "ask_model", lambda messages: asked.append(messages) or '"Guten Morgen"')
    monkeypatch.setattr(translate, "speak_in", spoken.append)
    result = translate.say_in_language({"phrase": "good morning", "language": "german"})
    assert result.ok and result.speech == "Guten Morgen" and spoken == ["German"]
    assert "German" in asked[0][0]["content"] and asked[0][1]["content"] == "good morning"
    assert not translate.say_in_language({"phrase": "hi", "language": "klingon"}).ok and spoken == ["German"]
    monkeypatch.setattr(translate, "ask_model", lambda messages: "")
    assert not translate.say_in_language({"phrase": "hi", "language": "french"}).ok
    monkeypatch.setattr(translate, "ask_model", None)
    assert not translate.say_in_language({"phrase": "hi", "language": "french"}).ok


def test_router():
    call = intents.route("how do I say where is the station in Japanese")
    assert call.tool == "say_in_language" and call.args == {"phrase": "where is the station", "language": "Japanese"}
    assert intents.route("say good morning in spanish").tool == "say_in_language"
    assert intents.route("translate thank you into French").args["phrase"] == "thank you"
    other = intents.route("what is the weather in Portland")
    assert other is None or other.tool != "say_in_language"
    typed = intents.route("say hello to Bob")
    assert typed is None or typed.tool != "say_in_language"


def test_everyday_words_reach_the_model_with_the_word_named(monkeypatch):
    # vc188 (#188): the old prompt let the 0.8 B brain complete "birthday" instead of
    # translating it ("Happy Birthday!"). The fix names the word in the system prompt;
    # the brain stays unstable for some words, so this pins the wiring end to end:
    # route -> tool -> prompt carries the word, and the tidied reply is the answer.
    expected = {"birthday": "Geburtstag", "apple": "Apfel", "house": "Haus",
                "water": "Wasser", "friend": "Freund"}
    asked: list[list[dict]] = []

    def fake_ask(messages):
        asked.append(messages)
        return expected[messages[-1]["content"]]

    monkeypatch.setattr(translate, "ask_model", fake_ask)
    for word, translation in expected.items():
        call = intents.route(f"translate {word} into german")
        assert call is not None and call.tool == "say_in_language" and call.args["phrase"] == word
        result = translate.say_in_language(call.args)
        assert result.ok and result.speech == translation, word
    for messages, word in zip(asked, expected, strict=True):
        assert f"'{word}'" in messages[0]["content"] and "German" in messages[0]["content"]
        assert messages[1]["content"] == word

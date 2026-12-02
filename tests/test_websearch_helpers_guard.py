"""Never-tested pure string helpers in voxa/websearch.py.

The public entry points (parse_results, format_for_prompt, source_line,
search_query_for, grounded_answer, search_record_fields, _site) are already
guarded by tests/test_websearch.py, but the eight helpers they reach -
_clean_query, _has_entity, _is_math, _clean, _real_url, _content_words,
_sentences and _trim_words - had ZERO word-boundary references in tests/ at
this tip. This guards what those helpers themselves measure at their
boundaries: the leading request words stripped and the 12-word cap in
_clean_query, the entity rule (capitalised word / number / two uncommon
words) in _has_entity, the all-math-token rule in _is_math, the tag-strip +
entity-unescape + whitespace-collapse in _clean, the uddg unwrap on a
self-built inner url in _real_url, the stopword/number/"bubble sort" rules
in _content_words, the terminal-punctuation split with an unterminated tail
in _sentences, and the word cap (with over-cap passthrough) in _trim_words.

Measured at the tip (re-probed in the task) with today = date(2026, 11, 30):
_clean_query("   please search for the weather in Paris   ") -> "the weather
in Paris"; _has_entity("OpenAI released GPT") -> True but ("hello world") ->
False; _is_math("what is 5 x 3") -> True but ("hello 2") -> False;
_clean("<b> Hello   &amp;   world </b>") -> "Hello & world"; _real_url
unwraps a uddg redirect and passes a plain url through; _content_words keeps
"bubble sort" but drops stopwords; _sentences splits on .!? and keeps an
unterminated tail; _trim_words caps at N words and returns all under the cap.
stdlib only (html, re, urllib), no GTK, no audio, no network, no display.
"""

from __future__ import annotations

import urllib.parse

from voxa.websearch import (
    _clean,
    _clean_query,
    _content_words,
    _has_entity,
    _is_math,
    _real_url,
    _sentences,
    _trim_words,
)


def test_clean_query_strips_leading_request_words():
    assert _clean_query("   please search for the weather in Paris   ") == "the weather in Paris"


def test_clean_query_trims_trailing_question_mark():
    assert _clean_query("what is the population of France?") == "what is the population of France"


def test_clean_query_strips_hey_voxa_and_look_up_lead():
    assert _clean_query("hey voxa, could you look up the price of bread now") == "the price of bread now"


def test_clean_query_caps_at_twelve_words():
    assert (
        _clean_query("one two three four five six seven eight nine ten eleven twelve thirteen")
        == "one two three four five six seven eight nine ten eleven twelve"
    )


def test_clean_query_strips_punctuation_both_ends():
    assert _clean_query("?? what is this !!") == "what is this"


def test_clean_query_whitespace_only_is_empty():
    assert _clean_query("   ") == ""


def test_has_entity_capitalised_word_is_true():
    assert _has_entity("the capital of France is Paris") is True


def test_has_entity_number_is_true():
    assert _has_entity("there are 3,500 items") is True


def test_has_entity_leading_capitalised_word_is_true():
    assert _has_entity("OpenAI released GPT") is True


def test_has_entity_two_uncommon_words_is_true():
    assert _has_entity("the quick brown fox jumps") is True


def test_has_entity_all_common_words_is_false():
    assert _has_entity("hello world") is False


def test_has_entity_empty_is_false():
    assert _has_entity("") is False


def test_is_math_two_plus_two_is_true():
    assert _is_math("2 + 2") is True


def test_is_math_spelled_plus_word_is_true():
    assert _is_math("12 plus 34") is True


def test_is_math_x_times_is_true():
    assert _is_math("what is 5 x 3") is True


def test_is_math_bare_number_is_true():
    assert _is_math("2024") is True


def test_is_math_math_word_alone_is_true():
    assert _is_math("plus") is True


def test_is_math_prose_is_false():
    assert _is_math("the capital of france") is False


def test_is_math_any_non_math_token_is_false():
    assert _is_math("hello 2") is False


def test_clean_strips_tags_unescapes_entities_and_collapses_whitespace():
    assert _clean("<b> Hello   &amp;   world </b>") == "Hello & world"


def test_clean_empty_is_empty():
    assert _clean("") == ""


def test_real_url_unwraps_uddg_redirect():
    inner = "https://example.invalid/path?x=1"
    enc = urllib.parse.quote(inner, safe="")
    assert _real_url("https://duckduckgo.com/?uddg=" + enc) == inner


def test_real_url_plain_url_passes_through():
    assert _real_url("https://e.co/?a=1") == "https://e.co/?a=1"


def test_real_url_unescapes_amp_before_parsing():
    assert _real_url("https://duckduckgo.com/?q=a&amp;b") == "https://duckduckgo.com/?q=a&b"


def test_content_words_drops_stopwords_keeps_content():
    assert sorted(_content_words("the cat sat on the mat")) == ["cat", "mat", "sat"]


def test_content_words_keeps_bubble_sort_phrase():
    assert sorted(_content_words("Bubble sort is slow")) == ["bubble", "slow", "sort"]


def test_content_words_of_is_not_a_stopword():
    assert sorted(_content_words("the of and")) == ["of"]


def test_sentences_splits_on_terminal_punctuation():
    assert _sentences("Hi there. How are you? Fine!  ") == ["Hi there.", "How are you?", "Fine!"]


def test_sentences_keeps_unterminated_tail():
    assert _sentences("no terminator here") == ["no terminator here"]


def test_trim_words_caps_at_limit():
    assert _trim_words("one two three four five", 3) == "one two three"


def test_trim_words_over_limit_returns_all():
    assert _trim_words("a b", 10) == "a b"

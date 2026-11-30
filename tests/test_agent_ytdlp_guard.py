"""Guard the never-tested stream-picking helpers of voxa/agent/ytdlp.py.

Offline only: no yt_dlp import, no resolve/_fetch call, no network/GTK/model.
"""

from __future__ import annotations

from voxa.agent import ytdlp as y


def test_is_url_accepts_http_and_https():
    assert y._is_url("http://x") is True
    assert y._is_url("https://x") is True


def test_is_url_rejects_non_http():
    assert y._is_url("cats") is False
    assert y._is_url("ftp://x") is False

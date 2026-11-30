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


def test_codec_rank_avc_and_vp9_top():
    assert y._codec_rank("avc1.64001f") == 2
    assert y._codec_rank("vp9.0") == 2


def test_codec_rank_av01_is_second():
    assert y._codec_rank("av01.0.08M.08") == 1


def test_codec_rank_unknown_is_zero():
    assert y._codec_rank("mp4v.20.300") == 0
    assert y._codec_rank("") == 0


def test_codec_rank_vp09_numbered_does_not_match_vp9():
    # Measured trap: the substring test is for "vp9"; yt-dlp's vp09 numbered
    # names do NOT contain "vp9", so they rank 0. Pinned, not "fixed".
    assert y._codec_rank("vp09.00.40.08") == 0

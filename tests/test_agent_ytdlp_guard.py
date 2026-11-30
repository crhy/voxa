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


def test_pick_audio_highest_abr_wins():
    formats = [
        {"vcodec": "none", "abr": 128.0, "url": "a128"},
        {"vcodec": "none", "abr": 96.0, "url": "a96"},
        {"vcodec": "none", "abr": None, "url": "anone"},
    ]
    assert y._pick_audio(formats) == "a128"


def test_pick_audio_none_when_empty():
    assert y._pick_audio([]) is None


def test_pick_audio_missing_abr_treated_as_zero():
    assert y._pick_audio([{"vcodec": "none", "url": "a0"}]) == "a0"


def test_pick_video_prefers_higher_codec_rank_on_height_tie():
    formats = [
        {"acodec": "none", "height": 1080, "vcodec": "av01", "url": "av1-1080"},
        {"acodec": "none", "height": 1080, "vcodec": "avc1", "url": "avc-1080"},
        {"acodec": "none", "height": 720, "vcodec": "vp9", "url": "vp9-720"},
        {"acodec": "none", "url": "noheight"},
    ]
    # tie at 1080 broken by codec rank avc1(2) > av01(1)
    assert y._pick_video(formats, 1080) == "avc-1080"


def test_pick_video_respects_max_height():
    formats = [
        {"acodec": "none", "height": 1080, "vcodec": "av01", "url": "av1-1080"},
        {"acodec": "none", "height": 1080, "vcodec": "avc1", "url": "avc-1080"},
        {"acodec": "none", "height": 720, "vcodec": "vp9", "url": "vp9-720"},
        {"acodec": "none", "url": "noheight"},
    ]
    assert y._pick_video(formats, 720) == "vp9-720"


def test_pick_video_missing_height_counts_as_zero():
    formats = [
        {"acodec": "none", "height": 1080, "vcodec": "av01", "url": "av1-1080"},
        {"acodec": "none", "height": 1080, "vcodec": "avc1", "url": "avc-1080"},
        {"acodec": "none", "height": 720, "vcodec": "vp9", "url": "vp9-720"},
        {"acodec": "none", "url": "noheight"},
    ]
    assert y._pick_video(formats, 0) == "noheight"


def test_pick_video_none_when_not_video_only():
    assert y._pick_video([{"vcodec": "x"}], 1080) is None


def _combined_formats():
    return [
        {"vcodec": "avc1", "acodec": "mp4a", "height": 1080, "abr": 128.0, "url": "c1080"},
        {"vcodec": "avc1", "acodec": "mp4a", "height": 720, "abr": 96.0, "url": "c720"},
        {"vcodec": "none", "acodec": "mp4a", "height": 720, "url": "notcombined"},
    ]


def test_pick_combined_respects_max_height():
    assert y._pick_combined(_combined_formats(), 1080) == "c1080"
    assert y._pick_combined(_combined_formats(), 720) == "c720"


def test_pick_combined_requires_vcodec_and_acodec_not_none():
    # "notcombined" has vcodec "none", so it never qualifies; only capped
    # heights remain, and max 0 admits none of them.
    assert y._pick_combined(_combined_formats(), 0) is None


def test_pick_combined_none_when_empty():
    assert y._pick_combined([], 1080) is None


def test_pick_combined_breaks_height_tie_on_abr():
    formats = [
        {"vcodec": "a", "acodec": "b", "height": 720, "abr": None, "url": "u1"},
        {"vcodec": "a", "acodec": "b", "height": 720, "abr": 96.0, "url": "u2"},
    ]
    assert y._pick_combined(formats, 720) == "u2"

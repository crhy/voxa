"""Speech that arrives while a slow computer transcribes is neither lost nor run together (#216)."""

import queue
import threading
import time

from voxa.conversation import ConversationController
from voxa.dictation import AUDIO_QUEUE_CHUNKS, DictationController, segment_stream

LOUD = b"\x10\x10" * 160  # 10 ms of 16 kHz audio
QUIET = b"\0\0" * 160


class Slow:
    model_name = "slow"
    ready = True

    def __init__(self) -> None:
        self.seconds = 0.0
        self.go = threading.Event()

    def transcribe(self, segment, *_args, **_kwargs) -> str:
        self.seconds += len(segment) / 32000.0
        self.go.wait(10)
        return "words"


def test_a_minute_of_speech_fits_at_the_shortest_chunk() -> None:
    assert AUDIO_QUEUE_CHUNKS * 0.010 >= 60


def test_dictation_keeps_what_is_said_while_it_transcribes() -> None:
    whisper = Slow()
    controller = DictationController(
        whisper, language="en", threshold=500, silence_ms=300, max_segment_seconds=20,
        on_text=lambda _text: None, on_status=lambda _status: None, on_auto_stop=lambda: None, on_error=print)
    controller.start()
    for chunk in range(3000):  # 30 s of speech, far faster than the recogniser reads it
        controller.feed(LOUD, 2000)
        if chunk % 500 == 0:
            time.sleep(0.02)
    whisper.go.set()
    deadline = time.monotonic() + 8
    while whisper.seconds < 29.9 and time.monotonic() < deadline:
        time.sleep(0.05)
    controller.stop()
    assert whisper.seconds > 29.9


def test_the_conversation_queue_drops_nothing_either() -> None:
    controller = ConversationController(
        wake_whisper=Slow(), prompt_whisper=Slow(), language="en", wake_word="voxa", threshold=500, silence_ms=300,
        max_segment_seconds=20, voice_detector=False, on_woken=lambda: None, on_prompt=lambda _t: None,
        on_status=lambda _s: None, on_error=print)
    for _ in range(3000):
        controller.feed(LOUD, 2000)
    assert controller.queue.qsize() == 3000


def test_a_backlog_read_at_once_still_has_its_pauses() -> None:
    waiting: queue.Queue = queue.Queue()
    said_at = time.monotonic() - 20.0
    for sentence in range(3):  # three sentences, one second each, one second apart
        for chunk in range(200):
            heard = said_at + sentence * 2 + chunk * 0.010
            waiting.put((LOUD, 2000, heard) if chunk < 100 else (QUIET, 0, heard))
    stop = threading.Event()
    threading.Timer(1.0, stop.set).start()
    segments = list(segment_stream(waiting, stop, threshold=500, silence_seconds=0.3, max_segment_seconds=20))
    assert len(segments) == 3

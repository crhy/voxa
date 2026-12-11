from __future__ import annotations

import threading

from .agent.tools import demosession  # noqa: E402
from .ui.glib_idle import idle  # noqa: E402


class DemoSpeechMixin:
    """Speaks the demo session's narration and runs its cues through the live window.

    The window mixes this in so the demo session talks through the same speech service as every
    other notice and calls tools through the registry the window built, instead of window.py
    carrying the wiring itself (window.py is pinned to a fixed line budget).
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # The demo session narrates from its own thread and waits for each line: the event is set
        # when the spoken line finishes or errors (a stopped utterance fires neither, so the
        # session's bounded narration wait is what keeps a take from hanging).
        demosession.SPEAK = self._demo_speak
        demosession.INVOKE = lambda name, args: self.tools.call(name, args)

    def _demo_speak(self, text: str) -> threading.Event:
        """Speak one demo line and hand back the event the session waits on.

        The line is dispatched to the main loop like every other notice. The event is set when
        the utterance finishes or errors; a stopped or replaced utterance fires neither, which
        is why the demo session's narration wait is bounded.
        """
        done = threading.Event()
        idle(self._say_notice_done, text, done)
        return done

    def _say_notice_done(self, text: str, done: threading.Event) -> bool:
        self._toast(text)
        self.speech.speak(
            text,
            self.settings.tts_rate,
            self._reply_voice(),
            on_started=lambda: None,
            on_done=lambda: done.set(),
            on_error=lambda error: done.set(),
        )
        return False
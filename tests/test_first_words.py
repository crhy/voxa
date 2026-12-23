"""How long she is silent before her first word: nothing hidden may hold the small brain."""

from __future__ import annotations

import socket
import threading
import time

import pytest

from voxa.llamacpp import LlamaCppClient
from voxa.ollama import OllamaClient


@pytest.fixture
def silent_brain():
    """A brain that is still reading the question: it takes the request and says nothing."""
    server = socket.create_server(("127.0.0.1", 0))
    server.settimeout(10)
    brain = type("Brain", (), {"url": f"http://127.0.0.1:{server.getsockname()[1]}"})()
    brain.asked, brain.left = threading.Event(), threading.Event()

    def serve() -> None:
        connection, _address = server.accept()
        connection.settimeout(10)
        while b"\r\n\r\n" not in connection.recv(65536):
            pass
        brain.asked.set()
        while connection.recv(65536):  # b"" means the other side hung up
            pass
        brain.left.set()

    threading.Thread(target=serve, daemon=True).start()
    yield brain
    server.close()


@pytest.mark.parametrize("client", [LlamaCppClient, OllamaClient])
def test_a_cancelled_question_lets_go_of_the_brain_while_it_is_still_reading(client, silent_brain, monkeypatch) -> None:
    monkeypatch.setattr(OllamaClient, "_brain_num_gpu", lambda *_args: None)
    cancel, answers = threading.Event(), []
    asking = threading.Thread(target=lambda: answers.append(client(silent_brain.url).generate_stream(
        model="tiny", prompt="hello", cancel_event=cancel, on_chunk=lambda _text: None)), daemon=True)
    asking.start()
    assert silent_brain.asked.wait(5)
    started = time.monotonic()
    cancel.set()
    assert silent_brain.left.wait(2)
    asking.join(2)
    assert time.monotonic() - started < 1.0
    assert answers == [""]  # no error for something that was done on purpose

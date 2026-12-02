"""A provider-agnostic connector for any OpenAI-compatible chat-completions gateway.

ChatGPT-compatible gateways and most "corporate AI" endpoints already speak the
OpenAI ``/chat/completions`` shape, so one connector lets Voxa point at any of
them. The API key is never stored in config or the repo: only the *name* of an
environment variable is kept, and the secret is read from ``os.environ`` at
request time. This module is exercised offline against a local stub and imports
only the standard library.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator

from .ollama import open_url


class OpenAICompatibleError(RuntimeError):
    """A problem talking to an OpenAI-compatible endpoint. Never carries the key."""


# Keeping the path as its own constant lets the connector and its checks agree
# on the exact endpoint without the base URL bleeding into a literal.
CHAT_COMPLETIONS_PATH = "/chat/completions"
MODELS_PATH = "/models"

# A chat answer can take a while to arrive on a distant gateway; the short API
# timeout is only used for the reachability probes.
GENERATE_TIMEOUT_SECONDS = 600

# Once the first token of a streamed answer is in, this is how long a single read
# may wait for the next one before the stream is considered broken. It is far
# longer than a token gap on any local server, and the whole answer is still cut
# off by GENERATE_TIMEOUT_SECONDS.
STREAM_IDLE_TIMEOUT_SECONDS = 60.0


def _content_from_payload(payload: object) -> str:
    """The assistant text from a chat.completions body (choices[0].message.content)."""
    if not isinstance(payload, dict):
        return ""
    choices = payload.get("choices") or []
    first = choices[0] if choices and isinstance(choices[0], dict) else {}
    message = first.get("message") if isinstance(first, dict) else None
    if isinstance(message, dict):
        return str(message.get("content") or "")
    return ""


def _delta_from_sse_event(event: str) -> str:
    """The assistant text inside one SSE ``data:`` event of a streaming chat answer.

    ``stream: true`` chat completions arrive as ``data: {json}`` lines; the text of
    each one lives in choices[0].delta.content (a finished body that some servers
    send as message.content is read here too). Comments, keep-alives and the
    ``[DONE]`` marker give "".
    """
    event = event.strip()
    if not event.startswith("data:"):
        return ""
    data = event[len("data:"):].strip()
    if not data or data == "[DONE]":
        return ""
    try:
        payload = json.loads(data)
    except json.JSONDecodeError:
        return ""
    if not isinstance(payload, dict):
        return ""
    choices = payload.get("choices") or []
    first = choices[0] if choices and isinstance(choices[0], dict) else {}
    if not isinstance(first, dict):
        return ""
    delta = first.get("delta")
    if isinstance(delta, dict) and delta.get("content") is not None:
        return str(delta.get("content") or "")
    message = first.get("message")
    if isinstance(message, dict) and message.get("content") is not None:
        return str(message.get("content") or "")
    return ""


def _extend_read_timeout(response, timeout: float) -> None:
    """Let the reads of an open stream idle longer than the first-token budget.

    The socket timeout that bounds the first token would cut a long answer off at
    its first slow gap, so once the answer is underway the same socket may wait
    ``timeout`` per read. Best effort: a response whose socket cannot be reached
    through the usual CPython layers keeps the short budget.
    """
    sock = getattr(getattr(getattr(response, "fp", None), "raw", None), "_sock", None)
    if sock is None:
        return
    try:
        sock.settimeout(timeout)
    except (OSError, ValueError):
        return


def _model_ids_from_payload(payload: object) -> list[str]:
    """The model names a GET /models body lists, in the order the server lists them."""
    if not isinstance(payload, dict):
        return []
    listed = payload.get("data")
    if not isinstance(listed, list):
        listed = payload.get("models")
    names: list[str] = []
    for entry in listed if isinstance(listed, list) else []:
        if isinstance(entry, str):
            names.append(entry)
        elif isinstance(entry, dict):
            name = entry.get("id") or entry.get("name") or ""
            if name:
                names.append(str(name))
    return names


class OpenAICompatibleClient:
    """Talks to an OpenAI-compatible endpoint exposing ``/chat/completions``."""

    def __init__(self, base_url: str, model: str, api_key_env: str, timeout: float = 5.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.timeout = timeout

    def _missing_setting(self) -> str | None:
        """A clear message for a missing base_url/model/key_env, or None when complete."""
        if not self.base_url:
            return "No OpenAI-compatible endpoint URL is set."
        if not self.model:
            return "No OpenAI-compatible model is selected."
        if not self.api_key_env:
            return "No environment variable is named for the OpenAI-compatible key."
        return None

    def _api_key(self) -> str:
        """Read the secret from the named environment variable at request time."""
        key = os.environ.get(self.api_key_env, "")
        if not key:
            # Names the variable only; the value never reaches the message.
            raise OpenAICompatibleError(
                f"The environment variable {self.api_key_env!r} is not set; "
                "an OpenAI-compatible endpoint needs an API key."
            )
        return key

    def _auth_headers(self) -> dict[str, str]:
        """The Authorization header of the named environment variable.

        No environment variable is named (a keyless endpoint on the loopback, like
        the big brain of crhy/voxa#116) means no Authorization header at all.
        """
        if not self.api_key_env:
            return {}
        return {"Authorization": f"Bearer {self._api_key()}"}

    def _request(
        self,
        body: dict,
        *,
        path: str = CHAT_COMPLETIONS_PATH,
        method: str = "POST",
        stream: bool = False,
    ) -> urllib.request.Request:
        headers = {"Accept": "text/event-stream" if stream else "application/json", **self._auth_headers()}
        payload = None
        if method == "POST":
            payload = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        return urllib.request.Request(f"{self.base_url}{path}", data=payload, headers=headers, method=method)

    def _post(self, body: dict, timeout: float) -> object:
        request = self._request(body)
        try:
            with open_url(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            # The server's body is the only detail shown; the Authorization
            # header we sent is never part of the response.
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise OpenAICompatibleError(
                f"OpenAI-compatible endpoint returned HTTP {exc.code}: {detail}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
            raise OpenAICompatibleError(f"OpenAI-compatible request failed: {exc}") from exc

    def _get(self, path: str, timeout: float) -> object:
        request = self._request({}, path=path, method="GET")
        try:
            with open_url(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise OpenAICompatibleError(
                f"OpenAI-compatible endpoint returned HTTP {exc.code}: {detail}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
            raise OpenAICompatibleError(f"OpenAI-compatible request failed: {exc}") from exc

    def list_models(self, timeout: float = 5.0) -> list[str]:
        """GET ``/models``: the model ids the endpoint offers, in the order it lists them.

        Ask AI never asked (its picker reads the configured model); the big brain of
        crhy/voxa#116 uses this twice over: which model to take when none is
        configured, and whether the server answers at all.
        """
        if not self.base_url:
            raise OpenAICompatibleError("No OpenAI-compatible endpoint URL is set.")
        return _model_ids_from_payload(self._get(MODELS_PATH, timeout))

    def stream_chat(
        self,
        messages: list[dict],
        *,
        model: str = "",
        first_token_timeout: float = 30.0,
        idle_read_timeout: float = STREAM_IDLE_TIMEOUT_SECONDS,
        total_timeout: float = GENERATE_TIMEOUT_SECONDS,
        max_tokens: int = 768,
    ) -> Iterator[str]:
        """Ask for a streaming answer and yield its text as it arrives.

        One POST to ``/chat/completions`` with ``stream: true``; each SSE ``data:``
        event's delta comes out the moment it is read, so a listener can start
        speaking before the answer is over. ``first_token_timeout`` bounds the wait
        for the very first token: a server that starts that late is not the fast
        path anyone asked for (#69), so it is an error here rather than a wait. The
        same budget covers connecting and reading the headers; after the first token
        each read may idle ``idle_read_timeout`` and the whole answer has
        ``total_timeout``.
        """
        if not self.base_url:
            raise OpenAICompatibleError("No OpenAI-compatible endpoint URL is set.")
        if not messages:
            raise OpenAICompatibleError("There is no text to send.")
        body: dict = {"messages": messages, "stream": True, "max_tokens": max_tokens}
        chosen = model or self.model
        if chosen:
            # An empty model asks nothing of the server, which answers with its own default.
            body["model"] = chosen
        request = self._request(body, stream=True)
        try:
            response = open_url(request, timeout=first_token_timeout)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise OpenAICompatibleError(
                f"OpenAI-compatible endpoint returned HTTP {exc.code}: {detail}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise OpenAICompatibleError(f"OpenAI-compatible request failed: {exc}") from exc
        return self._read_sse_stream(
            response,
            first_token_timeout=first_token_timeout,
            idle_read_timeout=idle_read_timeout,
            total_timeout=total_timeout,
        )

    @staticmethod
    def _read_sse_stream(
        response,
        *,
        first_token_timeout: float,
        idle_read_timeout: float,
        total_timeout: float,
    ) -> Iterator[str]:
        started = time.monotonic()
        first_token_in = False
        try:
            while True:
                try:
                    line = response.readline()
                except TimeoutError as exc:
                    if not first_token_in:
                        raise OpenAICompatibleError(
                            f"OpenAI-compatible endpoint sent no token within {first_token_timeout}s."
                        ) from exc
                    raise OpenAICompatibleError("OpenAI-compatible stream went silent mid-answer.") from exc
                except OSError as exc:
                    raise OpenAICompatibleError(f"OpenAI-compatible stream failed: {exc}") from exc
                if not line or line.strip() in (b"data: [DONE]", b"data:[DONE]"):
                    break
                text = _delta_from_sse_event(line.decode("utf-8", errors="replace"))
                if text:
                    if not first_token_in:
                        # The answer has begun: from here a gap of one first-token budget
                        # is a broken stream, not an unavailable server, and the wait for
                        # each next token may be longer than the wait for the first.
                        first_token_in = True
                        _extend_read_timeout(response, idle_read_timeout)
                    yield text
                if time.monotonic() - started > total_timeout:
                    raise OpenAICompatibleError("OpenAI-compatible answer ran past its time limit.")
        finally:
            response.close()

    def chat(self, messages: list[dict], *, num_predict: int = 768) -> str:
        """Send ``messages`` and return the assistant's text answer."""
        missing = self._missing_setting()
        if missing:
            raise OpenAICompatibleError(missing)
        if not messages:
            raise OpenAICompatibleError("There is no text to send.")
        body = {"model": self.model, "messages": messages, "max_tokens": num_predict}
        return _content_from_payload(self._post(body, timeout=self.timeout))

    def generate_stream(
        self,
        *,
        model: str = "",
        prompt: str = "",
        cancel_event: threading.Event | None = None,
        on_chunk: Callable[[str], None] | None = None,
        num_predict: int = 768,
        messages: list[dict] | None = None,
    ) -> str:
        """Ask the endpoint and deliver the answer, mirroring the other brain clients.

        Uses ``self.model`` (the configured model) and the OpenAI message shape;
        with no history the single ``prompt`` becomes the one user turn.
        """
        missing = self._missing_setting()
        if missing:
            raise OpenAICompatibleError(missing)
        chat_messages = messages if messages is not None else [{"role": "user", "content": (prompt or "").strip()}]
        if not chat_messages:
            raise OpenAICompatibleError("There is no text to send.")
        body = {"model": self.model, "messages": chat_messages, "max_tokens": num_predict}
        answer = _content_from_payload(self._post(body, timeout=GENERATE_TIMEOUT_SECONDS))
        if cancel_event is not None and cancel_event.is_set():
            return ""
        if answer and on_chunk is not None:
            on_chunk(answer)
        return answer

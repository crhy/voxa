"""Whisper on a chosen card must not allocate on card 0 from another thread.

rhY's 0.1.12 test (2026-12-09): turbo loaded on cuda:1 (RTX 3050) but transcribing
from the conversation thread aborted with "CUDA failed with error out of memory" -
CTranslate2 used that thread's current device, card 0 (the full RTX 4070).
"""
import threading

from voxa import transcription


class FakeCudart:
    def __init__(self):
        self.calls = []

    def cudaSetDevice(self, index):  # noqa: N802 - the C function's name
        self.calls.append((threading.get_ident(), index))
        return 0


class FakeModel:
    def transcribe(self, audio, **_kwargs):
        return [], None


def test_each_thread_binds_the_models_card_once(monkeypatch):
    fake = FakeCudart()
    monkeypatch.setattr(transcription, "_CUDART", fake)
    monkeypatch.setattr(transcription, "_CUDA_THREAD", threading.local())
    service = transcription.WhisperService()
    service._model = FakeModel()
    service._cuda_index = 1
    pcm = b"\x00\x01" * 1600
    service.transcribe(pcm)
    service.transcribe(pcm)  # same thread: no second call
    worker = threading.Thread(target=service.transcribe, args=(pcm,))
    worker.start()
    worker.join()
    assert [index for _thread, index in fake.calls] == [1, 1]
    assert len({thread for thread, _index in fake.calls}) == 2


def test_cpu_model_never_touches_cuda(monkeypatch):
    fake = FakeCudart()
    monkeypatch.setattr(transcription, "_CUDART", fake)
    monkeypatch.setattr(transcription, "_CUDA_THREAD", threading.local())
    service = transcription.WhisperService()
    service._model = FakeModel()
    service._cuda_index = None
    service.transcribe(b"\x00\x01" * 1600)
    assert fake.calls == []

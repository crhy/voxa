"""One WPM preference for native synthesis and fixed-speed audio sources."""

from __future__ import annotations

import io
import wave
from fractions import Fraction


def speed(rate: int) -> float:
    """Map the 80–350 WPM control to engine speeds with 180 as neutral.

    Kokoro and atempo require at least 0.5. Keep the low end adjustable.
    """
    rate = min(350, max(80, rate))
    return rate / 180 if rate >= 180 else 1 + (rate - 180) / 200


def edge_rate(rate: int) -> str:
    return f"{round(100 * (speed(rate) - 1)):+d}%"


class Tempo:
    """Pitch-preserving tempo filter for one continuous stream of PCM16."""

    def __init__(self, rate: int, emit):
        self.factor = speed(rate)
        self.emit = emit
        self.graph = None

    def push(self, chunk: dict) -> None:
        if self.factor == 1:
            self.emit(chunk)
            return
        import av

        if self.graph is None:
            self.layout = av.AudioLayout(f"{chunk['channels']}c")
            self.hz = chunk["rate"]
            graph = av.filter.Graph()
            source = graph.add_abuffer(sample_rate=self.hz, format="s16", layout=self.layout.name,
                                       time_base=Fraction(1, self.hz))
            graph.link_nodes(source, graph.add("atempo", str(self.factor)), graph.add("abuffersink"))
            graph.configure()
            self.graph = graph
        frame = av.AudioFrame(format="s16", layout=self.layout.name,
                              samples=len(chunk["data"]) // (2 * chunk["channels"]))
        frame.sample_rate = self.hz
        frame.planes[0].update(chunk["data"])
        self._feed(frame)

    def _feed(self, frame) -> None:
        self.graph.push(frame)
        while True:
            try:
                output = self.graph.pull()
            except (BlockingIOError, EOFError):
                return
            self.emit({"rate": self.hz, "channels": len(output.layout.channels),
                       "data": output.to_ndarray().tobytes()})

    def finish(self) -> None:
        if self.graph is not None:
            self._feed(None)


def paced_wav(data: bytes, rate: int) -> bytes:
    """Decode a fixed-speed server WAV or Google MP3 and return paced WAV audio."""
    if speed(rate) == 1:
        return data
    import av

    buf = io.BytesIO()
    with av.open(io.BytesIO(data)) as source, wave.open(buf, "wb") as wav:
        stream = source.streams.audio[0]
        wav.setparams((stream.channels, 2, stream.rate, 0, "NONE", ""))
        tempo = Tempo(rate, lambda chunk: wav.writeframesraw(chunk["data"]))
        convert = av.AudioResampler(format="s16", layout=stream.layout, rate=stream.rate)
        for frame in source.decode(stream):
            for pcm in convert.resample(frame):
                tempo.push({"rate": stream.rate, "channels": stream.channels, "data": pcm.to_ndarray().tobytes()})
        tempo.finish()
    return buf.getvalue()

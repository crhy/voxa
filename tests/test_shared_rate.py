import io
import wave

import pytest

from voxa import speechrate


def test_speed_covers_entire_control():
    rates = range(80, 351, 5)
    assert speechrate.edge_rate(220) == "+22%"
    assert speechrate.speed(180) == 1
    assert len({speechrate.edge_rate(rate) for rate in rates}) == len(rates)
    assert all(0.5 <= speechrate.speed(rate) <= 2 for rate in rates)


@pytest.mark.parametrize("channels", [1, 2])
def test_pitch_preserved_across_pcm_chunks_and_files(channels):
    pytest.importorskip("av")
    np = pytest.importorskip("numpy")
    hz = 24000
    tone = np.sin(2 * np.pi * 440 * np.arange(hz) / hz)
    raw = (tone * 16000).astype("<i2").repeat(channels).tobytes()
    chunks = []
    tempo = speechrate.Tempo(220, lambda c: chunks.append(c["data"]))
    for i in range(0, len(raw), 4096):
        tempo.push({"data": raw[i:i+4096], "channels": channels, "rate": hz})
    assert chunks
    tempo.finish()
    samples = np.frombuffer(b"".join(chunks), dtype="<i2")[::channels]
    assert len(samples) / hz == pytest.approx(180 / 220, abs=0.03)
    assert np.argmax(abs(np.fft.rfft(samples))) * hz / len(samples) == pytest.approx(440, abs=3)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setparams((channels, 2, hz, 0, "NONE", ""))
        wav.writeframes(raw)
    with wave.open(io.BytesIO(speechrate.paced_wav(buf.getvalue(), 120))) as wav:
        assert wav.getnchannels() == channels
        assert wav.getnframes() > hz * 1.3

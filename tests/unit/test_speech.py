import wave
from io import BytesIO
from unittest.mock import patch

import pytest
from haystack import Pipeline

from haystack_integrations.components.generators.gnani import GnaniSpeechGenerator


@pytest.fixture(autouse=True)
def test_key(monkeypatch):
    monkeypatch.setenv("GNANI_API_KEY", "private-test-key")


@pytest.mark.parametrize("model,voice", [("timbre-v2.5", "Pranav"), ("timbre-v3.0", "Shivani")])
def test_sse(model, voice):
    chunks = []
    with patch(
        "gnani.tts.GnaniTTSStreamClient.synthesize_stream", return_value=[b"12", b"34"]
    ) as synthesize:
        audio = GnaniSpeechGenerator(model=model, sample_rate=24000).run("hello", chunks.append)[
            "audio"
        ]
    assert synthesize.call_args.kwargs["voice"] == voice
    assert chunks == [b"12", b"34"]
    with wave.open(BytesIO(audio.data)) as wav:
        assert wav.getframerate() == 24000
        assert wav.readframes(2) == b"1234"


async def test_websocket():
    async def stream(self, **kwargs):
        yield b"12"
        yield b"34"

    with patch("gnani.tts.GnaniTTSRealtimeClient.synthesize", stream):
        output = await GnaniSpeechGenerator().run_async("नमस्ते")
    assert output["audio"].data.endswith(b"1234")


def test_empty_and_invalid_audio():
    with pytest.raises(ValueError, match="non-empty"):
        GnaniSpeechGenerator().run(" ")
    with patch("gnani.tts.GnaniTTSClient.synthesize", return_value=b""):
        with pytest.raises(RuntimeError, match="invalid WAV"):
            GnaniSpeechGenerator().run("test")
    with patch("gnani.tts.GnaniTTSStreamClient.synthesize_stream", return_value=[b"1"]):
        with pytest.raises(RuntimeError, match="incomplete PCM"):
            GnaniSpeechGenerator().run("test", list().append)


def test_serialization():
    pipeline = Pipeline()
    pipeline.add_component("speech", GnaniSpeechGenerator(voice="Arko", speed=1.2))
    data = pipeline.dumps()
    assert "private-test-key" not in data
    speech = Pipeline.loads(data).get_component("speech")
    assert speech.voice == "Arko"
    assert speech.speed == 1.2
    assert speech.api_key.resolve_value() == "private-test-key"

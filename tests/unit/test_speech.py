import wave
from io import BytesIO
from unittest.mock import patch

import pytest
from gnani.tts import TTSAudioChunkEvent, TTSCompletedEvent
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
        yield TTSAudioChunkEvent(b"12", 0)
        yield TTSAudioChunkEvent(b"34", 1)
        yield TTSCompletedEvent("request", 2)

    with patch("gnani.tts.GnaniTTSRealtimeClient.synthesize_events", stream):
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


async def test_websocket_rejects_partial_audio():
    async def stream(self, **kwargs):
        yield TTSAudioChunkEvent(b"12", 0)

    with patch("gnani.tts.GnaniTTSRealtimeClient.synthesize_events", stream):
        with pytest.raises(RuntimeError, match="disconnected"):
            await GnaniSpeechGenerator().run_async("Hello")


@pytest.mark.parametrize(
    "fmt,mime,rate",
    [
        ("raw", "audio/pcm", 16000),
        ("mp3", "audio/mpeg", 16000),
        ("ogg", "audio/ogg", 16000),
        ("alaw", "audio/alaw", 8000),
        ("mulaw", "audio/basic", 8000),
    ],
)
async def test_output_formats(fmt, mime, rate):
    bitrate = "64k" if fmt == "mp3" else None
    speech = GnaniSpeechGenerator(audio_format=fmt, bitrate=bitrate)
    chunks = []

    async def stream(self, **kwargs):
        yield TTSAudioChunkEvent(b"ab", 0)
        yield TTSAudioChunkEvent(b"cd", 1)
        yield TTSCompletedEvent("request", 2)

    with patch("gnani.tts.GnaniTTSClient.synthesize", return_value=b"abcd") as call:
        audio = speech.run("Hello")["audio"]
        config = call.call_args.kwargs["audio_config"]
        assert (config.container, config.sample_rate, config.bitrate) == (fmt, rate, bitrate)
    assert audio.mime_type == mime
    assert audio.meta["audio_format"] == fmt
    assert audio.data == b"abcd"
    with patch("gnani.tts.GnaniTTSStreamClient.synthesize_stream", return_value=[b"ab", b"cd"]):
        assert speech.run("Hello", chunks.append)["audio"] == audio
    assert chunks == [b"ab", b"cd"]
    chunks.clear()
    with patch("gnani.tts.GnaniTTSRealtimeClient.synthesize_events", stream):
        assert (await speech.run_async("Hello", chunks.append))["audio"] == audio
    assert chunks == [b"ab", b"cd"]


def test_rejects_invalid_settings_and_payloads():
    with pytest.raises(ValueError, match="audio_format"):
        GnaniSpeechGenerator(audio_format="aac")
    with pytest.raises(ValueError, match="bitrate"):
        GnaniSpeechGenerator(bitrate="64k")
    with pytest.raises(ValueError, match="2048"):
        GnaniSpeechGenerator().run("a" * 2049)
    with patch("gnani.tts.GnaniTTSClient.synthesize", return_value=b"x"):
        with pytest.raises(RuntimeError, match="incomplete"):
            GnaniSpeechGenerator(audio_format="raw").run("Hello")

import asyncio
import wave
from io import BytesIO
from unittest.mock import AsyncMock, patch

import pytest
from gnani.stt import (
    StreamError,
    StreamErrorEvent,
    StreamProcessingEvent,
    StreamTranscriptEvent,
)
from haystack import Pipeline
from haystack.dataclasses import ByteStream

from haystack_integrations.components.converters.gnani import GnaniRealtimeTranscriber
from haystack_integrations.components.generators.gnani import GnaniSpeechGenerator


@pytest.fixture
def stream(monkeypatch):
    monkeypatch.setenv("GNANI_API_KEY", "private-key")
    target = "haystack_integrations.components.converters.gnani.realtime.GnaniSTTStreamClient"
    with patch(target, autospec=True) as client:
        yield client


def transcript(text, index=1):
    return StreamTranscriptEvent(
        text, 1000, f"seg-{index}", str(index), 50, "", {"utterance_id": str(index)}, "en-IN"
    )


async def events(*items):
    for item in items:
        yield item
    await asyncio.Event().wait()


def test_serialized_pipeline(stream):
    pipeline = Pipeline()
    pipeline.add_component("speak", GnaniSpeechGenerator(audio_format="raw"))
    pipeline.add_component(
        "listen",
        GnaniRealtimeTranscriber(language_code="indic-auto", vad_threshold=0.5, min_silence_ms=100),
    )
    pipeline.connect("speak.audio", "listen.audio")
    yaml = pipeline.dumps()
    assert "private-key" not in yaml
    stream.return_value.events.return_value = events(
        StreamProcessingEvent("", {"utterance_id": "1"}), transcript("Hello"), transcript(" ", 2)
    )
    with patch("gnani.tts.GnaniTTSClient.synthesize", return_value=b"12"):
        result = Pipeline.loads(yaml).run(
            {"speak": {"text": "Hello"}, "listen": {"keywords": ["Hello"]}}
        )
    (doc,) = result["listen"]["transcription"]
    assert doc.content == "Hello"
    assert doc.meta["segment_id"] == "seg-1"
    assert doc.meta["detected_language_code"] == "en-IN"
    assert stream.call_args.kwargs["vad_threshold"] == 0.5
    assert stream.call_args.kwargs["keywords"] == ["Hello"]
    stream.return_value.close.assert_awaited_once()


async def test_chunk_boundaries_and_final_callback(stream):
    async def chunks():
        yield b"x"
        yield b"y" * 1024
        yield b"z"

    client = stream.return_value
    client.events.return_value = events(transcript("First"), transcript("Second", 2))
    seen = []
    out = await GnaniRealtimeTranscriber(min_silence_ms=100).run_async(
        chunks(), streaming_callback=seen.append
    )
    assert seen == out["transcription"]
    assert [doc.content for doc in seen] == ["First", "Second"]
    frames = [c.args[0] for c in client.send_audio.await_args_list]
    assert all(len(frame) == 1024 for frame in frames)
    assert frames[0] == b"x" + b"y" * 1023
    assert frames[1] == b"yz" + bytes(1022)
    assert frames[2:] and all(frame == bytes(1024) for frame in frames[2:])


def test_wav_validation(stream):
    buffer = BytesIO()
    with wave.open(buffer, "wb") as clip:
        clip.setparams((1, 2, 16000, 0, "NONE", ""))
        clip.writeframes(b"1234")
    wav = ByteStream(buffer.getvalue())
    with pytest.raises(ValueError, match="8000"):
        GnaniRealtimeTranscriber(sample_rate=8000).run(wav)
    listener = GnaniRealtimeTranscriber()
    for audio in (
        ByteStream(b"invalid"),
        ByteStream(wav.data[:-2]),
        b"1",
        b"",
        ByteStream(b"12", mime_type="audio/pcm", meta={"sample_rate": 8000}),
    ):
        with pytest.raises(ValueError):
            listener.run(audio)
    stream.assert_not_called()
    stream.return_value.events.return_value = events(transcript("Hello"))
    listener.run(wav)
    assert stream.return_value.send_audio.await_args_list[0].args[0] == b"1234" + bytes(1020)


async def test_error_interrupts_live_source(stream):
    cancelled = asyncio.Event()

    async def source():
        try:
            await asyncio.Event().wait()
            yield b""
        finally:
            cancelled.set()

    stream.return_value.events.return_value = events(StreamErrorEvent("invalid audio", "", {}))
    with pytest.raises(StreamError, match="invalid audio"):
        await GnaniRealtimeTranscriber(timeout=1).run_async(source())
    assert cancelled.is_set()
    stream.return_value.close.assert_awaited_once()


async def test_disconnect_after_partial_transcript(stream):
    async def disconnected():
        yield transcript("partial")

    stream.return_value.events.return_value = disconnected()
    with pytest.raises(RuntimeError, match="disconnected"):
        await GnaniRealtimeTranscriber().run_async(b"12")
    stream.return_value.close.assert_awaited_once()


async def test_timeout_closes_connection(stream):
    stream.return_value.connect = AsyncMock(side_effect=asyncio.Event().wait)
    with pytest.raises(TimeoutError):
        await GnaniRealtimeTranscriber(timeout=0.01).run_async(b"12")
    stream.return_value.close.assert_awaited_once()


async def test_empty_transcript(stream):
    stream.return_value.events.return_value = events(transcript("  "))
    with pytest.raises(RuntimeError, match="no transcript"):
        await GnaniRealtimeTranscriber(min_silence_ms=100).run_async(b"12")


async def test_partial_sample(stream):
    async def chunks():
        yield b"abc"

    stream.return_value.events.return_value = events()
    with pytest.raises(ValueError, match="Incomplete"):
        await GnaniRealtimeTranscriber().run_async(chunks())
    stream.return_value.close.assert_awaited_once()

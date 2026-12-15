import asyncio
import wave
from io import BytesIO

import pytest
from haystack import Pipeline

from haystack_integrations.components.generators.gnani import GnaniSpeechGenerator

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("model", ["timbre-v2.5", "timbre-v3.0"])
@pytest.mark.parametrize("transport", ["rest", "sse", "websocket"])
def test_speech(model, transport):
    pipeline = Pipeline()
    pipeline.add_component("speech", GnaniSpeechGenerator(model=model, language="en-IN"))
    chunks = []
    params = {"text": "The museum opens on Friday."}
    if transport != "rest":
        params["streaming_callback"] = chunks.append
    inputs = {"speech": params}
    result = (
        asyncio.run(pipeline.run_async(inputs))
        if transport == "websocket"
        else pipeline.run(inputs)
    )
    audio = result["speech"]["audio"]
    assert audio.mime_type == "audio/wav"
    with wave.open(BytesIO(audio.data)) as wav:
        assert wav.getframerate() == 16000
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        frames = wav.readframes(wav.getnframes())
        assert len(frames) > 8000 and any(frames)
        if transport != "rest":
            assert frames == b"".join(chunks)


def test_audio_round_trip():
    from haystack_integrations.components.converters.gnani import GnaniTranscriber

    pipeline = Pipeline()
    pipeline.add_component("speech", GnaniSpeechGenerator(language="hi-IN"))
    pipeline.add_component("listener", GnaniTranscriber(language_code="hi-IN"))
    pipeline.connect("speech.audio", "listener.file_path")
    result = Pipeline.loads(pipeline.dumps()).run(
        {"speech": {"text": "भारत की राजधानी नई दिल्ली है।"}}
    )
    transcript = result["listener"]["transcription"][0].content
    assert "दिल्ली" in transcript


@pytest.mark.parametrize("fmt", ["mp3", "ogg"])
def test_encoded_round_trip(fmt):
    from haystack_integrations.components.converters.gnani import GnaniTranscriber

    pipeline = Pipeline()
    pipeline.add_component("speech", GnaniSpeechGenerator(audio_format=fmt, language="en-IN"))
    pipeline.add_component("listener", GnaniTranscriber())
    pipeline.connect("speech.audio", "listener.file_path")
    result = pipeline.run({"speech": {"text": "The museum opens on Friday."}})
    assert "friday" in result["listener"]["transcription"][0].content.lower()

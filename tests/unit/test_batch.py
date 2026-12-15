from types import SimpleNamespace
from unittest.mock import patch

import pytest
from gnani.stt import BatchFile, BatchResult
from haystack import Pipeline

from haystack_integrations.components.converters.gnani import GnaniBatchTranscriber


@pytest.fixture
def transcribe(monkeypatch):
    monkeypatch.setenv("GNANI_API_KEY", "test-key")
    with patch("gnani.stt.GnaniSTTBatchClient.transcribe") as call:
        yield call


def result(status="COMPLETED", **fields):
    file = BatchFile(
        "file-1",
        "https://example.org/path/sample.wav?secret=private",
        "COMPLETED",
        _transcript=fields,
    )
    return BatchResult(SimpleNamespace(id="job-1", status=status), [file])


def test_file_metadata(transcribe):
    transcribe.return_value = result(full_transcript="Hello", language_code="en-IN")
    (document,) = GnaniBatchTranscriber(language_code="indic-auto").run(["sample.wav"])[
        "transcription"
    ]
    assert document.content == "Hello"
    assert document.meta["language_code"] == "en-IN"
    assert document.meta["file_name"] == "sample.wav"
    assert "private" not in str(document)
    assert transcribe.call_args.kwargs["language_code"] == "indic-auto"


def test_diarized_segments(transcribe):
    transcribe.return_value = result(
        segments=[
            {"text": " "},
            {
                "text": "नमस्ते",
                "start_time": 1.5,
                "end_time": 3,
                "language_detected": "hi-IN",
                "speaker_id": 0,
            },
        ]
    )
    (doc,) = GnaniBatchTranscriber(speakers=2).run(["call.wav"])["transcription"]
    assert doc.content == "नमस्ते"
    assert doc.meta["language_code"] == "hi-IN"
    assert doc.meta["speaker_id"] == 0
    assert doc.meta["start_time"] == 1.5
    assert transcribe.call_args.kwargs["diarization"]


@pytest.mark.parametrize(
    "response",
    [
        result("PARTIAL_FAILURE", full_transcript="partial"),
        result(),
        result(full_transcript="no segments"),
    ],
)
def test_incomplete_job(transcribe, response):
    transcribe.return_value = response
    with pytest.raises(RuntimeError, match="job-1|file-1"):
        GnaniBatchTranscriber(split_segments=True).run(["a.wav"])


def test_pipeline_roundtrip(monkeypatch):
    monkeypatch.setenv("GNANI_API_KEY", "private-token")
    pipeline = Pipeline()
    pipeline.add_component("batch", GnaniBatchTranscriber(speakers=2))
    data = pipeline.dumps()
    assert "private-token" not in data
    batch = Pipeline.loads(data).get_component("batch")
    assert batch.speakers == 2
    assert batch.api_key.resolve_value() == "private-token"


def test_uploads_and_context(transcribe):
    from haystack.dataclasses import ByteStream

    transcribe.return_value = result(full_transcript="Museum")
    batch = GnaniBatchTranscriber(denoise=True, transcription_format="codemix")
    files = [ByteStream(b"a", mime_type="audio/mpeg"), ByteStream(b"b")]
    topic = "Questions about the museum opening hours"
    batch.run(files, topic=topic, keywords=["museum"])
    assert transcribe.call_args.args == ([("audio_0.mp3", b"a"), ("audio_1.wav", b"b")],)
    options = transcribe.call_args.kwargs
    assert options["topic"] == topic
    assert options["keywords"] == ["museum"]
    assert options["format"] == "codemix"
    assert options["denoise"]


async def test_async_batch(monkeypatch):
    from gnani.stt import AsyncBatchFile, AsyncBatchResult

    monkeypatch.setenv("GNANI_API_KEY", "test-key")
    batch = GnaniBatchTranscriber(model="prisma-v2.5", multi_channel=True)
    job = result(full_transcript="Hello")
    with patch("gnani.stt.AsyncGnaniSTTBatchClient.transcribe") as call:
        call.return_value = AsyncBatchResult(job.job, [AsyncBatchFile(job[0])])
        docs = (await batch.run_async(["test.wav"], bias_words=["Hello"], bias_score=1.5))[
            "transcription"
        ]
        assert docs[0].content == "Hello"
        assert call.call_args.kwargs["bias_words"] == ["Hello"]
        assert call.call_args.kwargs["bias_score"] == 1.5
        assert call.call_args.kwargs["multi_channel"]
        call.return_value = result("PARTIAL_FAILURE", full_transcript="partial")
        with pytest.raises(RuntimeError, match="Incomplete"):
            await batch.run_async(["test.wav"])


def test_invalid_batch_options(monkeypatch):
    monkeypatch.setenv("GNANI_API_KEY", "test-key")
    with pytest.raises(ValueError, match="list of recordings"):
        GnaniBatchTranscriber().run([])
    with pytest.raises(ValueError, match="prisma-v3.0"):
        GnaniBatchTranscriber(model="prisma-v2.5").run(["call.wav"], keywords=["name"])
    with pytest.raises(ValueError, match="speaker_names"):
        GnaniBatchTranscriber().run(["call.wav"], keywords=["name"], speaker_names=["Ram"])

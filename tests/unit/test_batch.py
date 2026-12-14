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

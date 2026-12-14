from unittest.mock import patch

import pytest
from haystack import Document, Pipeline

from haystack_integrations.components.converters.gnani import GnaniTranscriber

CLIENT_PATH = "haystack_integrations.components.converters.gnani.transcriber.GnaniSTTClient"


def test_default_configuration():
    transcriber = GnaniTranscriber()

    assert transcriber.model == "prisma-v3.0"
    assert transcriber.language_code == "en-IN"
    assert transcriber.timeout == 60


@pytest.mark.parametrize("model", ["prisma-v2.5", "prisma-v3.0"])
def test_transcription(monkeypatch, model):
    monkeypatch.setenv("GNANI_API_KEY", "test-key")

    with patch(CLIENT_PATH) as client_class:
        client = client_class.return_value

        client.transcribe.return_value = {
            "success": True,
            "transcript": "नमस्ते भारत",
            "request_id": "test-request",
            "model": model,
        }

        transcriber = GnaniTranscriber(
            model=model,
            language_code="hi-IN",
        )

        result = transcriber.run("sample.wav")

        assert len(result["transcription"]) == 1

        document = result["transcription"][0]

        assert isinstance(document, Document)
        assert document.content == "नमस्ते भारत"
        assert document.meta["provider"] == "gnani"
        assert document.meta["model"] == model

        client.transcribe.assert_called_once_with(
            "sample.wav",
            language_code="hi-IN",
            model=model,
            format="verbatim",
        )


def test_failed_transcription(monkeypatch):
    monkeypatch.setenv("GNANI_API_KEY", "test-key")

    with patch(CLIENT_PATH) as client_class:
        client_class.return_value.transcribe.return_value = {"success": False}

        with pytest.raises(RuntimeError, match="transcription failed"):
            GnaniTranscriber().run("sample.wav")


def test_serialization(monkeypatch):
    monkeypatch.setenv("GNANI_API_KEY", "private-test-key")

    transcriber = GnaniTranscriber(language_code="hi-IN")
    data = transcriber.to_dict()

    assert "private-test-key" not in str(data)

    restored = GnaniTranscriber.from_dict(data)

    assert restored.model == transcriber.model
    assert restored.language_code == "hi-IN"


def test_pipeline_serialization():
    pipeline = Pipeline()

    pipeline.add_component(
        "transcriber",
        GnaniTranscriber(),
    )

    serialized = pipeline.dumps()
    restored = Pipeline.loads(serialized)

    assert restored.get_component("transcriber").model == "prisma-v3.0"


@pytest.mark.parametrize(
    "response", [{}, {"transcript": "  "}, {"transcript": "partial", "truncated": True}]
)
def test_unusable_audio(monkeypatch, response):
    monkeypatch.setenv("GNANI_API_KEY", "test-key")
    with patch(CLIENT_PATH) as client:
        client.return_value.transcribe.return_value = response
        with pytest.raises((ValueError, RuntimeError), match="truncated|no transcript"):
            GnaniTranscriber().run("silence.wav")


@pytest.mark.parametrize("options", [{"timeout": 0}, {"model": "other"}])
def test_invalid_options(options):
    with pytest.raises(ValueError):
        GnaniTranscriber(**options)


def test_missing_key(monkeypatch):
    monkeypatch.delenv("GNANI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GNANI_API_KEY"):
        GnaniTranscriber().run("sample.wav")

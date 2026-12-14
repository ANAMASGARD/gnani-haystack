import os

import pytest
from haystack import Pipeline
from haystack.components.writers import DocumentWriter
from haystack.document_stores.in_memory import InMemoryDocumentStore

from haystack_integrations.components.converters.gnani import GnaniTranscriber

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("model", ["prisma-v2.5", "prisma-v3.0"])
def test_index_audio(model):
    store = InMemoryDocumentStore()
    pipeline = Pipeline()
    pipeline.add_component("speech", GnaniTranscriber(model=model))
    pipeline.add_component("writer", DocumentWriter(document_store=store))
    pipeline.connect("speech.transcription", "writer.documents")
    pipeline.run({"speech": {"file_path": os.environ["GNANI_TEST_AUDIO"]}})
    (document,) = store.filter_documents()
    assert "museum" in document.content.lower()
    assert document.meta["model"] == model


def test_language_detection():
    from pathlib import Path

    from haystack.dataclasses import ByteStream

    clip = ByteStream.from_file_path(Path(os.environ["GNANI_TEST_AUDIO"]))
    (doc,) = GnaniTranscriber(language_code="indic-auto").run(
        clip, language_candidates=["en-IN", "hi-IN"], keywords=["museum"]
    )["transcription"]
    assert "museum" in doc.content.lower()
    assert doc.meta["detected_language_code"] == "en-IN"

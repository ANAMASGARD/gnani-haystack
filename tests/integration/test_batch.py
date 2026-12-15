import os
from pathlib import Path

import pytest
from haystack.dataclasses import ByteStream

from haystack_integrations.components.converters.gnani import GnaniBatchTranscriber

pytestmark = pytest.mark.integration


def check_speakers(docs):
    assert len({doc.meta["file_id"] for doc in docs}) == 2
    assert all(doc.meta["end_time"] > doc.meta["start_time"] for doc in docs)
    assert all(doc.meta["speaker_id"] is not None for doc in docs)
    assert "museum" in " ".join(doc.content for doc in docs).lower()


def test_speaker_documents():
    batch = GnaniBatchTranscriber(model="prisma-v2.5", diarization=True)
    result = batch.run(
        files=[os.environ["GNANI_TEST_AUDIO"], os.environ["GNANI_TEST_AUDIO_2"]],
        bias_words=["museum"],
        bias_score=1.0,
    )
    check_speakers(result["transcription"])


async def test_async_speaker_documents():
    batch = GnaniBatchTranscriber(
        language_code="indic-auto", diarization=True, transcription_format="verbatim"
    )
    result = await batch.run_async(
        files=[
            ByteStream.from_file_path(Path(os.environ[name]))
            for name in ("GNANI_TEST_AUDIO", "GNANI_TEST_AUDIO_2")
        ],
        keywords=["museum"],
        topic="The opening hours and ticket desk of a museum",
    )
    check_speakers(result["transcription"])

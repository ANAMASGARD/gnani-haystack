import os

import pytest

from haystack_integrations.components.converters.gnani import GnaniBatchTranscriber

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    "model,language", [("prisma-v2.5", "en-IN"), ("prisma-v3.0", "indic-auto")]
)
def test_speaker_documents(model, language):
    batch = GnaniBatchTranscriber(model=model, language_code=language, diarization=True)
    docs = batch.run(files=[os.environ["GNANI_TEST_AUDIO"], os.environ["GNANI_TEST_AUDIO_2"]])[
        "transcription"
    ]
    assert len({doc.meta["file_id"] for doc in docs}) == 2
    assert all(doc.meta["end_time"] > doc.meta["start_time"] for doc in docs)
    assert all(doc.meta["speaker_id"] is not None for doc in docs)
    assert "museum" in " ".join(doc.content for doc in docs).lower()

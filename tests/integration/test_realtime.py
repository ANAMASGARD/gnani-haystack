import os
import wave
from pathlib import Path

import pytest
from haystack import Pipeline
from haystack.dataclasses import ByteStream

from haystack_integrations.components.converters.gnani import GnaniRealtimeTranscriber

pytestmark = pytest.mark.integration


def test_realtime_wav():
    audio = ByteStream.from_file_path(Path(os.environ["GNANI_TEST_AUDIO"]))
    pipeline = Pipeline()
    pipeline.add_component("listen", GnaniRealtimeTranscriber(model="prisma-v2.5"))
    result = Pipeline.loads(pipeline.dumps()).run({"listen": {"audio": audio}})
    text = " ".join(doc.content for doc in result["listen"]["transcription"]).lower()
    assert "museum" in text and "desk" in text


async def test_realtime_pcm():
    async def chunks():
        for name in ("GNANI_TEST_AUDIO", "GNANI_TEST_AUDIO_2"):
            with wave.open(os.environ[name], "rb") as clip:
                while data := clip.readframes(320):
                    yield data
            if name == "GNANI_TEST_AUDIO":
                yield bytes(32000)

    pipeline = Pipeline()
    pipeline.add_component("listen", GnaniRealtimeTranscriber(language_code="indic-auto"))
    seen = []
    result = await pipeline.run_async(
        {
            "listen": {
                "audio": chunks(),
                "language_candidates": ["en-IN", "hi-IN"],
                "keywords": ["museum"],
                "streaming_callback": seen.append,
            }
        }
    )
    assert seen == result["listen"]["transcription"]
    assert len(seen) >= 2
    assert "friday" in " ".join(doc.content for doc in seen[:-1]).lower()
    assert "museum" in seen[-1].content.lower()
    assert all(doc.meta["detected_language_code"] == "en-IN" for doc in seen)

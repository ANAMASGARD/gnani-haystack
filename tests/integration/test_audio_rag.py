import os
import subprocess
import sys
from pathlib import Path

import pytest

from haystack_integrations.components.converters.gnani import GnaniTranscriber


@pytest.mark.integration
def test_spoken_question_and_answer(tmp_path):
    example = Path(__file__).resolve().parents[2] / "examples/audio_rag.py"
    output = tmp_path / "answer.wav"
    result = subprocess.run(
        [
            sys.executable,
            str(example),
            os.environ["GNANI_TEST_AUDIO_2"],
            os.environ["GNANI_TEST_AUDIO"],
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "friday" in result.stdout.splitlines()[-1].lower()
    (answer,) = GnaniTranscriber().run(str(output))["transcription"]
    assert "friday" in answer.content.lower()

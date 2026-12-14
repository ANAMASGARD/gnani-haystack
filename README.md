# Gnani AI for Haystack

Build Haystack pipelines for multilingual audio with Gnani AI. This independent community
integration uses the Gnani Vachana Python SDK. It is licensed under Apache-2.0.

## Index a recording

Use Python 3.11–3.13 and [uv](https://docs.astral.sh/uv/). From this checkout,
set `GNANI_API_KEY` in the environment and run the following commands with a short English clip.

```bash
uv sync --locked
uv run python examples/audio_indexing.py recording.wav --language en-IN
```

The example sends the recording to Gnani and writes the transcript to an in-memory
document store. Only use recordings you can share with the service. Live calls use credits.

```python
from haystack_integrations.components.converters.gnani import GnaniTranscriber

speech = GnaniTranscriber(model="prisma-v3.0", language_code="indic-auto")
documents = speech.run(file_path="recording.wav")["transcription"]
print(documents[0].content)
```

[Prisma REST](https://docs.gnani.ai/api/STT/speech-to-text) accepts up to 30 seconds.
Choose an explicit language such as `hi-IN` for `prisma-v2.5`. The component rejects
truncated and blank results to avoid silently indexing incomplete recordings.
The default Haystack secret stores the environment variable name in pipeline YAML.
Load pipelines only from trusted sources.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for offline checks. For live indexing tests,
point `GNANI_TEST_AUDIO` at a short English WAV containing the word “museum” and run
`GNANI_LIVE_TESTS=1 uv run pytest -m integration` with your API key set.

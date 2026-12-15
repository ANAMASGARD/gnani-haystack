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

## Index a batch

Use local recordings or public HTTPS URLs in one job. The SDK accepts inline audio
files up to 10 MiB each. The following example returns one document per speaker turn.

```python
from haystack_integrations.components.converters.gnani import GnaniBatchTranscriber

batch = GnaniBatchTranscriber(language_code="indic-auto", diarization=True)
for turn in batch.run(files=["interview.wav", "call.wav"])["transcription"]:
    print(turn.meta["file_name"], turn.meta["start_time"], turn.meta["speaker_id"], turn.content)
```

Leave diarization off for one document per file. Use `split_segments=True` for
timestamps without speaker separation. An incomplete job raises an error before
the writer receives any documents. For short clips `GnaniTranscriber` also accepts
a Haystack `ByteStream` of WAV audio in `file_path`.

See [model compatibility](docs/compatibility.md) for language options. To run the
batch tests, also set `GNANI_TEST_AUDIO_2` to a second short English speech file.

## Generate speech

```python
from pathlib import Path
from haystack_integrations.components.generators.gnani import GnaniSpeechGenerator

speech = GnaniSpeechGenerator(model="timbre-v3.0", voice="Shivani", language="hi-IN")
audio = speech.run(text="भारत की राजधानी नई दिल्ली है।")["audio"]
audio.to_file(Path("answer.wav"))
```

For `timbre-v2.5`, use a matching voice such as `Pranav`. The default voices are
`Shivani` for v3.0 and `Pranav` for v2.5. Both return a Haystack `ByteStream`.
Connect `speech.audio` directly to the transcriber's `file_path` input for short clips.

| Call | Transport | Output |
| --- | --- | --- |
| `speech.run(text)` | REST | WAV |
| `speech.run(text, streaming_callback=on_audio)` | SSE | PCM chunks and final WAV |
| `await speech.run_async(text, streaming_callback=on_audio)` | WebSocket | PCM chunks and final WAV |

Use a fast synchronous callback accepting one `bytes` argument. Chunks contain mono
16-bit little-endian PCM at `sample_rate` (16 kHz by default). Both streaming paths
buffer the complete utterance for the final WAV.

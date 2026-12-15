![Gnani AI × Haystack by deepset](https://raw.githubusercontent.com/ANAMASGARD/gnani-haystack/main/assets/gnani-haystack-banner.png)

# Gnani AI for Haystack

Build Haystack pipelines for multilingual audio with Gnani AI. This independent community
integration uses the Gnani Vachana Python SDK. It is licensed under Apache-2.0.

| Component | Transport | Output |
| --- | --- | --- |
| `GnaniTranscriber` | Prisma REST | One document for a short recording |
| `GnaniBatchTranscriber` | Prisma batch | Documents per file, segment or speaker turn |
| `GnaniRealtimeTranscriber` | Prisma WebSocket | A document as each utterance finishes |
| `GnaniSpeechGenerator` | Timbre REST, SSE or WebSocket | Audio as a `ByteStream` and optional streamed chunks |
| `GnaniChatGenerator` | Evon chat completions | Haystack chat messages and tool calls |

The speech components support Prisma and Timbre v2.5 and v3.0. They default to v3.0.

## Installation

Use Python 3.11–3.13. Install the integration with Evon chat support using

```bash
python -m pip install "gnani-haystack[llm]"
```

For speech alone, install `gnani-haystack`. Set `GNANI_API_KEY` in the environment
before running the examples. Live calls send text or recordings to Gnani and use
credits. Only use recordings you can share with the service.

## Index a recording

Try this with a short English recording named `recording.wav`.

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
a Haystack `ByteStream` in `file_path`. Both components accept WAV, MP3, Ogg, FLAC,
AAC and M4A in memory. Set the audio MIME type or use
`ByteStream.from_file_path(path, guess_mime_type=True)`. An omitted MIME type means WAV.

Use `await batch.run_async(files=clips, keywords=["museum"])` for asynchronous
polling with Prisma v3.0. Pass a list of `ByteStream` objects, file paths or
public URLs. Keep public URLs in a separate job. Both methods accept a per-job
`callback_url` and wait for all results. Set `denoise=True` on the component for
noisy recordings. For v2.5 use `bias_words` and `bias_score` to boost names.

See [model compatibility](https://github.com/ANAMASGARD/gnani-haystack/blob/main/docs/compatibility.md) for language options.

## Transcribe a live stream

```python
from pathlib import Path
from haystack.dataclasses import ByteStream
from haystack_integrations.components.converters.gnani import GnaniRealtimeTranscriber

listener = GnaniRealtimeTranscriber(language_code="indic-auto", sample_rate=16000)
result = listener.run(
    audio=ByteStream.from_file_path(Path("recording.wav")),
    language_candidates=["en-IN", "hi-IN"],
    streaming_callback=lambda doc: print(doc.content),
)
documents = result["transcription"]
```

Supply a mono, 16-bit WAV at the selected sample rate for paced playback.
For a live source, pass an async iterable of raw little-endian 16-bit mono PCM
chunks to `await listener.run_async(audio=chunks)`. Raw PCM bytes work too.
Use 8, 16, 44.1 or 48 kHz and keep sessions under 15 minutes including the
final silence. End the iterable to flush the last utterance. The callback
receives each completed document. Connect `transcription` to
`DocumentWriter.documents` to index the full list when the session ends.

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

The table shows the default `audio_format="wav"`. Use a fast synchronous callback
accepting one `bytes` argument. For `wav` and `raw`, chunks contain mono 16-bit
little-endian PCM at `sample_rate` (16 kHz by default). For `mp3`, `ogg` (Opus),
`mulaw` and `alaw`, callbacks receive encoded bytes. Both streaming paths also
return a complete `ByteStream`. G.711 µ-law and A-law always use 8 kHz.

```python
from pathlib import Path
from haystack_integrations.components.generators.gnani import GnaniSpeechGenerator

mp3 = GnaniSpeechGenerator(audio_format="mp3", bitrate="64k", language="en-IN")
mp3.run("The museum opens on Friday.")["audio"].to_file(Path("notice.mp3"))
```

Connect `speech.audio` to `GnaniRealtimeTranscriber.audio` for WAV or raw PCM.
Choose matching sample rates. Use REST or batch transcription for MP3 and Ogg.
A pipeline passes the completed audio to the next component. Use callbacks
for playback while audio is arriving.

## Chat with Evon

```python
from haystack_integrations.components.generators.gnani import GnaniChatGenerator

chat = GnaniChatGenerator(generation_kwargs={"reasoning_effort": "none"})
try:
    reply = chat.run(
        "भारत की राजधानी क्या है?", streaming_callback=lambda c: print(c.content, end="")
    )
    print()
finally:
    chat.close()
```

For asynchronous calls, await `run_async` and `close_async`. Pass Haystack tools to
`chat.run(..., tools=[...])` to get tool calls, or use
`Agent(chat_generator=chat, tools=[...])` to execute them. Evon supports one
response per request. Only use `tool_choice="required"` with a single tool.
See the [live Agent test](https://github.com/ANAMASGARD/gnani-haystack/blob/main/tests/integration/test_chat.py) for a ticket desk lookup.

## Ask a spoken question

[The audio RAG example](https://github.com/ANAMASGARD/gnani-haystack/blob/main/examples/audio_rag.py) transcribes short reference recordings,
indexes their contents in memory, retrieves relevant passages with BM25 and sends
the question and passages to Evon. Timbre reads the answer aloud into a WAV file.

```bash
uv run --extra llm python examples/audio_rag.py question.wav notice.wav --output answer.wav
```

Use English recordings of up to 30 seconds each. The first argument is the
recorded question. Add one or more reference recordings after it.

## Development

See [CONTRIBUTING.md](https://github.com/ANAMASGARD/gnani-haystack/blob/main/CONTRIBUTING.md) for offline checks. To run the full live suite,
set `GNANI_API_KEY` and provide two short English speech recordings. These tests
send the clips to Gnani, submit two batch jobs and use API credits. Run them serially.

```bash
# notice.wav says “The museum opens on Friday. Tickets are available at the blue desk.”
export GNANI_TEST_AUDIO=/path/to/notice.wav
# question.wav asks “What day does the museum open?”
export GNANI_TEST_AUDIO_2=/path/to/question.wav
GNANI_LIVE_TESTS=1 uv run --all-extras pytest -m integration
```

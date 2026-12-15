# Working on Gnani AI for Haystack

This repository builds one independent Apache-2.0 Python distribution,
`gnani-haystack`. It connects Gnani models to native Haystack pipelines and
agents. Keep the package usable alongside other Haystack integrations.

## Start here

- Check `git status -sb` and the current branch. Preserve unrelated changes.
- Read [README.md](README.md) for public examples, [CONTRIBUTING.md](CONTRIBUTING.md)
  for contribution expectations and [docs/compatibility.md](docs/compatibility.md)
  for provider limits and primary sources.
- Treat [pyproject.toml](pyproject.toml), [uv.lock](uv.lock) and
  [CI](.github/workflows/ci.yml) as the source of truth for dependencies and checks.
  Development uses Python 3.13. Support Python 3.11–3.13. Use Haystack 3.6+
  within the 3.x series and the Gnani Vachana 0.12.x SDK.
- Use the released SDK for authentication, uploads, polling, retries and wire
  formats. Check its installed signatures when provider documentation differs.
  Gnani's documentation MCP at `https://docs.gnani.ai/mcp` helps verify API
  changes. The separate speech MCP can exercise services. Neither is needed at runtime.

## Component map

Code lives under `src/haystack_integrations/components/`. Export public classes
from the relevant `gnani/__init__.py`. Leave shared parent namespaces without
`__init__.py`. Preserve input and output names, type annotations and defaults
when changing components. Downstream pipelines and saved YAML depend on them.

| Module | Contract |
| --- | --- |
| `converters/gnani/transcriber.py` | `GnaniTranscriber.run(file_path=...)` accepts a path string or audio `ByteStream` for clips up to 30 seconds. Connect `transcription` to `DocumentWriter.documents`. Reject truncated or blank transcripts. |
| `converters/gnani/batch.py` | `GnaniBatchTranscriber.run(files=[...])` accepts file paths, audio `ByteStream` objects or public HTTPS URLs. Keep sync and async inputs identical. Return documents per file or timed segment. Preserve language, file, job and speaker metadata. Reject partial failures before indexing. |
| `converters/gnani/realtime.py` | `GnaniRealtimeTranscriber` accepts WAV, PCM bytes or async PCM chunks. Pace 1,024-byte frames, flush with silence, close on cancellation and emit one document per utterance. |
| `generators/gnani/speech.py` | `GnaniSpeechGenerator` returns a `ByteStream` (default WAV) on `audio`. Sync calls use REST or SSE with a callback. Async calls use WebSocket. Callbacks take raw 16-bit mono PCM for WAV and raw output, encoded bytes for MP3, Ogg and G.711. |
| `generators/gnani/chat.py` | `GnaniChatGenerator` uses Haystack's OpenAIChatGenerator message and tool conversion with Gnani's lazy sync and async clients. Preserve `messages`, `replies`, streaming and Agent support. Close clients after use. |

- Prisma v2.5 REST takes an explicit language. Prisma v3.0 supports
  `indic-auto`, language candidates and context hints. Use batch for diarization.
- Timbre voices are model-specific. Defaults are Pranav for v2.5 and Shivani
  for v3.0. Test the final WAV and streamed samples together.
- Evon v3.5 supports one completion per request. Use `tool_choice="required"`
  with a single tool. Check tool calls even when the finish reason is `stop`.
- [Audio indexing](examples/audio_indexing.py) demonstrates transcription into
  a document store. [Audio RAG](examples/audio_rag.py) connects recorded questions,
  BM25 retrieval, Evon and Timbre. Keep both runnable from an installed wheel.

## Development and offline checks

Run from the repository root. Update the lockfile deliberately when changing dependencies.

```bash
uv sync --locked --all-extras --python 3.13
uv pip check
uv run --no-sync ruff format --check .
uv run --no-sync ruff check .
uv run --no-sync pyright
uv run --no-sync pytest -m "not integration" --cov=haystack_integrations
uv build
uv run --no-sync twine check --strict dist/*
```

Add focused regression tests under `tests/unit/`. Mock the SDK boundary and
exercise real Haystack connections and serialization where relevant. Use
`Secret.from_env_var("GNANI_API_KEY")` and resolve only when making a request.
Verify a pipeline can round-trip without embedding a token. Load trusted YAML only.

## Live checks

Live tests spend credits and upload audio. Run them serially with authorized
credentials and shareable speech fixtures. Keep keys, signed URLs, recordings
and service logs out of Git and PRs. Never print environment files or tokens.
Public CI runs offline and needs no Gnani key.

With `GNANI_API_KEY` already exported, point the variables below at two short
English WAVs. The first says “The museum opens on Friday. Tickets are available
at the blue desk.” The second asks “What day does the museum open?”

```bash
export GNANI_TEST_AUDIO=/path/to/notice.wav
export GNANI_TEST_AUDIO_2=/path/to/question.wav
GNANI_LIVE_TESTS=1 uv run --no-sync pytest -v --tb=short
```

The full suite submits two batch jobs, which may take several minutes.
Inspect failures before repeating billable calls. Report skips and distinguish
offline results from live model, transport and end-to-end coverage.
Test a built wheel in a new environment outside this checkout with no editable
install. Check imports come from that environment and run the examples there.

## Delivery

Use focused changes, descriptive branch names and signed-off commits with the
configured Git identity. Check the actual base when merging dependent PRs.
Before a release, verify the exact main commit, CI, version, distribution
contents, README links and clean installation. A development build does not
authorize publication. Publish only when requested. Check the status of
[Haystack proposal #874](https://github.com/deepset-ai/haystack-integrations/issues/874)
before any catalog submission. Wait for maintainer approval for that listing PR.

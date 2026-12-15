# Gnani and Haystack compatibility

These notes describe the upstream interfaces in [Haystack 3.6](https://pypi.org/project/haystack-ai/3.6.0/) and [gnani-vachana 0.12.0](https://pypi.org/project/gnani-vachana/0.12.0/). They do not establish live test coverage.

## Pipeline connections

Haystack connects components by [named, typed inputs and outputs](https://docs.haystack.deepset.ai/docs/custom-components). Use [`Secret.from_env_var("GNANI_API_KEY")`](https://docs.haystack.deepset.ai/docs/secret-management) so serialized pipelines store the variable name only.

- [AssemblyAITranscriber](https://github.com/AssemblyAI/assemblyai-haystack/blob/main/assemblyai_haystack/transcriber.py) takes one `file_path` and returns `transcription` as a list of `Document` objects. Its optional `speaker_labels` output contains one document per utterance with the speaker in `meta`.
- [RemoteWhisperTranscriber](https://docs.haystack.deepset.ai/docs/remotewhispertranscriber) takes a list of paths or binary streams as `sources` and returns `documents`. Check the output name when switching transcribers.
- [ByteStream](https://github.com/deepset-ai/haystack/blob/v3.6.0/haystack/dataclasses/byte_stream.py) carries audio bytes, MIME type and metadata. Its `to_file()` method writes only the bytes.

## Prisma transcription

| Interface | `prisma-v2.5` | `prisma-v3.0` |
| --- | --- | --- |
| [REST](https://docs.gnani.ai/api/STT/speech-to-text) | Default model. Supply one language code. | Select the model explicitly. Use a language code or `indic-auto` for detection. Read `detected_language_code` when present. |
| [Batch](https://docs.gnani.ai/api/STTBatch/Introduction) | Supply up to three codes. The service chooses one language per file and falls back to the first code. | Use `indic-auto` or up to four language hints. Each segment can have its own `language_detected`. |

[REST](https://docs.gnani.ai/api/introduction/capability-matrix) accepts one clip up to 30 seconds. For longer recordings or [speaker labels](https://docs.gnani.ai/api/STT/label-speakers), use batch on either model. Set `diarization=True` in the [batch SDK](https://github.com/Gnani-AI-Mintlify/gnani-vachana/blob/v0.12.0/gnani/stt/batch.py). The optional `speakers` limit (1–8) also enables diarization. Preserve each segment’s text, start, end and speaker ID.

The [SDK’s batch client](https://github.com/Gnani-AI-Mintlify/gnani-vachana/blob/v0.12.0/gnani/stt/batch.py#L407-L426) creates, starts and waits for the job in `transcribe()`. Inline uploads are limited to 10 MiB per audio file. Check each file’s `ok` flag before reading its transcript because `PARTIAL_FAILURE` can return normally.

## Timbre synthesis

Choose a [voice matching the model](https://docs.gnani.ai/api/TTS/available-voices), such as `Pranav` for `timbre-v2.5` or `Shivani` for `timbre-v3.0`. Only v3.0 supports [expressive audio tags](https://docs.gnani.ai/api/introduction/capability-matrix). The [Python SDK](https://github.com/Gnani-AI-Mintlify/gnani-vachana/blob/v0.12.0/gnani/tts/client.py) requires numeric speeds. Use 0.85–1.15 for v2.5. For v3.0 the service rounds values within 0.8–1.2 to 0.8, 1.0 or 1.2.

[REST](https://docs.gnani.ai/api/TTS/tts-inference) returns binary audio in the requested container. [SSE](https://docs.gnani.ai/api/TTS/tts-sse) and [WebSocket](https://docs.gnani.ai/api/TTS/tts-websocket) deliver base64 audio chunks followed by a completion event. For linear PCM in WAV, the [SDK’s SSE iterator](https://github.com/Gnani-AI-Mintlify/gnani-vachana/blob/v0.12.0/gnani/tts/client.py#L593-L642) strips chunk headers. Use [`GnaniTTSStreamClient.synthesize()`](https://github.com/Gnani-AI-Mintlify/gnani-vachana/blob/v0.12.0/gnani/tts/client.py#L830-L864) to assemble one playable WAV file.

## Evon chat and agents

Set [OpenAIChatGenerator](https://docs.haystack.deepset.ai/docs/openaichatgenerator) to `api_base_url="https://api.vachana.ai/v1"` and `model="evon-v3.5"` with the Gnani key. [Evon](https://docs.gnani.ai/api/LLM/openai-compatibility) accepts text through Chat Completions only, with `n=1`. Set `reasoning_effort="none"` in `generation_kwargs` to disable thinking for low-latency replies.

- [Haystack’s generator](https://github.com/deepset-ai/haystack/blob/v3.6.0/haystack/components/generators/chat/openai.py#L364-L453) accepts `messages` and returns `replies` as a list of `ChatMessage` objects. A `streaming_callback` receives intermediate chunks. Only forward answer text to synthesis. [Evon streams](https://docs.gnani.ai/api/LLM/streaming) reasoning separately and may send a final usage chunk with no choices.
- Pass the generator and tools to [Agent](https://docs.haystack.deepset.ai/docs/agent). Its `messages` output includes tool exchanges and `last_message` holds the final turn. [Evon’s tool rules](https://docs.gnani.ai/api/LLM/openai-compatibility) allow `tool_choice="required"` with exactly one tool. With multiple tools, use `auto` or name a function. Check `tool_calls` even when the finish reason is `stop`.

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
| [WebSocket](https://docs.gnani.ai/api/STT/stt-websocket) | One explicit language. Native digits with `transcription_format="transcribe"` for English or Hindi. | `indic-auto` accepts two to four language candidates. Pass `keywords` for terms. Language detection is per utterance. |
| [Batch](https://docs.gnani.ai/api/STTBatch/Introduction) | Supply up to three codes. The service chooses one language per file and falls back to the first code. | Use `indic-auto` or up to four language hints. Each segment can have its own `language_detected`. |

[REST](https://docs.gnani.ai/api/introduction/capability-matrix) accepts one clip up to 30 seconds. For longer recordings or [speaker labels](https://docs.gnani.ai/api/STT/label-speakers), use batch on either model. Set `diarization=True` in the [batch SDK](https://github.com/Gnani-AI-Mintlify/gnani-vachana/blob/v0.12.0/gnani/stt/batch.py). The optional `speakers` limit (1–8) also enables diarization. Preserve each segment’s text, start, end and speaker ID.

The [SDK’s batch client](https://github.com/Gnani-AI-Mintlify/gnani-vachana/blob/v0.12.0/gnani/stt/batch.py#L407-L426) creates, starts and waits for the job in `transcribe()`. Inline uploads are limited to 10 MiB per audio file. Check each file’s `ok` flag before reading its transcript because `PARTIAL_FAILURE` can return normally.

### Batch options

The [batch SDK](https://docs.gnani.ai/python-sdk/speech-to-text-batch) handles
uploads, polling and downloads. Configure `denoise` and `multi_channel` on
the component. With v3.0, choose `transcription_format` from `verbatim`,
`transcribe` or `codemix`. For each job, supply `keywords` and/or `topic`
(30–1,600 characters), or `speaker_names` alone. For v2.5, use `bias_words`
and `bias_score`. Pass `callback_url` at runtime to keep it out of saved
pipeline configuration. Cancelling local polling can leave a remote job running.

### Realtime input and SDK limits

`GnaniRealtimeTranscriber` sends 1,024-byte frames at the audio sample rate.
It pads the last frame with silence and adds trailing silence for voice activity
detection. It waits up to ten more seconds for pending speech within the total
session timeout. Set `vad_threshold`, `min_silence_ms`, `min_speech_ms`,
`min_segment_ms`, `max_speech_s` and `idle_timeout_sec` when constructing the
component. The SDK checks their ranges. The callback and return list use the
same documents. Metadata includes the model, configured and detected language,
segment ID and index, utterance ID, duration and latency.

The [0.12 SDK](https://docs.gnani.ai/python-sdk/speech-to-text) exposes no
`commit` or `update_settings` control frames. Start a new session to change
languages. Use REST for `topic`, `previous_text` and `speaker_names` together.
The REST and realtime clients omit substitution maps and v2.5 word boosting.

## Timbre synthesis

Choose a [voice matching the model](https://docs.gnani.ai/api/TTS/available-voices), such as `Pranav` for `timbre-v2.5` or `Shivani` for `timbre-v3.0`. Only v3.0 supports [expressive audio tags](https://docs.gnani.ai/api/introduction/capability-matrix). The [Python SDK](https://github.com/Gnani-AI-Mintlify/gnani-vachana/blob/v0.12.0/gnani/tts/client.py) requires numeric speeds. Use 0.85–1.15 for v2.5. For v3.0 the service rounds values within 0.8–1.2 to 0.8, 1.0 or 1.2.

[REST](https://docs.gnani.ai/api/TTS/tts-inference) returns binary audio in the requested container. [SSE](https://docs.gnani.ai/api/TTS/tts-sse) and [WebSocket](https://docs.gnani.ai/api/TTS/tts-websocket) deliver base64 audio chunks followed by a completion event. For linear PCM in WAV, the [SDK’s SSE iterator](https://github.com/Gnani-AI-Mintlify/gnani-vachana/blob/v0.12.0/gnani/tts/client.py#L593-L642) strips chunk headers. Use [`GnaniTTSStreamClient.synthesize()`](https://github.com/Gnani-AI-Mintlify/gnani-vachana/blob/v0.12.0/gnani/tts/client.py#L830-L864) to assemble one playable WAV file.

The [audio format](https://docs.gnani.ai/api/TTS/audio-formats) is selected
with `audio_format`. Only MP3 takes `bitrate`. For MP3 and Ogg, read
`requested_sample_rate` from the metadata and inspect the encoded file for the
actual rate. The other formats expose `sample_rate`. The SDK supports numeric
speeds and the ten language codes or `auto`. The API's `hi-en` option and named
speeds are unavailable through this SDK. Each request accepts up to 2,048
characters. The WebSocket path verifies the completion event before returning.

## Evon chat and agents

Set [OpenAIChatGenerator](https://docs.haystack.deepset.ai/docs/openaichatgenerator) to `api_base_url="https://api.vachana.ai/v1"` and `model="evon-v3.5"` with the Gnani key. [Evon](https://docs.gnani.ai/api/LLM/openai-compatibility) accepts text through Chat Completions only, with `n=1`. Set `reasoning_effort="none"` in `generation_kwargs` to disable thinking for low-latency replies.

- [Haystack’s generator](https://github.com/deepset-ai/haystack/blob/v3.6.0/haystack/components/generators/chat/openai.py#L364-L453) accepts `messages` and returns `replies` as a list of `ChatMessage` objects. A `streaming_callback` receives intermediate chunks. Only forward answer text to synthesis. [Evon streams](https://docs.gnani.ai/api/LLM/streaming) reasoning separately and may send a final usage chunk with no choices.
- Pass the generator and tools to [Agent](https://docs.haystack.deepset.ai/docs/agent). Its `messages` output includes tool exchanges and `last_message` holds the final turn. [Evon’s tool rules](https://docs.gnani.ai/api/LLM/openai-compatibility) allow `tool_choice="required"` with exactly one tool. With multiple tools, use `auto` or name a function. Check `tool_calls` even when the finish reason is `stop`.

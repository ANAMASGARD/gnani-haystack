import asyncio
import wave
from collections.abc import AsyncIterable, AsyncIterator, Callable
from io import BytesIO
from math import ceil

from haystack import Document, component
from haystack.dataclasses import ByteStream
from haystack.utils import Secret

from gnani.stt import (
    STREAM_CHUNK_BYTES,
    STREAM_CHUNK_SAMPLES,
    GnaniSTTStreamClient,
    StreamError,
    StreamErrorEvent,
    StreamProcessingEvent,
    StreamTranscriptEvent,
)

AudioSource = ByteStream | bytes | AsyncIterable[bytes]


def _pcm(audio: ByteStream, sample_rate: int) -> bytes:
    if audio.mime_type == "audio/pcm":
        if audio.meta.get("sample_rate", sample_rate) != sample_rate:
            raise ValueError("PCM sample rate does not match the transcriber")
        return audio.data
    try:
        with wave.open(BytesIO(audio.data), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, sample_rate):
                raise ValueError(f"Expected mono 16-bit WAV at {sample_rate} Hz")
            pcm = wav.readframes(wav.getnframes())
            if len(pcm) != wav.getnframes() * 2:
                raise ValueError("Truncated WAV audio")
            return pcm
    except (wave.Error, EOFError) as exc:
        raise ValueError("Expected a WAV or audio/pcm ByteStream") from exc


async def _frames(source: bytes | AsyncIterable[bytes]) -> AsyncIterator[bytes]:
    """Reframe arbitrary input chunks without buffering the entire live stream."""
    if isinstance(source, bytes):
        for offset in range(0, len(source), STREAM_CHUNK_BYTES):
            yield source[offset : offset + STREAM_CHUNK_BYTES].ljust(STREAM_CHUNK_BYTES, b"\0")
        return

    tail = b""
    async for chunk in source:
        data = tail + chunk
        end = len(data) - len(data) % STREAM_CHUNK_BYTES
        for offset in range(0, end, STREAM_CHUNK_BYTES):
            yield data[offset : offset + STREAM_CHUNK_BYTES]
        tail = data[end:]
    if len(tail) % 2:
        raise ValueError("Incomplete 16-bit PCM sample")
    if tail:
        yield tail.ljust(STREAM_CHUNK_BYTES, b"\0")


@component
class GnaniRealtimeTranscriber:
    """Stream mono 16-bit PCM to Prisma and return one document per utterance.

    Pass a WAV ByteStream, raw little-endian PCM bytes, or an async iterable
    of PCM chunks. The optional synchronous callback gets each final document
    as it arrives. The total timeout includes connection and audio playback.
    """

    def __init__(
        self,
        *,
        api_key: Secret | None = None,
        model: str = "prisma-v3.0",
        language_code: str = "en-IN",
        sample_rate: int = 16000,
        transcription_format: str = "verbatim",
        itn_native_numerals: bool = False,
        vad_threshold: float | None = None,
        min_silence_ms: int | None = None,
        min_speech_ms: int | None = None,
        min_segment_ms: int | None = None,
        max_speech_s: float | None = None,
        idle_timeout_sec: int | None = None,
        base_url: str = "https://api.vachana.ai",
        timeout: float = 900,
    ) -> None:
        if model not in ("prisma-v2.5", "prisma-v3.0"):
            raise ValueError("Expected prisma-v2.5 or prisma-v3.0")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.api_key = api_key if api_key is not None else Secret.from_env_var("GNANI_API_KEY")
        self.model = model
        self.language_code = language_code
        self.sample_rate = sample_rate
        self.transcription_format = transcription_format
        self.itn_native_numerals = itn_native_numerals
        self.vad_threshold = vad_threshold
        self.min_silence_ms = min_silence_ms
        self.min_speech_ms = min_speech_ms
        self.min_segment_ms = min_segment_ms
        self.max_speech_s = max_speech_s
        self.idle_timeout_sec = idle_timeout_sec
        self.base_url = base_url
        self.timeout = timeout

    @component.output_types(transcription=list[Document])
    def run(
        self,
        audio: AudioSource,
        *,
        streaming_callback: Callable[[Document], None] | None = None,
        language_candidates: list[str] | None = None,
        keywords: list[str] | None = None,
    ) -> dict[str, list[Document]]:
        """Run synchronously. In an event loop, await run_async instead."""
        return asyncio.run(
            self.run_async(
                audio,
                streaming_callback=streaming_callback,
                language_candidates=language_candidates,
                keywords=keywords,
            )
        )

    @component.output_types(transcription=list[Document])
    async def run_async(
        self,
        audio: AudioSource,
        *,
        streaming_callback: Callable[[Document], None] | None = None,
        language_candidates: list[str] | None = None,
        keywords: list[str] | None = None,
    ) -> dict[str, list[Document]]:
        """Send and receive concurrently, cancelling both on failure."""
        source = _pcm(audio, self.sample_rate) if isinstance(audio, ByteStream) else audio
        if isinstance(source, bytes) and (not source or len(source) % 2):
            raise ValueError("Expected non-empty 16-bit PCM audio")
        client = GnaniSTTStreamClient(
            api_key=self.api_key.resolve_value(),
            model=self.model,
            language_code=self.language_code,
            sample_rate=self.sample_rate,
            format=self.transcription_format,
            itn_native_numerals=self.itn_native_numerals,
            language_candidates=language_candidates,
            keywords=keywords,
            vad_threshold=self.vad_threshold,
            min_silence_ms=self.min_silence_ms,
            min_speech_ms=self.min_speech_ms,
            min_segment_ms=self.min_segment_ms,
            max_speech_s=self.max_speech_s,
            idle_timeout_sec=self.idle_timeout_sec,
            base_url=self.base_url,
        )
        documents: list[Document] = []
        idle = asyncio.Event()
        idle.set()

        async def receive() -> None:
            # A new utterance can start while the previous one is still processing.
            pending: set[str] = set()
            async for event in client.events():
                if isinstance(event, StreamErrorEvent):
                    raise StreamError(event.message, event.timestamp)
                if isinstance(event, StreamProcessingEvent):
                    if utterance := event.raw.get("utterance_id"):
                        pending.add(utterance)
                    idle.clear()
                elif isinstance(event, StreamTranscriptEvent):
                    pending.discard(event.raw.get("utterance_id", ""))
                    if not pending:
                        idle.set()
                    if not event.text.strip():
                        continue
                    doc = self._document(event)
                    documents.append(doc)
                    if streaming_callback is not None:
                        streaming_callback(doc)
            raise RuntimeError("Prisma disconnected before transcription finished")

        async with asyncio.timeout(self.timeout):
            try:
                await client.connect()
                sender = asyncio.create_task(self._send(client, source, idle))
                receiver = asyncio.create_task(receive())
                try:
                    done, _ = await asyncio.wait(
                        [sender, receiver], return_when=asyncio.FIRST_COMPLETED
                    )
                    for task in done:
                        task.result()
                finally:
                    sender.cancel()
                    receiver.cancel()
                    await asyncio.gather(sender, receiver, return_exceptions=True)
            finally:
                await client.close()

        if not documents:
            raise RuntimeError("Prisma returned no transcript. Check the recording and language.")
        return {"transcription": documents}

    async def _send(
        self,
        client: GnaniSTTStreamClient,
        source: bytes | AsyncIterable[bytes],
        idle: asyncio.Event,
    ) -> None:
        interval = STREAM_CHUNK_SAMPLES / self.sample_rate
        loop = asyncio.get_running_loop()
        deadline = loop.time()
        sent = False
        async for frame in _frames(source):
            await asyncio.sleep(max(0, deadline - loop.time()))
            deadline = loop.time() + interval
            await client.send_audio(frame)
            sent = True
        if not sent:
            raise ValueError("Expected non-empty 16-bit PCM audio")

        # The SDK has no commit frame. Let voice activity detection finish the last utterance.
        silence = (self.min_silence_ms or 500) / 1000 + 0.5
        for _ in range(ceil(silence / interval)):
            await asyncio.sleep(interval)
            await client.send_audio(bytes(STREAM_CHUNK_BYTES))
        await asyncio.wait_for(idle.wait(), timeout=10)

    def _document(self, event: StreamTranscriptEvent) -> Document:
        return Document(
            content=event.text,
            meta={
                "provider": "gnani",
                "model": self.model,
                "language_code": self.language_code,
                "detected_language_code": event.detected_language_code,
                "segment_id": event.segment_id,
                "utterance_id": event.raw.get("utterance_id"),
                "segment_index": event.segment_index,
                "audio_duration_ms": event.audio_duration_ms,
                "latency_ms": event.latency,
            },
        )

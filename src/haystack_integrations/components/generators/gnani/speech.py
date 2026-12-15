import asyncio
import wave
from collections.abc import Callable
from io import BytesIO
from typing import Any

from haystack import component
from haystack.dataclasses import ByteStream
from haystack.utils import Secret

from gnani.tts import (
    AudioConfig,
    GnaniTTSClient,
    GnaniTTSRealtimeClient,
    GnaniTTSStreamClient,
    TTSAudioChunkEvent,
    TTSCompletedEvent,
)

_MIME_TYPES = {
    "wav": "audio/wav",
    "raw": "audio/pcm",
    "mp3": "audio/mpeg",
    "ogg": "audio/ogg",
    "mulaw": "audio/basic",
    "alaw": "audio/alaw",
}


@component
class GnaniSpeechGenerator:
    """Synthesize speech with Timbre into a Haystack ByteStream.

    For WAV and raw output the callback receives mono 16-bit PCM bytes.
    Other formats deliver encoded chunks. Both methods return the complete audio.
    """

    def __init__(
        self,
        *,
        api_key: Secret | None = None,
        model: str = "timbre-v3.0",
        voice: str | None = None,
        language: str | None = None,
        speed: float | None = None,
        sample_rate: int = 16000,
        audio_format: str = "wav",
        bitrate: str | None = None,
        base_url: str = "https://api.vachana.ai",
        timeout: int = 60,
    ) -> None:
        if model not in ("timbre-v2.5", "timbre-v3.0"):
            raise ValueError("Expected timbre-v2.5 or timbre-v3.0")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.api_key = api_key if api_key is not None else Secret.from_env_var("GNANI_API_KEY")
        self.model = model
        self.voice = voice or ("Shivani" if model == "timbre-v3.0" else "Pranav")
        self.language = language
        self.speed = speed
        if audio_format not in _MIME_TYPES:
            raise ValueError(f"Expected audio_format in {', '.join(_MIME_TYPES)}")
        if bitrate is not None and audio_format != "mp3":
            raise ValueError("bitrate is only available for mp3")
        self.audio_format = audio_format
        self.bitrate = bitrate
        self.sample_rate = 8000 if audio_format in ("mulaw", "alaw") else sample_rate
        self.base_url = base_url
        self.timeout = timeout

    def _request(self, text: str) -> dict[str, Any]:
        if not text.strip():
            raise ValueError("Speech synthesis requires non-empty text")
        if len(text) > 2048:
            raise ValueError("Timbre accepts up to 2048 characters per request")
        return {
            "text": text,
            "model": self.model,
            "voice": self.voice,
            "language": self.language,
            "speed": self.speed,
            "audio_config": AudioConfig(
                sample_rate=self.sample_rate,
                container=self.audio_format,
                bitrate=self.bitrate,
            ),
        }

    @component.output_types(audio=ByteStream)
    def run(
        self, text: str, streaming_callback: Callable[[bytes], None] | None = None
    ) -> dict[str, ByteStream]:
        """Use REST for complete audio or SSE when a callback is supplied."""
        request = self._request(text)
        key = self.api_key.resolve_value()
        if streaming_callback is None:
            client = GnaniTTSClient(key, base_url=self.base_url, timeout=self.timeout)
            return self._output(client.synthesize(**request))

        stream = GnaniTTSStreamClient(key, base_url=self.base_url, timeout=self.timeout)
        audio = bytearray()
        for chunk in stream.synthesize_stream(**request):
            streaming_callback(chunk)
            audio.extend(chunk)
        return self._from_chunks(audio)

    @component.output_types(audio=ByteStream)
    async def run_async(
        self, text: str, streaming_callback: Callable[[bytes], None] | None = None
    ) -> dict[str, ByteStream]:
        """Stream over WebSocket with a total timeout in seconds."""
        request = self._request(text)
        client = GnaniTTSRealtimeClient(self.api_key.resolve_value(), base_url=self.base_url)
        audio = bytearray()
        async with asyncio.timeout(self.timeout):
            completed = False
            async for event in client.synthesize_events(**request):
                if isinstance(event, TTSAudioChunkEvent):
                    if streaming_callback is not None:
                        streaming_callback(event.data)
                    audio.extend(event.data)
                elif isinstance(event, TTSCompletedEvent):
                    completed = True
        if not completed:
            raise RuntimeError("Timbre disconnected before synthesis finished")
        return self._from_chunks(audio)

    def _from_chunks(self, audio: bytearray) -> dict[str, ByteStream]:
        # The SDK removes WAV headers. Compressed chunks must stay encoded.
        if self.audio_format != "wav":
            return self._output(bytes(audio))
        if not audio or len(audio) % 2:
            raise RuntimeError("Timbre returned empty or incomplete PCM audio")
        buffer = BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setparams((1, 2, self.sample_rate, 0, "NONE", "not compressed"))
            wav.writeframes(audio)
        return self._output(buffer.getvalue())

    def _output(self, audio: bytes) -> dict[str, ByteStream]:
        meta = {"model": self.model, "voice": self.voice, "audio_format": self.audio_format}
        if self.audio_format == "wav":
            try:
                with wave.open(BytesIO(audio), "rb") as wav:
                    if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (
                        1,
                        2,
                        self.sample_rate,
                    ):
                        raise RuntimeError("Timbre returned unexpected WAV parameters")
                    if (
                        not wav.getnframes()
                        or len(wav.readframes(wav.getnframes())) != wav.getnframes() * 2
                    ):
                        raise RuntimeError("Timbre returned empty or incomplete WAV audio")
            except (wave.Error, EOFError) as exc:
                raise RuntimeError("Timbre returned invalid WAV audio") from exc
        elif not audio or (self.audio_format == "raw" and len(audio) % 2):
            raise RuntimeError("Timbre returned empty or incomplete audio")
        # Compressed audio may be resampled by the encoder.
        rate = "requested_sample_rate" if self.audio_format in ("mp3", "ogg") else "sample_rate"
        return {
            "audio": ByteStream(
                data=audio,
                mime_type=_MIME_TYPES[self.audio_format],
                meta={**meta, rate: self.sample_rate},
            )
        }

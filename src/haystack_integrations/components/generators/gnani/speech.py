import asyncio
import wave
from collections.abc import Callable
from io import BytesIO
from typing import Any

from haystack import component
from haystack.dataclasses import ByteStream
from haystack.utils import Secret

from gnani.tts import AudioConfig, GnaniTTSClient, GnaniTTSRealtimeClient, GnaniTTSStreamClient


@component
class GnaniSpeechGenerator:
    """Synthesize a mono 16-bit WAV with Timbre.

    The optional callback receives raw PCM bytes at the requested sample rate
    and should return quickly. Both methods also return the complete WAV.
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
        self.sample_rate = sample_rate
        self.base_url = base_url
        self.timeout = timeout

    def _request(self, text: str) -> dict[str, Any]:
        if not text.strip():
            raise ValueError("Speech synthesis requires non-empty text")
        return {
            "text": text,
            "model": self.model,
            "voice": self.voice,
            "language": self.language,
            "speed": self.speed,
            "audio_config": AudioConfig(sample_rate=self.sample_rate),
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
        pcm = bytearray()
        for chunk in stream.synthesize_stream(**request):
            streaming_callback(chunk)
            pcm.extend(chunk)
        return self._from_pcm(pcm)

    @component.output_types(audio=ByteStream)
    async def run_async(
        self, text: str, streaming_callback: Callable[[bytes], None] | None = None
    ) -> dict[str, ByteStream]:
        """Stream over WebSocket with a total timeout in seconds."""
        request = self._request(text)
        client = GnaniTTSRealtimeClient(self.api_key.resolve_value(), base_url=self.base_url)
        pcm = bytearray()
        async with asyncio.timeout(self.timeout):
            async for chunk in client.synthesize(**request):
                if streaming_callback is not None:
                    streaming_callback(chunk)
                pcm.extend(chunk)
        return self._from_pcm(pcm)

    def _from_pcm(self, pcm: bytearray) -> dict[str, ByteStream]:
        if not pcm or len(pcm) % 2:
            raise RuntimeError("Timbre returned empty or incomplete PCM audio")
        buffer = BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setparams((1, 2, self.sample_rate, 0, "NONE", "not compressed"))
            wav.writeframes(pcm)
        return self._output(buffer.getvalue())

    def _output(self, audio: bytes) -> dict[str, ByteStream]:
        if not audio.startswith(b"RIFF") or audio[8:12] != b"WAVE" or len(audio) <= 44:
            raise RuntimeError("Timbre returned invalid WAV audio")
        meta = {"model": self.model, "voice": self.voice, "sample_rate": self.sample_rate}
        return {"audio": ByteStream(data=audio, mime_type="audio/wav", meta=meta)}

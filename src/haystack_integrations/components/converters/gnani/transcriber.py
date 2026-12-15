from typing import Any, Self

from haystack import Document, component, default_from_dict, default_to_dict
from haystack.dataclasses import ByteStream
from haystack.utils import Secret

from gnani.stt import GnaniSTTClient

from ._audio import audio_filename


@component
class GnaniTranscriber:
    """Transcribe audio into Haystack documents using Gnani Prisma."""

    def __init__(
        self,
        api_key: Secret | None = None,
        model: str = "prisma-v3.0",
        language_code: str = "en-IN",
        transcription_format: str = "verbatim",
        base_url: str = "https://api.vachana.ai",
        timeout: int = 60,
    ) -> None:
        self.api_key = api_key if api_key is not None else Secret.from_env_var("GNANI_API_KEY")
        if model not in ("prisma-v2.5", "prisma-v3.0"):
            raise ValueError("Expected prisma-v2.5 or prisma-v3.0")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.model = model
        self.language_code = language_code
        self.transcription_format = transcription_format
        self.base_url = base_url
        self.timeout = timeout

    @component.output_types(transcription=list[Document])
    def run(
        self,
        file_path: str | ByteStream,
        *,
        language_candidates: list[str] | None = None,
        keywords: list[str] | None = None,
        topic: str | None = None,
        previous_text: str | None = None,
        speaker_names: list[str] | None = None,
        itn_native_numerals: bool = False,
    ) -> dict[str, list[Document]]:
        """Transcribe a local audio file or a ByteStream with an audio MIME type.

        Prisma v3 accepts language candidates and context hints. Native
        numeral formatting applies to v2.5 in transcribe mode.
        """

        api_key = self.api_key.resolve_value()

        if not api_key:
            raise ValueError("GNANI_API_KEY is required.")

        client = GnaniSTTClient(
            api_key=api_key,
            base_url=self.base_url,
            timeout=self.timeout,
        )

        options: dict[str, Any] = {
            "language_code": self.language_code,
            "model": self.model,
            "format": self.transcription_format,
            "language_candidates": language_candidates,
            "keywords": keywords,
            "topic": topic,
            "previous_text": previous_text,
            "speaker_names": speaker_names,
            "itn_native_numerals": itn_native_numerals,
        }
        if isinstance(file_path, ByteStream):
            result = client.transcribe_bytes(
                file_path.data, filename=audio_filename(file_path), **options
            )
        else:
            result = client.transcribe(file_path, **options)

        if result.get("success") is False:
            raise RuntimeError("Gnani transcription failed.")

        if result.get("truncated"):
            raise ValueError("Prisma truncated the clip. Use batch for recordings over 30 seconds.")

        transcript = result.get("transcript")

        if not isinstance(transcript, str) or not transcript.strip():
            raise RuntimeError("Prisma returned no transcript. Check the recording and language.")

        metadata = {
            "provider": "gnani",
            "model": result.get("model") or self.model,
            "language_code": self.language_code,
            "request_id": result.get("request_id"),
            "detected_language_code": result.get("detected_language_code"),
        }

        document = Document(
            content=transcript,
            meta=metadata,
        )

        return {"transcription": [document]}

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration without exposing API credentials."""

        return default_to_dict(
            self,
            api_key=self.api_key.to_dict(),
            model=self.model,
            language_code=self.language_code,
            transcription_format=self.transcription_format,
            base_url=self.base_url,
            timeout=self.timeout,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """Restore a serialized component."""

        return default_from_dict(cls, data)

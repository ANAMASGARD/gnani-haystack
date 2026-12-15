from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from haystack import Document, component
from haystack.dataclasses import ByteStream
from haystack.utils import Secret

from gnani.stt import (
    AsyncBatchFile,
    AsyncBatchResult,
    AsyncGnaniSTTBatchClient,
    BatchFile,
    BatchResult,
    GnaniSTTBatchClient,
)

from ._audio import audio_filename

Recordings = list[str] | list[ByteStream]


@component
class GnaniBatchTranscriber:
    """Submit recordings as a single Prisma job and wait for all transcripts.

    Use local paths, ByteStreams or public HTTPS URLs in a job. Set diarization to return
    separate documents per speaker turn, or split_segments for timestamps alone.
    The job timeout excludes upload time.
    """

    def __init__(
        self,
        *,
        api_key: Secret | None = None,
        model: str = "prisma-v3.0",
        language_code: str = "en-IN",
        diarization: bool = False,
        speakers: int | None = None,
        split_segments: bool = False,
        transcription_format: str | None = None,
        denoise: bool = False,
        multi_channel: bool = False,
        base_url: str = "https://api.vachana.ai",
        timeout: int = 60,
        job_timeout: float = 1800,
    ) -> None:
        if model not in ("prisma-v2.5", "prisma-v3.0"):
            raise ValueError("Expected prisma-v2.5 or prisma-v3.0")
        if timeout <= 0 or job_timeout <= 0:
            raise ValueError("Timeouts must be positive")
        self.api_key = api_key if api_key is not None else Secret.from_env_var("GNANI_API_KEY")
        self.model = model
        self.language_code = language_code
        self.diarization = diarization or speakers is not None
        self.speakers = speakers
        self.split_segments = split_segments
        self.transcription_format = transcription_format
        self.denoise = denoise
        self.multi_channel = multi_channel
        self.base_url = base_url
        self.timeout = timeout
        self.job_timeout = job_timeout

    @component.output_types(transcription=list[Document])
    def run(
        self,
        files: Recordings,
        *,
        keywords: list[str] | None = None,
        topic: str | None = None,
        speaker_names: list[str] | None = None,
        bias_words: list[str] | None = None,
        bias_score: float | None = None,
        callback_url: str | None = None,
    ) -> dict[str, list[Document]]:
        """Return every transcript or raise if any file failed."""
        client = GnaniSTTBatchClient(
            api_key=self.api_key.resolve_value(), base_url=self.base_url, timeout=self.timeout
        )
        result = client.transcribe(
            self._inputs(files),
            **self._options(),
            keywords=keywords,
            topic=topic,
            speaker_names=speaker_names,
            bias_words=bias_words,
            bias_score=bias_score,
            callback_url=callback_url,
        )
        return self._output(result)

    @component.output_types(transcription=list[Document])
    async def run_async(
        self,
        files: Recordings,
        *,
        keywords: list[str] | None = None,
        topic: str | None = None,
        speaker_names: list[str] | None = None,
        bias_words: list[str] | None = None,
        bias_score: float | None = None,
        callback_url: str | None = None,
    ) -> dict[str, list[Document]]:
        """Use the SDK's async polling and concurrent transcript downloads."""
        client = AsyncGnaniSTTBatchClient(
            api_key=self.api_key.resolve_value(), base_url=self.base_url, timeout=self.timeout
        )
        result = await client.transcribe(
            self._inputs(files),
            **self._options(),
            keywords=keywords,
            topic=topic,
            speaker_names=speaker_names,
            bias_words=bias_words,
            bias_score=bias_score,
            callback_url=callback_url,
        )
        return self._output(result)

    @staticmethod
    def _inputs(files: Recordings) -> list[str | tuple[str, bytes]]:
        if not files or isinstance(files, str):
            raise ValueError("Provide a list of recordings")
        return [
            (audio_filename(file, f"audio_{i}"), file.data)
            if isinstance(file, ByteStream)
            else file
            for i, file in enumerate(files)
        ]

    def _options(self) -> dict[str, Any]:
        return {
            "language_code": self.language_code,
            "model": self.model,
            "diarization": self.diarization,
            "speakers": self.speakers,
            "format": self.transcription_format,
            "denoise": self.denoise,
            "multi_channel": self.multi_channel,
            "timeout": self.job_timeout,
            "progress": False,
        }

    def _output(self, result: BatchResult | AsyncBatchResult) -> dict[str, list[Document]]:
        if result.job.status != "COMPLETED" or not result or result.failed:
            raise RuntimeError(f"Incomplete Prisma batch job {result.job.id} ({result.job.status})")

        documents = []
        for file in result:
            documents.extend(self._documents(file, result.job.id))
        return {"transcription": documents}

    def _documents(self, file: BatchFile | AsyncBatchFile, job_id: str) -> list[Document]:
        # Never persist the query string of a signed recording URL.
        meta = {
            "provider": "gnani",
            "model": self.model,
            "job_id": job_id,
            "file_id": file.file_id,
            "file_name": Path(urlsplit(file.name).path).name,
            "duration_seconds": file.duration,
            "language_code": file.language or self.language_code,
        }
        if not file.text.strip():
            raise RuntimeError(f"No transcript for Prisma file {file.file_id}")
        if not (self.diarization or self.split_segments):
            return [Document(content=file.text, meta=meta)]

        segments = [segment for segment in file.segments if segment.text.strip()]
        if not segments:
            raise RuntimeError(f"No segments for Prisma file {file.file_id}")
        return [
            Document(
                content=segment.text,
                meta={
                    **meta,
                    "start_time": segment.start,
                    "end_time": segment.end,
                    "speaker_id": segment.speaker,
                    "language_code": segment.language or meta["language_code"],
                },
            )
            for segment in segments
        ]

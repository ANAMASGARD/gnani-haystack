from pathlib import Path
from urllib.parse import urlsplit

from haystack import Document, component
from haystack.utils import Secret

from gnani.stt import BatchFile, GnaniSTTBatchClient


@component
class GnaniBatchTranscriber:
    """Submit recordings as a single Prisma job and wait for all transcripts.

    Use local paths or public HTTPS URLs in a job. Set diarization to return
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
        self.base_url = base_url
        self.timeout = timeout
        self.job_timeout = job_timeout

    @component.output_types(transcription=list[Document])
    def run(self, files: list[str]) -> dict[str, list[Document]]:
        """Return every transcript or raise if any file failed."""
        if not files or isinstance(files, str):
            raise ValueError("Provide a list of recordings")
        client = GnaniSTTBatchClient(
            api_key=self.api_key.resolve_value(), base_url=self.base_url, timeout=self.timeout
        )
        result = client.transcribe(
            files,
            language_code=self.language_code,
            model=self.model,
            diarization=self.diarization,
            speakers=self.speakers,
            timeout=self.job_timeout,
            progress=False,
        )
        if result.job.status != "COMPLETED" or not result or result.failed:
            raise RuntimeError(f"Incomplete Prisma batch job {result.job.id} ({result.job.status})")

        documents = []
        for file in result:
            documents.extend(self._documents(file, result.job.id))
        return {"transcription": documents}

    def _documents(self, file: BatchFile, job_id: str) -> list[Document]:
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

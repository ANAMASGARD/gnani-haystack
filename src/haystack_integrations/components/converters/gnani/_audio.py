from haystack.dataclasses import ByteStream

_EXTENSIONS = {
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/ogg": "ogg",
    "audio/flac": "flac",
    "audio/x-flac": "flac",
    "audio/aac": "aac",
    "audio/mp4": "m4a",
    "audio/x-m4a": "m4a",
}


def audio_filename(audio: ByteStream, stem: str = "audio") -> str:
    """Give Prisma a decoder hint without forwarding user filenames or URLs."""
    mime = (audio.mime_type or "audio/wav").partition(";")[0].strip().lower()
    if mime not in _EXTENSIONS:
        raise ValueError(
            f"Unsupported recording MIME type {mime!r}. Use a WAV or encoded audio file."
        )
    return f"{stem}.{_EXTENSIONS[mime]}"

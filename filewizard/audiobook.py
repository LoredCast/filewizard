"""Collects synthesized speech and writes it as WAV, MP3 or an M4B audiobook with chapters."""

import wave
from pathlib import Path
from typing import List, Optional

AUDIO_FORMATS = ("wav", "mp3", "m4b")
CHAPTER_PAUSE_SECONDS = 0.8
MAX_WAV_BYTES = 2 ** 32 - 1024  # sizes in WAV headers are 32-bit


class SpeechRecorder:
    """Appends 16-bit mono PCM to a file and remembers where the chapters start."""

    def __init__(self, pcm_path: Path):
        self.path = pcm_path
        self.sample_rate = 0
        self.chapters: List[tuple] = []  # (title, first sample)
        self.samples = 0
        self._file = open(pcm_path, "wb")

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self._file.close()

    def start_chapter(self, title: str):
        if self.samples:
            self.add(self.sample_rate, bytes(2 * int(CHAPTER_PAUSE_SECONDS * self.sample_rate)))
        self.chapters.append((title, self.samples))

    def add(self, sample_rate: int, pcm: bytes):
        if self.sample_rate and sample_rate != self.sample_rate:
            raise ValueError(f"The speech engine changed its sample rate ({self.sample_rate} to {sample_rate} Hz).")
        self.sample_rate = sample_rate
        self._file.write(pcm)
        self.samples += len(pcm) // 2


def read_wav(source) -> tuple:
    """Returns (sample rate, 16-bit mono PCM) of a WAV file (path or binary file object)."""
    with wave.open(source, "rb") as wav:
        if wav.getsampwidth() != 2 or wav.getnchannels() != 1:
            raise ValueError("The speech engine returned audio that is not 16-bit mono.")
        return wav.getframerate(), wav.readframes(wav.getnframes())


def write_wav(recorder: SpeechRecorder, destination: Path):
    if recorder.samples * 2 > MAX_WAV_BYTES:
        raise ValueError("The recording is too long for a WAV file (4 GB); choose MP3 or M4B instead.")
    with wave.open(str(destination), "wb") as wav, open(recorder.path, "rb") as pcm:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(recorder.sample_rate)
        while block := pcm.read(1024 * 1024):
            wav.writeframes(block)


def _escape(value: str) -> str:
    value = " ".join(value.split())
    return "".join(f"\\{ch}" if ch in "=;#\\" else ch for ch in value)


def ffmetadata(recorder: SpeechRecorder, title: str, author: str) -> str:
    """Title, author and chapter marks in FFmpeg's metadata format."""
    lines = [";FFMETADATA1", f"title={_escape(title)}", f"album={_escape(title)}", "genre=Audiobook"]
    if author:
        lines += [f"artist={_escape(author)}", f"album_artist={_escape(author)}"]
    if len(recorder.chapters) > 1:
        ends = [start for _title, start in recorder.chapters[1:]] + [recorder.samples]
        for (chapter_title, start), end in zip(recorder.chapters, ends):
            lines += ["[CHAPTER]", f"TIMEBASE=1/{recorder.sample_rate}", f"START={start}", f"END={end}",
                      f"title={_escape(chapter_title)}"]
    return "\n".join(lines) + "\n"


def ffmpeg_command(recorder: SpeechRecorder, metadata_path: Path, cover_path: Optional[Path], destination: Path) -> List[str]:
    """Encodes the recording; the format follows from the extension of `destination` (.mp3 or .m4b)."""
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
               "-f", "s16le", "-ar", str(recorder.sample_rate), "-ac", "1", "-i", str(recorder.path),
               "-f", "ffmetadata", "-i", str(metadata_path)]
    if cover_path:
        command += ["-i", str(cover_path)]
    command += ["-map", "0:a", "-map_metadata", "1", "-map_chapters", "1"]
    if cover_path:
        command += ["-map", "2:v:0", "-c:v", "copy", "-disposition:v:0", "attached_pic"]
    if destination.suffix == ".mp3":
        command += ["-c:a", "libmp3lame", "-q:a", "4", "-id3v2_version", "3"]
    else:
        command += ["-c:a", "aac", "-b:a", "64k", "-movflags", "+faststart"]
    return command + [str(destination)]

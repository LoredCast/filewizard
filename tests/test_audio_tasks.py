"""Tests for the text-to-speech and link transcription jobs, with stand-ins for the speech engines."""

import io
import json
import shutil
import subprocess
import sys
import threading
import time
import types
import wave
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi.testclient import TestClient
from test_tts_text import make_epub

from filewizard import tts_engines
from filewizard.security import validate_tts_model_name

BOOK = {
    "toc.xhtml": "<h1>Contents</h1><p>List.</p>",
    "one.xhtml": "<h1>The = Start; #1</h1><p>Hello *world*.</p>",
    "two.xhtml": "<h1>Middle</h1><p>Some text here.</p>",
    "end.xhtml": "<h1>End</h1><p>Bye.</p>",
}


@pytest.fixture
def app(load_app, monkeypatch):
    """The app in local mode, with tasks running right away and a Piper stand-in: 0.01 s of audio per character."""
    app_main, _settings = load_app(local_only=True)
    app_main.load_app_config()
    app_main.APP_CONFIG["webhook_settings"].update({"enabled": True, "allowed_callback_urls": ["https://hooks.example.com"]})
    app_main.Base.metadata.create_all(bind=app_main.engine)
    app_main.spoken = []

    def piper(_voice, _settings):
        def synthesize(text):
            app_main.spoken.append(text)
            return 16000, b"\0\1" * (160 * len(text))
        return synthesize

    monkeypatch.setattr(app_main, "_piper_synthesizer", piper)
    monkeypatch.setattr(app_main, "send_webhook_notification", lambda *a: None)
    monkeypatch.setattr(app_main.huey, "immediate", True)
    return app_main


@pytest.fixture
def client(app):
    return TestClient(app.app)


def submit(client, path, name=None, **options):
    upload_id = f"test-upload-{time.monotonic_ns()}"
    client.post("/upload/chunk", data={"upload_id": upload_id, "chunk_number": 0}, files={"chunk": path.read_bytes()}).raise_for_status()
    return client.post("/upload/finalize", json={
        "upload_id": upload_id, "original_filename": name or path.name, "total_chunks": 1, "task_type": "tts",
        "model_name": "piper/test", **options})


def output_of(client, response):
    assert response.status_code == 202, response.text
    job = client.get(f"/job/{response.json()['id']}").json()
    # The API returns only the file name, not where the server keeps it.
    assert "/" not in (job["processed_filepath"] or "")
    return job, str(sys.modules["main"].PATHS.PROCESSED_DIR / (job["processed_filepath"] or ""))


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_chapters", "-show_format", "-show_streams", "-of", "json", path],
                         capture_output=True, check=True)
    return json.loads(out.stdout)


def test_text_to_wav(app, client, tmp_path):
    text = tmp_path / "note.txt"
    text.write_text("Hello *there*. How are you?", encoding="utf-8")
    job, path = output_of(client, submit(client, text))
    assert job["status"] == "completed", job["error_message"]
    assert app.spoken == ["Hello there. How are you?"]
    with wave.open(path) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getnframes()) == (16000, 1, 160 * len(app.spoken[0]))
    assert not list(app.PATHS.PROCESSED_DIR.glob(".tmp-*")) and not [p for p in app.PATHS.UPLOADS_DIR.iterdir() if p.is_file()]

    output_of(client, submit(client, text, skip_characters="?"))
    assert app.spoken[-1] == "Hello *there*. How are you"


@pytest.mark.skipif(not shutil.which("ffprobe"), reason="needs FFmpeg")
@pytest.mark.parametrize("tts_format", ["m4b", "mp3"])
def test_epub_to_audiobook(app, client, tmp_path, tts_format):
    book = make_epub(tmp_path / "book.epub", BOOK)  # its cover.png is not a real image, so encoding falls back to no cover
    job, path = output_of(client, submit(client, book, tts_format=tts_format, skip_chapters="End"))
    assert job["status"] == "completed", job["error_message"]
    assert path.endswith(f".{tts_format}")
    assert "Read 2 of 4 chapters" in job["result_preview"] and "4. End (skipped)" in job["result_preview"]
    info = probe(path)
    assert [c["tags"]["title"] for c in info["chapters"]] == ["The = Start; #1", "Middle"]
    assert info["format"]["tags"]["title"] == "The Test Book"
    assert info["format"]["tags"]["artist"] == "Ada Writer"
    # Chapter one: two paragraphs in one piece, then the pause between chapters
    assert float(info["chapters"][1]["start_time"]) == pytest.approx(len(app.spoken[0]) * 0.01 + 0.8, abs=0.01)
    assert float(info["format"]["duration"]) == pytest.approx(len("".join(app.spoken)) * 0.01 + 0.8, abs=0.1)


@pytest.mark.skipif(not shutil.which("ffprobe"), reason="needs FFmpeg")
def test_audiobook_keeps_the_cover(app, client, tmp_path, monkeypatch):
    cover = tmp_path / "cover.png"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=red:size=64x64", "-frames:v", "1", str(cover)], check=True)
    monkeypatch.setattr("test_tts_text.PNG", cover.read_bytes())
    _job, path = output_of(client, submit(client, make_epub(tmp_path / "book.epub", BOOK), tts_format="m4b"))
    assert [s["codec_name"] for s in probe(path)["streams"] if s["disposition"]["attached_pic"]] == ["png"]


def test_tts_errors(app, client, tmp_path):
    text = tmp_path / "note.txt"
    text.write_text("Hello.", encoding="utf-8")
    for options in ({"tts_format": "exe"}, {"skip_chapters": "5-2"}, {"skip_characters": "x" * 101}, {"model_name": "phonon/en"},
                    {"model_name": "qwen3/../x"}):
        assert submit(client, text, **options).status_code == 400, options
    job, _path = output_of(client, submit(client, make_epub(tmp_path / "book.epub", BOOK), skip_chapters="1-9"))
    assert job["status"] == "failed" and "nothing left to read" in job["error_message"]


def test_tts_stops_when_cancelled(app, client, tmp_path, monkeypatch):
    def cancelling_engine(_voice, _settings):
        def synthesize(text):
            app.spoken.append(text)
            with app.SessionLocal() as db:
                db.query(app.Job).update({"status": "cancelled"})
                db.commit()
            time.sleep(1.1)  # the task looks at the database once per second
            return 16000, b"\0\0"
        return synthesize

    monkeypatch.setattr(app, "_piper_synthesizer", cancelling_engine)
    text = tmp_path / "long.txt"
    text.write_text("A sentence to read. " * 200, encoding="utf-8")
    job, path = output_of(client, submit(client, text))
    assert job["status"] == "cancelled" and len(app.spoken) == 1
    assert not list(app.PATHS.PROCESSED_DIR.iterdir())


def test_zip_batches_skip_files_without_text(app, client, tmp_path):
    archive = tmp_path / "batch.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("a.md", "# Title\n\nText.")
        zf.writestr("photo.jpg", "x")
    response = submit(client, archive)
    assert response.status_code == 202
    with app.SessionLocal() as db:
        children = db.query(app.Job).filter(app.Job.parent_job_id == response.json()["id"]).all()
        assert [(c.original_filename, c.status) for c in children] == [("a.md", "completed")]


def test_api_accepts_epub(app, client, tmp_path):
    book = make_epub(tmp_path / "book.epub", BOOK)
    client.headers["Authorization"] = "Bearer ignored-in-local-mode"  # HTTPBearer wants the header to be there
    data = {"task_type": "tts", "callback_url": "https://hooks.example.com/x", "model_name": "piper/test", "skip_chapters": "2-3"}
    response = client.post("/api/v1/process", data=data, files={"file": ("book.epub", book.read_bytes())})
    assert response.status_code == 202, response.text
    assert app.spoken == ["End.\n\nBye."]
    assert client.post("/api/v1/process", data=data, files={"file": ("a.exe", b"x")}).status_code == 400


def test_piper_settings_reach_the_engine(load_app, monkeypatch):
    app_main, _ = load_app(local_only=True)

    class Config:
        def __init__(self, length_scale=None, noise_scale=None, noise_w_scale=None):
            self.values = (length_scale, noise_scale, noise_w_scale)

    seen = []

    class Voice:
        config = types.SimpleNamespace(sample_rate=22050)

        def synthesize_wav(self, _text, wav_file, syn_config):
            seen.append(syn_config.values)
            wav_file.writeframes(b"\1\0" * 10)

    monkeypatch.setattr(app_main, "SynthesisConfig", Config)
    monkeypatch.setattr(app_main, "get_piper_voice", lambda *_a: Voice())
    synthesize = app_main._piper_synthesizer("x", {"synthesis_config": {"length_scale": 1.5, "noise_scale": 0.5, "noise_w": 0.8}})
    assert synthesize("Hi") == (22050, b"\1\0" * 10)
    assert seen == [(1.5, 0.5, 0.8)]


# --- Engines ---------------------------------------------------------------------------------------
def test_voice_names():
    for name in ("phonon/en/default", "phonon/en/_6Aslh2Dx-fmn", "phonon/en/-a", "qwen3/English/uncle_fu", "kokoro/en-us/af_bella", "piper/en_US-lessac-medium"):
        assert validate_tts_model_name(name) == name
    for name in ("phonon/en", "qwen3/English/a/b", "phonon/en/../x", "other/en/x", "phonon/-x/a", "phonon/en/a\n", "kokoro/en-us/-x", "qwen3/English/a b"):
        with pytest.raises(ValueError):
            validate_tts_model_name(name)


def test_phonon(monkeypatch):
    np = pytest.importorskip("numpy")
    created = []

    class FakeTTS:
        sample_rate = 24000

        def __init__(self, model=None, lang=None):
            created.append((model, lang))

        def synth(self, text, voice=None):
            self.last = (text, voice)
            return np.array([0.0, 0.5, -2.0], dtype=np.float32)

    fake = types.SimpleNamespace(
        TTS=FakeTTS, DEFAULT_MODEL="hf://x/y", set_num_threads=lambda _n: None,
        catalog_voices=lambda: [{"name": "Zoë", "voice_id": "abc123", "language": "en"}, {"name": "Jean", "voice_id": "j1", "language": "fr"},
                                {"name": "Bad", "voice_id": "../x", "language": "English"}])
    monkeypatch.setitem(sys.modules, "ptts", fake)
    monkeypatch.setattr(tts_engines, "_phonon_models", {})

    voices, complete = tts_engines.list_phonon_voices({})
    assert complete and [v["id"] for v in voices] == ["phonon/en/default", "phonon/en/abc123"]
    voices, _ = tts_engines.list_phonon_voices({"models": {"en": "", "fr": "hf://gradium/phonon-40m-fr", False: ""}})
    assert {v["id"] for v in voices} == {"phonon/en/default", "phonon/fr/default", "phonon/no/default", "phonon/en/abc123", "phonon/fr/j1"}

    synthesize = tts_engines.phonon_synthesizer("en", "default", {})
    assert synthesize("Hi") == (24000, np.array([0, 16383, -32767], dtype="<i2").tobytes())
    tts_engines.phonon_synthesizer("en", "abc123", {})("Hi")
    assert created == [(None, "en")]  # loaded once
    with pytest.raises(ValueError, match="No Phonon model"):
        tts_engines.phonon_synthesizer("de", "default", {})
    with pytest.raises(ValueError, match="Invalid Phonon model"):
        tts_engines.phonon_synthesizer("en", "default", {"models": {"en": "/etc"}})


@pytest.fixture
def speech_server():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.requests.append((self.path, self.headers.get("Authorization"), request))
            buffer = io.BytesIO()
            with wave.open(buffer, "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(24000)
                wav.writeframes(b"\1\0" * 24)
            ok = request["voice"] != "nobody"
            self.send_response(200 if ok else 400)
            self.end_headers()
            self.wfile.write(buffer.getvalue() if ok else b"unknown voice")

        def log_message(self, *_args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.requests = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def test_qwen3(speech_server, monkeypatch):
    monkeypatch.setenv("QWEN3_TTS_API_KEY", "key")
    settings = {"base_url": f"http://127.0.0.1:{speech_server.server_address[1]}/v1/", "model": "qwen", "languages": ["English"], "speakers": ["ryan"]}
    assert [v["id"] for v in tts_engines.list_qwen3_voices(settings)] == ["qwen3/English/ryan"]
    assert tts_engines.qwen3_synthesizer("English", "ryan", settings)("Hello") == (24000, b"\1\0" * 24)
    path, authorization, request = speech_server.requests[0]
    assert (path, authorization) == ("/v1/audio/speech", "Bearer key")
    assert (request["model"], request["input"], request["voice"], request["language"]) == ("qwen", "Hello", "ryan", "English")
    with pytest.raises(RuntimeError, match="HTTP 400: unknown voice"):
        tts_engines.qwen3_synthesizer("English", "nobody", settings)("Hello")
    with pytest.raises(ValueError, match="not configured"):
        tts_engines.qwen3_synthesizer("English", "ryan", {})


# --- Links -----------------------------------------------------------------------------------------
@pytest.fixture
def fake_whisper(app, monkeypatch):
    class Model:
        def transcribe(self, path, **_kwargs):
            with open(path, "rb") as f:
                assert f.read() == b"audio"
            segment = types.SimpleNamespace(start=0.0, end=1.0, text=" Hello from the podcast. ")
            return iter([segment]), types.SimpleNamespace(language="en", language_probability=1.0, duration=1.0)

    monkeypatch.setattr(app, "get_whisper_model", lambda *_a: Model())


def test_transcribe_url(app, client, fake_whisper, monkeypatch):
    def download(_db, job_id, command, **kwargs):
        assert command[-2:] == ["--", "https://example.com/episode"]
        assert "SECRET_KEY" not in kwargs["env"]
        assert kwargs["max_file_bytes"] == app.APP_CONFIG["app_settings"]["max_file_size_bytes"]
        (kwargs["cwd"] / "media.m4a").write_bytes(b"audio")
        (kwargs["cwd"] / "title.txt").write_text("Episode 7: <b>Hi</b>", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(app, "run_cancellable_command", download)
    response = client.post("/api/v1/transcribe-url", json={"url": "https://example.com/episode", "model_size": "tiny", "generate_timestamps": True})
    job, path = output_of(client, response)
    assert response.json()["original_filename"] == "https://example.com/episode"
    assert job["status"] == "completed", job["error_message"]
    assert (job["original_filename"], job["input_filesize"]) == ("Episode 7: <b>Hi<-b>.m4a", 5)
    assert "Hello from the podcast." in open(path, encoding="utf-8").read() and path.endswith(".srt")
    assert not [p for p in app.PATHS.CHUNK_TMP_DIR.iterdir() if p.name.startswith("url_")]
    download = client.get(f"/download/{path.rsplit('/', 1)[1]}")
    assert download.status_code == 200 and "attachment" in download.headers["content-disposition"]


def test_transcribe_url_failures(app, client, monkeypatch):
    for payload in ({"url": "http://127.0.0.1/x"}, {"url": "file:///etc/passwd"}, {"url": "https://example.com/", "model_size": "/etc"},
                    {"url": "https://example.com/", "callback_url": "https://evil.example/"}):
        assert client.post("/api/v1/transcribe-url", json=payload).status_code == 400, payload

    def fail(*_args, **_kwargs):
        raise app.CommandFailed("rc=1", "ERROR: [youtube] Video unavailable")

    monkeypatch.setattr(app, "run_cancellable_command", fail)
    job, _path = output_of(client, client.post("/api/v1/transcribe-url", json={"url": "https://example.com/x"}))
    assert (job["status"], job["error_message"]) == ("failed", "Could not fetch the audio: [youtube] Video unavailable")

    app.APP_CONFIG["url_import_settings"]["enabled"] = False
    assert client.post("/api/v1/transcribe-url", json={"url": "https://example.com/x"}).status_code == 403
    assert "main-url-input" not in client.get("/").text


def test_transcribe_url_passes_the_language_on(app, client, monkeypatch):
    calls = []
    monkeypatch.setattr(app, "run_url_transcription_task", lambda *_a, **kwargs: calls.append(kwargs["language"]))
    for language in ("de", "auto", ""):
        assert client.post("/api/v1/transcribe-url", json={"url": "https://example.com/x", "language": language}).status_code == 202
    assert calls == ["de", None, None]
    assert client.post("/api/v1/transcribe-url", json={"url": "https://example.com/x", "language": "--evil"}).status_code == 400


def test_transcribe_url_uses_the_language(app, client, monkeypatch, tmp_path):
    media = tmp_path / "media.m4a"
    media.write_bytes(b"audio")
    calls = []
    monkeypatch.setattr(app, "_fetch_media", lambda *_a: (media, tmp_path / "out.txt"))
    monkeypatch.setattr(app.run_transcription_task, "call_local", lambda *_a, **kwargs: calls.append(kwargs["language"]))
    client.post("/api/v1/transcribe-url", json={"url": "https://example.com/x", "language": "de"}).raise_for_status()
    assert calls == ["de"]


def test_transcribe_url_follows_the_server_limits(app, client, monkeypatch):
    monkeypatch.setattr(app, "run_url_transcription_task", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "MIN_FREE_DISK_MB", 10**12)
    assert client.post("/api/v1/transcribe-url", json={"url": "https://example.com/x"}).status_code == 507
    monkeypatch.setattr(app, "MIN_FREE_DISK_MB", 0)
    monkeypatch.setattr(app, "_api_rate_limiter", app.RateLimiter(1, window_seconds=60))
    assert client.post("/api/v1/transcribe-url", json={"url": "https://example.com/x"}).status_code == 202
    assert client.post("/api/v1/transcribe-url", json={"url": "https://example.com/x"}).status_code == 429


def test_transcribe_url_needs_a_login(load_app):
    app_main, _ = load_app(local_only=False)
    response = TestClient(app_main.app).post("/api/v1/transcribe-url", json={"url": "https://example.com/x"})
    assert response.status_code == 401


def test_command_limits_and_cancellation(app, tmp_path):
    with app.SessionLocal() as db:
        app.create_job(db, app.JobCreate(id="j1", user_id="u", task_type="x", original_filename="x", input_filepath="x"))
        with pytest.raises(app.CommandFailed) as error:
            app.run_cancellable_command(db, "j1", ["dd", "if=/dev/zero", f"of={tmp_path / 'big'}", "bs=1000", "count=100"], timeout=20, max_file_bytes=5000)
        assert "rc=" in str(error.value) and (tmp_path / "big").stat().st_size == 5000
        with pytest.raises(Exception, match="timed out"):
            app.run_cancellable_command(db, "j1", ["sleep", "30"], timeout=0.5)
        app.update_job_status(db, "j1", "cancelled")
        with pytest.raises(Exception, match="cancelled"):
            app.run_cancellable_command(db, "j1", ["sleep", "30"], timeout=20)

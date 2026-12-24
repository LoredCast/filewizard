"""Tests for PDF tools, text splitting, pipelines, file previews and voice samples."""

import io
import shutil
import sqlite3
import time
import zipfile

import pypdf
import pytest
from fastapi.testclient import TestClient

from filewizard.db import Job, add_missing_columns, create_engine_and_session
from filewizard.pdf_tools import parse_pages, resolve_pdf_options, write_pdfs
from filewizard.text_split import read_text, split_text


def make_pdf(path, widths):
    """A PDF whose pages can be told apart by their width."""
    writer = pypdf.PdfWriter()
    for width in widths:
        writer.add_blank_page(width=width, height=300)
    writer.write(str(path))
    return path


def pages_of(source):
    return [(round(page.mediabox.width), page.rotation) for page in pypdf.PdfReader(source).pages]


# --- The modules on their own ---
@pytest.mark.parametrize("spec, expected", [
    ("", [1, 2, 3, 4, 5]), ("3, 1-2, 4-", [3, 1, 2, 4, 5]), ("-2", [1, 2]), ("3-1", [3, 2, 1]), ("4-99", [4, 5]), ("2,2", [2, 2]),
])
def test_parse_pages(spec, expected):
    assert parse_pages(spec, 5) == expected


@pytest.mark.parametrize("spec", ["x", "0", "9", "1 2", "-", "1,,2", "1-2-3", "0-3"])
def test_parse_pages_rejects(spec):
    with pytest.raises(ValueError):
        parse_pages(spec, 5)


@pytest.mark.parametrize("options", [{"pdf_rotate": 45}, {"pdf_split_every": -1}, {"pdf_compress": "tiny"}, {"pdf_pages": "a"}])
def test_pdf_options_are_checked(options):
    with pytest.raises(ValueError):
        resolve_pdf_options(options)


def test_write_pdfs(tmp_path):
    a, b = make_pdf(tmp_path / "a.pdf", [101, 102]), make_pdf(tmp_path / "b.pdf", [201, 202, 203])
    # The same page twice, rotated differently
    pages = [(b, 3, 0), (a, 1, 90), (a, 1, 0), (b, 1, 270)]
    out = tmp_path / "out"
    out.mkdir()
    assert [pages_of(p) for p in write_pdfs(pages, 0, out)] == [[(203, 0), (101, 90), (101, 0), (201, 270)]]
    assert [len(pages_of(p)) for p in write_pdfs(pages, 3, out)] == [3, 1]
    with pytest.raises(ValueError, match="no page 3"):
        write_pdfs([(a, 3, 0)], 0, out)


def test_parts_do_not_contain_the_other_pages(tmp_path):
    from pypdf.annotations import FreeText, Link
    from pypdf.generic import ArrayObject, DecodedStreamObject, DictionaryObject, NameObject, TextStringObject
    writer = pypdf.PdfWriter()
    for number in range(3):
        page = writer.add_blank_page(300, 300)
        content = DecodedStreamObject()
        content.set_data(f"(secretN{number}) Tj".encode())
        page[NameObject("/Contents")] = writer._add_object(content)
    for number in range(3):
        writer.add_annotation(number, Link(rect=(0, 0, 9, 9), target_page_index=(number + 1) % 3))
        writer.add_annotation(number, FreeText(text=f"noteN{number}", rect=(0, 0, 9, 9)))
    # A form field with a widget on every page
    field = writer._add_object(DictionaryObject({NameObject("/FT"): NameObject("/Tx"), NameObject("/T"): TextStringObject("field")}))
    widgets = ArrayObject()
    for number, page in enumerate(writer.pages):
        widget = writer._add_object(DictionaryObject({
            NameObject("/Type"): NameObject("/Annot"), NameObject("/Subtype"): NameObject("/Widget"), NameObject("/Parent"): field,
            NameObject("/P"): page.indirect_reference, NameObject("/TU"): TextStringObject(f"widgetN{number}")}))
        page["/Annots"].append(widget)
        widgets.append(widget)
    field.get_object()[NameObject("/Kids")] = widgets
    source = tmp_path / "source.pdf"
    writer.write(str(source))
    assert all(f"{word}N{n}".encode() in source.read_bytes() for word in ("secret", "note", "widget") for n in range(3))

    for number, part in enumerate(write_pdfs([(source, n, 0) for n in (1, 2, 3)], 1, tmp_path)):
        data = part.read_bytes()
        for word in ("secret", "note", "widget"):
            assert [n for n in range(3) if f"{word}N{n}".encode() in data] == [number]
        assert len(pypdf.PdfReader(part).pages) == 1
    # Rearranging everything does not store pages twice either.
    data = write_pdfs([(source, n, 0) for n in (3, 1, 2)], 0, tmp_path)[0].read_bytes()
    assert [data.count(f"secretN{n}".encode()) for n in range(3)] == [1, 1, 1]


def test_split_text_keeps_everything_and_cuts_at_paragraphs():
    paragraphs = [f"Paragraph {n}. " + "word " * (20 + n % 7) for n in range(100)]
    text = "\n\n".join(paragraphs)
    pieces = split_text(text, 7)
    assert len(pieces) == 7 and "".join(pieces) == text
    assert all(piece.startswith("Paragraph") for piece in pieces)
    lengths = [len(piece) for piece in pieces]
    assert max(lengths) < 1.3 * min(lengths)


def test_split_text_prefers_headings_and_copes_with_odd_input():
    markdown = "".join(f"# Chapter {n}\n\n" + "Some text.\n\n" * 30 for n in range(4))
    assert [piece[:11] for piece in split_text(markdown, 4, markdown=True)] == [f"# Chapter {n}" for n in range(4)]
    assert "".join(split_text("x" * 1000, 3)) == "x" * 1000
    assert "".join(split_text("ab", 10)) == "ab"
    assert split_text(" \n ", 3) == []


def test_read_text_encodings(tmp_path):
    for encoding in ("utf-8", "utf-8-sig", "utf-16", "cp1252"):
        path = tmp_path / encoding
        path.write_bytes("Grüße\r\n".encode(encoding))
        assert read_text(path) == "Grüße\r\n"


def test_columns_are_added_to_an_existing_database(tmp_path):
    db = tmp_path / "jobs.db"
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE jobs (id VARCHAR PRIMARY KEY, status VARCHAR)")
        connection.execute("INSERT INTO jobs VALUES ('a', 'completed')")
    engine = create_engine_and_session(f"sqlite:///{db}")[0]
    add_missing_columns(engine)
    add_missing_columns(engine)
    with sqlite3.connect(db) as connection:
        assert connection.execute("SELECT id, status, source_job_id, step_options FROM jobs").fetchall() == [("a", "completed", None, None)]


# --- Through the API ---
@pytest.fixture
def app(load_app, monkeypatch):
    app_main, _settings = load_app(local_only=True)
    app_main.load_app_config()
    app_main.Base.metadata.create_all(bind=app_main.engine)
    app_main.spoken = []

    def piper(_voice, _settings):
        def synthesize(text):
            app_main.spoken.append(text)
            return 16000, b"\0\1" * 1600
        return synthesize

    monkeypatch.setattr(app_main, "_piper_synthesizer", piper)
    monkeypatch.setattr(app_main, "available_tts_voices", lambda: [{"id": "piper/de_DE-test", "name": "Test"}])
    monkeypatch.setattr(app_main.huey, "immediate", True)
    return app_main


@pytest.fixture
def client(app):
    return TestClient(app.app)


def submit(client, name, data, task_type, **options):
    upload_id = f"test-upload-{time.monotonic_ns()}"
    client.post("/upload/chunk", data={"upload_id": upload_id, "chunk_number": 0}, files={"chunk": data}).raise_for_status()
    return client.post("/upload/finalize", json={
        "upload_id": upload_id, "original_filename": name, "total_chunks": 1, "task_type": task_type, **options})


def job_of(client, response):
    assert response.status_code == 202, response.text
    return client.get(f"/job/{response.json()['id']}").json()


def result(client, job):
    assert job["status"] == "completed", job["error_message"]
    return io.BytesIO(client.get(f"/download/{job['processed_filepath']}").content)


def source_pdf(client, tmp_path, name, widths):
    return job_of(client, submit(client, name, make_pdf(tmp_path / name, widths).read_bytes(), "source"))


def test_split_and_rotate_a_pdf(app, client, tmp_path):
    data = make_pdf(tmp_path / "in.pdf", [101, 102, 103, 104, 105]).read_bytes()
    job = job_of(client, submit(client, "My report.pdf", data, "pdf", pdf_split_every=2, pdf_rotate=90, pdf_pages="2-"))
    assert job["result_preview"] == "4 pages in 2 files."
    with zipfile.ZipFile(result(client, job)) as archive:
        assert archive.namelist() == ["My_report_01.pdf", "My_report_02.pdf"]
        assert pages_of(io.BytesIO(archive.read("My_report_02.pdf"))) == [(104, 90), (105, 90)]
    assert not list(app.PATHS.PROCESSED_DIR.glob(".tmp-*")) and not [p for p in app.PATHS.UPLOADS_DIR.iterdir() if p.is_file()]

    assert "no page 9" in job_of(client, submit(client, "a.pdf", data, "pdf", pdf_pages="9"))["error_message"]
    assert "could not be read" in job_of(client, submit(client, "a.pdf", b"no pdf", "pdf"))["error_message"]
    assert submit(client, "a.pdf", data, "pdf", pdf_rotate=5).status_code == 400
    assert submit(client, "a.txt", b"text", "pdf").status_code == 400


@pytest.mark.skipif(not shutil.which("gs"), reason="needs Ghostscript")
def test_compress_a_pdf(app, client, tmp_path):
    writer = pypdf.PdfWriter()
    page = writer.add_blank_page(300, 300)
    content = pypdf.generic.DecodedStreamObject()
    content.set_data(b"0 0 m 300 300 l S\n" * 20000)
    page[pypdf.generic.NameObject("/Contents")] = writer._add_object(content)
    writer.write(str(tmp_path / "big.pdf"))
    data = (tmp_path / "big.pdf").read_bytes()
    job = job_of(client, submit(client, "big.pdf", data, "pdf", pdf_compress="medium"))
    out = result(client, job)
    assert len(out.getvalue()) < len(data) / 2 and len(pages_of(out)) == 1
    # What can't be made smaller stays as it is.
    small = make_pdf(tmp_path / "small.pdf", [101]).read_bytes()
    assert len(result(client, job_of(client, submit(client, "small.pdf", small, "pdf", pdf_compress="high"))).getvalue()) <= len(small)


def test_page_editor(app, client, tmp_path):
    a, b = source_pdf(client, tmp_path, "a.pdf", [101, 102]), source_pdf(client, tmp_path, "b.pdf", [201, 202])
    assert client.get("/jobs").json() == []  # uploads for the editor are not jobs
    assert client.get("/jobs", params={"since": "2020-01-01T00:00:00Z"}).json() == []
    pages = [{"job_id": b["id"], "page": 2}, {"job_id": a["id"], "page": 1, "rotate": 180}]
    job = job_of(client, client.post("/api/v1/pdf/edit", json={"pages": pages, "name": "Merged.pdf"}))
    assert (job["task_type"], job["original_filename"]) == ("pdf", "Merged.pdf")
    assert pages_of(result(client, job)) == [(202, 0), (101, 180)]
    # The result can be edited again.
    again = job_of(client, client.post("/api/v1/pdf/edit", json={"pages": [{"job_id": job["id"], "page": 2, "rotate": 90}]}))
    assert pages_of(result(client, again)) == [(101, 270)]

    for bad in ([], [{"job_id": a["id"], "page": 0}], [{"job_id": a["id"], "page": 1, "rotate": 5}]):
        assert client.post("/api/v1/pdf/edit", json={"pages": bad}).status_code == 400
    assert client.post("/api/v1/pdf/edit", json={"pages": [{"job_id": "nope", "page": 1}]}).status_code == 404
    assert submit(client, "a.txt", b"text", "source").status_code == 400


def test_editor_uploads_expire(app, client, tmp_path):
    source = source_pdf(client, tmp_path, "a.pdf", [101])
    app.cleanup_stale_uploads.call_local()
    assert client.get(f"/preview/{source['id']}").json() == {"kind": "pdf", "pages": 1}
    with app.SessionLocal() as db:
        db.query(Job).update({"created_at": app.datetime(2020, 1, 1)})
        db.commit()
    app.cleanup_stale_uploads.call_local()
    assert client.get(f"/preview/{source['id']}").status_code == 404
    assert not list(app.PATHS.PROCESSED_DIR.glob("*.pdf"))


def test_split_a_text_file(app, client):
    text = "\n\n".join(f"Paragraph {n}." for n in range(300))
    job = job_of(client, submit(client, "Long text.md", text.encode(), "split_text", split_parts=3))
    assert job["result_preview"].startswith("Split into 3 files:\nLong_text_01.md (")
    with zipfile.ZipFile(result(client, job)) as archive:
        assert "".join(archive.read(name).decode() for name in archive.namelist()) == text
    for parts in (0, 1, 5000):
        assert submit(client, "a.txt", b"text", "split_text", split_parts=parts).status_code == 400
    assert submit(client, "a.pdf", b"text", "split_text", split_parts=2).status_code == 400


def next_step(client, job, task_type, **options):
    return client.post(f"/api/v1/jobs/{job['id']}/next", json={"task_type": task_type, **options})


def test_pipeline_from_a_finished_job(app, client):
    source = job_of(client, submit(client, "Book.txt", b"One. " * 400, "split_text", split_parts=2))
    batch = job_of(client, next_step(client, source, "tts", model_name="piper/test"))
    assert (batch["task_type"], batch["status"], batch["original_filename"]) == ("unzip", "completed", "Book.zip")
    assert batch["source_job_id"] == source["id"]
    assert "2/2 tasks succeeded" in batch["result_preview"]
    children = [job for job in client.get("/jobs").json() if job["parent_job_id"] == batch["id"]]
    assert sorted(job["original_filename"] for job in children) == ["Book_01.txt", "Book_02.txt"]
    assert all(job["processed_filepath"].endswith(".wav") for job in children)
    result(client, source)  # the input of a pipeline stays

    assert next_step(client, batch, "tts", model_name="piper/test").status_code == 400
    assert next_step(client, children[0], "ocr").json()["detail"] == "This step can't use .wav files."
    assert next_step(client, children[0], "tts", model_name="../x").status_code == 400
    assert next_step(client, {"id": "nope"}, "ocr").status_code == 404


def test_pipeline_waits_for_the_previous_step(app, client, tmp_path):
    app.huey.immediate = False
    data = make_pdf(tmp_path / "in.pdf", [101, 102]).read_bytes()
    first = submit(client, "in.pdf", data, "pdf", pdf_rotate=90).json()
    second = next_step(client, first, "pdf", pdf_rotate=90).json()
    third = next_step(client, second, "pdf", pdf_pages="2").json()
    assert (third["status"], third["processed_filepath"].endswith(".pdf")) == ("pending", True)
    app.start_overlooked_steps.call_local()
    assert client.get(f"/job/{second['id']}").json()["status"] == "pending"

    while (task := app.huey.dequeue()) is not None:
        app.huey.execute(task)
    third = client.get(f"/job/{third['id']}").json()
    assert pages_of(result(client, third)) == [(102, 180)]
    assert not [p for p in app.PATHS.UPLOADS_DIR.iterdir() if p.is_file()]


@pytest.mark.parametrize("what", ["cancelled", "failed", "deleted"])
def test_pipeline_ends_when_a_step_has_no_result(app, client, tmp_path, what):
    app.huey.immediate = False
    data = b"broken" if what == "failed" else make_pdf(tmp_path / "in.pdf", [101]).read_bytes()
    first = submit(client, "in.pdf", data, "pdf").json()
    second = next_step(client, first, "pdf").json()
    third = next_step(client, second, "pdf").json()
    if what == "cancelled":
        client.post(f"/job/{first['id']}/cancel").raise_for_status()
        assert next_step(client, first, "pdf").status_code == 400
    elif what == "deleted":
        with app.SessionLocal() as db:
            app.delete_jobs_and_files(db, [app.get_job(db, first["id"])])
        app.start_overlooked_steps.call_local()
    while (task := app.huey.dequeue()) is not None:
        app.huey.execute(task)
    for step, reason in ((second, f"the previous step {'failed' if what == 'failed' else 'was ' + what}"), (third, "the previous step failed")):
        step = client.get(f"/job/{step['id']}").json()
        assert (step["status"], step["error_message"]) == ("failed", f"Not started: {reason}.")


def test_cancelled_step_is_not_started(app, client, tmp_path):
    app.huey.immediate = False
    first = submit(client, "in.pdf", make_pdf(tmp_path / "in.pdf", [101]).read_bytes(), "pdf").json()
    second = next_step(client, first, "pdf").json()
    client.post(f"/job/{second['id']}/cancel").raise_for_status()
    while (task := app.huey.dequeue()) is not None:
        app.huey.execute(task)
    assert client.get(f"/job/{first['id']}").json()["status"] == "completed"
    assert client.get(f"/job/{second['id']}").json()["status"] == "cancelled"


def add_result(app, name, data, user="local_user", job_id=None):
    job_id = job_id or name.replace(".", "-")
    path = app.PATHS.PROCESSED_DIR / name
    path.write_bytes(data)
    with app.SessionLocal() as db:
        db.add(Job(id=job_id, user_id=user, task_type="conversion", status="completed", original_filename=name,
                   input_filepath="", processed_filepath=str(path)))
        db.commit()
    return job_id


def test_preview_and_edit_text(app, client):
    job_id = add_result(app, "a.srt", b"One\r\nTwo\r\n")
    assert client.get(f"/preview/{job_id}").json() == {"kind": "text", "text": "One\r\nTwo\r\n", "truncated": False}
    client.put(f"/preview/{job_id}/text", json={"text": "Eins\nZwei\n"}).raise_for_status()
    assert (app.PATHS.PROCESSED_DIR / "a.srt").read_bytes() == b"Eins\r\nZwei\r\n"
    big = add_result(app, "big.txt", b"x" * (2 * 1024 * 1024 + 1))
    assert client.get(f"/preview/{big}").json()["truncated"] is True
    assert client.put(f"/preview/{big}/text", json={"text": "x"}).status_code == 413
    assert client.put(f"/preview/{add_result(app, 'a.png', b'x')}/text", json={"text": "x"}).status_code == 415


def test_preview_media(app, client):
    mp3 = add_result(app, "a.mp3", b"0123456789")
    assert client.get(f"/preview/{mp3}").json() == {"kind": "audio"}
    part = client.get(f"/preview/{mp3}/file", headers={"Range": "bytes=2-4"})
    assert (part.status_code, part.content, part.headers["content-type"]) == (206, b"234", "audio/mpeg")
    svg = client.get(f"/preview/{add_result(app, 'a.svg', b'<svg/>')}/file")
    assert svg.headers["content-security-policy"].startswith("sandbox;")
    # HTML is shown as text and never served as a page.
    html = add_result(app, "a.html", b"<script>alert(1)</script>")
    assert client.get(f"/preview/{html}").json()["kind"] == "text"
    assert client.get(f"/preview/{html}/file").status_code == 415
    assert client.get(f"/preview/{add_result(app, 'a.docx', b'x')}").json() == {"kind": "none"}


def test_previews_belong_to_their_user(app, client):
    job_id = add_result(app, "other.txt", b"secret", user="someone-else")
    assert client.get(f"/preview/{job_id}").status_code == 404
    assert client.get(f"/preview/{job_id}/file").status_code == 404
    assert client.get(f"/preview/{job_id}/pages/1").status_code == 404
    assert client.put(f"/preview/{job_id}/text", json={"text": "x"}).status_code == 404
    assert next_step(client, {"id": job_id}, "tts", model_name="piper/test").status_code == 404
    pdf = add_result(app, "other.pdf", b"x", user="someone-else")
    assert client.post("/api/v1/pdf/edit", json={"pages": [{"job_id": pdf, "page": 1}]}).status_code == 404


@pytest.mark.skipif(not shutil.which("pdftoppm"), reason="needs Poppler")
def test_page_images(app, client, tmp_path):
    job_id = add_result(app, "a.pdf", make_pdf(tmp_path / "x.pdf", [200]).read_bytes())
    image = client.get(f"/preview/{job_id}/pages/1")
    assert image.headers["content-type"] == "image/jpeg" and image.content[:2] == b"\xff\xd8"
    assert client.get(f"/preview/{job_id}/pages/1", params={"size": 99999}).status_code == 400
    assert client.get(f"/preview/{job_id}/pages/2").status_code == 422


def test_voice_samples(app, client, monkeypatch):
    app.huey.immediate = False
    url = "/api/v1/tts-voices/sample"
    voice = {"voice": "piper/de_DE-test"}
    assert client.get(url, params=voice).status_code == 202
    assert client.get(url, params=voice).status_code == 202
    assert app.huey.pending_count() == 1  # asking again does not queue it twice
    app.huey.execute(app.huey.dequeue())
    sample = client.get(url, params=voice)
    assert (sample.status_code, sample.headers["content-type"]) == (200, "audio/wav")
    assert app.spoken == ["Hallo! So klinge ich, wenn ich deine Dokumente vorlese."]
    assert client.get(url, params={"voice": "piper/unknown"}).status_code == 404
    assert client.get(url, params={"voice": "../../x"}).status_code == 400


def test_failed_voice_sample_is_reported_and_tried_again(app, client, monkeypatch):
    def broken(*_args):
        raise RuntimeError("no model")
    monkeypatch.setattr(app, "_piper_synthesizer", broken)
    voice = {"voice": "piper/de_DE-test"}
    assert client.get("/api/v1/tts-voices/sample", params=voice).status_code == 202
    answer = client.get("/api/v1/tts-voices/sample", params=voice)
    assert answer.status_code == 502 and "no model" in answer.json()["detail"]
    assert client.get("/api/v1/tts-voices/sample", params=voice).status_code == 202


@pytest.mark.parametrize("voice, start", [
    ("piper/fr_FR-siwis-medium", "Bonjour"), ("kokoro/en-us/af_bella", "Hello"), ("kokoro/cmn/zf_xiaobei", "你好"), ("piper/xx_XX-a", "Hello"),
])
def test_voice_sample_language(app, voice, start):
    assert app.voice_sample_text(voice).startswith(start)

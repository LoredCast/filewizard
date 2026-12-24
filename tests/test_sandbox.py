"""Documents converted with pandoc must not be able to read files of the server or make requests."""

import http.server
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import zipfile
import zlib
from pathlib import Path

import pytest

from filewizard import sandbox

SECRET = "TOPSECRETKEY42"
needs_landlock = pytest.mark.skipif(not sandbox.landlock_abi(), reason="the kernel has no Landlock")
needs_tex = pytest.mark.skipif(not (shutil.which("xelatex") and shutil.which("pdftotext")), reason="needs xelatex and pdftotext")


@pytest.fixture
def secret(tmp_path):
    path = tmp_path / "config" / "secret.txt"
    path.parent.mkdir(exist_ok=True)
    path.write_text(SECRET)
    return path


def convert(tmp_path, name, text, ext, extra=()):
    """Runs the default pandoc command the way the conversion task does; returns the output file and stderr."""
    work = tmp_path / "tmp-job"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    source, output = tmp_path / name, work / f"out.{ext}"
    source.write_text(text)
    writer = {"txt": "plain", "tex": "latex"}.get(ext, ext)
    command = ["pandoc", "--standalone", str(source), "-o", str(output), f"--to={writer}", "--pdf-engine=xelatex", *extra]
    command, env = sandbox.sandbox_pandoc(command, work, output)
    result = subprocess.run(command, cwd=work, env=env, capture_output=True, text=True, timeout=120)
    return output, result.stderr


def content_of(path: Path) -> bytes:
    data = path.read_bytes()
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            data += b"".join(archive.read(name) for name in archive.namelist())
    if data.startswith(b"%PDF"):
        for stream in re.findall(rb"stream\r?\n(.*?)endstream", data, re.S):
            try:
                data += zlib.decompressobj().decompress(stream)
            except zlib.error:
                pass
        data += subprocess.run(["pdftotext", str(path), "-"], capture_output=True, check=True).stdout
    return data


@pytest.mark.parametrize("name,text", [
    ("a.rst", "Hello\n\n.. include:: {secret}\n   :literal:\n"),
    ("a.org", 'Hello\n\n#+INCLUDE: "{secret}" example\n'),
    ("a.tex", "\\documentclass{{article}}\\begin{{document}}Hello \\input{{{secret}}}\\end{{document}}"),
    ("a.md", "Hello ![x]({secret})\n"),
])
@pytest.mark.parametrize("ext", ["html", "txt", "docx", "epub", "odt"])
@pytest.mark.parametrize("landlock", [True, False])
def test_document_cannot_read_server_files(tmp_path, monkeypatch, secret, name, text, ext, landlock):
    if not landlock:  # pandoc's own sandbox has to be enough for these formats
        monkeypatch.setattr(sandbox, "landlock_abi", lambda: 0)
    output, stderr = convert(tmp_path, name, text.format(secret=secret), ext)
    assert output.exists(), stderr
    content = content_of(output)
    assert b"Hello" in content
    assert SECRET.encode() not in content


@needs_landlock
@needs_tex
@pytest.mark.parametrize("tex", [
    "\\input{{{secret}}}",
    "\\newread\\f\\openin\\f={secret} \\read\\f to\\x \\x",
    "\\special{{pdf:fstream @leak ({secret})}}\\special{{pdf:put @resources << /Leak @leak >>}}",
    "\\special{{pdf:fstream @leak (/proc/self/environ)}}\\special{{pdf:put @resources << /Leak @leak >>}}",
])
def test_tex_cannot_read_server_files(tmp_path, monkeypatch, secret, tex):
    monkeypatch.setenv("SECRET_KEY", SECRET)
    output, _ = convert(tmp_path, "a.md", "Hello\n\n```{=latex}\n" + tex.format(secret=secret) + "\n```\n", "pdf")
    if output.exists():
        assert SECRET.encode() not in content_of(output)


@needs_landlock
@needs_tex
def test_pdf_output_works(tmp_path):
    output, stderr = convert(tmp_path, "a.md", "# Title\n\nHello *world*, $x^2$. ![missing](nowhere.png)\n", "pdf")
    assert output.exists(), stderr
    assert b"Hello world" in content_of(output)


@pytest.mark.parametrize("ext", ["docx", pytest.param("pdf", marks=[needs_landlock, needs_tex])])
def test_documents_make_no_requests(tmp_path, ext):
    requests = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            self.send_error(404)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        output, stderr = convert(tmp_path, "a.md", f"Hello ![x](http://127.0.0.1:{server.server_port}/x.png)\n", ext)
    finally:
        server.shutdown()
    assert output.exists(), stderr
    assert requests == []


def test_configured_reference_document_is_used(tmp_path):
    reference, stderr = convert(tmp_path, "ref.md", "# Reference\n", "docx")
    assert reference.exists(), stderr
    kept = Path(shutil.copy(reference, tmp_path / "ref.docx"))
    output, stderr = convert(tmp_path, "a.md", "Hello\n", "docx", extra=[f"--reference-doc={kept}"])
    assert output.exists(), stderr


def test_sandbox_cannot_be_switched_off_in_the_command(tmp_path):
    command, env = sandbox.sandbox_pandoc(["/usr/bin/pandoc", "--sandbox=false", "a.md"], tmp_path, tmp_path / "a.html")
    assert "--sandbox" in command and "--sandbox=false" not in command
    assert "SECRET_KEY" not in env


def test_pdf_is_refused_without_landlock(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox, "landlock_abi", lambda: 0)
    command = ["pandoc", "a.md"]
    with pytest.raises(ValueError, match="Landlock"):
        sandbox.sandbox_pandoc(command, tmp_path, tmp_path / "a.pdf")
    assert sandbox.sandbox_pandoc(command, tmp_path, tmp_path / "a.pdf", allow_unsandboxed_tex=True)
    assert sandbox.sandbox_pandoc(command, tmp_path, tmp_path / "a.docx")


@needs_landlock
def test_restricted_process_sees_only_what_it_was_given(tmp_path, secret):
    work = tmp_path / "work"
    work.mkdir()
    rules = '{"read": ["/bin", "/usr/bin", "/lib", "/lib64", "/usr/lib", "/etc/ld.so.cache"], "write": ["%s"]}' % work
    script = f"echo ok > {work}/a; cat {work}/a; cat {secret}; echo x > {tmp_path}/b; cat /proc/self/environ"
    result = subprocess.run([sys.executable, "-I", sandbox.__file__, rules, "/bin/sh", "-c", script],
                            capture_output=True, text=True)
    assert result.stdout == "ok\n"
    assert result.stderr.lower().count("permission denied") == 3
    assert not (tmp_path / "b").exists()


# --- through the app's tasks ---

@pytest.fixture
def app(load_app):
    return load_app(local_only=True)[0]


@pytest.fixture
def run_job(app, monkeypatch):
    main = app
    main.Base.metadata.create_all(bind=main.engine)
    monkeypatch.setattr(main, "send_webhook_notification", lambda *a, **k: None)

    def run(task, source: Path, ext: str, *args):
        job_id = os.urandom(8).hex()
        upload = Path(shutil.copy(source, main.PATHS.UPLOADS_DIR / f"{job_id}{source.suffix}"))
        output = main.PATHS.PROCESSED_DIR / f"{job_id}.{ext}"
        with main.SessionLocal() as db:
            main.create_job(db, main.JobCreate(id=job_id, user_id="u", task_type="conversion", original_filename=source.name,
                                               input_filepath=str(upload), processed_filepath=str(output)))
        task.call_local(job_id, str(upload), str(output), *args)
        with main.SessionLocal() as db:
            job = main.get_job(db, job_id)
            return job.status, job.error_message, output
    return run


def default_tools():
    import yaml
    return yaml.safe_load((Path(sandbox.__file__).parent.parent / "settings.default.yml").read_text())["conversion_tools"]


@pytest.mark.parametrize("ext", ["html", "docx", "md", pytest.param("pdf", marks=[needs_landlock, needs_tex])])
def test_conversion_task(tmp_path, app, run_job, secret, ext):
    source = tmp_path / "doc.rst"
    source.write_text(f"Title\n=====\n\nHello\n\n.. include:: {secret}\n   :literal:\n")
    status, error, output = run_job(app.run_conversion_task, source, ext, "pandoc", ext, default_tools(), {}, "")
    assert status == "completed", error
    assert b"Hello" in content_of(output) and SECRET.encode() not in content_of(output)
    assert not list(app.PATHS.PROCESSED_DIR.glob("*tmp-*"))


@needs_tex
def test_pdf_without_landlock_when_allowed(tmp_path, app, run_job, secret, monkeypatch):
    monkeypatch.setattr(sandbox, "landlock_abi", lambda: 0)
    source = tmp_path / "doc.md"
    source.write_text("# Title\n\nHello, $x^2$.\n")
    status, error, _output = run_job(app.run_conversion_task, source, "pdf", "pandoc", "pdf", default_tools(), {}, "")
    assert status == "failed" and "Landlock" in error

    monkeypatch.setenv("ALLOW_UNSANDBOXED_TEX", "true")
    source.write_text("# Title\n\nHello, $x^2$.\n")
    status, error, output = run_job(app.run_conversion_task, source, "pdf", "pandoc", "pdf", default_tools(), {}, "")
    assert status == "completed", error
    assert b"Hello" in content_of(output)


def red_png(size=40):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    pixels = (b"\0" + b"\xff\0\0" * size) * size
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))


def test_pandoc_is_offered_without_a_system_pandoc(app, monkeypatch):
    monkeypatch.setenv("PATH", "/nonexistent")
    assert "pandoc" not in app._compute_unavailable_tools(default_tools())


STYLE = """<?xml version="1.0" encoding="utf-8"?>
<style xmlns="http://purl.org/net/xbiblio/csl" class="in-text" version="1.0"><info><title>t</title><id>t</id>
<updated>2020-01-01T00:00:00+00:00</updated></info><citation><layout><text value="CITED-"/><text variable="title"/></layout></citation>
<bibliography><layout><text variable="title"/></layout></bibliography></style>"""


@needs_landlock
@needs_tex
@pytest.mark.parametrize("style_in_zip", [True, False])
def test_academic_task(tmp_path, monkeypatch, app, run_job, secret, style_in_zip):
    archive = tmp_path / "paper.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("main.tex", "\\documentclass{article}\\usepackage{graphicx}\\begin{document}Hello \\cite{a}.\n"
                               "\\input{parts/two}\n\\input{%s}\n\\includegraphics{fig/red.png}\\end{document}" % secret)
        z.writestr("parts/two.tex", "Included chapter.")
        z.writestr("refs.bib", "@book{a, title={Sources}, author={X}, year=2000}")
        z.writestr("fig/red.png", red_png())
        if style_in_zip:
            z.writestr("style.csl", STYLE)
    fetched = []
    monkeypatch.setattr(app, "download_csl_style",
                        lambda url, target: (fetched.append(url), target.write_text(STYLE), target)[2])
    config = {"academic_settings": {"pandoc": {"csl_files": {"apa": "https://styles.example/apa"}}}}
    status, error, output = run_job(app.run_academic_pandoc_task, archive, "pdf", "pdf_apa", config, "")
    assert status == "completed", error
    content = content_of(output)
    assert b"Included chapter." in content and b"CITED-Sources" in content.replace(b"\n", b"")
    assert b"/Subtype /Image" in content or b"/Subtype/Image" in content
    assert SECRET.encode() not in content
    assert fetched == ([] if style_in_zip else ["https://styles.example/apa"])

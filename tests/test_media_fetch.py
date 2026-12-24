"""Tests for fetching linked media: URL checks, the guarded proxy, and yt-dlp against a local server."""

import socket
import subprocess
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from filewizard.media_fetch import (
    GuardedProxy,
    build_download_command,
    download_environment,
    explain_failure,
    find_download,
    is_public_address,
    validate_media_url,
)


@pytest.mark.parametrize("address, public", [
    ("93.184.215.14", True), ("2606:2800:21f:cb07:6820:80da:af6b:8b2c", True),
    ("127.0.0.1", False), ("10.1.2.3", False), ("172.17.0.1", False), ("192.168.1.1", False), ("169.254.169.254", False),
    ("100.64.0.1", False), ("0.0.0.0", False), ("224.0.0.1", False), ("255.255.255.255", False),
    ("::1", False), ("::", False), ("fe80::1%eth0", False), ("fd00::1", False), ("ff02::1", False),
    ("::ffff:127.0.0.1", False), ("64:ff9b::7f00:1", False), ("64:ff9b::a9fe:a9fe", False), ("2002:7f00:1::", False),
])
def test_is_public_address(address, public):
    assert is_public_address(address) is public


def test_validate_media_url():
    assert validate_media_url(" https://www.youtube.com/watch?v=abc ") == "https://www.youtube.com/watch?v=abc"
    for bad in ("", None, "file:///etc/passwd", "ftp://example.com/a", "ytsearch:cats", "https://", "https://u:p@example.com/",
                "http://localhost/x", "http://127.0.0.1/", "http://[::1]/", "http://169.254.169.254/latest", "http://10.0.0.1/",
                "https://example.com:22/", "https://example.com:x/", "https://exa mple.com/", "http://[::1", "https://e.com/" + "a" * 3000):
        with pytest.raises(ValueError):
            validate_media_url(bad)


class _Media(BaseHTTPRequestHandler):
    """/tone.wav, /feed.xml (RSS), /redirect -> /tone.wav, /private -> an address the proxy must refuse."""

    audio = b""

    def do_GET(self):
        self.server.hits.append(self.path)
        base = f"http://127.0.0.1:{self.server.server_address[1]}"
        content_type = "audio/wav"
        body = self.audio
        if self.path in ("/redirect", "/private"):
            self.send_response(302)
            self.send_header("Location", f"{base}/tone.wav" if self.path == "/redirect" else "http://169.254.169.254/latest/meta-data")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.path == "/feed.xml":
            content_type = "application/rss+xml"
            items = "".join(f'<item><title>{t}</title><enclosure url="{base}/tone.wav?{t[-1]}" type="audio/wav" length="1"/></item>'
                            for t in ("Episode 2", "Episode 1"))
            body = f'<?xml version="1.0"?><rss version="2.0"><channel><title>Pod</title>{items}</channel></rss>'.encode()
        elif not self.path.startswith("/tone.wav"):
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_HEAD = do_GET

    def log_message(self, *_args):
        pass


@pytest.fixture
def media_server(tmp_path):
    path = tmp_path / "tone.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(8000)
        wav.writeframes(b"\0\0" * 8000)
    _Media.audio = path.read_bytes()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Media)
    server.hits = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def _request(proxy, head: str) -> bytes:
    with socket.create_connection(proxy.server_address, timeout=10) as conn:
        conn.sendall(f"{head}\r\n\r\n".encode())
        answer = b""
        while block := conn.recv(65536):
            answer += block
        return answer


def test_proxy_refuses_private_addresses_and_ports(media_server, monkeypatch):
    port = media_server.server_address[1]
    with GuardedProxy(allowed_ports=None) as proxy:
        for target in (f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}", "169.254.169.254:80"):
            assert b" 403 " in _request(proxy, f"CONNECT {target} HTTP/1.1")
        assert b" 403 " in _request(proxy, f"GET http://127.0.0.1:{port}/tone.wav HTTP/1.1\r\nHost: x")
        assert b" 403 " in _request(proxy, "GET file:///etc/passwd HTTP/1.1")
        # A public name that resolves to a private address
        resolve = socket.getaddrinfo
        monkeypatch.setattr(socket, "getaddrinfo", lambda host, *a, **k: resolve("127.0.0.1" if host == "rebind.example.com" else host, *a, **k))
        assert b" 403 " in _request(proxy, f"CONNECT rebind.example.com:{port} HTTP/1.1")
    with GuardedProxy(address_allowed=lambda _a: True) as proxy:
        assert b" 403 " in _request(proxy, "CONNECT 127.0.0.1:22 HTTP/1.1")
    assert media_server.hits == []


def test_proxy_forwards_allowed_requests(media_server):
    port = media_server.server_address[1]
    with GuardedProxy(address_allowed=lambda _a: True, allowed_ports=None) as proxy:
        answer = _request(proxy, f"GET http://127.0.0.1:{port}/tone.wav HTTP/1.1\r\nHost: x")
        assert b" 200 " in answer and answer.endswith(_Media.audio)
        assert _request(proxy, f"GET http://127.0.0.1:{port}/nope HTTP/1.1\r\nHost: x").startswith(b"HTTP/1.0 404")


def _download(url, directory, max_bytes=10_000_000, address_allowed=lambda address: address == "127.0.0.1"):
    pytest.importorskip("yt_dlp")
    directory.mkdir()
    with GuardedProxy(address_allowed=address_allowed, allowed_ports=None) as proxy:
        return subprocess.run(build_download_command(url, directory, proxy.url, max_bytes), env=download_environment(directory),
                              cwd=directory, capture_output=True, text=True, timeout=90)


def test_download_with_yt_dlp(media_server, tmp_path):
    base = f"http://127.0.0.1:{media_server.server_address[1]}"

    result = _download(f"{base}/feed.xml", tmp_path / "feed")
    path, title = find_download(tmp_path / "feed")
    assert path is not None, result.stderr
    assert path.read_bytes() == _Media.audio
    assert title == "Episode 2"  # the newest episode only
    assert "/tone.wav?1" not in media_server.hits

    _download(f"{base}/redirect", tmp_path / "redirect")
    assert find_download(tmp_path / "redirect")[0].suffix == ".wav"


def test_failed_downloads_are_explained(media_server, tmp_path):
    base = f"http://127.0.0.1:{media_server.server_address[1]}"

    result = _download(f"{base}/tone.wav", tmp_path / "big", max_bytes=1000)
    assert find_download(tmp_path / "big")[0] is None
    assert "larger" in explain_failure(result.stdout + result.stderr)

    result = _download(f"{base}/private", tmp_path / "private")
    assert result.returncode != 0 and find_download(tmp_path / "private")[0] is None
    assert "403" in explain_failure(result.stdout + "\n" + result.stderr)

    # With the real address check nothing on this machine is reachable at all.
    media_server.hits.clear()
    result = _download(f"{base}/tone.wav", tmp_path / "local", address_allowed=is_public_address)
    assert result.returncode != 0 and media_server.hits == []


def test_find_download_cleans_the_title(tmp_path):
    (tmp_path / "media.m4a").write_bytes(b"x")
    (tmp_path / "title.txt").write_text("AC/DC: \x1b[31mLive\u202e\\ now \nsecond line", encoding="utf-8")
    assert find_download(tmp_path) == (tmp_path / "media.m4a", "AC-DC: [31mLive- now")


def test_explain_failure():
    assert explain_failure("[x] a\nERROR: [youtube] abc: Video unavailable\n") == "[youtube] abc: Video unavailable"
    assert explain_failure("ERROR: No route; please report this issue on  https://github.com/yt-dlp/yt-dlp/issues") == "No route"
    assert "live stream" in explain_failure("[download] Foo does not pass filter (!is_live), skipping ..")
    assert explain_failure("") == "No audio was found behind this link."

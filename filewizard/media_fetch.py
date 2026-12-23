"""
Downloads the audio behind a YouTube, podcast or direct media link with yt-dlp.

The link comes from a user and yt-dlp follows redirects, feeds and playlists on its own, so checking
the URL alone would not keep it away from the server's own network. yt-dlp therefore runs as a child
process whose only way out is GuardedProxy, which resolves every host itself and connects to public
addresses only. That also covers redirects and DNS names that change between check and use.
"""

import ipaddress
import logging
import os
import select
import shutil
import socket
import socketserver
import sys
import threading
from pathlib import Path
from typing import Callable, List, Optional
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

MAX_URL_LENGTH = 2048
ALLOWED_PORTS = frozenset({80, 443, 8080, 8443})
CONNECT_TIMEOUT = 20
IDLE_TIMEOUT = 120
_MAX_HEADER_BYTES = 64 * 1024
_NAT64 = ipaddress.ip_network("64:ff9b::/96")


def is_public_address(address: str) -> bool:
    """False for loopback, private, link-local (cloud metadata), multicast and reserved addresses."""
    ip = ipaddress.ip_address(address.split("%", 1)[0])
    if isinstance(ip, ipaddress.IPv6Address):
        # IPv6 addresses that stand for an IPv4 one are judged by that one.
        if ip in _NAT64:
            ip = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        else:
            ip = ip.ipv4_mapped or ip.sixtofour or (ip.teredo[1] if ip.teredo else None) or ip
    return ip.is_global and not ip.is_multicast


def validate_media_url(url: Optional[str]) -> str:
    """Accepts public http(s) links without credentials. Raises ValueError with a readable message."""
    url = (url or "").strip()
    if not url:
        raise ValueError("A link is required.")
    if len(url) > MAX_URL_LENGTH or any(ch.isspace() or not ch.isprintable() for ch in url):
        raise ValueError("This is not a valid link.")
    try:
        parts = urlsplit(url)
        host, port = parts.hostname, parts.port
    except ValueError:
        raise ValueError("This is not a valid link.") from None
    if parts.scheme.lower() not in ("http", "https") or not host:
        raise ValueError("Only http:// and https:// links are supported.")
    if parts.username is not None or parts.password is not None:
        raise ValueError("Links with a user name or password are not supported.")
    if port is not None and port not in ALLOWED_PORTS:
        raise ValueError(f"Links to port {port} are not allowed.")
    try:
        public = is_public_address(host)
    except ValueError:  # a host name; checked by GuardedProxy when it is resolved
        public = host.lower().rstrip(".") != "localhost"
    if not public:
        raise ValueError("Links to private or local addresses are not allowed.")
    return url


class _ProxyHandler(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.settimeout(IDLE_TIMEOUT)
        try:
            head, rest = self._read_head()
            method, target, version = head.split(b"\r\n", 1)[0].decode("latin-1").split(" ", 2)
        except (OSError, ValueError):
            return
        try:
            if method == "CONNECT":
                host, _, port = target.rpartition(":")
                upstream = self.server.connect(host.strip("[]"), int(port))
                forward = rest
            else:
                parts = urlsplit(target)
                if parts.scheme != "http" or not parts.hostname:
                    raise PermissionError("unsupported request")
                upstream = self.server.connect(parts.hostname, parts.port or 80)
                path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
                # One request per connection, so a later request can't reuse it for another host.
                headers = [line for line in head.split(b"\r\n")[1:]
                           if line and not line.lower().startswith((b"connection:", b"proxy-"))]
                forward = b"\r\n".join([f"{method} {path} {version}".encode("latin-1"), *headers, b"Connection: close", b"", b""]) + rest
        except PermissionError as e:
            logger.warning("Link import: blocked a connection to %s (%s).", target[:200], e)
            self._reply(b"403 Forbidden")
            return
        except (OSError, ValueError):
            self._reply(b"502 Bad Gateway")
            return
        with upstream:
            try:
                if method == "CONNECT":
                    self.request.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
                if forward:
                    upstream.sendall(forward)
                self._tunnel(upstream)
            except OSError:
                pass

    def _read_head(self) -> tuple:
        data = b""
        while b"\r\n\r\n" not in data:
            block = self.request.recv(8192)
            if not block or len(data) > _MAX_HEADER_BYTES:
                raise ValueError("bad request")
            data += block
        head, rest = data.split(b"\r\n\r\n", 1)
        return head, rest

    def _reply(self, status: bytes):
        try:
            self.request.sendall(b"HTTP/1.1 " + status + b"\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        except OSError:
            pass

    def _tunnel(self, upstream: socket.socket):
        peers = {self.request: upstream, upstream: self.request}
        while True:
            readable, _, _ = select.select(list(peers), [], [], IDLE_TIMEOUT)
            if not readable:
                return
            for source in readable:
                block = source.recv(65536)
                if not block:
                    return
                peers[source].sendall(block)


class GuardedProxy(socketserver.ThreadingTCPServer):
    """An HTTP proxy on a random loopback port that only connects to public addresses. Use as a context manager."""

    daemon_threads = True
    block_on_close = False

    def __init__(self, address_allowed: Callable[[str], bool] = is_public_address, allowed_ports=ALLOWED_PORTS):
        self._address_allowed = address_allowed
        self._allowed_ports = allowed_ports
        super().__init__(("127.0.0.1", 0), _ProxyHandler)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def __enter__(self):
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *_exc):
        self.shutdown()
        self.server_close()

    def handle_error(self, request, client_address):
        logger.debug("Link import: proxy connection failed.", exc_info=True)

    def connect(self, host: str, port: int) -> socket.socket:
        if self._allowed_ports is not None and port not in self._allowed_ports:
            raise PermissionError(f"port {port} is not allowed")
        error: Exception = PermissionError("private or local address")
        for family, kind, proto, _name, address in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM):
            if not self._address_allowed(address[0]):
                continue
            upstream = socket.socket(family, kind, proto)
            try:
                upstream.settimeout(CONNECT_TIMEOUT)
                upstream.connect(address)  # the address that was checked, not the name
                upstream.settimeout(IDLE_TIMEOUT)
                return upstream
            except OSError as e:
                upstream.close()
                error = e
        raise error


# Protocols yt-dlp downloads itself; others would start external programs that ignore the proxy.
_PROTOCOLS = "[protocol~='^(https?|m3u8|m3u8_native|http_dash_segments)$']"
_FORMATS = f"ba{_PROTOCOLS}/b[height<=480]{_PROTOCOLS}/b{_PROTOCOLS}"


def build_download_command(url: str, directory: Path, proxy_url: str, max_bytes: int, max_minutes: float = 0) -> List[str]:
    filters = "!is_live & live_status!=?is_upcoming"
    if max_minutes > 0:
        filters += f" & duration<=?{int(max_minutes * 60)}"
    command = [
        sys.executable, "-I", "-m", "yt_dlp",
        "--ignore-config", "--no-plugin-dirs", "--no-cache-dir", "--no-remote-components", "--no-progress",
        "--proxy", proxy_url, "--socket-timeout", "30", "--retries", "5",
        # One recording per link: the video itself, or the newest episode of a feed.
        "--no-playlist", "--playlist-items", "1",
        "--match-filters", filters, "--max-filesize", str(max_bytes),
        "--format", _FORMATS, "--downloader", "native", "--fixup", "never", "--ffmpeg-location", "/nonexistent",
        "--no-mtime", "--paths", str(directory), "--output", "media.%(ext)s",
        "--print-to-file", "after_move:%(title)s", str(directory / "title.txt"),
    ]
    # YouTube needs a JavaScript runtime; the "deno" package installs one next to the interpreter.
    deno = shutil.which("deno", path=os.pathsep.join([str(Path(sys.executable).parent), os.environ.get("PATH", "")]))
    if deno:
        command += ["--js-runtimes", f"deno:{deno}"]
    if _ca_settings():
        command += ["--compat-options", "no-certifi"]  # otherwise yt-dlp ignores them
    return command + ["--", url]


def _ca_settings() -> dict:
    """Certificate settings of the server, e.g. for a network with its own certificate authority."""
    return {name: os.environ[name] for name in ("SSL_CERT_FILE", "SSL_CERT_DIR") if os.environ.get(name)}


def download_environment(directory: Path) -> dict:
    """A minimal environment: no application secrets, no proxy settings, caches inside the job's directory."""
    return {"PATH": os.environ.get("PATH", os.defpath), "HOME": str(directory), "LANG": "C.UTF-8", "TMPDIR": str(directory),
            **_ca_settings()}


def find_download(directory: Path) -> tuple:
    """Returns (file, title) of a finished download, or (None, '')."""
    media = next((p for p in sorted(directory.glob("media.*")) if p.suffix not in (".part", ".ytdl") and p.is_file()
                  and not p.is_symlink() and p.stat().st_size), None)
    if media is None:
        return None, ""
    try:
        title = (directory / "title.txt").read_text(encoding="utf8", errors="replace").splitlines()[0]
    except (OSError, IndexError):
        title = ""
    title = "".join(ch for ch in title if ch.isprintable()).replace("/", "-").replace("\\", "-")
    return media, " ".join(title.split())[:150]


def explain_failure(output: str) -> str:
    """The most useful line of yt-dlp's output for the job's error message."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    for line in reversed(lines):
        if line.startswith("ERROR:"):
            # Without yt-dlp's request to report the problem to its developers
            return line[len("ERROR:"):].split("; please report this issue on", 1)[0].strip()[:500]
    if any("larger than max-filesize" in line for line in lines):
        return "The recording is larger than the upload size limit."
    if any("does not pass filter" in line for line in lines):
        return "The recording is a live stream or longer than allowed."
    return "No audio was found behind this link."

"""Turns text, Markdown, EPUB and PDF files into chapters of plain text for text-to-speech."""

import posixpath
import re
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import List, Optional
from urllib.parse import unquote, urlsplit

import yaml

MARKDOWN_EXTENSIONS = frozenset({".md", ".markdown"})
# Files picked up from ZIP batches and accepted by the API. Other text files work as single uploads.
TTS_EXTENSIONS = frozenset({".txt", ".epub", ".pdf"}) | MARKDOWN_EXTENSIONS

DEFAULT_SKIP_CHARACTERS = "*_#~`|^\\"
MAX_SKIP_CHARACTERS = 100
MAX_SKIP_CHAPTERS_LENGTH = 1000

# Limits for untrusted EPUB archives.
MAX_EPUB_MEMBER_BYTES = 32 * 1024 * 1024
MAX_EPUB_TOTAL_BYTES = 256 * 1024 * 1024
MAX_COVER_BYTES = 10 * 1024 * 1024
MAX_TOC_DEPTH = 2

_BLOCK_TAGS = frozenset({
    "address", "article", "aside", "blockquote", "body", "br", "caption", "dd", "div", "dl", "dt", "figcaption",
    "figure", "footer", "form", "h1", "h2", "h3", "h4", "h5", "h6", "header", "hr", "li", "main", "ol", "p", "pre",
    "section", "table", "td", "th", "tr", "ul",
})
_HEADINGS = {f"h{n}": n for n in range(1, 7)}
_VOID_TAGS = frozenset({"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"})
_SKIPPED_TAGS = frozenset({"head", "script", "style", "nav", "svg", "rt", "rp", "template", "audio", "video"})
# epub:type / role values that are page furniture rather than text to read aloud.
_SKIPPED_TYPES = frozenset({
    "pagebreak", "noteref", "footnote", "footnotes", "endnote", "endnotes", "rearnote", "rearnotes", "toc", "landmarks",
    "page-list", "index", "titlepage", "copyright-page", "colophon",
})
_FRONT_MATTER_TITLE_RE = re.compile(
    r"(cover|title ?page|half ?title|(table of )?contents|copyright( page)?|imprint|colophon|index|bibliography"
    r"|(end|foot)?notes|also by .*|(the )?(full )?project gutenberg.*licen[sc]e"
    r"|umschlag|titelseite|inhalt(sverzeichnis)?|impressum|register|literaturverzeichnis|anmerkungen"
    r"|couverture|page de titre|table des matières|sommaire|mentions légales"
    r"|cubierta|portada|índice|créditos|copertina|frontespizio|indice)",
    re.I,
)
_URL_RE = re.compile(r"\bhttps?://([^\s/<>()\[\]]+)[^\s<>()\[\]]*", re.I)
_SENTENCE_END_RE = re.compile(r"(?<=[.!?…])[\"'”’»)\]]*\s+|(?<=[。！？])")
_APOSTROPHES = "'’"


@dataclass
class Chapter:
    title: str
    text: str
    front_matter: bool = False


@dataclass
class Book:
    chapters: List[Chapter] = field(default_factory=list)
    title: str = ""
    author: str = ""
    cover: Optional[bytes] = None


class _HtmlBlocks(HTMLParser):
    """
    Collects ("id", anchor), ("heading", level, text) and ("text", text) items in document order.
    Only the given `anchors` are reported, because they end a paragraph; others (page numbers, note
    references) sit in the middle of sentences.
    A tolerant HTML parser is used on purpose: many EPUBs are not well-formed XHTML.
    """

    def __init__(self, skip_tags=frozenset(), anchors=frozenset()):
        super().__init__(convert_charrefs=True)
        self.items: List[tuple] = []
        self._skip_tags = _SKIPPED_TAGS | skip_tags
        self._anchors = anchors
        self._buffer: List[str] = []
        self._heading = 0
        self._in_list_item = False
        self._skipping: Optional[str] = None  # tag whose content is being skipped, and its nesting depth
        self._skip_depth = 0

    def flush(self):
        text = " ".join("".join(self._buffer).split())
        self._buffer = []
        if not text:
            return
        if (self._heading or self._in_list_item) and text[-1].isalnum():
            spoken = text + "."  # a pause; otherwise the voice runs on into the next paragraph
        else:
            spoken = text
        self.items.append(("heading", self._heading, text, spoken) if self._heading else ("text", spoken))

    def handle_starttag(self, tag, attrs):
        if self._skipping:
            if tag == self._skipping:
                self._skip_depth += 1
            return
        attrs = {name: value or "" for name, value in attrs}
        types = {t.removeprefix("doc-") for t in f"{attrs.get('epub:type', '')} {attrs.get('role', '')}".lower().split()}
        if tag in _BLOCK_TAGS:
            self.flush()
        if attrs.get("id") in self._anchors:
            self.flush()
            self.items.append(("id", attrs["id"]))
        if tag not in _VOID_TAGS and (tag in self._skip_tags or types & _SKIPPED_TYPES or attrs.get("aria-hidden") == "true"):
            self._skipping, self._skip_depth = tag, 1
            return
        if tag in _HEADINGS:
            self._heading = _HEADINGS[tag]
        elif tag == "li":
            self._in_list_item = True

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in _VOID_TAGS:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if self._skipping:
            if tag == self._skipping:
                self._skip_depth -= 1
                if self._skip_depth == 0:
                    self._skipping = None
            return
        if tag in _BLOCK_TAGS:
            self.flush()
        if tag in _HEADINGS:
            self._heading = 0
        elif tag == "li":
            self._in_list_item = False

    def handle_data(self, data):
        if not self._skipping:
            self._buffer.append(data)


def html_items(markup: str, skip_tags=frozenset(), anchors=frozenset()) -> List[tuple]:
    parser = _HtmlBlocks(skip_tags, anchors)
    parser.feed(markup)
    parser.close()
    parser.flush()
    return parser.items


def _spoken(item: tuple) -> str:
    return item[3] if item[0] == "heading" else item[1]


def _chapter(title: str, paragraphs: List[str]) -> Optional[Chapter]:
    text = "\n\n".join(paragraphs)
    if not any(ch.isalnum() for ch in text):
        return None
    title = " ".join(title.split())[:200]
    return Chapter(title, text, bool(_FRONT_MATTER_TITLE_RE.fullmatch(title.strip(" .:"))))


# --- Markdown -----------------------------------------------------------------------------------
_YAML_HEADER_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n(?:---|\.\.\.)[ \t]*(?:\r?\n|\Z)", re.S)

_FOOTNOTE_RE = re.compile(r"^\[\^[^\]\s]+\]:.*(?:\n[ \t]+\S.*)*", re.M)
_FOOTNOTE_REF_RE = re.compile(r"\[\^[^\]\s]+\]")


def _parse_markdown(source: str) -> Book:
    from markdown_it import MarkdownIt

    book = Book()
    header = _YAML_HEADER_RE.match(source)
    if header:
        try:
            meta = yaml.safe_load(header.group(1))
        except yaml.YAMLError:
            meta = None
        if isinstance(meta, dict):
            source = source[header.end():]
            author = meta.get("author") or ""
            book.title = str(meta.get("title") or "")
            book.author = ", ".join(str(a) for a in author) if isinstance(author, list) else str(author)

    source = _FOOTNOTE_REF_RE.sub("", _FOOTNOTE_RE.sub("", source))
    rendered = MarkdownIt("commonmark", {"html": True}).enable(["table", "strikethrough"]).render(source)
    # Code blocks (<pre>) are not meant to be read aloud.
    items = html_items(rendered, skip_tags=frozenset({"pre"}))
    levels = [item[1] for item in items if item[0] == "heading"]
    # Chapters start at the highest heading level that is used more than once: a single H1 is the title.
    split_level = next((level for level in range(1, 7) if levels.count(level) > 1), 0)
    title, paragraphs = "", []
    for item in items:
        if item[0] == "heading":
            if item[1] == 1 and not book.title:
                book.title = item[2] if levels.count(1) == 1 else ""
            if item[1] == split_level:
                book.chapters.append(_chapter(title or book.title, paragraphs))
                title, paragraphs = item[2], []
        paragraphs.append(_spoken(item))
    book.chapters.append(_chapter(title or book.title, paragraphs))
    return book


# --- EPUB ---------------------------------------------------------------------------------------
def _local(tag) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


class _Epub:
    """Reads members of an EPUB in memory (nothing is extracted to disk) within size limits."""

    def __init__(self, path: Path):
        self._zip = zipfile.ZipFile(path)
        self._read = 0

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self._zip.close()

    def read(self, name: str, limit: int = MAX_EPUB_MEMBER_BYTES) -> bytes:
        with self._zip.open(name) as member:
            data = member.read(limit + 1)
        self._read += len(data)
        if len(data) > limit or self._read > MAX_EPUB_TOTAL_BYTES:
            raise ValueError("The EPUB is too large to process.")
        return data

    def xml(self, name: str) -> ET.Element:
        data = self.read(name)
        if b"<!ENTITY" in data:
            raise ValueError("The EPUB contains XML entity declarations, which are not supported.")
        return ET.fromstring(data)


def _resolve(base: str, href: str) -> tuple:
    """Resolves an href relative to the file `base`; returns (path in the archive, fragment)."""
    parts = urlsplit(href)
    path = unquote(parts.path)
    return (posixpath.normpath(posixpath.join(posixpath.dirname(base), path)) if path else base), unquote(parts.fragment)


def _toc_from_nav(nav: ET.Element, base: str) -> List[tuple]:
    entries = []

    def walk(ol, depth):
        for li in ol:
            if _local(li.tag) != "li":
                continue
            for child in li:
                if _local(child.tag) == "a" and child.get("href"):
                    entries.append((*_resolve(base, child.get("href")), " ".join("".join(child.itertext()).split())))
                elif _local(child.tag) == "ol" and depth < MAX_TOC_DEPTH:
                    walk(child, depth + 1)

    for element in nav.iter():
        if _local(element.tag) == "nav" and "toc" in (element.get("{http://www.idpf.org/2007/ops}type") or "").split():
            for child in element:
                if _local(child.tag) == "ol":
                    walk(child, 1)
            break
    return entries


def _toc_from_ncx(ncx: ET.Element, base: str) -> List[tuple]:
    entries = []

    def walk(parent, depth):
        for point in parent:
            if _local(point.tag) != "navPoint":
                continue
            label = next(("".join(c.itertext()) for c in point if _local(c.tag) == "navLabel"), "")
            src = next((c.get("src") for c in point if _local(c.tag) == "content"), None)
            if src:
                entries.append((*_resolve(base, src), " ".join(label.split())))
            if depth < MAX_TOC_DEPTH:
                walk(point, depth + 1)

    for element in ncx.iter():
        if _local(element.tag) == "navMap":
            walk(element, 1)
            break
    return entries


def _parse_epub(path: Path) -> Book:
    book = Book()
    try:
        with _Epub(path) as epub:
            container = epub.xml("META-INF/container.xml")
            opf_name = next(e.get("full-path") for e in container.iter() if _local(e.tag) == "rootfile")
            opf = epub.xml(opf_name)

            manifest, spine, cover_id, ncx_id = {}, [], None, None
            for element in opf.iter():
                tag = _local(element.tag)
                if tag == "title" and not book.title:
                    book.title = " ".join((element.text or "").split())
                elif tag == "creator" and element.text:
                    book.author = ", ".join(filter(None, [book.author, " ".join(element.text.split())]))
                elif tag == "meta" and element.get("name") == "cover":
                    cover_id = element.get("content")
                elif tag == "item" and element.get("href"):
                    manifest[element.get("id")] = (_resolve(opf_name, element.get("href"))[0], element.get("media-type") or "",
                                                   (element.get("properties") or "").split())
                elif tag == "spine":
                    ncx_id = element.get("toc")
                elif tag == "itemref" and element.get("linear") != "no":
                    spine.append(element.get("idref"))

            nav_name = next((name for name, _type, props in manifest.values() if "nav" in props), None)
            ncx_name = manifest[ncx_id][0] if ncx_id in manifest else next(
                (name for name, media_type, _props in manifest.values() if media_type == "application/x-dtbncx+xml"), None)
            toc = []
            for name, parse in ((nav_name, _toc_from_nav), (ncx_name, _toc_from_ncx)):
                if name and not toc:
                    try:
                        toc = parse(epub.xml(name), name)
                    except (ET.ParseError, KeyError):
                        toc = []  # broken table of contents: fall back to one chapter per file
            starts = {}
            for doc_name, fragment, title in toc:
                starts.setdefault((doc_name, fragment), title)

            cover = next((name for name, media_type, props in manifest.values()
                          if "cover-image" in props and media_type.startswith("image/")), None)
            if not cover and cover_id in manifest and manifest[cover_id][1].startswith("image/"):
                cover = manifest[cover_id][0]
            if cover:
                try:
                    data = epub.read(cover, MAX_COVER_BYTES)
                    if data.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")):
                        book.cover = data
                except (KeyError, ValueError):
                    pass

            title, paragraphs, in_toc_chapter = "", [], False

            def finish():
                book.chapters.append(_chapter(title, paragraphs))

            for idref in spine:
                doc_name, media_type, props = manifest.get(idref, ("", "", []))
                if media_type not in ("application/xhtml+xml", "text/html") or "nav" in props:
                    continue
                try:
                    markup = epub.read(doc_name).decode("utf-8-sig", errors="replace")
                except KeyError:
                    continue
                items = html_items(markup, anchors={fragment for name, fragment in starts if name == doc_name and fragment})
                if (doc_name, "") in starts:
                    finish()
                    title, paragraphs, in_toc_chapter = starts[(doc_name, "")], [], True
                elif not in_toc_chapter:
                    # Not in the table of contents (or there is none): a chapter of its own.
                    finish()
                    title, paragraphs = next((i[2] for i in items if i[0] == "heading"), ""), []
                for item in items:
                    if item[0] == "id":
                        finish()
                        title, paragraphs, in_toc_chapter = starts[(doc_name, item[1])], [], True
                    else:
                        paragraphs.append(_spoken(item))
            finish()
    except (zipfile.BadZipFile, KeyError, StopIteration, ET.ParseError, RuntimeError, NotImplementedError) as e:
        raise ValueError(f"Not a readable EPUB file (DRM-protected or damaged?): {e}") from e
    return book


# --- Entry points -------------------------------------------------------------------------------
def _parse_pdf(path: Path) -> Book:
    import pypdf

    pages = [page.extract_text() or "" for page in pypdf.PdfReader(str(path)).pages]
    return Book([_chapter("", pages)])


def load_book(path: Path) -> Book:
    """Reads a file into chapters. Raises ValueError with a readable message when there is no text in it."""
    suffix = path.suffix.lower()
    if suffix == ".epub":
        book = _parse_epub(path)
    elif suffix == ".pdf":
        book = _parse_pdf(path)
    else:
        try:
            source = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            raise ValueError("Text-to-speech needs a text, Markdown, EPUB or PDF file (text must be UTF-8).") from None
        book = _parse_markdown(source) if suffix in MARKDOWN_EXTENSIONS else Book([_chapter("", [source])])
    book.chapters = [chapter for chapter in book.chapters if chapter]
    if not book.chapters:
        raise ValueError("No readable text was found in the file.")
    for number, chapter in enumerate(book.chapters, 1):
        chapter.title = chapter.title or (book.title if len(book.chapters) == 1 else f"Section {number}")
    return book


def parse_skip_chapters(spec: Optional[str]) -> tuple:
    """Parses "1-3, 7, Appendix" into (set of chapter numbers, list of case-folded title parts)."""
    numbers, titles = set(), []
    if spec and len(spec) > MAX_SKIP_CHAPTERS_LENGTH:
        raise ValueError(f"The list of chapters to skip is too long (at most {MAX_SKIP_CHAPTERS_LENGTH} characters).")
    for part in (p.strip() for p in (spec or "").split(",")):
        match = re.fullmatch(r"(\d{1,5})(?:\s*-\s*(\d{1,5}))?", part)
        if match:
            first, last = int(match.group(1)), int(match.group(2) or match.group(1))
            if first < 1 or last < first:
                raise ValueError(f"Invalid chapter range '{part}'.")
            numbers.update(range(first, last + 1))
        elif part:
            titles.append(part.casefold())
    return numbers, titles


def select_chapters(book: Book, skip_chapters: Optional[str] = "", skip_front_matter: bool = True) -> List[Chapter]:
    """The chapters to read. Numbers count from 1 in the order of the file, front matter included."""
    numbers, titles = parse_skip_chapters(skip_chapters)
    selected = [
        chapter for number, chapter in enumerate(book.chapters, 1)
        if number not in numbers
        and not any(part in chapter.title.casefold() for part in titles)
        # A file with a single chapter is read whatever it is called.
        and not (skip_front_matter and chapter.front_matter and len(book.chapters) > 1)
    ]
    if not selected:
        raise ValueError("Every chapter is skipped; there is nothing left to read.")
    return selected


def _spoken_url(match: re.Match) -> str:
    """The host name, plus the punctuation of the sentence if the URL ends with it."""
    end = match.group(0)[-1]
    return match.group(1).rstrip(".,;:!?") + (end if end in ".,;:!?" else "")


def clean_for_speech(text: str, skip_characters: str = DEFAULT_SKIP_CHARACTERS) -> str:
    """
    Normalizes text for a speech engine: drops invisible characters, shortens URLs to their host
    and removes `skip_characters`. A skipped character between two letters becomes a space
    ("snake_case", "one—two"); apostrophes just disappear.
    """
    text = _URL_RE.sub(_spoken_url, unicodedata.normalize("NFC", text))
    # "Cf": soft hyphens, zero-width characters, byte order marks; "Cc": control characters.
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch) not in ("Cf", "Cc"))
    if skip_characters:
        skipped = re.escape(skip_characters)
        spaced = re.escape("".join(ch for ch in skip_characters if ch not in _APOSTROPHES))
        if spaced:
            text = re.sub(rf"(?<=\w)[{spaced}]+(?=\w)", " ", text)
        text = re.sub(f"[{skipped}]", "", text)
    text = re.sub(r"[^\S\n]+", " ", text)
    return re.sub(r" ?\n[ \n]*\n ?", "\n\n", text).strip()


def split_for_speech(text: str, limit: int) -> List[str]:
    """Splits text into pieces of at most `limit` characters, at paragraph or sentence ends where possible."""
    pieces, current = [], ""

    def add(part: str, separator: str):
        nonlocal current
        if current and len(current) + len(separator) + len(part) > limit:
            pieces.append(current)
            current = ""
        current = f"{current}{separator}{part}" if current else part

    for paragraph in text.split("\n\n"):
        separator = "\n\n"
        for sentence in _SENTENCE_END_RE.split(" ".join(paragraph.split())):
            while len(sentence) > limit:
                cut = sentence.rfind(" ", limit // 2, limit)
                cut = cut if cut > 0 else limit
                add(sentence[:cut], separator)
                sentence, separator = sentence[cut:].lstrip(), " "
            if sentence:
                add(sentence, separator)
                separator = " "
    if current:
        pieces.append(current)
    # Engines fail on, or read out loud, pieces without any letters or digits ("...", "* * *").
    return [piece for piece in pieces if any(ch.isalnum() for ch in piece)]

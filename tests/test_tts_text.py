"""Tests for the chapter extraction and text clean-up behind text-to-speech."""

import zipfile

import pytest

from filewizard import tts_text
from filewizard.tts_text import (
    clean_for_speech,
    load_book,
    parse_skip_chapters,
    select_chapters,
    split_for_speech,
)

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32
CONTAINER = """<?xml version="1.0"?><container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" version="1.0">
<rootfiles><rootfile full-path="OEBPS/book.opf" media-type="application/oebps-package+xml"/></rootfiles></container>"""
OPF = """<?xml version="1.0"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
<dc:title>The Test Book</dc:title><dc:creator>Ada Writer</dc:creator></metadata>
<manifest>{manifest}<item id="img" href="cover.png" media-type="image/png" properties="cover-image"/></manifest>
<spine toc="ncx">{spine}</spine></package>"""
NAV = """<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops"><body>
<nav epub:type="toc"><ol>{entries}</ol></nav></body></html>"""


def page(body: str) -> str:
    return ('<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
            f"<head><title>Not read</title></head><body>{body}</body></html>")


def make_epub(path, docs: dict, toc=None, container=CONTAINER):
    """`docs` maps file names to XHTML bodies in reading order; `toc` is a list of (href, title)."""
    manifest = "".join(f'<item id="d{i}" href="{name}" media-type="application/xhtml+xml"/>' for i, name in enumerate(docs))
    if toc is not None:
        manifest += '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
    spine = "".join(f'<itemref idref="d{i}"/>' for i in range(len(docs)))
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip")
        zf.writestr("META-INF/container.xml", container)
        zf.writestr("OEBPS/book.opf", OPF.format(manifest=manifest, spine=spine))
        zf.writestr("OEBPS/cover.png", PNG)
        if toc is not None:
            zf.writestr("OEBPS/nav.xhtml", NAV.format(entries="".join(f'<li><a href="{h}">{t}</a></li>' for h, t in toc)))
        for name, body in docs.items():
            zf.writestr(f"OEBPS/{name}", page(body))
    return path


@pytest.fixture
def epub(tmp_path):
    return make_epub(
        tmp_path / "book.epub",
        {
            "copy.xhtml": "<p>All rights reserved.</p>",
            "one.xhtml": '<h1>One</h1><p>First<span epub:type="pagebreak" id="p5" title="5">5</span> <a id="x"></a>chapter'
                         '<a epub:type="noteref" href="#n">1</a>.</p><script>evil()</script>',
            "one_b.xhtml": "<p>Still chapter one.</p>",
            "two.xhtml": '<h1 id="a">Two</h1><p>Second.</p><h1 id="b">Three</h1><p>Third.</p>'
                         '<aside epub:type="footnote"><p>A footnote.</p></aside>',
        },
        toc=[("copy.xhtml", "Copyright"), ("one.xhtml", "Chapter One"), ("two.xhtml#a", "Chapter Two"), ("two.xhtml#b", "Chapter Three")],
    )


def test_epub_chapters_follow_the_table_of_contents(epub):
    book = load_book(epub)
    assert (book.title, book.author, book.cover) == ("The Test Book", "Ada Writer", PNG)
    assert [c.title for c in book.chapters] == ["Copyright", "Chapter One", "Chapter Two", "Chapter Three"]
    assert book.chapters[1].text == "One.\n\nFirst chapter.\n\nStill chapter one."
    assert book.chapters[2].text == "Two.\n\nSecond."
    assert book.chapters[3].text == "Three.\n\nThird."  # without the footnote


def test_chapter_selection(epub):
    book = load_book(epub)

    def titles(*args, **kwargs):
        return [c.title for c in select_chapters(book, *args, **kwargs)]

    assert titles() == ["Chapter One", "Chapter Two", "Chapter Three"]
    assert titles(skip_front_matter=False)[0] == "Copyright"
    assert titles("2, three") == ["Chapter Two"]
    assert titles("1-3") == ["Chapter Three"]
    with pytest.raises(ValueError, match="nothing left"):
        titles("chapter")


def test_epub_without_table_of_contents_uses_files_and_headings(tmp_path):
    book = load_book(make_epub(tmp_path / "b.epub", {"a.xhtml": "<h2>Intro</h2><p>Hello.</p>", "b.xhtml": "<p>World.</p>"}))
    assert [(c.title, c.text) for c in book.chapters] == [("Intro", "Intro.\n\nHello."), ("Section 2", "World.")]


def test_text_before_the_first_table_of_contents_entry_is_kept(tmp_path):
    book = load_book(make_epub(tmp_path / "b.epub", {"a.xhtml": "<p>Dedication text.</p>", "b.xhtml": "<p>Body.</p>"},
                               toc=[("b.xhtml", "Start")]))
    assert [c.text for c in book.chapters] == ["Dedication text.", "Body."]


def test_epub_limits_and_damaged_files(tmp_path, monkeypatch):
    entity = '<!DOCTYPE x [<!ENTITY a "aaaa">]>' + CONTAINER.split("?>", 1)[1]
    with pytest.raises(ValueError, match="entity"):
        load_book(make_epub(tmp_path / "entity.epub", {"a.xhtml": "<p>x</p>"}, container=entity))

    big = make_epub(tmp_path / "big.epub", {"a.xhtml": "<p>" + "x" * 5000 + "</p>"})
    monkeypatch.setattr(tts_text, "MAX_EPUB_TOTAL_BYTES", 4000)
    with pytest.raises(ValueError, match="too large"):
        load_book(big)

    broken = tmp_path / "broken.epub"
    broken.write_bytes(b"not a zip")
    with pytest.raises(ValueError, match="Not a readable EPUB"):
        load_book(broken)


def test_markdown(tmp_path):
    path = tmp_path / "notes.md"
    path.write_text("---\ntitle: My Notes\nauthor: [Ann, Bob]\n---\n# Notes\nIntro *text*[^1] with [a link](https://example.com/x).\n\n"
                    "[^1]: A note\n    on two lines.\n\n"
                    "## Setup\n- one\n- two\n\n```sh\nrm -rf /\n```\n\n## Usage\nRun `it`.\n", encoding="utf-8")
    book = load_book(path)
    assert (book.title, book.author) == ("My Notes", "Ann, Bob")
    assert [c.title for c in book.chapters] == ["My Notes", "Setup", "Usage"]
    assert book.chapters[0].text == "Notes.\n\nIntro text with a link."
    assert book.chapters[1].text == "Setup.\n\none.\n\ntwo."  # no code block
    assert book.chapters[2].text == "Usage.\n\nRun it."


def test_plain_text_and_unreadable_files(tmp_path):
    text = tmp_path / "a.txt"
    text.write_text("# Not a heading\nHello.", encoding="utf-8")
    assert load_book(text).chapters[0].text == "# Not a heading\nHello."
    text.write_text(" \n* * *\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No readable text"):
        load_book(text)
    text.write_bytes(b"\xff\xfe\x00\x81")
    with pytest.raises(ValueError, match="UTF-8"):
        load_book(text)


def test_parse_skip_chapters():
    assert parse_skip_chapters("1-3, 7 ,Appendix,") == ({1, 2, 3, 7}, ["appendix"])
    assert parse_skip_chapters(None) == (set(), [])
    for bad in ("3-1", "0"):
        with pytest.raises(ValueError):
            parse_skip_chapters(bad)


def test_clean_for_speech():
    assert clean_for_speech("**Bold** snake_case ~x~ a|b") == "Bold snake case x a b"
    assert clean_for_speech("See https://www.example.com/a/b?c=1#d.") == "See www.example.com."
    assert clean_for_speech("At http://example.com. Or (https://example.org/x) here") == "At example.com. Or (example.org) here"
    assert clean_for_speech("don't stop—now", "'—") == "dont stop now"
    assert clean_for_speech("keep *this*", "") == "keep *this*"
    assert clean_for_speech("soft\u00adhyphen\ufeff \x07bell") == "softhyphen bell"
    assert clean_for_speech("[a]-b^", "]^-\\") == "[a b"  # characters with a meaning in regular expressions


def test_split_for_speech():
    text = "One sentence. Another one! " * 30 + "\n\n" + "word " * 200 + "\n\n...\n\n" + "x" * 250
    pieces = split_for_speech(text, 100)
    assert all(len(p) <= 100 and any(ch.isalnum() for ch in p) for p in pieces)
    letters = [ch for ch in text if ch.isalnum()]
    assert [ch for p in pieces for ch in p if ch.isalnum()] == letters
    assert split_for_speech("Short. Text.\n\nMore.", 100) == ["Short. Text.\n\nMore."]

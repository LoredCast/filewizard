"""Splits a long text or Markdown file into parts of about the same length."""

import re
from pathlib import Path
from typing import List

TEXT_SPLIT_EXTENSIONS = frozenset({".txt", ".md", ".markdown"})
MAX_PARTS = 1000

# Where a text may be cut, best first. The cut is made at the end of the match.
_BREAKS = (re.compile(r"\n\s*\n"), re.compile(r"\n"), re.compile(r"[.!?…。！？][\"'”’)\]]*\s+"), re.compile(r"\s+"))
_HEADING = re.compile(r"\n(?=#{1,6} )")


def resolve_split_parts(value) -> int:
    parts = int(value or 0)
    if not 2 <= parts <= MAX_PARTS:
        raise ValueError(f"Choose a number of parts from 2 to {MAX_PARTS}.")
    return parts


def read_text(path: Path) -> str:
    data = path.read_bytes()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
            return data.decode("utf-16", errors="replace")
        return data.decode("cp1252", errors="replace")


def _cut_near(text: str, target: int, low: int, high: int, markdown: bool) -> int:
    """The best place to cut between low and high: at a heading, a paragraph, a line, a sentence or a word."""
    for pattern in ((_HEADING,) if markdown else ()) + _BREAKS:
        ends = [m.end() for m in pattern.finditer(text, low, high) if low < m.end() < high]
        if ends:
            return min(ends, key=lambda end: abs(end - target))
    return target


def split_text(text: str, parts: int, markdown: bool = False) -> List[str]:
    """
    Up to `parts` pieces that together are exactly `text`. Cuts move by at most a quarter of a
    piece to a natural break, so the pieces stay about equally long.
    """
    pieces, start = [], 0
    size = len(text) / parts
    reach = int(size / 4)
    for number in range(1, parts):
        target = round(number * size)
        cut = _cut_near(text, target, max(start, target - reach), min(len(text), target + reach + 1), markdown)
        if cut > start:
            pieces.append(text[start:cut])
            start = cut
    pieces.append(text[start:])
    return [piece for piece in pieces if piece.strip()]

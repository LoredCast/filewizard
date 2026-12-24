"""Merges, splits, rotates, rearranges and compresses PDFs. Used by the PDF task and the page editor."""

import re
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Tuple

MAX_PDF_PAGES = 5000
ROTATIONS = (0, 90, 180, 270)
# Ghostscript's presets, by how the choices are named here: 300, 150 and 72 dpi images.
COMPRESSION_PRESETS = {"high": "/printer", "medium": "/ebook", "small": "/screen"}
_RANGE_RE = re.compile(r"(\d+)?\s*(-)?\s*(\d+)?")


def parse_pages(spec: str, total: int) -> List[int]:
    """Page numbers in the given order: "3, 1-2, 5-" (1-based; an open end means the last page). "" = all pages."""
    if not spec.strip():
        return list(range(1, total + 1))
    pages: List[int] = []
    for part in spec.split(","):
        match = _RANGE_RE.fullmatch(part.strip())
        if not match or not (match[1] or match[3]) or (match[3] and not match[2]):
            raise ValueError(f"'{part.strip()}' is not a page or a range like 2-5.")
        first = int(match[1] or 1)
        last = int(match[3] or total) if match[2] else first
        if first < 1 or last < 1 or first > total:
            raise ValueError(f"There is no page {first}; the document has {total}.")
        last = min(last, total)
        pages += range(first, last + 1) if first <= last else range(first, last - 1, -1)
        if len(pages) > MAX_PDF_PAGES:
            raise ValueError(f"Too many pages (at most {MAX_PDF_PAGES}).")
    return pages


def resolve_pdf_options(options: dict) -> dict:
    """Checks the options of a PDF task before it is queued. Raises ValueError."""
    pages = (options.get("pdf_pages") or "").strip()
    if len(pages) > 1000:
        raise ValueError("The list of pages is too long.")
    parse_pages(pages, MAX_PDF_PAGES)
    rotate, every = int(options.get("pdf_rotate") or 0), int(options.get("pdf_split_every") or 0)
    compress = options.get("pdf_compress") or ""
    if rotate not in ROTATIONS:
        raise ValueError("Pages can be rotated by 90, 180 or 270 degrees.")
    if not 0 <= every <= MAX_PDF_PAGES:
        raise ValueError(f"Invalid number of pages per file (1 to {MAX_PDF_PAGES}).")
    if compress and compress not in COMPRESSION_PRESETS:
        raise ValueError(f"Invalid compression '{compress}'. Allowed: {', '.join(COMPRESSION_PRESETS)}")
    return {"pdf_pages": pages, "pdf_rotate": rotate, "pdf_split_every": every, "pdf_compress": compress}


def open_pdf(path: Path):
    import pypdf
    try:
        reader = pypdf.PdfReader(str(path))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError("The PDF is protected with a password.")
        len(reader.pages)
        return reader
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"The PDF could not be read: {e}") from e


def page_count(path: Path) -> int:
    return len(open_pdf(path).pages)


def _drop_other_pages(writer) -> None:
    """
    Links and form fields refer to pages that are not in the result, and copying a page brings those
    along: a single page of a document would secretly contain all the others.
    """
    from pypdf.generic import DictionaryObject

    def number(obj):
        return obj.indirect_reference.idnum if obj.indirect_reference else None

    def annotations(page):
        annots = page.get("/Annots")
        entries = annots.get_object() if annots is not None else None
        return [entry.get_object() for entry in entries or []]

    kept_pages = list(writer.pages)
    kept = {number(page) for page in kept_pages}
    kept_annotations = {number(annotation) for page in kept_pages for annotation in annotations(page)}
    others = [obj for obj in writer._objects
              if isinstance(obj, DictionaryObject) and obj.get("/Type") == "/Page" and number(obj) not in kept]
    for page in others:
        for annotation in annotations(page):
            if isinstance(annotation, DictionaryObject) and number(annotation) not in kept_annotations:
                annotation.clear()
        page.clear()
    if others:
        writer.compress_identical_objects(remove_duplicates=False, remove_unreferenced=True)


def write_pdfs(pages: Iterable[Tuple[Path, int, int]], split_every: int, out_dir: Path,
               on_progress: Optional[Callable[[int, int], None]] = None) -> List[Path]:
    """
    Writes the pages, given as (file, page number, rotation), in this order to one PDF, or to
    several with `split_every` pages each. Returns the files.
    """
    import pypdf
    pages = list(pages)
    if not pages:
        raise ValueError("No pages are left.")
    if len(pages) > MAX_PDF_PAGES:
        raise ValueError(f"Too many pages (at most {MAX_PDF_PAGES}).")
    readers, results = {}, []
    size = split_every or len(pages)
    for start in range(0, len(pages), size):
        writer = pypdf.PdfWriter()
        for done, (path, number, rotation) in enumerate(pages[start:start + size], start + 1):
            reader = readers.get(path) or readers.setdefault(path, open_pdf(path))
            if not 1 <= number <= len(reader.pages):
                raise ValueError(f"There is no page {number}; the document has {len(reader.pages)}.")
            page = writer.add_page(reader.pages[number - 1])
            if rotation:
                page.rotate(rotation)
            if on_progress:
                on_progress(done, len(pages))
        target = out_dir / f"part-{len(results) + 1:04d}.pdf"
        _drop_other_pages(writer)
        with open(target, "wb") as f:
            writer.write(f)
        results.append(target)
    return results


def compress_command(source: Path, target: Path, preset: str) -> List[str]:
    return ["gs", "-dSAFER", "-sDEVICE=pdfwrite", f"-dPDFSETTINGS={COMPRESSION_PRESETS[preset]}", "-dNOPAUSE", "-dBATCH",
            "-dQUIET", "-dAutoRotatePages=/None", f"-sOutputFile={target}", str(source)]


def render_command(source: Path, page: int, size: int, target_stem: Path) -> List[str]:
    """Renders a page as <target_stem>.jpg; the longer side gets `size` pixels."""
    return ["pdftoppm", "-jpeg", "-singlefile", "-f", str(page), "-l", str(page), "-scale-to", str(size),
            str(source), str(target_stem)]

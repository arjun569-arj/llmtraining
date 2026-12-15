"""Read benefit documents page by page, so answers and reviews can point back to a page."""
from __future__ import annotations

import hashlib
import html
import re
from pathlib import Path

SUPPORTED = (".pdf", ".docx", ".txt", ".md", ".html", ".htm")


def _clean(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _pdf(path: Path) -> list[str]:
    from pypdf import PdfReader
    pages = []
    for p in PdfReader(str(path)).pages:
        try:
            pages.append(p.extract_text(extraction_mode="layout") or "")
        except Exception:
            pages.append(p.extract_text() or "")
    if not any(t.strip() for t in pages):
        raise ValueError(f"{path.name} has no text layer (it is probably a scan). Run it through OCR first, "
                         "for example with your scanner software or ocrmypdf, then upload the result.")
    return pages


def _docx(path: Path) -> list[str]:
    """Word files have no fixed pages: page breaks are used when present, otherwise ~3,000-character sections.
    Tables are kept as pipe-separated rows, which is how benefit grids are usually laid out."""
    import docx
    d = docx.Document(str(path))
    from docx.oxml.ns import qn
    parts, pages = [], []
    body = d.element.body
    for child in body.iterchildren():
        if child.tag == qn("w:p"):
            text = "".join(t.text or "" for t in child.iter(qn("w:t")))
            if child.findall(".//" + qn("w:br")) and any(br.get(qn("w:type")) == "page"
                                                           for br in child.iter(qn("w:br"))):
                parts.append(text)
                pages.append("\n".join(parts))
                parts = []
                continue
            parts.append(text)
        elif child.tag == qn("w:tbl"):
            for row in child.iter(qn("w:tr")):
                cells = ["".join(t.text or "" for t in c.iter(qn("w:t"))).strip() for c in row.iter(qn("w:tc"))]
                parts.append(" | ".join(cells))
    if parts:
        pages.append("\n".join(parts))
    if len(pages) == 1 and len(pages[0]) > 4000:
        text, pages = pages[0], []
        while text:
            cut = text.rfind("\n", 0, 3000) if len(text) > 3000 else len(text)
            cut = cut if cut > 1000 else min(3000, len(text))
            pages.append(text[:cut])
            text = text[cut:]
    return pages


def _html(path: Path) -> list[str]:
    t = path.read_text(encoding="utf-8", errors="replace")
    t = re.sub(r"(?is)<(script|style).*?</\1>", " ", t)
    t = re.sub(r"(?i)</(p|div|tr|li|h\d)>|<br\s*/?>", "\n", t)
    t = re.sub(r"(?i)</t[dh]>", " | ", t)
    return [html.unescape(re.sub(r"<[^>]+>", "", t))]


def read_pages(path: str | Path) -> list[str]:
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".pdf":
        pages = _pdf(p)
    elif ext == ".docx":
        pages = _docx(p)
    elif ext in (".html", ".htm"):
        pages = _html(p)
    elif ext in (".txt", ".md"):
        text = p.read_text(encoding="utf-8", errors="replace")
        pages = [t for t in re.split(r"\f|\n-{3,}\s*page break\s*-{3,}\n", text, flags=re.I)]
    else:
        raise ValueError(f"{p.name}: unsupported file type. Use {', '.join(SUPPORTED)}.")
    return [_clean(t) for t in pages if _clean(t)]


def joined(pages: list[str]) -> str:
    """The text the model reads: pages joined with page markers it can cite."""
    if len(pages) == 1:
        return pages[0]
    return "\n\n".join(f"[Page {i + 1}]\n{t}" for i, t in enumerate(pages))


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

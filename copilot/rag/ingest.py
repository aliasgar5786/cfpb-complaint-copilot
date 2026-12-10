"""PDF -> page-aware, section-aware chunks.

Each chunk keeps (doc_id, title, page, section) so every answer sentence can cite
something a human can open and check.
"""
from __future__ import annotations

import pathlib
import re
from dataclasses import dataclass

from pypdf import PdfReader

DOC_ID_RE = re.compile(r"Doc ID:\s*(KB-\d+)")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    page: int
    section: str
    text: str

    @property
    def cite(self) -> str:
        return f"{self.doc_id} p.{self.page}"


def _clean(text: str) -> str:
    text = re.sub(r"-\n(?=[0-9A-Z])", "-", text)  # rejoin "EF-\n1001" style breaks
    text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)
    return text.strip()


def _is_heading(line: str) -> bool:
    # Section headings in the KB are short lines without a sentence-ending period.
    return 0 < len(line) < 70 and not line.endswith((".", ":", ",")) and not line.startswith(("Doc ID", "Fix", "Cause", "Severity"))


def load_pdf(path: pathlib.Path, max_words: int = 140) -> list[Chunk]:
    reader = PdfReader(str(path))
    pages = [_clean(p.extract_text() or "") for p in reader.pages]
    header = pages[0].split("Doc ID")[0].strip().split("\n") if pages else [path.stem]
    title = " ".join(header)
    m = DOC_ID_RE.search(pages[0]) if pages else None
    doc_id = m.group(1) if m else path.stem
    chunks: list[Chunk] = []
    section = title
    for pno, page in enumerate(pages, start=1):
        buf: list[str] = []

        def flush():
            if buf:
                body = " ".join(buf)
                chunks.append(Chunk(f"{doc_id}#{len(chunks)}", doc_id, title, pno, section, f"{section}. {body}"))
                buf.clear()

        for line in page.split("\n"):
            if pno == 1 and line in header:
                continue
            # Lines produced by PDF wrapping are joined; a short line with no period starts a new section.
            if _is_heading(line) and not (buf and not buf[-1].endswith((".", ":")) and not buf[-1].startswith("Doc ID")):
                flush()
                section = line
                continue
            buf.append(line)
            if sum(len(b.split()) for b in buf) >= max_words:
                flush()
        flush()
    return chunks


def load_corpus(kb_dir: pathlib.Path) -> list[Chunk]:
    out: list[Chunk] = []
    for pdf in sorted(kb_dir.glob("*.pdf")):
        out.extend(load_pdf(pdf))
    return out

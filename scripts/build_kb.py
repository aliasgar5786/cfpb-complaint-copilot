"""Render the knowledge-base Markdown sources in data/kb_src into PDFs in data/kb.

The copilot ingests the PDFs (not the Markdown), so retrieval is tested against the
same artifact type a real support team has: exported runbooks and policy PDFs.
"""
from __future__ import annotations

import pathlib

from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "kb_src"
OUT = ROOT / "data" / "kb"


def render(md_path: pathlib.Path, pdf_path: pathlib.Path) -> None:
    styles = getSampleStyleSheet()
    story = []
    for raw in md_path.read_text().splitlines():
        line = raw.strip()
        if not line:
            story.append(Spacer(1, 6))
        elif line == "<<<PAGE>>>":
            story.append(PageBreak())
        elif line.startswith("# "):
            story.append(Paragraph(line[2:], styles["Title"]))
        elif line.startswith("## "):
            story.append(Paragraph(line[3:], styles["Heading2"]))
        else:
            story.append(Paragraph(line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"), styles["BodyText"]))
    doc = SimpleDocTemplate(str(pdf_path), pagesize=LETTER, title=md_path.stem, invariant=1)
    doc.build(story)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for md in sorted(SRC.glob("*.md")):
        render(md, OUT / f"{md.stem}.pdf")
        print(f"built {md.stem}.pdf")


if __name__ == "__main__":
    main()

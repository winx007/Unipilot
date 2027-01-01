"""PDF validation, page-aware extraction, chunking, and Markdown summary management."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from pathlib import Path
from zipfile import BadZipFile, ZipFile
import re
import xml.etree.ElementTree as ET

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import settings
from models.schemas import SummarySections


@dataclass
class PageText:
    page_number: int
    text: str


@dataclass
class DocumentChunk:
    chunk_id: str
    material_id: str
    subject_id: str | None
    filename: str
    page_number: int
    text: str


class PDFValidationError(ValueError):
    """Raised when an uploaded PDF fails validation."""


def validate_pdf(file_path: Path) -> None:
    """Validate supported PDF or PowerPoint Open XML source files."""
    if not file_path.exists() or not file_path.is_file():
        raise PDFValidationError(f"File not found: {file_path}")
    suffix = file_path.suffix.lower()
    if suffix not in {".pdf", ".pptx"}:
        raise PDFValidationError(f"Unsupported file type '{file_path.suffix}'. Choose a PDF or PPTX file.")
    if file_path.stat().st_size == 0:
        raise PDFValidationError("Uploaded PDF file is empty (0 bytes).")
    if suffix == ".pdf":
        with open(file_path, "rb") as fh:
            header = fh.read(5)
        if header != b"%PDF-":
            raise PDFValidationError("Invalid PDF header. File may be corrupted or not a real PDF.")
    else:
        try:
            with ZipFile(file_path) as archive:
                if "ppt/presentation.xml" not in archive.namelist():
                    raise PDFValidationError("Invalid PowerPoint file.")
        except BadZipFile as exc:
            raise PDFValidationError("Invalid PPTX file. The presentation may be corrupted.") from exc


def extract_pdf_pages(file_path: Path) -> list[PageText]:
    """Extract text from every PDF page or every PPTX slide."""
    validate_pdf(file_path)
    if file_path.suffix.lower() == ".pptx":
        slides: list[PageText] = []
        with ZipFile(file_path) as archive:
            names = [n for n in archive.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)]
            names.sort(key=lambda n: int(re.search(r"slide(\d+)", n).group(1)))
            for index, name in enumerate(names, start=1):
                root = ET.fromstring(archive.read(name))
                # A PowerPoint paragraph can contain many separately styled word fragments.
                paragraphs = []
                for para in root.iter():
                    if not para.tag.endswith("}p"):
                        continue
                    line = "".join(node.text or "" for node in para.iter() if node.tag.endswith("}t"))
                    if line.strip():
                        paragraphs.append(line.strip())
                text = "\n".join(paragraphs)
                slides.append(PageText(page_number=index, text=text))
        return slides
    pages: list[PageText] = []
    try:
        import pymupdf as fitz  # PyMuPDF

        with fitz.open(file_path) as doc:
            for idx, page in enumerate(doc, start=1):
                txt = (page.get_text("text") or "").strip()
                pages.append(PageText(page_number=idx, text=txt))
        return pages
    except Exception:
        pass

    from pypdf import PdfReader

    reader = PdfReader(str(file_path))
    for idx, page in enumerate(reader.pages, start=1):
        txt = (page.extract_text() or "").strip()
        pages.append(PageText(page_number=idx, text=txt))
    return pages


def chunk_pdf_pages(
    pages: list[PageText],
    material_id: str,
    filename: str,
    subject_id: str | None = None,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[DocumentChunk]:
    """Split extracted PDF pages into overlapping chunks with page metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[DocumentChunk] = []
    counter = 0
    for page in pages:
        for piece in splitter.split_text(page.text):
            cleaned = piece.strip()
            if not cleaned:
                continue
            counter += 1
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{material_id}_c{counter}",
                    material_id=material_id,
                    subject_id=subject_id,
                    filename=filename,
                    page_number=page.page_number,
                    text=cleaned,
                )
            )
    return chunks


def render_summary_markdown(
    filename: str,
    page_count: int,
    sections: SummarySections,
    page_references: list[int] | None = None,
) -> str:
    """Format a structured, plain-language summary without page references."""

    lines: list[str] = [
        f"# Study Summary: {filename}",
        "",
        "## Introduction",
        sections.introduction.strip(),
        "",
        "## Main Points",
    ]
    for point in sections.main_points:
        lines.append(f"- {point.strip()}")

    if sections.formulas_and_definitions:
        lines.extend(["", "### Key Definitions & Formulas"])
        for item in sections.formulas_and_definitions:
            lines.append(f"- {item.strip()}")

    if sections.examples:
        lines.extend(["", "### Examples"])
        for ex in sections.examples:
            lines.append(f"- {ex.strip()}")

    lines.extend(
        [
            "",
            "## Conclusion",
            sections.conclusion.strip(),
        ]
    )
    if sections.topics:
        lines.append(f"- **Extracted Topics:** {', '.join(sections.topics)}")
    lines.append("")
    return "\n".join(lines)


def render_summary_html(filename: str, page_count: int, sections: SummarySections) -> str:
    """Render a polished study guide with clear hierarchy and styled study callouts."""
    def heading_and_detail(value: str, fallback: str) -> tuple[str, str]:
        text = value.strip()
        for separator in (" — ", " – ", " :: "):
            if separator in text:
                heading, detail = text.split(separator, 1)
                if heading.strip() and detail.strip():
                    return heading.strip().strip("*"), detail.strip()
        definition = re.match(r"^(.{1,70}?)\s+(?:means|refers to|is defined as)\s+(.+)$", text, re.IGNORECASE)
        if definition:
            return definition.group(1).strip(), definition.group(2).strip()
        if ":" in text:
            heading, detail = text.split(":", 1)
            if 1 <= len(heading.strip()) <= 80 and detail.strip():
                return heading.strip().strip("*"), detail.strip()
        if "=" in text:
            heading, detail = text.split("=", 1)
            if 1 <= len(heading.strip()) <= 70 and detail.strip():
                return heading.strip(), f"= {detail.strip()}"
        return fallback, text

    def callout_class(value: str) -> str:
        formula_markers = ("=", "→", "∑", "Σ", "√", "∫")
        is_formula = any(marker in value for marker in formula_markers)
        is_formula = is_formula or value.strip().lower().startswith(("formula", "equation"))
        return "formula-card" if is_formula else "definition-card"

    main_points = "".join(
        f'<section class="study-point"><h3>{escape(heading)}</h3><p>{escape(detail)}</p></section>'
        for index, item in enumerate(sections.main_points, start=1)
        if item.strip()
        for heading, detail in [heading_and_detail(item, f"Key idea {index}")]
    ) or '<p class="empty-note">No detailed points were extracted.</p>'

    study_callouts = "".join(
        f'<section class="study-callout {callout_class(item)}">'
        f'{f"<h3>{escape(heading)}</h3>" if heading else ""}<p>{escape(detail)}</p></section>'
        for item in sections.formulas_and_definitions
        if item.strip()
        for heading, detail in [heading_and_detail(item, "")]
    )
    examples = "".join(
        f'<section class="example-card">'
        f'{f"<h3>{escape(heading)}</h3>" if heading else ""}<p>{escape(detail)}</p></section>'
        for item in sections.examples
        if item.strip()
        for heading, detail in [heading_and_detail(item, "")]
    )
    topic_chips = "".join(f'<span class="topic-chip">{escape(topic)}</span>' for topic in sections.topics if topic.strip())
    definitions_section = (
        f'<section class="guide-section"><h2>Key terms, definitions, and formulas</h2><div class="callout-list">{study_callouts}</div></section>'
        if study_callouts else ""
    )
    examples_section = (
        f'<section class="guide-section"><h2>Examples</h2><div class="example-list">{examples}</div></section>'
        if examples else ""
    )
    topics_section = (
        f'<section class="guide-section topic-section"><h2>Topics covered</h2><div class="topic-list">{topic_chips}</div></section>'
        if topic_chips else ""
    )
    display_filename = filename.rsplit(".", 1)[0].replace("_", " ").strip()
    safe_filename = escape(display_filename or filename)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{safe_filename} — Study Guide</title>
<style>
:root {{ color-scheme: light; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; padding: 28px; background: #eef2f7; color: #1f2937; font: 11pt/1.65 Arial, sans-serif; }}
.study-guide {{ max-width: 850px; margin: 0 auto; padding: 42px 50px; background: #fff; border: 1px solid #dbe3ee; border-radius: 14px; box-shadow: 0 12px 35px rgba(15,23,42,.08); }}
.guide-header {{ padding-bottom: 24px; border-bottom: 3px solid #1d4ed8; }}
.eyebrow {{ margin: 0 0 7px; color: #1d4ed8; font-size: 9pt; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; }}
h1 {{ margin: 0; color: #172554; font-size: 25pt; line-height: 1.2; overflow-wrap: anywhere; word-wrap: break-word; }}
.guide-subtitle {{ margin: 10px 0 0; color: #64748b; }}
.guide-section {{ margin-top: 28px; }}
h2 {{ margin: 0 0 13px; padding-bottom: 7px; border-bottom: 1px solid #cbd5e1; color: #1e3a8a; font-size: 16pt; }}
h3 {{ margin: 0 0 6px; color: #1e293b; font-size: 12pt; line-height: 1.35; }}
p {{ margin: 0; }}
.overview-card {{ padding: 16px 18px; border-left: 4px solid #1d4ed8; border-radius: 7px; background: #eff6ff; }}
.study-point {{ margin: 12px 0; padding: 14px 16px; border: 1px solid #dbe3ee; border-radius: 8px; background: #fff; }}
.study-point p, .study-callout p, .example-card p {{ color: #334155; }}
.callout-list, .example-list {{ display: block; }}
.study-callout {{ margin: 10px 0; padding: 14px 16px; border: 1px solid #a7f3d0; border-left: 5px solid #059669; border-radius: 8px; background: #ecfdf5; }}
.study-callout.formula-card {{ border-color: #bfdbfe; border-left-color: #2563eb; background: #eff6ff; }}
.study-callout.formula-card p {{ font-family: Arial, sans-serif; }}
.example-card {{ margin: 10px 0; padding: 14px 16px; border: 1px solid #fde68a; border-left: 5px solid #d97706; border-radius: 8px; background: #fffbeb; }}
.conclusion-card {{ padding: 16px 18px; border: 1px solid #c7d2fe; border-radius: 8px; background: #eef2ff; }}
.topic-list {{ display: block; }}
.topic-chip {{ display: inline-block; padding: 4px 10px; border: 1px solid #cbd5e1; border-radius: 999px; background: #f8fafc; color: #334155; font-size: 9pt; }}
.empty-note {{ color: #64748b; font-style: italic; }}
@media print {{ body {{ padding: 0; background: #fff; font-size: 10.5pt; }} .study-guide {{ max-width: none; margin: 0; padding: 0; border: 0; border-radius: 0; box-shadow: none; }} .guide-section {{ margin-top: 20px; }} }}
</style></head><body><article class="study-guide">
<header class="guide-header"><p class="eyebrow">Study guide</p><h1>{safe_filename}</h1></header>
<section class="guide-section"><h2>Overview</h2><p class="overview-card">{escape(sections.introduction.strip())}</p></section>
<section class="guide-section"><h2>Detailed explanation</h2>{main_points}</section>
{definitions_section}{examples_section}
<section class="guide-section"><h2>Key takeaway</h2><p class="conclusion-card">{escape(sections.conclusion.strip())}</p></section>
{topics_section}</article></body></html>"""


def save_summary_html(material_id: str, content: str, summary_dir: Path | None = None) -> Path:
    target_dir = summary_dir or settings.summary_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / f"{material_id}.html"
    path.write_text(content, encoding="utf-8")
    return path


def read_summary_html(summary_path: str | Path | None) -> str:
    if not summary_path:
        return ""
    path = Path(summary_path)
    if path.exists() and path.suffix.lower() == ".html":
        return path.read_text(encoding="utf-8")
    if path.exists() and path.suffix.lower() == ".md":
        content = escape(path.read_text(encoding="utf-8"))
        return f"<!doctype html><html><body><article><pre>{content}</pre></article></body></html>"
    return ""


def create_summary_pdf(summary_html: str, output_path: Path) -> Path:
    """Lay out summary HTML across printable pages using PyMuPDF Story."""
    import pymupdf as fitz

    output_path.parent.mkdir(parents=True, exist_ok=True)
    story = fitz.Story(
        html=summary_html,
        user_css=(
            "body { margin: 0; padding: 0; background: #fff; font-family: sans-serif; "
            "font-size: 10.5pt; color: #1f2937; } "
            ".study-guide { width: auto; max-width: none; margin: 0; padding: 0; "
            "border: 0; border-radius: 0; box-shadow: none; } "
            "h1 { color: #1d4ed8; font-size: 20pt; overflow-wrap: anywhere; "
            "word-wrap: break-word; } h2 { margin-top: 18pt; color: #1e3a8a; } "
            "h2, h3 { page-break-after: avoid; } h3 { color: #1e293b; } .study-point { margin: 7pt 0; padding: 9pt; } li { margin-bottom: 5pt; } "
            ".callout-list, .example-list { display: block; } .topic-list { display: block; }"
        ),
    )
    page = fitz.paper_rect("a4")
    writer = fitz.DocumentWriter(str(output_path))
    body = page + (42, 42, -42, -42)
    more = True
    while more:
        device = writer.begin_page(page)
        more, _filled = story.place(body)
        story.draw(device)
        writer.end_page()
    writer.close()
    with fitz.open(output_path) as document:
        page_count = len(document)
        for page_number, pdf_page in enumerate(document, start=1):
            y = pdf_page.rect.height - 30
            pdf_page.draw_line((42, y - 10), (pdf_page.rect.width - 42, y - 10), color=(0.78, 0.82, 0.88), width=0.6)
            pdf_page.insert_text(
                (pdf_page.rect.width - 66, y),
                f"{page_number} / {page_count}",
                fontsize=8,
                color=(0.39, 0.45, 0.55),
            )
        document.saveIncr()
    return output_path


def save_summary_markdown(
    material_id: str, content: str, summary_dir: Path | None = None
) -> Path:
    target_dir = summary_dir or settings.summary_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / f"{material_id}.md"
    path.write_text(content, encoding="utf-8")
    return path


def read_summary_markdown(summary_path: str | Path | None) -> str:
    if not summary_path:
        return ""
    p = Path(summary_path)
    return p.read_text(encoding="utf-8") if p.exists() else ""


def delete_summary_markdown(summary_path: str | Path | None) -> None:
    if not summary_path:
        return
    p = Path(summary_path)
    if p.exists():
        p.unlink()

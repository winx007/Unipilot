"""Tests for PDF validation, extraction, chunking, and Markdown summary formatting."""

from __future__ import annotations

from pathlib import Path

import fitz
import pytest

from models.schemas import SummarySections
from services.pdf_processor import (
    PDFValidationError,
    chunk_pdf_pages,
    extract_pdf_pages,
    render_summary_markdown,
    validate_pdf,
)


def _create_sample_pdf(path: Path, pages_text: list[str]) -> Path:
    doc = fitz.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()
    return path


def test_pdf_validation_rejects_invalid_files(tmp_path: Path) -> None:
    missing = tmp_path / "missing.pdf"
    with pytest.raises(PDFValidationError):
        validate_pdf(missing)

    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("hello", encoding="utf-8")
    with pytest.raises(PDFValidationError):
        validate_pdf(txt_file)

    fake_pdf = tmp_path / "fake.pdf"
    fake_pdf.write_text("not a pdf", encoding="utf-8")
    with pytest.raises(PDFValidationError):
        validate_pdf(fake_pdf)


def test_pdf_extraction_chunking_and_markdown_summary(tmp_path: Path) -> None:
    pdf_path = _create_sample_pdf(
        tmp_path / "lecture1.pdf",
        [
            "Page one covers Gradient Descent and loss minimization.",
            "Page two covers Backpropagation and chain rule formulas.",
        ],
    )
    pages = extract_pdf_pages(pdf_path)
    assert len(pages) == 2
    assert pages[0].page_number == 1
    assert "Gradient Descent" in pages[0].text

    chunks = chunk_pdf_pages(pages, material_id="mat_1", filename="lecture1.pdf")
    assert len(chunks) >= 2
    assert all(c.material_id == "mat_1" for c in chunks)
    assert {c.page_number for c in chunks} == {1, 2}

    sections = SummarySections(
        introduction="Intro to optimization.",
        main_points=["Gradient descent updates weights iteratively."],
        formulas_and_definitions=["w = w - lr * grad"],
        examples=["Linear regression MSE minimization."],
        conclusion="Master these before neural networks.",
        topics=["Gradient Descent", "Backpropagation"],
    )
    md = render_summary_markdown("lecture1.pdf", 2, sections, [1, 2])
    assert "## Introduction" in md
    assert "## Main Points" in md
    assert "## Conclusion" in md
    assert "## Source Information" not in md
    assert "Page References" not in md
    assert "lecture1.pdf" in md

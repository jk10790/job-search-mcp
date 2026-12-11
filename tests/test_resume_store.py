"""The saved resume: where it lives, how files are read, and what is refused."""

from __future__ import annotations

import json
import os
import stat
import zipfile
from pathlib import Path

import pytest

from job_search_mcp.storage import resume_store
from job_search_mcp.storage.resume_store import ResumeStoreError

LONG_TEXT = "Jane Doe, Senior Backend Engineer. " * 10
PAD = "\n" + "Filler experience line.\n" * 10

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def make_docx(path: Path, body_xml: str, extra_xml_prefix: str = "", headers: tuple[str, ...] = ()) -> Path:
    document = (
        f'<?xml version="1.0" encoding="UTF-8"?>{extra_xml_prefix}'
        f'<w:document xmlns:w="{W}"><w:body>{body_xml}</w:body></w:document>'
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("word/document.xml", document)
        for i, header in enumerate(headers, 1):
            zf.writestr(
                f"word/header{i}.xml",
                f'<?xml version="1.0"?>{extra_xml_prefix}<w:hdr xmlns:w="{W}">{header}</w:hdr>',
            )
    return path


def para(text: str, bullet: bool = False) -> str:
    num = '<w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="3"/></w:numPr></w:pPr>' if bullet else ""
    return f"<w:p>{num}<w:r><w:t>{text}</w:t></w:r></w:p>"


def make_pdf(path: Path, lines: list[str]) -> Path:
    """A one-page PDF whose text layer is `lines` (hand-built; pypdf reads it back)."""
    stream = "BT /F1 12 Tf 14 TL 50 700 Td " + " T* ".join(f"({line}) Tj" for line in lines) + " ET"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        "/Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = b"%PDF-1.4\n"
    offsets = []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{obj}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(out)
    return path


# ------------------------------------------------------------------ location, permissions


def test_the_resume_lives_under_the_data_dir(tmp_path):
    assert resume_store.resume_dir() == tmp_path / "home" / "resume"


def test_save_writes_owner_only_files_in_an_owner_only_dir():
    resume_store.save_resume("Jane Doe\nEngineer" + PAD, "pasted")
    directory = resume_store.resume_dir()
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    names = sorted(p.name for p in directory.iterdir())
    assert names == ["resume.json", "resume.txt"]  # no temp files left behind
    for name in names:
        assert stat.S_IMODE((directory / name).stat().st_mode) == 0o600
    meta = json.loads((directory / "resume.json").read_text())
    assert set(meta) == {"source", "saved_at", "sha"} and meta["saved_at"].endswith("+00:00")


def test_loosely_permissioned_existing_dir_is_tightened(tmp_path, monkeypatch):
    loose = tmp_path / "loose"
    loose.mkdir(mode=0o755)
    os.chmod(loose, 0o755)
    monkeypatch.setenv("JOB_SEARCH_HOME", str(loose))
    resume_store.save_resume("text" + PAD)
    assert stat.S_IMODE(loose.stat().st_mode) == 0o700
    assert stat.S_IMODE((loose / "resume").stat().st_mode) == 0o700


def test_load_roundtrip_and_resave_replaces():
    assert resume_store.load_resume() is None
    resume_store.save_resume("first version" + PAD, "a")
    resume_store.save_resume("second version\nline 2" + PAD, "my resume page")
    saved = resume_store.load_resume()
    assert saved.text == ("second version\nline 2" + PAD).strip() and saved.source == "my resume page"


def test_empty_text_is_refused_and_keeps_the_old_resume():
    resume_store.save_resume("keep me" + PAD)
    with pytest.raises(ResumeStoreError):
        resume_store.save_resume("   \n ")
    assert resume_store.load_resume().text == ("keep me" + PAD).strip()


def test_a_failed_write_leaves_the_previous_resume_intact(monkeypatch):
    resume_store.save_resume("old resume" + PAD)

    def boom(src, dst):
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(resume_store.os, "replace", boom)
        with pytest.raises(OSError):
            resume_store.save_resume("new resume" + PAD)
    assert resume_store.load_resume().text == ("old resume" + PAD).strip()
    assert not [p for p in resume_store.resume_dir().iterdir() if p.name.startswith(".")]  # temp cleaned up


# ------------------------------------------------------------------ reading files


def test_txt_and_md_are_read_with_bom_and_crlf(tmp_path):
    f = tmp_path / "r.txt"
    f.write_bytes("﻿Jane Doe\r\nEngineer\r\n".encode("utf-8"))
    assert resume_store.read_resume_file(str(f)) == "Jane Doe\nEngineer"
    m = tmp_path / "r.MD"
    m.write_text("# Jane\n- bullet")
    assert resume_store.read_resume_file(str(m)) == "# Jane\n- bullet"


def test_save_from_file_labels_the_source_with_the_file_name_unless_given(tmp_path):
    f = tmp_path / "cv.txt"
    f.write_text("Jane" + PAD)
    assert resume_store.save_resume_from_file(str(f)).source == "file: cv.txt"
    assert resume_store.save_resume_from_file(str(f), "my label").source == "my label"


def test_docx_paragraphs_tables_hyperlinks_tabs_breaks_and_bullets_in_order(tmp_path):
    body = (
        para("Jane Doe")
        + '<w:p><w:r><w:t>Email</w:t></w:r><w:r><w:tab/></w:r><w:hyperlink><w:r><w:t>jane@x.com</w:t></w:r></w:hyperlink></w:p>'
        + "<w:p><w:r><w:t>line one</w:t><w:br/><w:t>line two</w:t></w:r></w:p>"
        + para("Built things", bullet=True)
        + "<w:tbl><w:tr><w:tc>" + para("Skill A") + "</w:tc><w:tc>" + para("Skill B") + "</w:tc></w:tr>"
        "<w:tr><w:tc>" + para("Skill C") + "</w:tc></w:tr></w:tbl>"
        + para("The end")
    )
    text = resume_store.read_resume_file(str(make_docx(tmp_path / "r.docx", body)))
    assert text.split("\n") == [
        "Jane Doe", "Email\tjane@x.com", "line one", "line two", "- Built things",
        "Skill A", "Skill B", "Skill C", "The end",
    ]


def test_docx_deleted_text_and_numid_zero_are_not_bullets_or_text(tmp_path):
    body = (
        '<w:p><w:pPr><w:numPr><w:numId w:val="0"/></w:numPr></w:pPr><w:r><w:t>plain</w:t></w:r>'
        "<w:del><w:r><w:delText>gone</w:delText></w:r></w:del></w:p>"
    )
    assert resume_store.read_resume_file(str(make_docx(tmp_path / "r.docx", body))) == "plain"


def test_pdf_text_is_extracted(tmp_path):
    pdf = make_pdf(tmp_path / "r.pdf", ["Jane Doe", "Senior Engineer"])
    text = resume_store.read_resume_file(str(pdf))
    assert "Jane Doe" in text and "Senior Engineer" in text


def test_pdf_without_text_says_scanned_and_paste(tmp_path):
    pdf = make_pdf(tmp_path / "scan.pdf", [])
    with pytest.raises(ResumeStoreError, match=r"scanned PDF\? paste the text instead"):
        resume_store.read_resume_file(str(pdf))


def test_a_broken_pdf_is_a_one_line_error(tmp_path):
    f = tmp_path / "bad.pdf"
    f.write_bytes(b"not a pdf at all")
    with pytest.raises(ResumeStoreError) as exc:
        resume_store.read_resume_file(str(f))
    assert "\n" not in str(exc.value) and "bad.pdf" in str(exc.value)


@pytest.mark.parametrize("name", ["r.rtf", "r.doc", "r", "r.exe"])
def test_unsupported_types_are_refused(tmp_path, name):
    f = tmp_path / name
    f.write_text("x")
    with pytest.raises(ResumeStoreError, match="Unsupported file type"):
        resume_store.read_resume_file(str(f))


def test_missing_file_and_directory_are_refused(tmp_path):
    with pytest.raises(ResumeStoreError, match="not found"):
        resume_store.read_resume_file(str(tmp_path / "nope.txt"))
    with pytest.raises(ResumeStoreError, match="not found"):
        resume_store.read_resume_file(str(tmp_path))


def test_over_10_mb_is_refused(tmp_path):
    f = tmp_path / "big.txt"
    with open(f, "wb") as handle:
        handle.truncate(10 * 1024 * 1024 + 1)
    with pytest.raises(ResumeStoreError, match="10 MB"):
        resume_store.read_resume_file(str(f))


def test_file_with_no_text_is_refused(tmp_path):
    f = tmp_path / "blank.txt"
    f.write_text("  \n\n ")
    with pytest.raises(ResumeStoreError, match="No text"):
        resume_store.read_resume_file(str(f))
    with pytest.raises(ResumeStoreError, match="No text"):
        resume_store.read_resume_file(str(make_docx(tmp_path / "e.docx", "<w:p/>")))


def test_docx_zip_bomb_is_refused_before_it_is_expanded(tmp_path, monkeypatch):
    monkeypatch.setattr(resume_store, "MAX_DOCX_XML_BYTES", 100_000)
    bomb = make_docx(tmp_path / "bomb.docx", para("a" * 500_000))  # tiny on disk, big when inflated
    assert bomb.stat().st_size < 10_000
    with pytest.raises(ResumeStoreError, match="too much data"):
        resume_store.read_resume_file(str(bomb))


def test_docx_with_a_lying_size_header_is_still_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(resume_store, "MAX_DOCX_XML_BYTES", 100_000)
    real = zipfile.ZipFile.getinfo

    def lying(self, name):
        info = real(self, name)
        info.file_size = 10  # header claims it is small
        return info

    monkeypatch.setattr(zipfile.ZipFile, "getinfo", lying)
    bomb = make_docx(tmp_path / "bomb.docx", para("a" * 500_000))
    with pytest.raises(ResumeStoreError):  # zipfile itself rejects the size/CRC mismatch
        resume_store.read_resume_file(str(bomb))


@pytest.mark.parametrize(
    "prefix",
    [
        '<!DOCTYPE foo [<!ENTITY x "boom">]>',
        '<!doctype w:document SYSTEM "http://evil.example/x.dtd">',
        '<!ENTITY lol "lol">',
    ],
)
def test_docx_with_a_dtd_or_entity_is_rejected(tmp_path, prefix):
    f = make_docx(tmp_path / "xxe.docx", para("hi"), extra_xml_prefix=prefix)
    with pytest.raises(ResumeStoreError, match="DTD or entity"):
        resume_store.read_resume_file(str(f))


def test_a_non_zip_docx_and_a_zip_without_document_xml_are_one_line_errors(tmp_path):
    f = tmp_path / "x.docx"
    f.write_text("plain text pretending")
    with pytest.raises(ResumeStoreError, match="Could not open"):
        resume_store.read_resume_file(str(f))
    g = tmp_path / "y.docx"
    with zipfile.ZipFile(g, "w") as zf:
        zf.writestr("hello.txt", "x")
    with pytest.raises(ResumeStoreError, match="not a Word document"):
        resume_store.read_resume_file(str(g))


def test_docx_page_header_text_is_read_first_and_deduplicated(tmp_path):
    f = make_docx(
        tmp_path / "h.docx",
        para("Summary") + para("Jane Doe"),
        headers=(para("Jane Doe") + para("jane@x.com | 555-0100"), para("Jane Doe")),
    )
    lines = resume_store.read_resume_file(str(f)).split("\n")
    assert lines[:2] == ["Jane Doe", "jane@x.com | 555-0100"]
    assert lines[2:] == ["Summary", "Jane Doe"]  # body keeps its own lines


def test_docx_header_with_a_dtd_or_too_big_is_refused(tmp_path, monkeypatch):
    f = make_docx(tmp_path / "x.docx", para("body"), headers=(para("h"),), extra_xml_prefix="")
    with zipfile.ZipFile(f, "a") as zf:
        zf.writestr("word/header9.xml", '<!DOCTYPE x [<!ENTITY a "b">]><w:hdr xmlns:w="%s"/>' % W)
    with pytest.raises(ResumeStoreError, match="DTD or entity"):
        resume_store.read_resume_file(str(f))
    g = make_docx(tmp_path / "big.docx", para("body"), headers=(para("a" * 500_000),))
    monkeypatch.setattr(resume_store, "MAX_DOCX_XML_BYTES", 100_000)
    with pytest.raises(ResumeStoreError, match="too much data"):
        resume_store.read_resume_file(str(g))


def styled(style: str, text: str) -> str:
    return f'<w:p><w:pPr><w:pStyle w:val="{style}"/></w:pPr><w:r><w:t>{text}</w:t></w:r></w:p>'


def test_docx_list_styles_become_bullets_and_headings_become_markdown(tmp_path):
    body = (
        styled("Title", "Jane Doe")
        + styled("Heading1", "Experience")
        + styled("Heading2", "Acme Corp")
        + styled("ListBullet", "Built services")
        + styled("ListNumber2", "Shipped it")
        + styled("ListBullet", "")  # empty paragraph stays empty
        + styled("Normal", "plain line")
    )
    text = resume_store.read_resume_file(str(make_docx(tmp_path / "s.docx", body)))
    assert text.split("\n") == ["# Jane Doe", "# Experience", "## Acme Corp", "- Built services", "- Shipped it", "", "plain line"]


def test_style_derived_markdown_reads_as_sections_for_the_resume_parser(tmp_path):
    from job_search_mcp.utils.resume_parser import parse_resume_sections

    body = (
        styled("Title", "Jane Doe") + para("jane@x.com")
        + styled("Heading1", "Experience") + styled("ListBullet", "Built services")
        + styled("Heading1", "Education") + para("BS Computer Science")
    )
    text = resume_store.read_resume_file(str(make_docx(tmp_path / "p.docx", body)))
    names = [n.lower() for n in parse_resume_sections(text)]
    assert any("experience" in n for n in names) and any("education" in n for n in names)


# ------------------------------------------------------------------ real-layout PDFs (reportlab)


def _layout_pdf(path: Path) -> Path:
    pytest.importorskip("reportlab")
    from reportlab.lib.enums import TA_JUSTIFY
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import ListFlowable, ListItem, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    head = ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=13)
    norm = ParagraphStyle("n", fontName="Helvetica", fontSize=10.5, leading=14)
    just = ParagraphStyle("j", parent=norm, alignment=TA_JUSTIFY)
    job = Table([[Paragraph("<b>Senior Engineer, Acme Corp</b>", norm), Paragraph("Jan 2020 - Present", norm)]], colWidths=[330, 114])
    job.setStyle(TableStyle([("ALIGN", (1, 0), (1, 0), "RIGHT"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    item = lambda t: ListItem(Paragraph(t, norm), leftIndent=18, bulletText="•")
    story = [
        Paragraph("Jane Doe", head),
        Paragraph("jane@example.com | linkedin.com/in/janedoe", norm),
        Spacer(1, 8),
        Paragraph("SUMMARY", head),
        Paragraph(
            "Engineer who has spent many years building reliable systems in complex distributed environments "
            "and mentoring teammates across several product teams and time zones.",
            just,
        ),
        Spacer(1, 8),
        Paragraph("EXPERIENCE", head),
        job,
        ListFlowable(
            [
                item("Built an event pipeline processing millions of records per day across several regions with strict latency goals and on call ownership."),
                item("Led migration to Kubernetes."),
            ],
            bulletType="bullet",
            leftIndent=18,
        ),
        PageBreak(),
        Paragraph("EDUCATION", head),
        Paragraph("BS Computer Science", norm),
    ]
    SimpleDocTemplate(str(path), pagesize=letter, leftMargin=72, rightMargin=72).build(story)
    return path


def test_real_layout_pdf_reads_cleanly(tmp_path):
    text = resume_store.read_resume_file(str(_layout_pdf(tmp_path / "real.pdf")))
    lines = text.split("\n")
    assert lines[0] == "Jane Doe" and "linkedin.com/in/janedoe" in lines[1]  # no "in/ x" breakage
    assert "  " not in text and "​" not in text
    # justified paragraph is one line, not one word per line
    assert any(l.startswith("Engineer who has spent") and l.endswith("time zones.") for l in lines)
    # the title and its right-aligned dates stay separated, not one phrase
    assert "Senior Engineer, Acme Corp | Jan 2020 - Present" in lines
    # wrapped bullet is one "- " line; each bullet on its own line
    assert any(l.startswith("- Built an event pipeline") and l.endswith("on call ownership.") for l in lines)
    assert "- Led migration to Kubernetes." in lines
    # headings are never glued to what follows; page two comes after
    assert "SUMMARY" in lines and "EXPERIENCE" in lines and lines.index("EDUCATION") > lines.index("EXPERIENCE")
    assert lines[-1] == "BS Computer Science"


def test_tidy_joins_only_where_safe_and_falls_back_when_layout_fails(tmp_path, monkeypatch):
    tidy = resume_store._tidy_pdf_page
    # heading then lowercase line: not joined; short line not joined; sentence end not joined
    assert tidy("PROFESSIONAL EXPERIENCE\nlead engineer at a bank") == "PROFESSIONAL EXPERIENCE\nlead engineer at a bank"
    long_a = "Designed and operated a payments platform handling large volumes of transactions daily"
    assert tidy(f"{long_a}.\nlead of the team") == f"{long_a}.\nlead of the team"
    assert tidy(f"{long_a}\ncontinuing on the next line") == f"{long_a} continuing on the next line"
    assert tidy("Role   Co      2019 - 2021") == "Role Co | 2019 - 2021"
    assert tidy("•  one\n      wrapped\n•  two") == "- one wrapped\n- two"

    pdf = make_pdf(tmp_path / "plain.pdf", ["Jane Doe", "Senior Engineer"])
    from pypdf import PageObject

    real = PageObject.extract_text

    def no_layout(self, *a, **k):
        if k.get("extraction_mode") == "layout":
            raise ValueError("layout broke")
        return real(self, *a, **k)

    monkeypatch.setattr(PageObject, "extract_text", no_layout)
    assert "Senior Engineer" in resume_store.read_resume_file(str(pdf))


def test_short_text_is_refused_and_the_saved_resume_is_untouched():
    resume_store.save_resume(LONG_TEXT, "good")
    with pytest.raises(ResumeStoreError, match="Only 2 characters"):
        resume_store.save_resume("hi")
    assert resume_store.load_resume().text == LONG_TEXT.strip()


def test_short_extracted_file_text_is_refused(tmp_path):
    f = tmp_path / "scan.txt"
    f.write_text("page 1")
    with pytest.raises(ResumeStoreError, match="at least 200"):
        resume_store.save_resume_from_file(str(f))
    assert resume_store.load_resume() is None

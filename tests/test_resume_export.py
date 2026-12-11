"""Tests for job_search_mcp.storage.resume_export (docx + pdf)."""

import os
import re
import stat

import pytest

docx = pytest.importorskip("docx")
pytest.importorskip("reportlab")
pypdf = pytest.importorskip("pypdf")

from job_search_mcp.storage import resume_export as rx  # noqa: E402
from job_search_mcp.storage.resume_export import ResumeExportError, export_resume, sanitize_base_name  # noqa: E402

RESUME = """# Priya Raman
Austin, TX | priya.raman@example.com | (512) 555-0142 | linkedin.com/in/priyaraman-example | [github](https://github.com/praman-example)

## Summary
Backend engineer with **data pipelines** experience in Python & Go; cut p95 latency by *38%* on a C++/C# service.

## Experience
### Senior Engineer | Northwind | 2021 - Present
- Built a Kafka -> Spark pipeline for 2M events/day, saving $120k
  - Mentored 3 engineers
* Owned the billing_service rewrite; 5 * 3 = 15 jobs; if a < b and b > c
• Published docs at https://example.com/docs.
---
## Skills
**Languages:** Python, Go, SQL, C++, C#
"""
EXPECTED = ("Priya Raman Austin, TX | priya.raman@example.com | (512) 555-0142 | linkedin.com/in/priyaraman-example | github "
            "Summary Backend engineer with data pipelines experience in Python & Go; cut p95 latency by 38% on a C++/C# service. "
            "Experience Senior Engineer | Northwind | 2021 - Present Built a Kafka -> Spark pipeline for 2M events/day, saving $120k "
            "Mentored 3 engineers Owned the billing_service rewrite; 5 * 3 = 15 jobs; if a < b and b > c "
            "Published docs at https://example.com/docs. Skills Languages: Python, Go, SQL, C++, C#").split()


def docx_text(path):
    return "\n".join(p.text for p in docx.Document(str(path)).paragraphs)


def pdf_text(path):
    return "\n".join(p.extract_text() for p in pypdf.PdfReader(str(path)).pages)


def words(text):
    return re.sub(r"(?m)^\s*[–-] ", "", text).split()  # drop the PDF's bullet dashes


def test_roundtrip_both_formats(tmp_path):
    files = export_resume(RESUME, tmp_path / "out", "Priya")
    assert [f.suffix for f in files] == [".docx", ".pdf"]
    for text in (docx_text(files[0]), pdf_text(files[1])):
        assert words(text) == EXPECTED
        assert not re.search(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", text)  # no control characters
        assert "**" not in text and "](" not in text


def test_docx_structure_and_metadata(tmp_path):
    f = export_resume(RESUME, tmp_path, "s", ["docx"])[0]
    d = docx.Document(str(f))
    styles = [(p.style.name, p.text) for p in d.paragraphs]
    assert styles[0] == ("Title", "Priya Raman")
    assert ("Heading 1", "Experience") in styles
    assert ("Heading 2", "Senior Engineer | Northwind | 2021 - Present") in styles
    assert ("List Bullet", "Mentored 3 engineers") in styles
    assert sum(s == "List Bullet" for s, _ in styles) == 4
    assert not d.tables and not d.inline_shapes
    assert (d.sections[0].page_width.inches, d.sections[0].left_margin.inches) == (8.5, 0.75)
    assert d.core_properties.author == "" and d.core_properties.title == "Priya Raman"
    assert d.core_properties.created.year >= 2024
    assert "data pipelines" in [r.text for p in d.paragraphs for r in p.runs if r.bold]


def test_pdf_metadata_and_bullets(tmp_path):
    f = export_resume(RESUME, tmp_path, "m", ["pdf"])[0]
    meta = pypdf.PdfReader(str(f)).metadata
    assert meta.title == "Priya Raman"
    assert "anonymous" not in str(dict(meta)).lower()
    assert re.search(r"\n\s*– Built a Kafka", pdf_text(f))


def test_links_are_safe_and_clickable(tmp_path):
    md = RESUME + "\nSee [bad](javascript:alert(1)), [ok](https://ok.example/x) and www.example.org.\n"
    docx_file, pdf_file = export_resume(md, tmp_path, "l")
    targets = {r.target_ref for r in docx.Document(str(docx_file)).part.rels.values() if r.is_external}
    assert {"mailto:priya.raman@example.com", "https://github.com/praman-example", "https://linkedin.com/in/priyaraman-example",
            "https://example.com/docs", "https://ok.example/x", "https://www.example.org"} <= targets
    assert not any("javascript" in t for t in targets)
    assert "bad (javascript:alert(1))" in docx_text(docx_file)
    uris = {a.get_object()["/A"]["/URI"] for p in pypdf.PdfReader(str(pdf_file)).pages for a in p.get("/Annots", [])}
    assert "https://ok.example/x" in uris and not any("javascript" in u for u in uris)


def test_plain_text_caps_headings():
    blocks = rx.parse_resume("JANE DOE\njane@example.com | 555 123 4567\n\nSUMMARY\nEngineer.\n\nSKILLS\nPYTHON, SQL\n")
    assert [(b.kind, b.text) for b in blocks if b.kind != "blank"] == [
        ("title", "JANE DOE"), ("contact", "jane@example.com | 555 123 4567"), ("heading", "SUMMARY"),
        ("para", "Engineer."), ("heading", "SKILLS"), ("para", "PYTHON, SQL")]


@pytest.mark.parametrize("src,expected", [
    ("snake_case_name and __init__", [("snake_case_name and __init__", False, False)]),
    ("5 * 3 * 2", [("5 * 3 * 2", False, False)]),
    ("a **unclosed", [("a **unclosed", False, False)]),
    ("x *it* **b**", [("x ", False, False), ("it", False, True), (" ", False, False), ("b", True, False)]),
])
def test_inline_edge_cases(src, expected):
    assert [(r.text, r.bold, r.italic) for r in rx._inline(src)] == expected


def test_emoji_dropped_from_both_formats(tmp_path):
    md = "# Jo Bloggs\n\U0001F4E7 jo@example.com | \U0001F1FA\U0001F1F8 NYC\n\n## Work\n- Shipped \U0001F680 fast ❤️\n"
    files = export_resume(md, tmp_path, "e")
    for text in (docx_text(files[0]), pdf_text(files[1])):
        assert words(text) == "Jo Bloggs jo@example.com | NYC Work Shipped fast".split()


def test_unicode_pdf(tmp_path):
    md = "# Łukasz Żółć\nWarszawa | l@example.com\n\n## Summary\nLed teams → shipped, café “quoted” ≥ 5\n"
    if not any(all(os.path.isfile(p) for p in fam) for fam in rx._FONT_FAMILIES):
        pytest.skip("no TrueType font installed")
    files = export_resume(md, tmp_path, "u")
    for text in (docx_text(files[0]), pdf_text(files[1])):
        assert "Łukasz Żółć" in text and "→" in text


def test_uncovered_letters_fail_cleanly(tmp_path, monkeypatch):
    monkeypatch.setattr(rx, "_FONT_FAMILIES", [])
    with pytest.raises(ResumeExportError, match="U\\+0141"):
        export_resume("# Łukasz\nx\n", tmp_path / "o", "x")
    assert not list((tmp_path / "o").glob("*")) if (tmp_path / "o").exists() else True


def test_multipage_keeps_headings_with_content(tmp_path):
    parts = ["# Long Person", "a@b.co", ""]
    for s in range(8):
        parts += [f"## Section {s}", ""] + [f"- bullet {s}-{i} " + "word " * 18 for i in range(15)] + [""]
    files = export_resume("\n".join(parts), tmp_path, "long")
    reader = pypdf.PdfReader(str(files[1]))
    assert len(reader.pages) >= 3
    for page in reader.pages:
        assert not re.fullmatch(r"Section \d", page.extract_text().strip().splitlines()[-1].strip())
    assert "bullet 7-14" in pdf_text(files[1]) and "bullet 7-14" in docx_text(files[0])


@pytest.mark.parametrize("bad", ["", "  \n\t\n", "---\n", "#\n", "\U0001F680\n"])
def test_empty_refused(tmp_path, bad):
    with pytest.raises(ResumeExportError):
        export_resume(bad, tmp_path / "o", "x")
    assert not (tmp_path / "o").exists()


@pytest.mark.parametrize("fmts", [[], ["odt"], ["docx", "docx"], "pdf", ["PDF"]])
def test_bad_formats(tmp_path, fmts):
    with pytest.raises(ResumeExportError):
        export_resume("# A\nb\n", tmp_path / "o", "x", fmts)


@pytest.mark.parametrize("raw,expect", [
    ("../../etc/passwd", "etc-passwd"),
    ("Acme/Corp: Sr. Engineer \U0001F680", "Acme-Corp - Sr. Engineer"),
    ("a" * 500, "a" * 100),
    ("....", "resume"),
    ("Zoë Łukasz", "Zoë Łukasz"),
])
def test_sanitize(raw, expect):
    assert sanitize_base_name(raw) == expect


def test_files_stay_inside_out_dir(tmp_path):
    out = tmp_path / "out"
    files = export_resume("# A\nb\n", out, "../../escape/..//x")
    assert all(f.parent == out for f in files) and [p.name for p in tmp_path.iterdir()] == ["out"]


def test_never_overwrites(tmp_path):
    a = export_resume("# A\nfirst\n", tmp_path, "r")
    b = export_resume("# A\nfirst\n", tmp_path, "r")
    assert [p.name for p in b] == ["r (2).docx", "r (2).pdf"]
    (tmp_path / "z.pdf").write_bytes(b"keep")
    c = export_resume("# A\nz\n", tmp_path, "z")
    assert [p.name for p in c] == ["z (2).docx", "z (2).pdf"]
    assert (tmp_path / "z.pdf").read_bytes() == b"keep" and "first" in docx_text(a[0])


def test_permissions(tmp_path):
    out = tmp_path / "a" / "b"
    old = os.umask(0)
    try:
        files = export_resume("# A\nb\n", out, "p")
    finally:
        os.umask(old)
    assert stat.S_IMODE(out.stat().st_mode) == stat.S_IMODE(out.parent.stat().st_mode) == 0o700
    assert all(stat.S_IMODE(f.stat().st_mode) == 0o600 for f in files)
    assert sorted(p.name for p in out.iterdir()) == sorted(f.name for f in files)  # no temp files
    os.chmod(tmp_path, 0o755)
    export_resume("# A\nb\n", tmp_path, "q")
    assert stat.S_IMODE(tmp_path.stat().st_mode) == 0o755


def test_failure_leaves_no_partial_files(tmp_path, monkeypatch):
    real, calls = rx._write_no_clobber, []

    def flaky(path, data):
        calls.append(path)
        if len(calls) == 2:
            raise OSError("disk full")
        return real(path, data)

    monkeypatch.setattr(rx, "_write_no_clobber", flaky)
    with pytest.raises(ResumeExportError, match="disk full"):
        export_resume("# A\nb\n", tmp_path, "f")
    assert list(tmp_path.iterdir()) == []
    monkeypatch.setattr(rx, "build_pdf", lambda *a: (_ for _ in ()).throw(ResumeExportError("boom")))
    with pytest.raises(ResumeExportError, match="boom"):
        export_resume("# A\nb\n", tmp_path, "g")
    assert list(tmp_path.iterdir()) == []


def test_backticks_triple_star_and_autolinks():
    runs = rx._inline("Used `kubectl` with ***critical*** <a@b.co> and <https://x.io/p>")
    assert [(r.text, r.bold, r.italic, r.url) for r in runs] == [
        ("Used kubectl with ", False, False, None), ("critical", True, True, None), (" ", False, False, None),
        ("a@b.co", False, False, "mailto:a@b.co"), (" and ", False, False, None),
        ("https://x.io/p", False, False, "https://x.io/p")]


def test_rules_and_fences_print_nothing_and_sub_bullets_stay_bullets(tmp_path):
    md = "# A B\n\n## Work\n---\n***\n```python\n- top\n  - nested item\n```\n"
    assert [(b.kind, b.text) for b in rx.parse_resume(md) if b.kind != "blank"] == [
        ("title", "A B"), ("heading", "Work"), ("bullet", "top"), ("bullet", "nested item")]
    for f in export_resume(md, tmp_path, "r"):
        text = docx_text(f) if f.suffix == ".docx" else pdf_text(f)
        assert "`" not in text and "---" not in text and "***" not in text and "nested item" in text


SHAPES = {
    "all_hash": "# Alex Example\nRichmond, VA | alex@example.com | linkedin.com/in/alex\n\n# Summary\nBuilds things.\n\n# Experience\n- Did stuff\n",
    "bold_name": "**Alex Example**\n\nRichmond, VA | alex@example.com\n\n## Summary\nBuilds things.\n",
    "one_line": "Alex Example | Richmond, VA | alex@example.com | https://alex.example.com\n\n# Summary\nBuilds things.\n",
    "one_line_hash": "# Alex Example | Richmond, VA | alex@example.com\n\n# Summary\nBuilds things.\n",
    "plain_caps": "ALEX EXAMPLE\nalex@example.com | 804 555 0100\n\nSUMMARY\nBuilds things.\n",
}


@pytest.mark.parametrize("shape", SHAPES)
def test_title_and_contact_shapes(tmp_path, shape):
    blocks = [(b.kind, b.text) for b in rx.parse_resume(SHAPES[shape]) if b.kind != "blank"]
    assert blocks[0][0] == "title" and "Alex Example".lower() in blocks[0][1].lower() and "|" not in blocks[0][1]
    assert blocks[1][0] == "contact" and "alex@example.com" in blocks[1][1] and blocks[1][1].count("Alex") == 0
    assert blocks[2][0] == "heading" and blocks[2][1].lower() == "summary"
    docx_file, pdf_file = export_resume(SHAPES[shape], tmp_path, "s")
    d = docx.Document(str(docx_file))
    assert d.paragraphs[0].style.name == "Title" and d.paragraphs[1].alignment == 1  # centered contact line
    assert d.paragraphs[2].style.name == "Heading 1"
    assert "alex@example.com" in pdf_text(pdf_file)


def test_contact_information_heading_stays_a_section(tmp_path):
    md = "# Contact Information\nAlex Example | alex@example.com\n\n# Summary\nBuilds things.\n"
    kinds = [(b.kind, b.text) for b in rx.parse_resume(md) if b.kind != "blank"]
    assert kinds[0] == ("heading", "Contact Information") and kinds[1][0] == "para" and kinds[2] == ("heading", "Summary")
    for f in export_resume(md, tmp_path, "c"):
        text = docx_text(f) if f.suffix == ".docx" else pdf_text(f)
        assert words(text) == "Contact Information Alex Example | alex@example.com Summary Builds things.".split()


def test_section_word_is_never_the_name():
    assert rx.parse_resume("# Summary\nAlex | a@b.co\n\n# Skills\nGo\n")[0].kind == "heading"


@pytest.mark.parametrize("name", ["con", "NUL.txt", "com1", "Aux"])
def test_names_reserved_on_windows_get_a_prefix(name):
    assert sanitize_base_name(name).startswith("resume - ")

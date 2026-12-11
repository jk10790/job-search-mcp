"""Export a tailored resume (markdown-like or plain text) to .docx and .pdf.

One parser builds a small block list that both renderers consume, so the two
files hold identical text. Layout is plain and ATS-safe: single column, US
Letter, no tables, text boxes or images.
"""

from __future__ import annotations

import io
import os
import re
import tempfile
import unicodedata
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Sequence
from xml.sax.saxutils import escape as _esc

FORMATS = ("docx", "pdf")
_LINK_HEX = "1F4E9E"
_FONT = "Calibri"


class ResumeExportError(ValueError):
    """Raised when a resume cannot be exported; the message is safe to show."""


@dataclass(frozen=True)
class Run:
    text: str
    bold: bool = False
    italic: bool = False
    url: Optional[str] = None


@dataclass
class Block:
    kind: str  # title | contact | heading | bullet | para | blank
    runs: List[Run] = field(default_factory=list)
    level: int = 0  # heading 1-3

    @property
    def text(self) -> str:
        return "".join(r.text for r in self.runs)

# Control chars, zero-width/format chars, emoji and pictographs (plus the
# joiners/selectors that glue them together) are removed from the source.
_STRIP_RE = re.compile(
    "[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u00ad\u200b-\u200f\u202a-\u202e\u2060\ufeff"
    "\ufe0e\ufe0f\u20e3\U0001f000-\U0001faff\u2600-\u27bf\U000e0000-\U000e007f]+ ?"
)
_LINK_RE = re.compile(r"\[([^\[\]]*)\]\(\s*((?:[^()\s]|\([^()\s]*\))+)\s*\)")
_BARE_RE = re.compile(
    r"https?://[^\s<>\"]+|[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"
    r"|(?:www\.|(?:linkedin|github|gitlab)\.com/)[^\s<>\"]+"
)
_AUTOLINK_RE = re.compile(r"<((?:https?://|mailto:)[^\s<>]+|[^\s<>@]+@[^\s<>]+\.[A-Za-z]{2,})>")
_BULLET_RE = re.compile(r"^[-*+\u2022\u00b7]\s+(\S.*)$")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_RULE_RE = re.compile(r"^\s*(?:(?:-\s*){3,}|(?:\*\s*){3,}|(?:_\s*){3,})$")


def _href(url: str) -> Optional[str]:
    low = url.lower()
    if low.startswith(("http://", "https://", "mailto:")):
        return url
    if low.startswith(("www.", "linkedin.com/", "github.com/", "gitlab.com/")):
        return "https://" + url
    if re.fullmatch(r"[^@\s]+@[^@\s]+\.[A-Za-z]{2,}", url):
        return "mailto:" + url
    return None


def _trim(url: str) -> str:
    while url and (url[-1] in ".,;:!?'\"" or (url[-1] == ")" and url.count(")") > url.count("("))):
        url = url[:-1]
    return url


def _close(s: str, start: int, delim: str) -> int:
    j = start
    while (j := s.find(delim, j)) != -1:
        after = s[j + len(delim):j + len(delim) + 1]
        ok = j > start and not s[j - 1].isspace()
        if delim == "*":  # single star: not part of '**', not intra-word
            ok = ok and s[j - 1] != "*" and after != "*" and not after.isalnum()
        if ok:
            return j
        j += 1
    return -1


def _inline(s: str, bold=False, italic=False, url=None) -> List[Run]:
    out: List[Run] = []
    buf: List[str] = []

    def flush():
        if buf:
            out.append(Run("".join(buf), bold, italic, url))
            buf.clear()

    i, n = 0, len(s)
    while i < n:
        c, prev = s[i], (s[i - 1] if i else "")
        if c == "[" and (m := _LINK_RE.match(s, i)):
            label, target = m.group(1) or m.group(2), m.group(2)
            flush()
            href = _href(target)
            out.extend(_inline(label, bold, italic, href))
            if not href:
                out.append(Run(f" ({target})", bold, italic))
            i = m.end()
            continue
        if c == "`" and (j := s.find("`", i + 1)) > i + 1:
            buf.append(s[i + 1:j])  # inline code: keep the text, drop the backticks
            i = j + 1
            continue
        if c == "<" and (m := _AUTOLINK_RE.match(s, i)):
            flush()
            out.append(Run(m.group(1), bold, italic, _href(m.group(1))))
            i = m.end()
            continue
        if c == "*":
            if s.startswith("***", i) and i + 3 < n and not s[i + 3].isspace() and (j := _close(s, i + 3, "***")) != -1:
                flush()
                out.extend(_inline(s[i + 3:j], True, True, url))
                i = j + 3
                continue
            if s.startswith("**", i) and i + 2 < n and not s[i + 2].isspace() and (j := _close(s, i + 2, "**")) != -1:
                flush()
                out.extend(_inline(s[i + 2:j], True, italic, url))
                i = j + 2
                continue
            if (not s.startswith("**", i) and i + 1 < n and not s[i + 1].isspace()
                    and not prev.isalnum() and (j := _close(s, i + 1, "*")) != -1):
                flush()
                out.extend(_inline(s[i + 1:j], bold, True, url))
                i = j + 1
                continue
        if url is None and not (prev.isalnum() or prev in "@._%+-/") and (m := _BARE_RE.match(s, i)):
            shown = _trim(m.group(0))
            if href := _href(shown):
                flush()
                out.append(Run(shown, bold, italic, href))
                i += len(shown)
                continue
        buf.append(c)
        i += 1
    flush()
    merged: List[Run] = []
    for r in out:
        if merged and merged[-1].bold == r.bold and merged[-1].italic == r.italic and merged[-1].url == r.url:
            merged[-1] = Run(merged[-1].text + r.text, r.bold, r.italic, r.url)
        elif r.text:
            merged.append(r)
    return merged


def _is_caps(s: str) -> bool:
    letters = [ch for ch in s if ch.isalpha()]
    return (len(letters) >= 3 and len(s) <= 60 and s == s.upper()
            and all(ch.isalpha() or ch in " &/-'" for ch in s))


def _is_contact(t: str) -> bool:
    return any(x in t for x in ("@", "http", "|", "\u00b7", "linkedin")) or bool(re.search(r"\d[\d\s().-]{7,}\d", t))


def parse_resume(text: str) -> List[Block]:
    """Parse markdown-like or plain text into blocks."""
    text = _STRIP_RE.sub("", text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    "))
    lines = [ln.rstrip() for ln in text.split("\n")]
    has_hash = any(_HEADING_RE.match(ln.strip()) for ln in lines)
    blocks: List[Block] = []
    for raw in lines:
        s = raw.strip()
        if not s:
            if blocks and blocks[-1].kind != "blank":
                blocks.append(Block("blank"))
        elif _RULE_RE.match(s) or set(s) == {"#"} or s.startswith("```"):
            continue  # rules, code fences and bare '#' are markup only; headings draw their own rule
        elif m := _HEADING_RE.match(s):
            body = re.sub(r"\s+#+$", "", m.group(2)).strip()
            if body:
                blocks.append(Block("heading", _inline(body), len(m.group(1))))
        elif m := _BULLET_RE.match(s):
            blocks.append(Block("bullet", _inline(m.group(1).strip())))
        elif not has_hash and _is_caps(s):
            blocks.append(Block("heading", _inline(s), 0))  # ALL-CAPS line
        else:
            blocks.append(Block("para", _inline(s)))
    while blocks and blocks[-1].kind == "blank":
        blocks.pop()
    while blocks and blocks[0].kind == "blank":
        blocks.pop(0)
    _title_and_contact(blocks)
    for b in blocks:  # '#','##', ALL-CAPS -> section; '###' -> sub; '####'+ -> sub-sub
        if b.kind == "heading":
            b.level = 1 if b.level <= 2 else b.level - 1 if b.level == 3 else 3
    return blocks


_SECTIONS = {
    "summary", "professional summary", "profile", "objective", "experience", "work experience",
    "professional experience", "education", "skills", "technical skills", "projects", "certifications",
    "contact", "contact information", "contact info", "awards", "publications", "languages",
}
_SEP_RE = re.compile(r"\s[|\u00b7\u2022]\s")


def _split_runs(runs: List[Run], k: int):
    head, tail = [], []
    for r in runs:
        n = len(r.text)
        if k >= n:
            head.append(r)
        elif k <= 0:
            tail.append(r)
        else:
            head.append(replace(r, text=r.text[:k]))
            tail.append(replace(r, text=r.text[k:]))
        k -= n
    return head, tail


def _title_and_contact(blocks: List[Block]) -> None:
    first = blocks[0] if blocks else None
    if not first or first.kind not in ("heading", "para") or first.text.strip(" :").lower() in _SECTIONS:
        return
    nxt = next((b for b in blocks[1:] if b.kind != "blank"), None)
    m = _SEP_RE.search(first.text)
    split = bool(m and 0 < m.start() <= 60 and not _is_contact(first.text[:m.start()]))
    if split:  # "Name | City | email | link" on one line
        first.runs, tail = _split_runs(first.runs, m.start())[0], _split_runs(first.runs, m.end())[1]
        blocks.insert(1, Block("contact", tail))
    else:
        short = len(first.text) <= 80 and not _is_contact(first.text)
        contact_next = bool(nxt and nxt.kind == "para" and len(nxt.text) <= 300 and _is_contact(nxt.text))
        lone_h1 = first.kind == "heading" and first.level == 1 and not any(
            b.kind == "heading" and b.level == 1 for b in blocks[1:])
        if not (short and (contact_next or lone_h1 or (first.kind == "para" and not first.text.endswith(".")))):
            return
    first.kind, first.level = "title", 0
    taken = int(split)
    for b in blocks[1:]:
        if b.kind == "contact" or (b.kind == "blank" and not taken):
            continue
        if b.kind == "para" and taken < 2 and len(b.text) <= 300 and _is_contact(b.text):
            b.kind = "contact"
            taken += 1
        else:
            break


_WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"{p}{n}" for p in ("COM", "LPT") for n in range(1, 10))}


def sanitize_base_name(name: str) -> str:
    """A safe, readable file stem from an arbitrary company/title string."""
    out = []
    for ch in unicodedata.normalize("NFC", str(name or "")):
        if ch.isalnum() or unicodedata.category(ch) == "Mn" or ch in " _.,&+()'-":
            out.append(ch)
        elif ch.isspace() or ch in "/\\:|*?\"<>":
            out.append("-")
    s = re.sub(r"\.{2,}", "", "".join(out))
    s = re.sub(r"\s*-+\s*", lambda m: " - " if " " in m.group(0) else "-", s)
    s = re.sub(r"\s+", " ", s)[:100].strip(" .-_")
    if s.split(".")[0].strip().upper() in _WINDOWS_RESERVED:
        s = f"resume - {s}"
    return s or "resume"


def _write_no_clobber(path: Path, data: bytes) -> None:
    """Atomically create path; raises FileExistsError rather than overwrite."""
    fd, tmp = tempfile.mkstemp(prefix=".resume-export-", dir=str(path.parent))  # 0600
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.link(tmp, path)
    finally:
        os.unlink(tmp)


def _pbdr(pPr) -> None:
    """Thin grey bottom border, inserted in schema order."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    for old in pPr.findall(qn("w:pBdr")):
        pPr.remove(old)
    box = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    for k, v in (("val", "single"), ("sz", "4"), ("space", "1"), ("color", "808080")):
        bottom.set(qn("w:" + k), v)
    box.append(bottom)
    later = {qn("w:" + t) for t in ("shd", "tabs", "spacing", "ind", "contextualSpacing", "jc", "outlineLvl", "rPr")}
    for el in pPr:
        if el.tag in later:
            el.addprevious(box)
            return
    pPr.append(box)


def _style(style, size, bold=None, italic=None) -> None:
    from docx.oxml.ns import qn
    from docx.shared import Pt, RGBColor
    f = style.font
    f.name, f.size, f.bold, f.italic = _FONT, Pt(size), bold, italic
    f.color.rgb = RGBColor(0, 0, 0)
    rPr = style.element.get_or_add_rPr()
    rf = rPr.find(qn("w:rFonts"))
    for k in ("eastAsia", "cs"):
        rf.set(qn("w:" + k), _FONT)
    for el in (rf, rPr.find(qn("w:color"))):  # drop theme font/colour overrides
        for attr in [a for a in el.attrib if "heme" in a]:
            del el.attrib[attr]
    for tag in ("w:spacing", "w:kern"):
        for el in rPr.findall(qn(tag)):
            rPr.remove(el)


def _add_runs(par, runs: Sequence[Run], force_bold=False, size=None) -> None:
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt, RGBColor
    from docx.text.run import Run as DocxRun
    for r in runs:
        if r.url:
            link = OxmlElement("w:hyperlink")
            link.set(qn("r:id"), par.part.relate_to(r.url, RT.HYPERLINK, is_external=True))
            r_el = OxmlElement("w:r")
            link.append(r_el)
            par._p.append(link)
            run = DocxRun(r_el, par)
            run.font.color.rgb = RGBColor.from_string(_LINK_HEX)
            run.font.underline = True
        else:
            run = par.add_run()
        run.text = r.text
        run.bold = True if r.bold and not force_bold else None
        run.italic = True if r.italic else None
        if size:
            run.font.size = Pt(size)


def build_docx(blocks: Sequence[Block], title: str) -> bytes:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Inches(0.75)

    st = doc.styles
    _style(st["Normal"], 10.5)
    st["Normal"].paragraph_format.space_after = Pt(2)
    st["Normal"].paragraph_format.line_spacing = 1.05
    pf = st["Title"].paragraph_format
    _style(st["Title"], 20, True)
    pf.alignment, pf.space_before, pf.space_after, pf.keep_with_next = WD_ALIGN_PARAGRAPH.CENTER, Pt(0), Pt(2), True
    for old in st["Title"].element.get_or_add_pPr().findall("{*}pBdr"):
        old.getparent().remove(old)
    for name, size, italic, before in (("Heading 1", 11.5, None, 9), ("Heading 2", 10.5, None, 5),
                                       ("Heading 3", 10.5, True, 3)):
        _style(st[name], size, True, italic)
        pf = st[name].paragraph_format
        pf.space_before, pf.space_after, pf.keep_with_next, pf.line_spacing = Pt(before), Pt(3 if before == 9 else 1), True, 1.0
    _pbdr(st["Heading 1"].element.get_or_add_pPr())
    _style(st["List Bullet"], 10.5)
    st["List Bullet"].paragraph_format.space_after = Pt(1)

    cp = doc.core_properties
    cp.author = cp.last_modified_by = cp.subject = cp.keywords = cp.comments = cp.category = ""
    cp.title = title
    cp.created = cp.modified = datetime.now(timezone.utc)

    for b in blocks:
        if b.kind == "blank":
            continue
        if b.kind == "title":
            _add_runs(doc.add_paragraph(style="Title"), b.runs, force_bold=True)
        elif b.kind == "contact":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            _add_runs(p, b.runs, size=9.5)
        elif b.kind == "heading":
            _add_runs(doc.add_paragraph(style=f"Heading {b.level}"), b.runs, force_bold=True)
        elif b.kind == "bullet":
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.left_indent = Inches(0.25)
            p.paragraph_format.first_line_indent = Inches(-0.18)
            _add_runs(p, b.runs)
        else:
            _add_runs(doc.add_paragraph(), b.runs)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()

# (regular, bold, italic, bold-italic) system TrueType families, used only when
# the text needs glyphs outside Latin-1/cp1252 (built-in Helvetica).
_FONT_FAMILIES = [
    tuple(f"/System/Library/Fonts/Supplemental/Arial{x}.ttf" for x in ("", " Bold", " Italic", " Bold Italic")),
    tuple(f"C:/Windows/Fonts/{x}.ttf" for x in ("arial", "arialbd", "ariali", "arialbi")),
    tuple(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{x}.ttf" for x in ("", "-Bold", "-Oblique", "-BoldOblique")),
]


def _cp1252(text: str) -> bool:
    try:
        text.encode("cp1252")
        return True
    except UnicodeEncodeError:
        return False


def _pdf_fonts(chars: set) -> Sequence[str]:
    """Names of (regular, bold, italic, bold-italic) fonts able to draw `chars`."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    if all(_cp1252(c) for c in chars):
        return "Helvetica", "Helvetica-Bold", "Helvetica-Oblique", "Helvetica-BoldOblique"
    missing = {c for c in chars if not _cp1252(c)}
    for fam in _FONT_FAMILIES:
        if not all(os.path.isfile(p) for p in fam):
            continue
        names = [f"ResumeTT{abs(hash(fam[0])) % 10**8}-{i}" for i in range(4)]
        try:
            fonts = [TTFont(n, p) for n, p in zip(names, fam)]
        except Exception:
            continue
        gone = {c for c in chars if ord(c) not in fonts[0].face.charToGlyph}
        missing &= gone
        if not gone:
            for f in fonts:
                pdfmetrics.registerFont(f)
            pdfmetrics.registerFontFamily(names[0], *names)
            return names
    shown = ", ".join(f"{c!r} (U+{ord(c):04X})" for c in sorted(missing)[:10]) or "these characters"
    raise ResumeExportError(f"PDF export cannot draw {shown}: no installed font has them. "
                            "Remove them or export docx only.")


def _markup(runs: Sequence[Run], force_bold=False) -> str:
    out = []
    for r in runs:
        t = _esc(r.text)
        t = f"<b>{t}</b>" if r.bold and not force_bold else t
        t = f"<i>{t}</i>" if r.italic else t
        if r.url:
            t = f'<a href="{_esc(r.url, {chr(34): "&quot;"})}" color="#{_LINK_HEX}"><u>{t}</u></a>'
        out.append(t)
    return "".join(out)


def build_pdf(blocks: Sequence[Block], title: str) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle as PS
    from reportlab.lib.units import inch
    from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate

    chars = {c for t in [b.text for b in blocks] for c in t if not c.isspace()} | {"\u2013"}
    reg, bold, ital, bi = _pdf_fonts(chars)
    body = PS("body", fontName=reg, fontSize=10.5, leading=13, spaceAfter=2)
    sty = {
        "title": PS("t", parent=body, fontName=bold, fontSize=20, leading=24, alignment=TA_CENTER, keepWithNext=1),
        "contact": PS("c", parent=body, fontSize=9.5, leading=12, alignment=TA_CENTER),
        1: PS("h1", parent=body, fontName=bold, fontSize=11.5, leading=14, spaceBefore=9, spaceAfter=0, keepWithNext=1),
        2: PS("h2", parent=body, fontName=bold, spaceBefore=5, spaceAfter=1, keepWithNext=1),
        3: PS("h3", parent=body, fontName=bi, spaceBefore=3, spaceAfter=1, keepWithNext=1),
        "bullet": PS("b", parent=body, leftIndent=18, bulletIndent=6, bulletFontName=reg, spaceAfter=1),
    }
    story = []
    for b in blocks:
        if b.kind == "blank":
            continue
        # bullets are drawn as an en dash: a real bullet glyph extracts as a control character
        key = b.level if b.kind == "heading" else b.kind
        story.append(Paragraph(_markup(b.runs, b.kind in ("title", "heading")), sty.get(key, body),
                               bulletText="\u2013" if b.kind == "bullet" else None))
        if b.kind == "heading" and b.level == 1:
            hr = HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#808080"), spaceBefore=1, spaceAfter=3)
            hr.keepWithNext = 1
            story.append(hr)
    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                      topMargin=0.75 * inch, bottomMargin=0.75 * inch,
                      title=title, author="", subject="", creator="").build(story)
    return buf.getvalue()


def export_resume(markdown_text: str, out_dir, base_name: str, formats=FORMATS) -> List[Path]:
    """Write the resume as docx and/or pdf into out_dir; return the paths.

    Existing files are never overwritten: a " (2)", " (3)", ... suffix is used.
    Either every requested file is written or none is.
    """
    fmts = [f for f in FORMATS if f in formats]
    if not fmts or len(formats) != len(fmts):
        raise ResumeExportError("formats must be a non-empty list drawn from: docx, pdf.")
    if not isinstance(markdown_text, str):
        raise ResumeExportError("Resume text must be a string.")
    blocks = parse_resume(markdown_text)
    if not any(b.text.strip() for b in blocks):
        raise ResumeExportError("Resume text is empty; nothing to export.")

    stem = sanitize_base_name(base_name)
    head = next((b.text.strip() for b in blocks if b.kind == "title"), stem)
    build = {"docx": build_docx, "pdf": build_pdf}
    rendered = {f: build[f](blocks, head) for f in fmts}  # render everything before touching the disk

    directory = Path(out_dir).expanduser()
    try:
        for d in reversed([p for p in [directory, *directory.parents] if not p.exists()]):
            d.mkdir(mode=0o700)
            os.chmod(d, 0o700)  # new folders only, whatever the umask
    except OSError as exc:
        raise ResumeExportError(f"Cannot create output folder {directory}: {exc}") from exc
    for n in range(1, 1000):
        paths = [directory / f"{stem}{'' if n == 1 else f' ({n})'}.{f}" for f in fmts]
        created: List[Path] = []
        try:
            for p, f in zip(paths, fmts):
                _write_no_clobber(p, rendered[f])
                created.append(p)
            return paths
        except OSError as exc:  # roll back so no partial set is left behind
            for p in created:
                p.unlink(missing_ok=True)
            if not isinstance(exc, FileExistsError):
                raise ResumeExportError(f"Could not write resume files: {exc}") from exc
    raise ResumeExportError("Too many existing files with this name; pick another name.")

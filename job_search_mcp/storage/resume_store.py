"""One saved resume, kept as local text in the data directory.

Layout: `<home>/resume/resume.txt` (the text) and `<home>/resume/resume.json` (source
label, saved_at in UTC, sha256 of the text). The directory is 0700, the files 0600,
and each file is written to a temp name then renamed, so a reader never sees half a
file. The text is never logged here.

Reading a file supports .txt, .md, .pdf (pypdf) and .docx (stdlib only: a zip of
XML). The .docx reader caps what it will decompress and refuses any XML that
declares a DTD or entities, so a hostile file cannot blow up memory.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from xml.etree import ElementTree as ET

from ..paths import resume_dir

MAX_FILE_BYTES = 10 * 1024 * 1024
MIN_RESUME_CHARS = 200
# A resume's document.xml is a few hundred KB at most; this leaves room for a
# very long one while stopping a zip bomb long before memory matters.
MAX_DOCX_XML_BYTES = 30 * 1024 * 1024
SUPPORTED_EXTENSIONS = (".txt", ".md", ".pdf", ".docx")

_TEXT_NAME = "resume.txt"
_META_NAME = "resume.json"
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"


class ResumeStoreError(ValueError):
    """A resume could not be read or saved. The message is one line, safe to show the user."""


@dataclass
class SavedResume:
    text: str
    source: str
    saved_at: str
    sha: str


class ResumeUnavailable(RuntimeError):
    """The work needs a saved resume and there is none."""

    def __init__(self, message: str, *, code: str = "no_resume"):
        super().__init__(message)
        self.code = code


def _normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# -- reading files ------------------------------------------------------------


_ZERO_WIDTH = re.compile("[\u200b-\u200f\u202a-\u202e\u2060\ufeff\u00ad]")
_BULLET = re.compile("^[\u2022\u25cf\u25aa\u25e6\u2023\u2219\u00b7\uf0b7\uf0a7\uf0d8\x7f*]\\s+|^[-\u2013\u2014]\\s+")
_WIDE_GAP = re.compile(r" {6,}|\t+")
_SENTENCE_END = (".", "!", "?", ":", ";")


def _tidy_pdf_page(text: str) -> str:
    """Layout-mode PDF text to plain lines: no page indent or space runs, "- " bullets, wrapped lines rejoined.

    A big gap inside a line (a title and its dates) becomes " | ". Joins are conservative:
    a bullet takes the indented lines under it; a paragraph line takes the next one only
    when it is long, ends mid-sentence, and the next starts lowercase at the same indent.
    A heading or job line (short, all caps, or containing " | ") never joins anything.
    """
    out: list[str] = []
    kinds: list[str] = []  # "blank" | "bullet" | "para" | "other", parallel to out
    indents: list[int] = []
    for raw in _ZERO_WIDTH.sub("", text).replace("\r", "").split("\n"):
        body = raw.strip()
        if not body:
            out.append("")
            kinds.append("blank")
            indents.append(0)
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        body = _WIDE_GAP.sub(" | ", body)
        body = re.sub(r" {2,}", " ", body)
        bullet = _BULLET.match(body)
        if bullet:
            out.append("- " + body[bullet.end():].strip())
            kinds.append("bullet")
            indents.append(indent)
            continue
        if out and kinds[-1] in ("bullet", "bcont") and indent > indents[-1] and " | " not in body:
            out[-1] += " " + body  # a wrapped bullet line
            kinds[-1] = "bcont"
            continue
        prev = out[-1] if out else ""
        can_join = (
            kinds
            and kinds[-1] == "para"
            and abs(indent - indents[-1]) <= 1
            and len(prev) >= 50
            and not prev.endswith(_SENTENCE_END)
            and " | " not in prev
            and " | " not in body
            and not prev.isupper()
            and body[0].islower()
        )
        if can_join:
            out[-1] += " " + body
            continue
        out.append(body)
        kinds.append("para" if " | " not in body and not body.isupper() else "other")
        indents.append(indent)
    return "\n".join(out)


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ResumeStoreError(f"{path.name} is password-protected; remove the password or paste the text instead.")
        pages: list[str] = []
        for page in reader.pages:
            text = ""
            try:
                text = _tidy_pdf_page(page.extract_text(extraction_mode="layout") or "")
            except Exception:
                text = ""
            if not text.strip():  # layout mode failed or found nothing: the plain extractor
                text = _ZERO_WIDTH.sub("", page.extract_text() or "")
            pages.append(text)
        return "\n\n".join(pages)
    except ResumeStoreError:
        raise
    except Exception as exc:
        raise ResumeStoreError(f"Could not read {path.name} as a PDF ({type(exc).__name__}); paste the text instead.") from exc


def _paragraph(el: ET.Element, extra: list[ET.Element]) -> str:
    """Text of one w:p in document order: runs, hyperlinks, tabs, line breaks."""
    parts: list[str] = []

    def walk(node: ET.Element) -> None:
        for child in node:
            tag = child.tag
            if tag == f"{_W}t":
                parts.append(child.text or "")
            elif tag == f"{_W}tab":
                parts.append("\t")
            elif tag in (f"{_W}br", f"{_W}cr"):
                parts.append("\n")
            elif tag == f"{_W}noBreakHyphen":
                parts.append("-")
            elif tag == f"{_W}txbxContent":
                extra.append(child)  # a text box: its paragraphs follow this one
            elif tag in (f"{_MC}Fallback", f"{_W}pPr", f"{_W}rPr"):
                continue  # Fallback repeats the Choice's text; pPr/rPr hold no text
            else:
                walk(child)

    walk(el)
    return "".join(parts)


def _style(p: ET.Element) -> str:
    style = p.find(f"{_W}pPr/{_W}pStyle")
    return (style.get(f"{_W}val") or "") if style is not None else ""


def _is_bullet(p: ET.Element) -> bool:
    if _style(p).lower().replace(" ", "").startswith(("listbullet", "listnumber")):
        return True  # Word's "List Bullet" styles carry their numbering in the style, not the paragraph
    num = p.find(f"{_W}pPr/{_W}numPr")
    if num is None:
        return False
    num_id = num.find(f"{_W}numId")
    return num_id is None or num_id.get(f"{_W}val") != "0"


_HEADING_PREFIX = {"title": "# ", "heading1": "# ", "heading2": "## ", "heading3": "### "}


def _docx_lines(node: ET.Element, out: list[str]) -> None:
    for child in node:
        if child.tag == f"{_W}p":
            extra: list[ET.Element] = []
            text = _paragraph(child, extra)
            prefix = ""
            if text.strip():
                heading = _HEADING_PREFIX.get(_style(child).lower().replace(" ", ""))
                prefix = heading or ("- " if _is_bullet(child) else "")
            out.append(prefix + text)
            for box in extra:
                _docx_lines(box, out)
        elif child.tag == f"{_MC}Fallback":
            continue
        elif child.tag in (f"{_W}pPr", f"{_W}tblPr", f"{_W}trPr", f"{_W}tcPr", f"{_W}tblGrid"):
            continue
        else:
            _docx_lines(child, out)  # body, tbl, tr, tc, sdt, sdtContent, ...


def _docx_part_lines(path: Path, xml: bytes) -> list[str]:
    head = xml.lower()
    if b"<!doctype" in head or b"<!entity" in head:
        raise ResumeStoreError(f"{path.name} contains a DTD or entity declaration, which is not allowed; paste the text instead.")
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        raise ResumeStoreError(f"{path.name} has unreadable document XML.") from exc
    lines: list[str] = []
    _docx_lines(root, lines)
    return lines


def _read_docx(path: Path) -> str:
    too_big = f"{path.name} expands to too much data to read safely; paste the text instead."
    parts: dict[str, bytes] = {}
    try:
        with zipfile.ZipFile(path) as zf:
            names = sorted(n for n in zf.namelist() if re.fullmatch(r"word/header\d*\.xml", n))
            if "word/document.xml" not in zf.namelist():
                raise ResumeStoreError(f"{path.name} is not a Word document (no word/document.xml).")
            budget = MAX_DOCX_XML_BYTES
            for name in names + ["word/document.xml"]:
                info = zf.getinfo(name)
                if info.file_size > budget:
                    raise ResumeStoreError(too_big)
                with zf.open(info) as handle:
                    data = handle.read(budget + 1)  # headers can lie about size
                if len(data) > budget:
                    raise ResumeStoreError(too_big)
                budget -= len(data)
                parts[name] = data
    except ResumeStoreError:
        raise
    except (zipfile.BadZipFile, OSError, RuntimeError, NotImplementedError) as exc:
        raise ResumeStoreError(f"Could not open {path.name} as a .docx ({type(exc).__name__}).") from exc
    # Page headers often hold the name and contact line: read them first, once each.
    lines: list[str] = []
    seen: set[str] = set()
    for name in sorted(n for n in parts if n != "word/document.xml"):
        for line in _docx_part_lines(path, parts[name]):
            key = line.strip()
            if key and key in seen:
                continue
            seen.add(key)
            if key:
                lines.append(line)
    return "\n".join(lines + _docx_part_lines(path, parts["word/document.xml"]))


def read_resume_file(file_path: str) -> str:
    """Extract text from a resume file. Raises ResumeStoreError with a one-line reason."""
    path = Path(str(file_path).strip()).expanduser()
    if not path.is_file():
        raise ResumeStoreError(f"File not found: {path}")
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ResumeStoreError(f"Unsupported file type {ext or '(none)'!r}; use .txt, .md, .pdf or .docx, or paste the text.")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ResumeStoreError(f"{path.name} is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB.")
    if ext == ".pdf":
        raw = _read_pdf(path)
    elif ext == ".docx":
        raw = _read_docx(path)
    else:
        raw = path.read_bytes().decode("utf-8-sig", errors="replace")
    text = _normalize(raw)
    if not text:
        hint = " (scanned PDF? paste the text instead)" if ext == ".pdf" else "; paste the text instead"
        raise ResumeStoreError(f"No text could be extracted from {path.name}{hint}.")
    return text


# -- the store ------------------------------------------------------------------


def _write_atomic(directory: Path, name: str, data: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=f".{name}.")  # mkstemp creates 0600
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, directory / name)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def save_resume(text: str, source: str = "") -> SavedResume:
    """Replace the saved resume with `text`. `source` is a free label ("pasted text", a doc link, a file name)."""
    clean = _normalize(str(text or ""))
    if not clean:
        raise ResumeStoreError("The resume text is empty.")
    if len(clean) < MIN_RESUME_CHARS:
        raise ResumeStoreError(
            f"Only {len(clean)} characters of resume text found (need at least {MIN_RESUME_CHARS}); "
            "nothing was saved and your existing resume is unchanged. A scanned PDF has no text layer, so paste the text instead."
        )
    if len(clean.encode("utf-8")) > MAX_FILE_BYTES:
        raise ResumeStoreError(f"The resume text is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB.")
    saved = SavedResume(
        text=clean,
        source=(source or "").strip()[:500] or "pasted text",
        saved_at=datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        sha=hashlib.sha256(clean.encode("utf-8")).hexdigest(),
    )
    directory = resume_dir()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(directory, 0o700)
    _write_atomic(directory, _TEXT_NAME, saved.text)
    meta = {"source": saved.source, "saved_at": saved.saved_at, "sha": saved.sha}
    _write_atomic(directory, _META_NAME, json.dumps(meta))
    return saved


def save_resume_from_file(file_path: str, source: str = "") -> SavedResume:
    text = read_resume_file(file_path)
    return save_resume(text, source or f"file: {Path(str(file_path).strip()).name}")


def load_resume() -> Optional[SavedResume]:
    """The saved resume, or None when nothing is saved."""
    directory = resume_dir()
    try:
        text = (directory / _TEXT_NAME).read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    if not text.strip():
        return None
    meta: dict[str, Any] = {}
    try:
        meta = json.loads((directory / _META_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    return SavedResume(
        text=text,
        source=str(meta.get("source") or "unknown"),
        saved_at=str(meta.get("saved_at") or "unknown"),
        sha=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )

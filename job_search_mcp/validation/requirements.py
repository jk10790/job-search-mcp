"""A posting's must-haves, listed and checked by code. No model call in here.

The model only reads and judges. Code lists what the posting requires, rejects an
answer that drops or invents something, counts years from the resume's own
dates, caps the score when a hard requirement is missing, and writes the report.

    check_must_haves   jd.analyze answer -> verified, numbered must-have list
    check_answers      fit.evaluate answer -> every id answered, quotes verbatim
    build_report       years from dates, downgrade, score cap, the stored report
    recruiter_search   where each must-have term sits in a draft, word for word
    new_in_draft       words in a draft's titles/employers/dates/degrees/skills
                       that the original resume (or confirmed skills) lacks
    render_block       the compact text the assistant must show unchanged

"""

from __future__ import annotations

import math
import re
from bisect import bisect_right
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, List, Optional, Sequence, Tuple

KINDS = ("experience", "skill", "education", "certification", "other")
STATUSES = ("shown", "partial", "not_shown")
MAX_COVERAGE_REJECTIONS = 2  # after this many coverage-only rejections the list is accepted

BLOCK_PREFIX = "Show this block to the user unchanged; do not summarise it or leave lines out."
NO_RECORD_LINE = "no requirement check recorded for this run"

_TR = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", " ": " "})


def _tr(text: Any) -> str:
    """Typographic quotes and dashes to ASCII; line breaks kept."""
    return str(text or "").translate(_TR)


def _flat(text: Any) -> str:
    return re.sub(r"\s+", " ", _tr(text)).strip()


def _spaced(text: Any) -> str:
    """Whitespace collapsed, characters as written: for text shown to the user."""
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _phrase_re(phrase: str) -> Optional["re.Pattern[str]"]:
    words = _flat(phrase).split(" ")
    if not words or not words[0]:
        return None
    return re.compile(r"\s+".join(re.escape(w) for w in words), re.IGNORECASE)


def contains(text: str, phrase: str) -> bool:
    """Whitespace-, case- and quote-style-insensitive substring test."""
    pattern = _phrase_re(phrase)
    return bool(pattern and pattern.search(_tr(text)))


def _short(text: str, n: int = 70) -> str:
    text = _spaced(text)
    return text if len(text) <= n else text[: n - 3].rstrip() + "..."


# ---------------------------------------------------------------- headings (posting)

_REQ_HEADS = (
    "basic qualifications", "minimum qualifications", "required qualifications", "minimum requirements",
    "required skills", "required experience", "what you'll need", "what you will need", "what you need",
    "what we're looking for", "what we are looking for", "must-haves", "must haves", "must-have", "must have",
    "requirements", "qualifications", "required",
)
_END_HEADS = (
    "preferred qualifications", "preferred skills", "preferred experience", "preferred", "nice-to-haves",
    "nice to haves", "nice-to-have", "nice to have", "bonus points", "bonus", "benefits", "perks",
    "what we offer", "compensation", "salary", "pay range", "equal opportunity", "equal employment", "eeo",
    "visa sponsorship", "sponsorship", "about us", "about the company", "who we are", "responsibilities",
    "what you'll do", "what you will do", "about the role", "the role", "how to apply", "work authorization",
)
_HEAD_RE = re.compile(
    r"(?<![A-Za-z])("
    + "|".join(re.escape(h).replace(r"\ ", r"\s+") for h in sorted(_REQ_HEADS + _END_HEADS, key=len, reverse=True))
    + r")(?![A-Za-z])",
    re.IGNORECASE,
)


def _headings(text: str) -> List[Tuple[int, int, bool]]:
    """(start, end, is_required_heading) for each heading, in order.

    On flattened text there are no line breaks to rely on, so a heading is a known
    phrase followed by a colon, alone on its line, or written in Title Case.
    """
    found = []
    for m in _HEAD_RE.finditer(text):
        phrase = m.group(1)
        after = text[m.end():m.end() + 40].lstrip(" ")
        before = text[max(0, m.start() - 1):m.start()]
        colon = after.startswith(":")
        own_line = before in ("", "\n") and (after.startswith("\n") or not after)
        words = [w for w in re.split(r"\s+", phrase) if len(w) > 3]
        titled = all(w[0].isupper() for w in words) if words else phrase[0].isupper()
        if colon or own_line or titled:
            found.append((m.start(), m.end(), _flat(phrase).lower() in _REQ_HEADS))
    return found


def required_segments(posting: str) -> List[Tuple[int, int]]:
    """Character spans of the posting's required section(s); [] when no heading is found."""
    text = _tr(posting)
    heads = _headings(text)
    spans = []
    for i, (_, end, required) in enumerate(heads):
        if required:
            stop = heads[i + 1][0] if i + 1 < len(heads) else len(text)
            if text[end:stop].strip(" :\n"):
                spans.append((end, stop))
    return spans


_FILLER = frozenset("""
a an the and or of in on at by for to with as is are be been have has had must should will would can may
all any one more most least than that this these those who what which you we our your their it its
following include includes including such e.g i.e etc eg ie plus
at least minimum min years year yrs yr experience experienced
required requirement requirements qualification qualifications basic skills skill need needed needs
ability able demonstrated proven strong solid good excellent working knowledge understanding hands-on
total combined relevant candidate candidates role position job
""".split())


# A short run ending in a colon ("Frontend Expertise:") names the lines under it and
# asks for nothing itself, so a quote that starts after it still covers its requirement.
_LABEL = re.compile(r"[^.:;\n]{1,60}:")

_RUN_SPLIT = re.compile(r"(?<=[a-z0-9)][.!?])\s+(?=[A-Z])|\s*[•●▪]\s*|\n\s*[-*]\s+")


def _uncovered(posting: str, segments: List[Tuple[int, int]], quotes: Sequence[str]) -> List[str]:
    """Required text no quote covers. Matched on the typographic-normalised posting
    (`_tr` keeps every offset), shown as the posting wrote it."""
    text = _tr(posting)
    mask = bytearray(len(text))
    for quote in quotes:
        pattern = _phrase_re(quote)
        for m in (pattern.finditer(text) if pattern else ()):
            mask[m.start():m.end()] = b"\x01" * (m.end() - m.start())
    out: List[str] = []
    for start, stop in segments:
        pos = start
        while pos < stop:
            if mask[pos]:
                pos += 1
                continue
            end = pos
            while end < stop and not mask[end]:
                end += 1
            cuts = [pos]
            for cut in _RUN_SPLIT.finditer(text, pos, end):
                cuts += [cut.start(), cut.end()]
            cuts.append(end)
            for lo, hi in zip(cuts[::2], cuts[1::2]):
                piece = text[lo:hi]
                if _LABEL.fullmatch(piece.lstrip(" \t\n*•-#:").rstrip()):
                    continue
                words = re.findall(r"[A-Za-z][A-Za-z0-9'+#./-]*", piece)
                if any(w.lower().strip(".'-/") not in _FILLER for w in words):
                    fragment = _spaced(posting[lo:hi]).strip(" ,;:.-*•()")
                    if fragment:
                        out.append(_short(fragment, 110))
            pos = end
    return out


# ---------------------------------------------------------------- A: the must-have list

_WORD_NUMBERS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen".split())}


def _numbers_in(text: str) -> set:
    nums = {float(n) for n in re.findall(r"(?<![\d.])\d+(?:\.\d+)?", text)}
    nums |= {float(_WORD_NUMBERS[w]) for w in re.findall(r"[a-z]+", text.lower()) if w in _WORD_NUMBERS}
    return nums


_SENT_END = re.compile(r"[a-z0-9)]{2}[.!?]\s+(?:[-*•●▪]\s*)?[A-Z]")
_LUMP = re.compile(r"\b(?:all|each)\s+of\s+(?:the\s+following|these)\b|\n\s*[-*•●▪]\s", re.I)
_YEARS_STMT = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?|" + "|".join(_WORD_NUMBERS) + r")\s*\+?\s*(?:or\s+more\s+)?(?:years?|yrs?)\b", re.I)
_OPTIONAL = re.compile(r"preferred|a plus|nice to have|bonus|ideal|desired|desirable", re.I)
_EACH_LEAD = re.compile(r"\b(?:all|each)\s+of\s+(?:the\s+following|these)\b", re.I)


def _years_problems(text: str, segments: List[Tuple[int, int]], items: List[Dict[str, Any]]) -> List[str]:
    """A years figure the required section states must reach the must-haves it governs."""
    out: List[str] = []
    for start, stop in segments:
        stmts = []
        for m in _YEARS_STMT.finditer(text, start, stop):
            word = m.group(1).lower()
            n = float(_WORD_NUMBERS[word]) if word in _WORD_NUMBERS else float(word)
            after = text[m.end():min(stop, m.end() + 40)]
            cut = _SENT_END.search(after)
            if 0 < n <= 60 and not _OPTIONAL.search(after[: cut.start() + 2] if cut else after):
                stmts.append((m, n))
        for i, (m, n) in enumerate(stmts):
            if not any(it["years"] == n for it in items):
                out.append(f"the posting states {n:g} years ('{_short(m.group(0), 40)}') but no must-have has years {n:g}")
                continue
            if not _EACH_LEAD.search(text[m.end():m.end() + 60]):
                continue
            bound = stmts[i + 1][0].start() if i + 1 < len(stmts) else stop
            cut = _SENT_END.search(text, m.end(), bound)
            bound = cut.start() + 2 if cut else bound
            lacking = []
            for it in items:
                hit = _phrase_re(it["quote"]).search(text, m.end(), stop)
                if hit and hit.start() < bound and it["years"] != n:
                    lacking.append(f"'{_short(it['quote'], 50)}'")
            if lacking:
                out.append(f"under '{_short(m.group(0), 30)} ... all of the following' the posting gives {n:g} years to each; "
                           f"years {n:g} is missing on: " + ", ".join(lacking))
    return out


@dataclass
class MustHaveCheck:
    items: List[Dict[str, Any]] = field(default_factory=list)  # verified, numbered
    problems: List[str] = field(default_factory=list)  # reasons to reject the answer
    uncovered: List[str] = field(default_factory=list)  # required-section text no quote covers
    section_found: bool = False
    empty: bool = False  # no must-haves listed for a posting that has text


def check_must_haves(posting: str, raw: Any) -> MustHaveCheck:
    """Verify the model's must_haves against the posting text."""
    result = MustHaveCheck()
    text = _tr(posting)
    if raw is None:
        raw = []
    if not isinstance(raw, list):
        result.problems.append("must_haves must be a list")
        return result
    numbers = _numbers_in(text)
    seen = set()
    for index, entry in enumerate(raw, 1):
        where = f"must_haves[{index}]"
        if not isinstance(entry, dict):
            result.problems.append(f"{where} is not an object")
            continue
        quote = entry.get("quote")
        match = _word_re(quote).search(text) if isinstance(quote, str) else None
        if not match:
            result.problems.append(f"{where} quote is not word for word in the posting: '{_short(str(quote), 60)}'")
            continue
        problems_before = len(result.problems)
        span = text[match.start():match.end()]
        if _LUMP.search(span) or _SENT_END.search(span):
            result.problems.append(f"{where} lumps several requirements into one quote: '{_short(span, 60)}' (one item per requirement)")
        terms = entry.get("terms")
        if not isinstance(terms, list) or not (1 <= len(terms) <= 4) or not all(isinstance(t, str) and t.strip() for t in terms):
            result.problems.append(f"{where} needs 1-4 terms (strings)")
        else:
            for term in terms:
                if len(term.split()) > 4:
                    result.problems.append(f"{where} term has more than 4 words: '{_short(term, 40)}'")
                elif not contains(text, term):
                    result.problems.append(f"{where} term is not in the posting: '{_short(term, 40)}'")
        years = entry.get("years")
        if years is not None:
            if isinstance(years, bool) or not isinstance(years, (int, float)) or not (0 < years <= 60):
                result.problems.append(f"{where} years must be a number or null")
            elif float(years) not in numbers:
                result.problems.append(f"{where} years {years:g} does not appear in the posting")
        if entry.get("kind") not in KINDS:
            result.problems.append(f"{where} kind must be one of {'|'.join(KINDS)}")
        key = _flat(text[match.start():match.end()]).lower()
        if len(result.problems) > problems_before or key in seen:
            continue
        seen.add(key)
        result.items.append({
            "id": f"M{len(result.items) + 1}",
            "quote": _spaced(str(posting)[match.start():match.end()]),
            "terms": [_flat(t) for t in terms],
            "years": float(years) if years is not None else None,
            "kind": entry["kind"],
        })
    result.empty = not raw and bool(text.strip())
    segments = required_segments(text)
    result.section_found = bool(segments)
    if segments:
        result.uncovered = _uncovered(posting, segments, [i["quote"] for i in result.items])
        if result.items and not [p for p in result.problems if "lumps" in p]:
            result.problems.extend(_years_problems(text, segments, result.items))
    return result


def rejection_message(check: MustHaveCheck, *, coverage: bool) -> str:
    if coverage and check.empty:
        return ("must_haves is empty, but the posting lists requirements. Add one must-have per separately "
                "required thing, then resend the complete JSON with the same token.")
    if not coverage:
        shown = "; ".join(check.problems[:3]) + (f"; +{len(check.problems) - 3} more" if len(check.problems) > 3 else "")
        return f"must_haves rejected: {shown}. Fix these and resend the complete JSON with the same token."
    shown = "; ".join(f"'{u}'" for u in check.uncovered[:4]) + (f"; +{len(check.uncovered) - 4} more" if len(check.uncovered) > 4 else "")
    return (f"must_haves leave out required text from the posting: {shown}. Add a must-have quoting each "
            "(one per separately required thing), then resend the complete JSON with the same token.")


# ---------------------------------------------------------------- B: answering the list

def check_answers(must_haves: Sequence[Dict[str, Any]], raw: Any, resume_text: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Every must-have answered exactly once, every quote verbatim in the resume."""
    ids = [m["id"] for m in must_haves]
    if not isinstance(raw, list):
        return [], ["requirement_checks must be a list"]
    problems: List[str] = []
    by_id: Dict[str, Dict[str, Any]] = {}
    for entry in raw:
        cid = str(entry.get("id")) if isinstance(entry, dict) else ""
        if cid not in ids:
            problems.append(f"unknown id '{_short(cid, 20)}'")
        elif cid in by_id:
            problems.append(f"{cid} answered twice")
        else:
            by_id[cid] = entry
    missing = [i for i in ids if i not in by_id]
    if missing:
        quote = {m["id"]: m["quote"] for m in must_haves}
        problems.append("missing " + ", ".join(f"{i} ({_short(quote[i], 40)})" for i in missing[:4]))
    clean = []
    for cid in ids:
        entry = by_id.get(cid)
        if entry is None:
            continue
        status, quotes = entry.get("status"), entry.get("resume_quotes")
        if status not in STATUSES:
            problems.append(f"{cid} status must be shown|partial|not_shown")
            continue
        quotes = [q for q in quotes if isinstance(q, str) and q.strip()] if isinstance(quotes, list) else []
        if status != "not_shown" and not quotes:
            problems.append(f"{cid} is {status} but has no resume_quotes")
        for q in quotes:
            if not _substantive(q):
                problems.append(f"{cid} quote is too short to show anything: '{_short(q, 50)}'")
            elif not word_for_word(resume_text, q):
                problems.append(f"{cid} quote is not word for word in the resume: '{_short(q, 50)}'")
        clean.append({"id": cid, "status": status, "resume_quotes": quotes})
    return clean, problems


def answers_message(problems: Sequence[str], total: int) -> str:
    shown = "; ".join(problems[:4]) + (f"; +{len(problems) - 4} more" if len(problems) > 4 else "")
    return f"requirement_checks rejected: {shown}. Resend the complete JSON, all {total} ids, quotes copied from the resume."


# ---------------------------------------------------------------- years from the resume's dates

_MON = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_DATE = rf"(?:{_MON}\.?,?\s+)?(?:19|20)\d\d|\d{{1,2}}/(?:19|20)\d\d"
_RANGE = re.compile(rf"(?<![\w/])({_DATE})\s*(?:-|to|until|through|till)\s*({_DATE}|present|current|now|today|ongoing)(?![\w])", re.I)
_MONTHS = {m: i for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}
_SECTIONS = {
    "summary": "summary|professional summary|profile|professional profile|objective|about me",
    "skills": "skills|technical skills|core competencies|key skills|technologies|tools|technical proficiencies|skills and tools|skills & tools",
    "experience": "experience|work experience|professional experience|employment|employment history|work history|relevant experience|career history",
    "education": "education|education & training|education and training|academic background",
    "other": "certifications?|licenses|projects|personal projects|awards|publications|languages|interests|volunteer experience|references|patents|honors",
}
_SECTION_RE = {k: re.compile(rf"^[\s#*_|-]*(?:{v})[\s:*_|-]*$", re.I) for k, v in _SECTIONS.items()}
_INLINE_SKILLS = re.compile(r"^[\s#*_-]*(?:technical skills|skills|technologies|core competencies)\s*:\s*\S", re.I)
_BULLET = re.compile(r"^\s*[-*•●▪]\s")


def _idx(token: str, today: date, *, end: bool) -> Optional[int]:
    token = token.strip().lower()
    if re.fullmatch(r"present|current|now|today|ongoing", token):
        return today.year * 12 + today.month
    m = re.fullmatch(r"(?:([a-z]+)\.?,?\s+)?((?:19|20)\d\d)", token)
    if m:
        month = _MONTHS.get((m.group(1) or "jan")[:3], 1)
        # a bare year is January; as an end it counts the previous year's months only (conservative)
        return int(m.group(2)) * 12 + month - (1 if end and not m.group(1) else 0)
    m = re.fullmatch(r"(\d{1,2})/((?:19|20)\d\d)", token)
    return int(m.group(2)) * 12 + int(m.group(1)) if m and 1 <= int(m.group(1)) <= 12 else None


@dataclass
class _Layout:
    lines: List[str]
    offsets: List[int]
    sections: List[str]  # per line: summary|skills|experience|education|other|heading|none
    entries: List[Dict[str, Any]]  # first, header_last, end, span(start_idx,end_idx)|None


def _layout(text: Any, today: Optional[date] = None) -> _Layout:
    today = today or date.today()
    lines = _tr(text).split("\n")
    offsets, pos = [], 0
    for line in lines:
        offsets.append(pos)
        pos += len(line) + 1
    sections, current = [], "none"
    for line in lines:
        kind = next((k for k, rx in _SECTION_RE.items() if rx.match(line)), None) if len(line) < 60 else None
        if kind is None and _INLINE_SKILLS.match(line):
            sections.append("skills")  # "Skills: Python, AWS" on one line; the section does not continue
            continue
        sections.append("heading" if kind else current)
        current = kind or current
    entries: List[Dict[str, Any]] = []
    for i, line in enumerate(lines):
        m = _RANGE.search(line)
        if not m or sections[i] not in ("experience", "none"):
            continue
        start, stop = _idx(m.group(1), today, end=False), _idx(m.group(2), today, end=True)
        span = (start, stop) if start is not None and stop is not None and stop >= start else None
        first = i
        prev = lines[i - 1].strip() if i else ""
        if prev and not _BULLET.match(lines[i - 1]) and not _RANGE.search(prev) and len(prev) <= 100 \
                and not prev.endswith(".") and sections[i - 1] == sections[i]:
            first = i - 1
        entries.append({"first": first, "header_last": i, "end": len(lines), "span": span})
    for j, entry in enumerate(entries):
        stops = [len(lines)] + ([entries[j + 1]["first"]] if j + 1 < len(entries) else [])
        stops += [k for k in range(entry["header_last"] + 1, len(lines)) if sections[k] == "heading"][:1]
        entry["end"] = min(stops)
    return _Layout(lines, offsets, sections, entries)


def _line_of(layout: _Layout, pos: int) -> int:
    return bisect_right(layout.offsets, pos) - 1


_NO_DATES = "years unknown (no readable dates"


def _stated_years(quotes: Sequence[str]) -> float:
    return max((float(n) for q in quotes for n in re.findall(r"(\d+(?:\.\d+)?)\+?\s*(?:years|yrs)", q, re.I)), default=0.0)


def years_shown(resume_text: str, quotes: Sequence[str], today: Optional[date] = None) -> Tuple[Optional[float], str]:
    """Years of dated work whose entries contain the quotes; (None, why) when it cannot be told."""
    quotes = [q for q in quotes if isinstance(q, str)]
    layout = _layout(resume_text, today)
    if not any(e["span"] for e in layout.entries):
        return None, _NO_DATES + " in the resume)"
    text = _tr(resume_text)
    firsts = [e["first"] for e in layout.entries]
    spans = []
    for quote in quotes:
        for m in (_word_re(quote).finditer(text) if _substantive(quote) else ()):
            line = _line_of(layout, m.start())
            at = bisect_right(firsts, line) - 1
            if at >= 0 and line < layout.entries[at]["end"] and layout.entries[at]["span"]:
                spans.append(layout.entries[at]["span"])
    if spans:
        spans.sort()
        months, (cur_s, cur_e) = 0, spans[0]
        for s, e in spans[1:]:
            if s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                months, cur_s, cur_e = months + cur_e - cur_s + 1, s, e
        months += cur_e - cur_s + 1
        return months / 12, ""
    stated = _stated_years(quotes)
    if stated:
        return None, f"{stated:g} years stated, not dated"
    return None, "years unknown (quote is not under a dated job)"


def _round1(x: float) -> float:
    return math.floor(x * 10 + 0.5) / 10


# ---------------------------------------------------------------- B: the report (years, downgrade, cap)

def build_report(
    must_haves: Sequence[Dict[str, Any]],
    checks: Sequence[Dict[str, Any]],
    resume_text: str,
    *,
    model_score: int,
    model_should_apply: bool,
    audit: Optional[Dict[str, Any]] = None,
    today: Optional[date] = None,
) -> Dict[str, Any]:
    """Combine the model's verdicts with what code can count. `checks` are already verified."""
    answers = {c["id"]: c for c in checks}
    rows, reasons = [], []
    for item in must_haves:
        answer = answers.get(item["id"], {"status": "not_shown", "resume_quotes": []})
        status, quotes = answer["status"], list(answer["resume_quotes"])
        need = item.get("years")
        row = {"id": item["id"], "quote": item["quote"], "kind": item["kind"], "years_required": need,
               "model_status": status, "status": status, "resume_quotes": quotes, "years_shown": None, "years_note": ""}
        if need and status != "not_shown":
            shown, note = years_shown(resume_text, quotes, today)
            row["years_shown"], row["years_note"] = (None if shown is None else _round1(shown)), note
            if shown is not None and shown * 12 < need * 12 - 1e-9:
                row["status"] = "partial"
                reasons.append(f"{item['id']} shows {_round1(shown):g} of {need:g} years")
            elif shown is None and not note.startswith(_NO_DATES) and _stated_years(quotes) < need:
                row["status"] = "partial"
                reasons.append(f"{item['id']}: {need:g} years not confirmed by any dated job")
        if need and status == "not_shown":
            reasons.append(f"{item['id']} not shown ({need:g} years required)")
        elif item["kind"] in ("education", "certification") and status == "not_shown":
            reasons.append(f"{item['id']} not shown ({item['kind']})")
        rows.append(row)
    capped = bool(reasons)
    score = min(model_score, 4) if capped else model_score
    should_apply = False if capped else model_should_apply
    audit = audit or {}
    return {
        "version": 1, "checks": rows, "section_found": bool(audit.get("section_found")),
        "uncovered": list(audit.get("uncovered") or []), "model_score": model_score, "score": score,
        "should_apply": should_apply,
        "cap_reason": "; ".join(reasons) if capped else "",
        "changed": capped and (score != model_score or should_apply != model_should_apply),
    }


# ---------------------------------------------------------------- C: recruiter search

def _word_re(term: Any) -> "re.Pattern[str]":
    flat = _flat(term) if isinstance(term, str) else ""
    if not flat:
        return re.compile(r"(?!)")
    body = re.escape(flat).replace(r"\ ", r"\s+")
    return re.compile(rf"(?<![A-Za-z0-9_]){body}(?![A-Za-z0-9_+#])", re.IGNORECASE)


def _substantive(quote: str) -> bool:
    """A quote with a real word in it: 2+ characters that are not filler, or a one-letter skill (C, R)."""
    words = (w.lower().strip(".'-/") for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9'+#./-]*", _tr(quote)))
    return any(w not in _FILLER and (len(w) >= 2 or w in ("c", "r")) for w in words)


def word_for_word(text: str, term: str) -> bool:
    return bool(_word_re(term).search(_tr(text)))


def _regions(text: str) -> Tuple[str, str]:
    """(job-title lines, Skills section) of a resume or draft."""
    layout = _layout(text)
    titles = "\n".join(l for e in layout.entries for l in layout.lines[e["first"]:e["header_last"] + 1])
    skills = "\n".join(l for l, s in zip(layout.lines, layout.sections) if s == "skills")
    return titles, skills


def recruiter_search(draft: str, must_haves: Sequence[Dict[str, Any]], job_title: str) -> List[Dict[str, str]]:
    """Per must-have term (deduped) and the posting title: job title / Skills / elsewhere / nowhere."""
    titles, skills = _regions(draft)
    wanted: Dict[str, Dict[str, Any]] = {}
    title_forms = []
    if job_title.strip():
        title_forms = [job_title.strip()]
        head = re.split(r"\s+-\s+|,|\(", job_title, maxsplit=1)[0].strip()
        if head and head.lower() != job_title.strip().lower():
            title_forms.append(head)
        wanted[job_title.strip().lower()] = {"term": job_title.strip(), "ids": [], "is_title": True}
    for item in must_haves:
        for term in item.get("terms") or []:
            entry = wanted.setdefault(term.lower(), {"term": term, "ids": [], "is_title": False})
            if item["id"] not in entry["ids"]:
                entry["ids"].append(item["id"])
    out = []
    for entry in wanted.values():
        term = entry["term"]
        forms = title_forms if entry["is_title"] else [term]
        hit = lambda region: any(word_for_word(region, f) for f in forms)  # noqa: E731
        where = ("job title" if hit(titles) else "Skills" if hit(skills)
                 else "elsewhere in the resume only" if hit(draft) else "nowhere")
        out.append({"term": term, "ids": ",".join(entry["ids"]), "where": where, "is_title": entry["is_title"]})
    return out


# ---------------------------------------------------------------- D: what a draft adds

_MONTH_WORDS = re.compile(rf"^{_MON}$", re.I)


def _tokens(text: str) -> List[str]:
    out = []
    for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9+#.&'/-]*", _tr(text)):
        t = t.rstrip(".,'-/&").lower()
        if t:
            out.append(t[:3] if _MONTH_WORDS.match(t) else t)
    return out


_NOT_NEW = frozenset(["present", "current", "and", "of", "the", "at", "in", "for", "a", "an", "to", "or", "with"])


def new_in_draft(original: str, draft: str, flagged_numbers: Sequence[str] = ()) -> Dict[str, List[str]]:
    """What the draft's titles/employers/dates, degrees and Skills entries add over the original."""
    known = set(_tokens(original))
    layout = _layout(draft)

    def fresh(chunks: Sequence[str]) -> List[str]:
        out: List[str] = []
        for token in _tokens("\n".join(chunks)):
            if token not in known and token not in _NOT_NEW and token not in out:
                out.append(token)
        return out

    headers = [l for e in layout.entries for l in layout.lines[e["first"]:e["header_last"] + 1]]
    education = [l for l, s in zip(layout.lines, layout.sections) if s == "education"]
    skill_entries = []
    for line, section in zip(layout.lines, layout.sections):
        if section == "skills":
            for part in re.split(r"[,;|•\n]|\s-\s", line):
                part = part.strip(" *-_#")
                if ":" in part:
                    part = part.split(":", 1)[1].strip()
                skill_entries.append(part)
    new_skills = []
    for entry in skill_entries:
        if entry and len(entry) <= 40 and not word_for_word(original, entry) \
                and entry not in new_skills:
            new_skills.append(entry)
    out = {
        "titles, employers, dates": fresh(headers),
        "degrees": fresh(education),
        "Skills entries": new_skills,
        "names or terms": _new_terms(draft, known),
        "numbers": [str(n) for n in flagged_numbers],
    }
    reported = {t for k in ("titles, employers, dates", "degrees") for t in out[k]}
    reported |= set(_tokens(" ".join(new_skills)))
    out["names or terms"] = [t for t in out["names or terms"] if t.lower() not in reported]
    return out


_MARKERS = " \t#*-_>•●▪"


def _new_terms(draft: str, known: set) -> List[str]:
    """Name- or technology-looking tokens anywhere in the draft that the original never uses."""
    found: List[str] = []
    for line in _tr(draft).split("\n"):
        for m in re.finditer(r"[A-Za-z0-9][A-Za-z0-9+#.&'/-]*", line):
            token = m.group(0).rstrip(".,'-/&")
            low = _tokens(token)
            if not token or not low or low[0] in known or low[0] in _NOT_NEW or re.fullmatch(r"[\d.,%$/+-]+", token):
                continue
            before = line[:m.start()].rstrip(_MARKERS)
            initial = not before or before[-1] in ".!?:"
            termish = (any(c in token for c in "+#") or any(c.isdigit() for c in token) or "." in token.strip(".")
                       or any(c.isupper() for c in token[1:]) or (token[0].isupper() and not initial))
            if termish and token not in found:
                found.append(token)
    return found


# ---------------------------------------------------------------- D: the block

def _capped(items: Sequence[str], n: int = 8) -> str:
    items = list(items)
    return ", ".join(items[:n]) + (f", +{len(items) - n} more" if len(items) > n else "")


def header_line(report: Dict[str, Any]) -> str:
    rows = report["checks"]
    if not rows:
        return "Requirement check: NOTHING WAS CHECKED (no must-haves listed)"
    if report.get("uncovered"):
        return f"Requirement check ({len(rows)} must-haves checked; some required text was NOT checked, see below)"
    return f"Requirement check ({len(rows)} must-haves, all {len(rows)} checked)"


def years_text(row: Dict[str, Any]) -> str:
    """The years a must-have needs against what the resume shows; "" when it names no years."""
    if not row.get("years_required"):
        return ""
    if row.get("years_shown") is not None:
        return f"{row['years_shown']:g} of {row['years_required']:g} years shown"
    if row["status"] != "not_shown":
        return f"{row['years_note']} (needs {row['years_required']:g})"
    return f"needs {row['years_required']:g} years"


def cap_line(report: Dict[str, Any]) -> str:
    """The score-cap sentence; "" when no hard requirement is missing."""
    if not report.get("cap_reason"):
        return ""
    if report.get("changed"):
        return f"Score: model said {report['model_score']}; capped at {report['score']} (should_apply=false) because: {report['cap_reason']}"
    return f"Hard requirement not met: {report['cap_reason']}"


def render_block(report: Optional[Dict[str, Any]], search: Optional[List[Dict[str, str]]] = None,
                 new: Optional[Dict[str, List[str]]] = None) -> str:
    """The code-written block. `search`/`new` only exist for a draft."""
    if not report:
        return f"{BLOCK_PREFIX}\n{NO_RECORD_LINE}"
    rows = report["checks"]
    lines = [BLOCK_PREFIX, header_line(report)]
    if not report.get("section_found"):
        lines.append("required section not found; list is the model's reading")
    for row in rows:
        parts = [f"{row['id']} [{row['status']}] \"{_short(row['quote'], 200)}\""]
        if years_text(row):
            parts.append(years_text(row))
        if row["resume_quotes"] and row["status"] != "not_shown":
            qs = row["resume_quotes"]
            shown_q = " | ".join(f"\"{_short(q, 90)}\"" for q in qs[:3]) + (f" | +{len(qs) - 3} more" if len(qs) > 3 else "")
            parts.append(f"resume: {shown_q}")
        if row["status"] != row["model_status"]:
            parts.append(f"(model said {row['model_status']})")
        lines.append(" -- ".join(parts))
    if report.get("uncovered"):
        lines.append("NOT CHECKED (required text no must-have covers): " + "; ".join(f"'{u}'" for u in report["uncovered"][:4])
                     + (f"; +{len(report['uncovered']) - 4} more" if len(report["uncovered"]) > 4 else ""))
    if cap_line(report):
        lines.append(cap_line(report))
    if search is not None:
        lines.append("Recruiter search (exact words, case-insensitive; no score):")
        for s in search:
            label = "posting title" if s["is_title"] else s["term"] + (f" ({s['ids']})" if s["ids"] else "")
            note = {"nowhere": " -- add only if true", "elsewhere in the resume only": " -- not in titles or Skills"}.get(s["where"], "")
            lines.append(f"  {label}: {s['where']}{note}")
    if new is not None:
        found = {k: v for k, v in new.items() if v}
        if found:
            lines.append("NEW, not in your resume: " + "; ".join(f"{k}: {_capped(v)}" for k, v in found.items()))
        else:
            lines.append("NEW, not in your resume: nothing found in titles, employers, dates, degrees, Skills entries, names or terms")
    return "\n".join(lines)

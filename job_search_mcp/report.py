"""HTML reports the code writes from data the tools already hold.

The assistant relays tool text imperfectly, so each report carries the whole
result and the tool hands back its path. Every builder is a pure function:
dicts in, one self-contained HTML string out (inline CSS, no script, no
external asset). All text is escaped, because postings and resumes are
untrusted; only http and https links become links.
"""

from __future__ import annotations

import difflib
import html
import os
import tempfile
from pathlib import Path
from typing import Any, Optional, Sequence
from urllib.parse import urlsplit

from . import paths
from .validation import requirements

_CSS = """
:root{--bg:#f6f7f9;--card:#fff;--text:#1d2129;--muted:#5b6472;--line:#dde1e7;--green:#146c2e;--green-bg:#e3f4e8;
--amber:#8a5a00;--amber-bg:#fdf0d2;--red:#a1261b;--red-bg:#fbe4e1}
@media(prefers-color-scheme:dark){:root{--bg:#14171c;--card:#1d2128;--text:#e6e9ee;--muted:#9aa4b2;--line:#323843;
--green:#7fd99a;--green-bg:#17301f;--amber:#f0c36a;--amber-bg:#35290d;--red:#f29a92;--red-bg:#3b1a17}}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:960px;margin:0 auto;padding:24px 16px 48px}
h1{font-size:1.5rem;margin:0 0 4px}h2{font-size:1.1rem;margin:0 0 10px}
.facts{color:var(--muted);margin:0 0 16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin:0 0 16px;overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:.9rem}
th,td{text-align:left;vertical-align:top;padding:6px 8px;border-bottom:1px solid var(--line)}
th{color:var(--muted);font-weight:600;white-space:nowrap}
pre{white-space:pre-wrap;word-wrap:break-word;margin:0;font:13px/1.5 ui-monospace,Menlo,Consolas,monospace}
a{color:inherit}summary{cursor:pointer;font-weight:600}
.badge{display:inline-block;padding:1px 8px;border-radius:999px;font-size:.8rem;font-weight:600;white-space:nowrap}
.shown{background:var(--green-bg);color:var(--green)}.partial{background:var(--amber-bg);color:var(--amber)}
.not_shown{background:var(--red-bg);color:var(--red)}
.warn{background:var(--amber-bg);color:var(--amber);border-radius:6px;padding:6px 10px;margin:0 0 8px}
.add{background:var(--green-bg)}.del{background:var(--red-bg)}
"""

_STATUS_LABEL = {"shown": "shown", "partial": "partial", "not_shown": "not shown"}


def _e(value: Any) -> str:
    return html.escape("" if value is None else str(value))


def _link(url: Any) -> str:
    """An anchor for an http(s) URL; anything else is plain escaped text."""
    text = str(url or "").strip()
    try:
        parts = urlsplit(text)
    except ValueError:
        return _e(text)
    if parts.scheme in ("http", "https") and parts.netloc:
        host = parts.netloc.removeprefix("www.")
        return f'<a href="{_e(text)}" rel="noopener noreferrer" title="{_e(text)}">{_e(host)}</a>'
    return _e(text)


def _badge(status: str) -> str:
    cls = status if status in _STATUS_LABEL else "partial"
    return f'<span class="badge {cls}">{_e(_STATUS_LABEL.get(status, status))}</span>'


def _page(title: str, facts: Sequence[str], body: str) -> str:
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'\">"
        f"<title>{_e(title)}</title><style>{_CSS}</style></head><body><main>"
        f'<h1>{_e(title)}</h1><p class="facts">{_e(" · ".join(f for f in facts if f))}</p>{body}</main></body></html>'
    )


def _card(heading: str, inner: str) -> str:
    return f'<section class="card"><h2>{_e(heading)}</h2>{inner}</section>'


def _table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """`rows` hold ready HTML cells."""
    th = "".join(f"<th>{_e(h)}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>"


def _list(items: Sequence[Any]) -> str:
    return "<ul>" + "".join(f"<li>{_e(i)}</li>" for i in items) + "</ul>" if items else "<p>none</p>"


def _details(heading: str, text: str, *, open_: bool = False) -> str:
    return f'<section class="card"><details{" open" if open_ else ""}><summary>{_e(heading)}</summary><pre>{_e(text)}</pre></details></section>'


# ---------------------------------------------------------------- search and list


def search_report(roles: Sequence[dict[str, Any]], title: str, facts: Sequence[str], warnings: Sequence[Any] = ()) -> str:
    """Every role in a search or list result, one table row each."""
    rows = []
    for role in roles:
        fit = f"fit {role.get('fit_score')}" if role.get("fit_score") is not None else ""
        blockers = ", ".join(str(b) for b in role.get("possible_blockers") or [])
        rows.append([
            _e(role.get("id")), _e(role.get("company")), _e(role.get("job_title")), _e(role.get("location")),
            _e(role.get("remote_mode")), _e(role.get("posted_label")), _e(role.get("compensation")),
            _e(fit), _e(role.get("triage_verdict")), _e(blockers),
            _link(role.get("apply_url") or role.get("canonical_url")),
        ])
    head = ["id", "company", "title", "location", "remote", "posted", "pay", "fit", "triage", "blockers", "apply"]
    body = "".join(f'<p class="warn">warning: {_e(w)}</p>' for w in warnings)
    body += _card(f"{len(roles)} roles", _table(head, rows) if rows else "<p>none</p>")
    return _page(title, facts, body)


# ---------------------------------------------------------------- requirement check


def _requirements(report: Optional[dict[str, Any]], search: Optional[list[dict[str, Any]]] = None,
                  new: Optional[dict[str, list[str]]] = None) -> str:
    """The requirement check as `requirements.render_block` words it, with nothing cut short."""
    if not report:
        return _card("Requirement check", f"<p>{_e(requirements.NO_RECORD_LINE)}</p>")
    inner = ""
    if not report.get("section_found"):
        inner += "<p>required section not found; list is the model's reading</p>"
    rows = []
    for row in report["checks"]:
        quotes = "".join(f"<p>&ldquo;{_e(q)}&rdquo;</p>" for q in row["resume_quotes"]) if row["status"] != "not_shown" else ""
        model = f" (model said {_e(row['model_status'])})" if row["status"] != row["model_status"] else ""
        rows.append([_e(row["id"]), _badge(row["status"]) + model, _e(row["quote"]), _e(requirements.years_text(row)), quotes])
    if rows:
        inner += _table(["id", "status", "posting says", "years", "resume shows"], rows)
    if report.get("uncovered"):
        inner += "<p>NOT CHECKED (required text no must-have covers):</p>" + _list(report["uncovered"])
    if requirements.cap_line(report):
        inner += f'<p class="warn">{_e(requirements.cap_line(report))}</p>'
    out = _card(requirements.header_line(report), inner)
    if search is not None:
        notes = {"nowhere": " -- add only if true", "elsewhere in the resume only": " -- not in titles or Skills"}
        rows = [[
            _e("posting title" if s["is_title"] else s["term"] + (f" ({s['ids']})" if s["ids"] else "")),
            _e(s["where"] + notes.get(s["where"], "")),
        ] for s in search]
        out += _card("Recruiter search (exact words, case-insensitive; no score)", _table(["term", "where"], rows))
    if new is not None:
        found = {k: v for k, v in new.items() if v}
        inner = _table(["kind", "new"], [[_e(k), _e(", ".join(v))] for k, v in found.items()]) if found else (
            "<p>nothing found in titles, employers, dates, degrees, Skills entries, names or terms</p>")
        out += _card("NEW, not in your resume", inner)
    return out


# ---------------------------------------------------------------- fit


def fit_report(role: dict[str, Any], evaluation: dict[str, Any], sponsorship: str = "") -> str:
    """A recorded fit: the verdict, the full requirement check, and the posting it was judged against."""
    title = f"Fit: {role.get('job_title') or 'role'} at {role.get('company') or 'the company'}"
    facts = [f"{evaluation.get('score')}/10, should_apply={evaluation.get('should_apply')}"]
    link = role.get("apply_url") or role.get("canonical_url")
    body = _card("Apply link", f"<p>{_link(link)}</p>") if link else ""
    body += _card("Matching", _list(evaluation.get("matching_areas") or [])) + _card("Missing", _list(evaluation.get("missing_areas") or []))
    if sponsorship:
        body += _card("Sponsorship", f"<p>{_e(sponsorship)}</p>")
    body += _requirements(evaluation.get("requirement_report"))
    body += _details("Posting text", role.get("raw_text") or "(none captured)")
    return _page(title, facts, body)


# ---------------------------------------------------------------- draft


def changed_lines(original: str, draft: str) -> list[tuple[str, str]]:
    """Lines only the original has (`-`) and lines only the draft has (`+`), in order."""
    a, b = original.splitlines(), draft.splitlines()
    out: list[tuple[str, str]] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "equal":
            out += [("-", line) for line in a[i1:i2]] + [("+", line) for line in b[j1:j2]]
    return out


def draft_report(data: dict[str, Any]) -> str:
    """A finished tailored draft. `data`: job_title, company, run_id, draft_id, requirement_report, search, new,
    validation (None, or quality_score, is_valid, issues, flagged), original, draft."""
    title = f"Draft: {data.get('job_title') or 'the role'} at {data.get('company') or 'the company'}"
    facts = [f"run_id: {data['run_id']}", f"draft_id: {data['draft_id']}"]
    body = _requirements(data.get("requirement_report"), data.get("search"), data.get("new"))

    validation = data.get("validation")
    if validation is None:
        inner = "<p>none recorded</p>"
    else:
        verdict = "valid" if validation["is_valid"] else "NOT valid (has errors)"
        inner = f"<p>quality {_e(validation['quality_score'])}/100, {_e(verdict)}</p>"
        rows = [[_e(i["severity"]), _e(i["category"]), _e(i["message"]), _e(i.get("suggestion"))] for i in validation["issues"]]
        if rows:
            inner += _table(["severity", "category", "issue", "suggestion"], rows)
        if validation["flagged"]:
            inner += "<p>UNVERIFIED NUMBERS still in the draft after the grounding pass (not traceable to the source resume):</p>" + _list(validation["flagged"])
        else:
            inner += "<p>grounding: no unverified numbers remain.</p>"
    body += _card("Validation", inner)

    changes = changed_lines(data["original"], data["draft"])
    if changes:
        lines = "".join(
            f'<tr class="{"add" if sign == "+" else "del"}"><td>{"added" if sign == "+" else "removed"}</td>'
            f"<td>{sign}</td><td><pre>{_e(line)}</pre></td></tr>" for sign, line in changes
        )
        inner = f"<table><tbody>{lines}</tbody></table>"
    else:
        inner = "<p>No differences from the saved resume.</p>"
    body += _card("What changed (against your saved resume)", inner)
    body += _details("Full draft", data["draft"], open_=True)
    return _page(title, facts, body)


# ---------------------------------------------------------------- writing


def write(name: str, document: str) -> Path:
    """Save `document` as reports/<name> (0600), replacing any earlier file of that name atomically."""
    target = paths.reports_dir() / name
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".tmp-", suffix=".html")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(document)
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return target.resolve()

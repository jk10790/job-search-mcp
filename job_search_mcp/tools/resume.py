"""Tools that save and show the one resume fit and tailor runs use."""

from __future__ import annotations

from ..storage import resume_store
from ..tool_rendering import (
    TOKEN_CAP,
    estimate_tokens,
    paginate_text_blocks,
)
from . import common
from .app import mcp


@mcp.tool()
def resume_save(file_path: str = "", text: str = "", source: str = "") -> str:
    """Save the user's resume locally (replacing any earlier one); fit and tailor runs use it. Pass EXACTLY ONE of file_path / text.

    A user can give you their resume in two ways:
    (a) a file they upload or point to (.pdf, .docx, .txt, .md) -> pass its
        path as `file_path`;
    (b) pasted text -> pass it as `text`.
    `source` is an optional label shown by `resume_show` (a file name is used
    when you pass `file_path`).

    The saved copy does not follow the original: if the user edits their
    resume, call this again. Reply shows the character count and the first
    lines -- check them with the user (a scanned PDF or odd layout can read
    badly). Runs already started keep the text they started with.
    """
    has_file, has_text = bool((file_path or "").strip()), bool((text or "").strip())
    if has_file == has_text:
        return "Pass exactly one of file_path or text."
    try:
        if has_file:
            saved = resume_store.save_resume_from_file(file_path, source)
        else:
            saved = resume_store.save_resume(text, source)
    except resume_store.ResumeStoreError as exc:
        return f"Not saved: {exc}"
    except OSError as exc:
        return f"Not saved: could not write the resume ({type(exc).__name__})."
    lines = saved.text.split("\n")
    preview = "\n".join(line[:160] for line in lines[:15])
    more = f"\n... ({len(lines) - 15} more lines)" if len(lines) > 15 else ""
    return (
        f"Saved resume from {saved.source}: {len(saved.text)} characters, {len(lines)} lines. "
        "Fit and tailor runs started from now on use it; re-save after editing the original.\n"
        f"--- first lines ---\n{preview}{more}"
    )


@mcp.tool()
def resume_show(offset: int = 0) -> str:
    """Show the saved resume: where it came from, when, and its text (paginated by lines).

    Use it to check what fit and tailor runs will read. If nothing is saved it
    says so; see `resume_save` for the ways a user can provide one. If
    a "more" note appears, call again with the offset it names.
    """
    try:
        saved = resume_store.load_resume()
    except OSError as exc:
        return f"Could not read the saved resume ({type(exc).__name__})."
    if saved is None:
        return common._NO_RESUME
    lines = saved.text.split("\n")
    start = max(0, int(offset))
    if start >= len(lines):
        return f"offset {start} is past the end of the resume ({len(lines)} lines)."
    head = f"Saved resume: source {saved.source}; saved {saved.saved_at}; {len(saved.text)} characters, {len(lines)} lines."
    body, next_offset, has_more = paginate_text_blocks(
        lines, offset=start, max_tokens=max(1, TOKEN_CAP - 200 - estimate_tokens(head)), sep="\n"
    )
    out = f"{head}\n\n--- lines {start + 1}-{next_offset} of {len(lines)} ---\n{body}"
    if has_more:
        out += f"\n\n{len(lines) - next_offset} more line(s). Call resume_show(offset={next_offset}) to continue."
    return out

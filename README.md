# job-search-mcp

A Claude Code plugin that finds jobs on company career boards, checks your resume
against each posting, and tailors the resume for the roles you pick.

- **Search:** about 300 companies' public job boards, plus any you add, filtered by
  criteria you write in plain words (your "brief").
- **Other sources:** Claude can also hand in a posting URL, or results from a Dice connector.
- **Fit:** Claude reads the posting and judges. Code checks its quotes, counts years
  from your resume's dates, and caps the score when a required year count, degree or
  certification is not shown.
- **Tailoring:** code removes numbers your resume does not support and flags other
  unsupported claims. You approve the draft before it is exported to DOCX or PDF.

It runs on your computer, inside your own Claude session. It needs no API key and
never applies to a job for you.

## Install

Install [uv](https://docs.astral.sh/uv/), then in Claude Code:

```
/plugin marketplace add jk10790/job-search-mcp
/plugin install job-search-mcp@job-search-mcp
```

It works in the terminal, in an IDE, and in the desktop app's Code tab, but not in
plain claude.ai chat. The first start downloads dependencies, so it takes a moment.

Use a Sonnet model: the plugin was tested with it. Haiku is untested.

To update, run these in a terminal, then restart Claude Code:

```bash
claude plugin marketplace update job-search-mcp
claude plugin update job-search-mcp@job-search-mcp
```

## Use

Say **"set up my job search"**. Claude asks for your resume (PDF, DOCX, text,
Markdown or pasted), target titles, locations and visa needs, then writes a brief
for you to approve.

After that, ask in your own words:

- "Find new jobs"
- "Check my fit for this one"
- "Tailor my resume for role 42"
- "Stop showing me jobs that need a security clearance"

Search, fit and draft results are also saved as HTML reports; Claude gives you the path.

## Your data

Everything is stored in `~/.job-search`: resume, brief, roles and drafts, plus
`exports/` and `reports/`. Updating or uninstalling the plugin leaves it alone. To
erase your data, delete that folder.

To move it, set `JOB_SEARCH_HOME`. To move only exports, set `JOB_SEARCH_EXPORT_DIR`.

## Network access

The server sends your resume and brief nowhere. Claude reads them as part of your
session. The server only makes read-only requests to:

- **Job boards:** Greenhouse, Lever, Ashby, SmartRecruiters and Workday.
- **Pages you or Claude hand it.** It follows robots.txt and always refuses LinkedIn,
  Glassdoor, Indeed and private network addresses.
- **PyPI,** through uv, to install dependencies.

Exports go to Google Drive only if you ask, through your own Drive connector.

## Limits

- Search covers only the companies in the catalog and those you add.
- Indeed results carry no job text, so Claude uses the employer's own page instead.
  Dice text may be only a preview.
- Pages that need JavaScript, or have under 350 characters of text, may be refused.
- Scanned PDFs cannot be read; paste the text. Resumes should be 200 to 1000 words.
- Sponsorship figures are past US Department of Labor filings (H-1B and PERM) matched
  by company name. They can be wrong and do not promise sponsorship.
- Freshness details are evidence, not proof that a job is real.
- The checks can miss things. Read every draft before you use it.

## Development

```bash
uv sync
uv run pytest
claude plugin validate .
```

| Path | Contents |
|---|---|
| `skills/job-search/SKILL.md` | the order of work and rules Claude follows |
| `job_search_mcp/tools/` | the MCP tools |
| `job_search_mcp/services/` | search, brief and freshness logic |
| `job_search_mcp/pipelines/` | fit and tailoring steps, paused while Claude answers |
| `job_search_mcp/validation/` | requirement and grounding checks |
| `job_search_mcp/data/discovery_sources.yml` | the company catalog |

**Releasing.** Raise the version in all five files, or `claude plugin update` does
nothing: `pyproject.toml`, `uv.lock`, `job_search_mcp/__init__.py`,
`.claude-plugin/plugin.json` and `.claude-plugin/marketplace.json`.

**Refreshing sponsorship data.** Follow the instructions at the top of
`scripts/build_sponsors.py`. Its tests need extra packages:

```bash
uv run --with pandas --with openpyxl python -m pytest tests/test_build_sponsors.py
```

## License

MIT. See [LICENSE](LICENSE).

The job-board scanning approach was inspired by
[santifer/career-ops](https://github.com/santifer/career-ops) (MIT). No code from it
is included.

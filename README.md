# job-search-mcp

A Claude Code plugin that finds jobs on company career boards, checks your
resume against each posting, and tailors the resume for the roles you pick.
It is an MCP server plus a skill that tells Claude the order of work.

The server does the retrieval, filtering and checking in code. Claude does the
reading and judging in your own session. The server makes no model calls and
needs no API key.

What it does:

- Searches a catalog of about 300 companies' public job boards, and any
  company you add, against criteria you write in plain words (a "brief").
- Lets Claude ingest postings it found elsewhere (a posting URL, or results
  from an Indeed or Dice connector).
- Judges fit. Code checks each must-have from the posting against your
  resume and caps the score when a years, education or certification
  requirement is not shown.
- Tailors your resume for a role. Code rejects numbers, scale claims and
  skills your resume does not support. You review the draft in chat before
  anything is exported to DOCX or PDF.

It never applies to a job for you.

## Install

Needs [uv](https://docs.astral.sh/uv/). In Claude Code:

```
/plugin marketplace add jk10790/job-search-mcp
/plugin install job-search-mcp@job-search-mcp
```

It runs where local MCP servers run: Claude Code in the terminal, in an IDE,
or in the desktop app's Code tab. It does not run in plain claude.ai chat.
The first start downloads the Python dependencies, so it takes a moment.

## First use

Ask Claude to set up your job search. It will ask for your resume (a PDF,
DOCX, text or Markdown file, or pasted text), your target titles, locations
and whether you need visa sponsorship, then write and confirm a brief with
you. After that, ask it to find jobs, check your fit for one, or tailor your
resume for one.

## Where your data lives

Everything is stored in `~/.job-search` (set `JOB_SEARCH_HOME` to move it):
your saved resume, brief, saved roles, drafts and exported files. It is
outside the plugin folder, so updating or uninstalling the plugin does not
delete it. Delete that folder to remove your data.

## Network access

The server contacts only public hosts, using plain GET requests:

- Company job boards in the catalog: Greenhouse (`boards-api.greenhouse.io`),
  Lever (`api.lever.co`), Ashby (`api.ashbyhq.com`), SmartRecruiters
  (`api.smartrecruiters.com`) and Workday (`*.myworkdayjobs.com`).
- Pages you or Claude hand it: a posting URL for `ingest_posting`, or pages
  for `web_research`. These respect robots.txt, and login-gated hosts are
  refused.
- PyPI, through uv, to install dependencies on first start.

Your resume and brief are not sent anywhere by the server. Claude itself
reads them as part of your session, as with any Claude Code work. Saving
exports to Google Drive happens only if you ask, through your own Drive
connector.

## Sponsorship data

Sponsorship information comes from US Department of Labor disclosure data
(certified H-1B LCA and PERM filings), matched to company names. Each report
states the filing period it covers. These numbers are history, not a promise
that a company will sponsor you or that a given role is eligible. Matching on
names can miss a company or confuse two.

## Limits

- The catalog covers tracked companies. Other sources need Claude to find
  postings and hand them in.
- Indeed results carry no job text, so they cannot be ingested directly;
  Claude is pointed to the employer's own board instead. Dice text may be
  only a preview.
- Postings that render their description with JavaScript may be refused.
- Freshness information is evidence, not a verdict on whether a job is real.
- The checks catch unsupported claims in a draft. They do not replace
  reading it. Review every draft yourself.

## Development

```
uv sync
uv run pytest
```

The plugin starts the server with
`uv run --directory ${CLAUDE_PLUGIN_ROOT} --frozen --no-dev python -m job_search_mcp.server`;
see `.mcp.json`.

## License

MIT. See [LICENSE](LICENSE).

The job-board scanning approach was inspired by
[santifer/career-ops](https://github.com/santifer/career-ops) (MIT). No code
from it is included.

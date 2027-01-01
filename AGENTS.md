# AGENTS.md

Guidance for coding agents working in this repository. `CLAUDE.md` imports this file.

## What this is

`moarch-ai` (PyPI) scaffolds AI projects whose functions are named, typed and described but empty
(docs/adr/0001). It is a sibling of `moarch` (Flutter) and `moarch-py` (FastAPI), and
**keeps their command words**: `init`, `create <thing>`, `update`, `doctor`, `release bump`. The
words it uses for its own ideas are in `GLOSSARY.md`; decisions are in `docs/adr/`.

## Commands

```sh
uv sync
uv run python -m pytest                     # fast: every type and option, no network
uv run python -m pytest -m scaffold         # installs real projects and runs their checks (slow)
uv run python -m pytest -m scaffold -k tabular
uv run python -m ruff format .
uv run python -m ruff check .
uv run python -m mypy
uv run python -m moarch_ai <args>           # run this checkout's CLI
```

Run tools as `python -m <tool>`, never the `.venv/Scripts/*.exe` launchers: antivirus on the
maintainer's Windows machine sandboxes those.

## Architecture

`cli.py` (Typer) → `<name>_command.py` (disk, uv, output) → `scaffold.py` (pure: options → files)
→ `render.py` (Jinja).

- **Generation is pure.** `scaffold.render_project(options)` returns every file and touches
  nothing, so the tests can render every type and option in seconds.
- **`project_types.py` is the registry.** A type lists its modules in the order their owner should
  write them (a module imports only from ones above it), its `make` commands, its two models, its
  settings, its packages and its API endpoint.
- **The YAML and its typed classes come from the same data** (`settings` and `models`), so they
  cannot disagree. Every model of a type has the same keys.
- **Options and added models reach shared files only through anchors** (`# moarch:<name>` lines,
  `scaffold.inserts_for`). `init` and `create` use the same inserts, so adding an option later ends
  like ticking it at `init` (tested).
- **An option reaches a file without an anchor by rendering it again.** `create` replaces such a
  file only while its owner has not edited it; otherwise it prints the change to make by hand.
- **Security functions stay empty and closed** (docs/adr/0004). The generated `SECURITY.md` names
  the file for each risk: a new option that adds a risk adds its line there.
- **`update` never replaces an edited file of the `code` or `content` group**, not even with
  `--force`. Only `project` files (Makefile, CI, Docker) can be forced.

## Add a project type

1. An entry in `project_types.py`, added to `PROJECT_TYPES`.
2. A template per module in `templates/code/<slug>/`, or `templates/code/shared/` when a second
   type uses it.
3. Its line in the README table. The tests pick the type up on their own.

## Rules for templates

- Generated code passes the project's own `ruff` and `mypy --strict`.
- A function has a clear name, full types, a one-line description and `raise NotImplementedError`.
  `main()` lists its steps when there are more than two.
- A README opens with `## In short`: under 200 words, one everyday example, no term left
  unexplained. The technical part comes after it, in tables and steps.
- Descriptions are in plain words, for someone who is learning. No comment repeats the code.
- Model names and package indexes change: check them at the provider before editing `providers.py`
  or `pyproject_file.py`.
- Action pins in `templates/project/ci.yml.j2` match `.github/workflows/`.

## Release conventions

- Commits: Conventional Commits 1.0, lower-case types, the command as scope (`fix(init): …`).
- Branches: `feat/<slug>`, `fix/<slug>`.
- Every change bumps the version in `pyproject.toml` (`uv version --bump <part>`) and gets a
  newest-first `## <version> — <dd/mm/yyyy>` entry in `CHANGELOG.md`, unless the current version
  has no tag yet.
- Pushing a tag `v<version>` publishes to PyPI (`.github/workflows/release.yml`).

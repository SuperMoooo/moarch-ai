"""Shared steps of every command: print a plan, write it, run uv and ruff."""

from __future__ import annotations

from pathlib import Path

from rich.markup import escape

from moarch_ai.dependencies import Dependencies
from moarch_ai.file_plan import FileConflictError, FilePlan
from moarch_ai.manifest import ProjectManifest, hash_content
from moarch_ai.project_files import read_project_text
from moarch_ai.terminal import FAILED, OK, WARNING, console
from moarch_ai.uv_runner import CommandFailedError, find_tool, run

# Through python.exe: antivirus sandboxes the launchers in a new `.venv/Scripts`.
RUFF = ["uv", "run", "python", "-m", "ruff"]


class UsageError(Exception):
    """A problem with how a command was called, shown without a traceback."""


def print_plan(plan: FilePlan, title: str) -> None:
    """Lists each file: `+` is new, `~` changes, `!` would replace yours."""
    conflicts = set(plan.conflicts())
    console.print(f"[bold]{escape(title)}[/]")
    for path in sorted(plan.files):
        marker = _plan_marker(plan, path, conflicts)
        console.print(f"  {marker} {escape(path)}", highlight=False)


def print_packages(dependencies: Dependencies) -> None:
    """Names the packages a real run would add."""
    console.print(f"Packages:     {escape(', '.join(dependencies.runtime)) or 'none'}")
    console.print(f"Dev packages: {escape(', '.join(dependencies.development)) or 'none'}")


def refuse_conflicts(plan: FilePlan) -> None:
    """Fails a dry run where the real run would fail."""
    if conflicts := plan.conflicts():
        raise FileConflictError(conflicts)


def refuse_uncommitted(root: Path, paths: list[str]) -> None:
    """Stops `--force` from replacing work that git cannot give back."""
    existing = [path for path in paths if (root / path).exists()]
    if not existing or find_tool("git") is None or not is_in_git(root):
        return
    status = ["git", "status", "--porcelain", "--untracked-files=all", "--ignored", "--"]
    if uncommitted := run([*status, *existing], cwd=root):
        raise UsageError(
            "--force would replace files with changes that are not committed. Commit or stash "
            f"them first:\n{uncommitted}"
        )


def is_in_git(root: Path) -> bool:
    """Whether [root] is inside a git repository."""
    try:
        run(["git", "rev-parse", "--is-inside-work-tree"], cwd=root)
    except CommandFailedError:
        return False
    return True


def write_and_record(root: Path, manifest: ProjectManifest, plan: FilePlan) -> None:
    """Writes an addition to a project, formats it and records what was written."""
    # A shared file its owner never touched stays "untouched" after this edit.
    untouched_edits = {
        path
        for path in plan.edits
        if manifest.files.get(path) == hash_content(read_project_text(root / path))
    }
    plan.write()
    _format_python(root, [path for path in plan.files if path.endswith((".py", ".ipynb"))])
    recorded = [
        path
        for path in plan.files
        if path != "pyproject.toml" and (path not in plan.edits or path in untouched_edits)
    ]
    manifest.record({path: read_project_text(root / path) for path in recorded})
    manifest.save(root)


def add_packages(root: Path, dependencies: Dependencies) -> None:
    """`uv add` for each group; on failure, says how to do it by hand."""
    commands = []
    if dependencies.runtime:
        commands.append(["uv", "add", *dependencies.runtime])
    if dependencies.development:
        commands.append(["uv", "add", "--dev", *dependencies.development])
    if not commands:
        return
    try:
        with console.status("Installing packages with uv (PyTorch can take minutes)..."):
            for command in commands:
                run(command, cwd=root)
    except CommandFailedError as error:
        console.print(f"{FAILED} {escape(str(error))}")
        console.print("The files are written. Fix the problem above, then run in the project:")
        for command in commands:
            console.print(f"  {' '.join(command)}", highlight=False)
        raise SystemExit(1) from error
    console.print(f"{OK} Installed packages and wrote uv.lock")


def _plan_marker(plan: FilePlan, path: str, conflicts: set[str]) -> str:
    if path in conflicts:
        return "!"
    return "~" if (plan.root / path).exists() else "+"


def _format_python(root: Path, paths: list[str]) -> None:
    if not paths or not (root / ".venv").exists():
        return
    try:
        run([*RUFF, "check", "--fix", "--quiet", "--exit-zero", *paths], cwd=root)
        run([*RUFF, "format", "--quiet", *paths], cwd=root)
    except CommandFailedError as error:
        console.print(f"{WARNING} Could not format the new files: {escape(str(error))}")

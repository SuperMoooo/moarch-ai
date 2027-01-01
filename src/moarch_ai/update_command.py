"""`moarch-ai update`: refreshes generated files their owner has not edited."""

from __future__ import annotations

import difflib
import shutil
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

from rich.markup import escape

from moarch_ai import __version__
from moarch_ai.manifest import ProjectManifest
from moarch_ai.project_files import read_project_text, refuse_paths_outside, write_project_text
from moarch_ai.project_writer import UsageError, refuse_uncommitted
from moarch_ai.refresh import FileCheck, FileStatus, classify, files_to_write
from moarch_ai.scaffold import FileGroup, GeneratedFile, render_project
from moarch_ai.terminal import OK, WARNING, console
from moarch_ai.uv_runner import run


@dataclass(frozen=True)
class UpdateRequest:
    """Everything `moarch-ai update` was called with."""

    name: str | None
    project_root: Path
    show_list: bool
    show_diff: bool
    dry_run: bool
    force: bool


def run_update(request: UpdateRequest) -> None:
    """Refreshes untouched files, and exits 1 while an edited one needs review."""
    root = request.project_root.resolve()
    if request.show_list:
        _print_names(render_project(ProjectManifest.load(root).options))
        return
    manifest = ProjectManifest.load_writable(root)
    rendered = render_project(manifest.options)
    selected = _select_files(rendered, request.name)
    with console.status("Rendering and formatting the templates..."):
        formatted = format_like_the_project(root, rendered)
    checks = [_check(root, manifest, file, formatted[file.path]) for file in selected]

    writes = files_to_write(checks, force=request.force, named_path=request.name)
    is_preview = request.dry_run or request.show_diff
    if not is_preview:
        refuse_uncommitted(
            root, [check.path for check in writes if check.status is FileStatus.NEEDS_REVIEW]
        )
    _print_report(checks, writes, is_preview=is_preview)
    if request.show_diff:
        _print_diffs(checks)
    if not is_preview:
        _apply(root, manifest, checks, writes)
    if any(check.status is FileStatus.NEEDS_REVIEW and check not in writes for check in checks):
        raise SystemExit(1)


def format_like_the_project(root: Path, files: dict[str, GeneratedFile]) -> dict[str, str]:
    """Every file as it reads after the project's own ruff, without touching the project."""
    if not (root / ".venv").exists():
        raise UsageError("The project has no environment yet. Run `uv sync` in it first.")
    ruff = ["uv", "run", "--project", str(root), "python", "-m", "ruff"]
    with tempfile.TemporaryDirectory(prefix="moarch-ai-") as scratch_folder:
        scratch = Path(scratch_folder)
        for file in files.values():
            write_project_text(scratch, file.path, file.content)
        shutil.copyfile(root / "pyproject.toml", scratch / "pyproject.toml")
        run([*ruff, "check", "--fix", "--quiet", "--exit-zero", "."], cwd=scratch)
        run([*ruff, "format", "--quiet", "."], cwd=scratch)
        return {path: read_project_text(scratch / path) for path in files}


def _select_files(files: dict[str, GeneratedFile], name: str | None) -> list[GeneratedFile]:
    if name is None:
        return list(files.values())
    if name in files:
        return [files[name]]
    if name in set(FileGroup):
        return [file for file in files.values() if file.group == name]
    raise UsageError(f"No file or group '{name}'. `moarch-ai update --list` shows every name.")


def _check(root: Path, manifest: ProjectManifest, file: GeneratedFile, expected: str) -> FileCheck:
    path = root / file.path
    current = read_project_text(path) if path.exists() else None
    status = classify(
        expected=expected, current=current, recorded_hash=manifest.files.get(file.path)
    )
    check = FileCheck(file.path, status, expected, current)
    if status is FileStatus.NEEDS_REVIEW and file.belongs_to_owner:
        # The owner wrote this code; an emptier template must never replace it.
        return replace(check, status=FileStatus.EDITED)
    return check


def _apply(
    root: Path, manifest: ProjectManifest, checks: list[FileCheck], writes: list[FileCheck]
) -> None:
    refuse_paths_outside(root, [check.path for check in writes])
    for check in writes:
        write_project_text(root, check.path, check.expected)
    matching = [*writes, *(check for check in checks if check.status is FileStatus.UP_TO_DATE)]
    before = dict(manifest.files)
    manifest.record({check.path: check.expected for check in matching})
    if manifest.files != before:
        manifest.save(root)


def _print_names(files: dict[str, GeneratedFile]) -> None:
    for group in FileGroup:
        console.print(f"[bold]{group}[/]")
        for file in files.values():
            if file.group is group:
                console.print(f"  {escape(file.path)}", highlight=False)


def _print_report(checks: list[FileCheck], writes: list[FileCheck], *, is_preview: bool) -> None:
    by_status = {
        status: [check for check in checks if check.status is status and check not in writes]
        for status in FileStatus
    }
    console.print(f"{OK} {len(by_status[FileStatus.UP_TO_DATE])} up to date")
    _print_paths("Would write" if is_preview else "Wrote", writes)
    _print_paths("Yours, kept", by_status[FileStatus.EDITED])
    _print_paths("Deleted (`moarch-ai doctor --fix` restores them)", by_status[FileStatus.DELETED])
    _print_paths(
        f"New in moarch-ai {__version__} (`moarch-ai update <path>` adds one)",
        by_status[FileStatus.NEW],
    )
    if by_status[FileStatus.NEEDS_REVIEW]:
        console.print(f"{WARNING} You edited these and their templates changed too.")
        _print_paths(
            "Needs review (--diff shows how, --force takes the template)",
            by_status[FileStatus.NEEDS_REVIEW],
        )


def _print_paths(title: str, checks: list[FileCheck]) -> None:
    if not checks:
        return
    console.print(f"[bold]{title}[/] ({len(checks)})")
    for check in checks:
        console.print(f"  {escape(check.path)}", highlight=False)


def _print_diffs(checks: list[FileCheck]) -> None:
    for check in checks:
        if check.status not in {FileStatus.REFRESHABLE, FileStatus.NEEDS_REVIEW, FileStatus.NEW}:
            continue
        diff = difflib.unified_diff(
            (check.current or "").splitlines(keepends=True),
            check.expected.splitlines(keepends=True),
            fromfile=f"{check.path} (yours)",
            tofile=f"{check.path} (template)",
        )
        console.print("".join(diff), markup=False, highlight=False, end="")

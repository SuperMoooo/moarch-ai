"""`moarch-ai release bump`: raises the project's version."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from pathlib import Path

from moarch_ai.changelog import add_entry
from moarch_ai.project_files import read_project_text, write_project_text
from moarch_ai.project_writer import UsageError
from moarch_ai.pyproject_file import read_project_field
from moarch_ai.terminal import OK, console
from moarch_ai.uv_runner import run


class VersionPart(StrEnum):
    """The part of a version `release bump` raises."""

    MAJOR = "major"
    MINOR = "minor"
    PATCH = "patch"


@dataclass(frozen=True)
class ReleaseBumpRequest:
    """Everything `moarch-ai release bump` was called with."""

    part: VersionPart
    project_root: Path
    changelog: bool


def run_release_bump(request: ReleaseBumpRequest) -> None:
    """Raises the version with uv, in any uv project; never commits or tags."""
    root = request.project_root.resolve()
    if not (root / "pyproject.toml").exists():
        raise UsageError(f"No pyproject.toml in {root}: run this in the project's folder.")
    changelog_path = root / "CHANGELOG.md"
    # Read before the bump, so an unreadable changelog stops it with nothing changed.
    has_changelog = request.changelog and changelog_path.exists()
    changelog = read_project_text(changelog_path) if has_changelog else None
    run(["uv", "version", "--bump", request.part.value], cwd=root)
    version = read_project_field(root, "version")
    if version is None:
        raise UsageError(f"{root / 'pyproject.toml'} has no version to read.")
    console.print(f"{OK} Version {version} in pyproject.toml")
    if request.changelog:
        write_project_text(root, changelog_path.name, add_entry(changelog, version, date.today()))
        console.print(f"{OK} Added a {version} entry to CHANGELOG.md; write what changed in it")
    console.print(f"\n[bold]Next:[/] commit, then tag that commit: git tag v{version}")

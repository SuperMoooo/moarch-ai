"""`moarch-ai doctor`: reports what would stop the project or a later command."""

from __future__ import annotations

import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import yaml
from rich.markup import escape

from moarch_ai.dependencies import Dependencies, dependencies_for
from moarch_ai.file_plan import anchor_line, has_anchor
from moarch_ai.manifest import ProjectManifest
from moarch_ai.options import ProjectOptions
from moarch_ai.project_files import (
    ProjectFileError,
    read_project_text,
    read_project_toml,
    write_project_text,
)
from moarch_ai.project_writer import add_packages
from moarch_ai.scaffold import config_path, render_project
from moarch_ai.terminal import FAILED, OK, WARNING, console
from moarch_ai.update_command import format_like_the_project
from moarch_ai.uv_runner import CommandFailedError, find_tool, run

_ENV_KEY = re.compile(r"^([A-Z][A-Z0-9_]*)=", re.MULTILINE)
_REQUIREMENT_NAME = re.compile(r"^[A-Za-z0-9._-]+")


@dataclass(frozen=True)
class DoctorRequest:
    """Everything `moarch-ai doctor` was called with."""

    project_root: Path
    fix: bool


@dataclass(frozen=True)
class Finding:
    """One thing that is wrong, and what to do about it."""

    problem: str
    advice: str
    fix: Callable[[], None] | None = None
    """Repairs it, for what needs no decision."""

    is_warning: bool = False


def run_doctor(request: DoctorRequest) -> None:
    """Checks the project, repairs what it can with --fix, and exits 1 on a problem."""
    root = request.project_root.resolve()
    manifest = ProjectManifest.load_writable(root)
    findings = _diagnose(root, manifest)
    if request.fix:
        # The list shrinks as packages and files come back, so each repair runs once.
        for finding in findings:
            if finding.fix is not None:
                finding.fix()
        findings = _diagnose(root, manifest)
    for finding in findings:
        marker = WARNING if finding.is_warning else FAILED
        console.print(f"{marker} {escape(finding.problem)}", highlight=False)
        console.print(f"    {finding.advice}", markup=False, highlight=False)
    problems = [finding for finding in findings if not finding.is_warning]
    if problems:
        fixable = sum(finding.fix is not None for finding in problems)
        hint = f"; --fix repairs {fixable}" if fixable and not request.fix else ""
        console.print(f"\n{len(problems)} problem(s){hint}")
        raise SystemExit(1)
    console.print(f"{OK} The project is healthy")


def _diagnose(root: Path, manifest: ProjectManifest) -> list[Finding]:
    return [
        *_check_files(root, manifest),
        *_check_anchors(root, manifest.options),
        *_check_config(root, manifest.options),
        *_check_env(root, manifest.options),
        *_check_packages(root, manifest.options),
        *_check_lock(root),
    ]


def _check_files(root: Path, manifest: ProjectManifest) -> list[Finding]:
    files = render_project(manifest.options)
    missing = [path for path in files if not (root / path).exists()]

    def restore() -> None:
        formatted = format_like_the_project(root, files)
        for path in missing:
            write_project_text(root, path, formatted[path])
        manifest.record({path: formatted[path] for path in missing})
        manifest.save(root)
        console.print(f"{OK} Restored {len(missing)} file(s), as they were first generated")

    if not missing:
        return []
    return [
        Finding(
            f"Missing: {', '.join(missing)}",
            "get them back from git, or run `moarch-ai doctor --fix` for empty ones",
            fix=restore,
        )
    ]


def _check_anchors(root: Path, options: ProjectOptions) -> list[Finding]:
    findings = []
    for path, file in render_project(options).items():
        target = root / path
        if not target.exists():
            continue
        source = read_project_text(target)
        for anchor in re.findall(r"^\s*# moarch:([a-z]+)$", file.content, re.MULTILINE):
            if not has_anchor(source, anchor):
                findings.append(
                    Finding(
                        f"{path} lost its `{anchor_line(anchor, path)}` line",
                        "`moarch-ai create` adds code there: put the line back",
                        is_warning=True,
                    )
                )
    return findings


def _check_config(root: Path, options: ProjectOptions) -> list[Finding]:
    relative_path = config_path(options)
    path = root / relative_path
    if not path.exists():
        return []
    try:
        data = yaml.safe_load(read_project_text(path))
    except yaml.YAMLError as error:
        return [Finding(f"{relative_path} is not valid YAML", str(error))]
    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, list) or not models:
        return [Finding(f"{relative_path} lists no models", "add one item under `models:`")]
    names = [model.get("name") if isinstance(model, dict) else None for model in models]
    if None in names:
        return [Finding(f"A model in {relative_path} has no name", "start it with `- name:`")]
    if repeated := sorted({str(name) for name in names if names.count(name) > 1}):
        return [
            Finding(
                f"{relative_path} lists {', '.join(repeated)} more than once",
                "give each item its own name",
            )
        ]
    return []


def _check_env(root: Path, options: ProjectOptions) -> list[Finding]:
    example = root / ".env.example"
    keys = _ENV_KEY.findall(read_project_text(example)) if example.exists() else []
    if not keys:
        return []
    env = root / ".env"
    if not env.exists():

        def copy_example() -> None:
            shutil.copyfile(example, env)
            console.print(f"{OK} Copied .env.example to .env; fill in your values")

        return [
            Finding(".env is missing", "copy .env.example to .env", copy_example, is_warning=True)
        ]
    missing = [key for key in keys if key not in _ENV_KEY.findall(read_project_text(env))]
    if not missing:
        return []
    return [Finding(f".env has no {', '.join(missing)}", "add them to .env", is_warning=True)]


def _check_packages(root: Path, options: ProjectOptions) -> list[Finding]:
    document = read_project_toml(root / "pyproject.toml").unwrap()
    needed = dependencies_for(options)
    runtime = _package_names(document.get("project", {}).get("dependencies", []))
    development = _package_names(document.get("dependency-groups", {}).get("dev", []))
    missing = Dependencies(
        runtime=tuple(name for name in needed.runtime if name not in runtime),
        development=tuple(name for name in needed.development if name not in development),
    )
    if not missing.runtime and not missing.development:
        return []
    return [
        Finding(
            f"pyproject.toml lacks {', '.join((*missing.runtime, *missing.development))}",
            "`moarch-ai doctor --fix` adds them",
            fix=lambda: add_packages(root, missing),
        )
    ]


def _package_names(requirements: list[object]) -> set[str]:
    matches = (_REQUIREMENT_NAME.match(str(requirement)) for requirement in requirements)
    return {match.group().lower().replace("_", "-") for match in matches if match}


def _check_lock(root: Path) -> list[Finding]:
    if find_tool("uv") is None:
        return [
            Finding(
                "uv is not installed",
                "https://docs.astral.sh/uv/getting-started/installation/",
            )
        ]

    def lock() -> None:
        try:
            run(["uv", "lock"], cwd=root)
        except (CommandFailedError, ProjectFileError) as error:
            console.print(f"{FAILED} {escape(str(error))}")

    if not (root / "uv.lock").exists():
        return [Finding("uv.lock is missing", "`moarch-ai doctor --fix` writes it", fix=lock)]
    try:
        run(["uv", "lock", "--check"], cwd=root)
    except CommandFailedError:
        return [
            Finding(
                "uv.lock does not match pyproject.toml",
                "`moarch-ai doctor --fix` updates it",
                fix=lock,
            )
        ]
    return []

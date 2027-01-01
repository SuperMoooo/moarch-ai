"""`moarch-ai create`: adds an option or a model to an existing project."""

from __future__ import annotations

import difflib
from dataclasses import dataclass, replace
from pathlib import Path

import yaml
from rich.markup import escape

from moarch_ai.dependencies import Dependencies, dependencies_for
from moarch_ai.file_plan import FilePlan, insert_at_anchor
from moarch_ai.manifest import ProjectManifest, hash_content
from moarch_ai.naming import parse_model_function_name, parse_model_id
from moarch_ai.options import (
    OPTIONS_BY_KEY,
    AgentFramework,
    OptionsError,
    ProjectOptions,
    Tracing,
    Tracking,
    VectorStore,
)
from moarch_ai.project_files import read_project_text
from moarch_ai.project_writer import (
    UsageError,
    add_packages,
    print_packages,
    print_plan,
    refuse_conflicts,
    write_and_record,
)
from moarch_ai.pyproject_file import add_requirements, set_torch_build
from moarch_ai.scaffold import config_path, inserts_for, render_project
from moarch_ai.terminal import OK, WARNING, console


@dataclass(frozen=True)
class CreateOptionRequest:
    """Everything `moarch-ai create <option>` was called with."""

    key: str
    project_root: Path
    dry_run: bool
    install: bool
    tracking: Tracking = Tracking.NONE
    tracing: Tracing = Tracing.NONE
    framework: AgentFramework = AgentFramework.NONE
    vector_store: VectorStore | None = None


@dataclass(frozen=True)
class CreateModelRequest:
    """Everything `moarch-ai create model` was called with."""

    name: str
    project_root: Path
    dry_run: bool


def run_create_option(request: CreateOptionRequest) -> None:
    """Adds an option, so the project ends as if `init` had ticked it."""
    root = request.project_root.resolve()
    manifest = ProjectManifest.load_writable(root)
    current = manifest.options
    if current.has(request.key):
        console.print(f"{OK} Nothing to add: the project already has {request.key}.")
        return
    try:
        updated = current.with_added(
            request.key,
            tracking=request.tracking,
            tracing=request.tracing,
            framework=request.framework,
            vector_store=request.vector_store,
        )
    except OptionsError as error:
        raise UsageError(str(error)) from error

    added_packages = _new_packages(current, updated)
    plan = plan_changes(root, manifest, updated)
    _plan_pyproject(plan, updated, added_packages, list_dependencies=not request.install)
    added = [
        OPTIONS_BY_KEY[key].label for key in OPTIONS_BY_KEY if key in updated.keys - current.keys
    ]
    if request.dry_run:
        print_plan(plan, f"Would add {'; '.join(added)}")
        print_packages(added_packages)
        refuse_conflicts(plan)
        return
    skipped = _skipped_changes(root, manifest, updated, plan)
    manifest.options = updated
    write_and_record(root, manifest, plan)
    for label in added:
        console.print(f"{OK} Added {escape(label)}")
    for path in plan.files:
        marker = "~" if path in plan.edits else "+"
        console.print(f"  {marker} {escape(path)}", highlight=False)
    _print_skipped(skipped)
    if request.install:
        add_packages(root, added_packages)
    elif added_packages.runtime or added_packages.development:
        console.print("\n[bold]Next:[/]\n  uv sync")


def run_create_model(request: CreateModelRequest) -> None:
    """Adds a model to the YAML config and an empty builder to `model.py`."""
    root = request.project_root.resolve()
    manifest = ProjectManifest.load_writable(root)
    current = manifest.options
    if not current.type.has_models:
        raise UsageError(f"A project of type {current.type.slug} calls no model.")
    has_builder = current.type.builder is not None
    name = (parse_model_function_name if has_builder else parse_model_id)(request.name)
    if name in _listed_models(root / config_path(current)):
        raise UsageError(f"{config_path(current)} already lists a model called '{name}'.")
    if name in current.added_models or name in {model.name for model in current.models}:
        raise UsageError(
            f"'{name}' was in this project before. Add it back to {config_path(current)} by hand."
        )
    updated = replace(current, added_models=(*current.added_models, name))

    plan = plan_changes(root, manifest, updated)
    if request.dry_run:
        print_plan(plan, f"Would add the model {name}")
        return
    manifest.options = updated
    write_and_record(root, manifest, plan)
    console.print(f"{OK} Added [bold]{escape(name)}[/] to {config_path(updated)}")
    console.print("\n[bold]Next:[/]")
    console.print(f"  set its values in {config_path(updated)}")
    if has_builder:
        console.print(f"  write build_{name} in {updated.name.package}/model.py")


def plan_changes(root: Path, manifest: ProjectManifest, updated: ProjectOptions) -> FilePlan:
    """The files [updated] adds to the project, and the snippets it puts in shared ones."""
    plan = FilePlan(root)
    current_files = render_project(manifest.options)
    updated_files = render_project(updated)
    already_inserted = inserts_for(manifest.options)
    inserts = [insert for insert in inserts_for(updated) if insert not in already_inserted]
    for insert in inserts:
        source = plan.files.get(insert.path) or read_project_text(root / insert.path)
        content = insert_at_anchor(source, insert.anchor, insert.snippet, relative_path=insert.path)
        plan.edit(insert.path, content)
    for path, file in updated_files.items():
        if path not in current_files:
            plan.add(path, file.content)
        elif (
            path not in plan.files
            and file.content != current_files[path].content
            and _is_untouched(root, manifest, path)
        ):
            plan.edit(path, file.content)
    return plan


def _skipped_changes(
    root: Path, manifest: ProjectManifest, updated: ProjectOptions, plan: FilePlan
) -> dict[str, str]:
    """What [updated] changes in files the owner edited, as a diff to copy from."""
    current_files = render_project(manifest.options)
    skipped = {}
    for path, file in render_project(updated).items():
        before = current_files.get(path)
        if before is None or before.content == file.content or path in plan.files:
            continue
        if (root / path).exists():
            lines = difflib.unified_diff(
                before.content.splitlines(), file.content.splitlines(), n=0, lineterm=""
            )
            skipped[path] = "\n".join(list(lines)[2:])
    return skipped


def _print_skipped(skipped: dict[str, str]) -> None:
    for path, diff in skipped.items():
        console.print(f"\n{WARNING} You edited {escape(path)}, so add this to it yourself:")
        console.print(diff, markup=False, highlight=False)


def _is_untouched(root: Path, manifest: ProjectManifest, path: str) -> bool:
    """Whether the owner left the file as it was written, like a README not yet edited."""
    target = root / path
    return target.exists() and manifest.files.get(path) == hash_content(read_project_text(target))


def _plan_pyproject(
    plan: FilePlan, options: ProjectOptions, added: Dependencies, *, list_dependencies: bool
) -> None:
    before = read_project_text(plan.root / "pyproject.toml")
    after = set_torch_build(before, options)
    if list_dependencies:
        after = add_requirements(after, added)
    if after != before:
        plan.edit("pyproject.toml", after)


def _new_packages(current: ProjectOptions, updated: ProjectOptions) -> Dependencies:
    old, new = dependencies_for(current), dependencies_for(updated)
    return Dependencies(
        runtime=tuple(name for name in new.runtime if name not in old.runtime),
        development=tuple(name for name in new.development if name not in old.development),
    )


def _listed_models(path: Path) -> set[str]:
    """The names under `models:`, as the owner's YAML has them now."""
    try:
        data = yaml.safe_load(read_project_text(path))
    except yaml.YAMLError as error:
        raise UsageError(f"{path} is not valid YAML: {error}") from error
    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, list):
        raise UsageError(f"{path} has no `models:` list to add to.")
    return {str(model.get("name")) for model in models if isinstance(model, dict)}

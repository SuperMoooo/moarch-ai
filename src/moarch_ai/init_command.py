"""`moarch-ai init`: collects the answers, writes the project, installs its packages."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from rich.markup import escape

from moarch_ai.dependencies import dependencies_for
from moarch_ai.file_plan import FilePlan
from moarch_ai.manifest import MANIFEST_FILE, ProjectManifest
from moarch_ai.naming import ProjectName
from moarch_ai.options import (
    AgentFramework,
    OptionsError,
    ProjectOptions,
    Target,
    TorchBuild,
    Tracing,
    Tracking,
    VectorStore,
    default_keys,
    options_for,
)
from moarch_ai.project_files import read_project_text
from moarch_ai.project_types import TYPES_BY_SLUG
from moarch_ai.project_writer import (
    RUFF,
    UsageError,
    add_packages,
    is_in_git,
    print_packages,
    print_plan,
    refuse_conflicts,
    refuse_uncommitted,
)
from moarch_ai.providers import PROVIDERS_BY_SLUG
from moarch_ai.pyproject_file import build_pyproject, read_project_field, replaced_settings
from moarch_ai.scaffold import render_project
from moarch_ai.specs import ProjectType
from moarch_ai.terminal import OK, console
from moarch_ai.uv_runner import find_tool, run
from moarch_ai.wizard import (
    ask_framework,
    ask_options,
    ask_project_type,
    ask_provider,
    ask_target,
    ask_torch_build,
    ask_tracing,
    ask_tracking,
    ask_vector_store,
)


@dataclass(frozen=True)
class InitRequest:
    """Everything `moarch-ai init` was called with; None means "not given"."""

    name: str | None
    type_slug: str | None
    take_defaults: bool
    option_keys: frozenset[str]
    target: Target | None
    provider_slug: str | None
    vector_store: VectorStore | None
    framework: AgentFramework | None
    tracing: Tracing | None
    tracking: Tracking | None
    torch_build: TorchBuild | None
    dry_run: bool
    force: bool
    install: bool


def run_init(request: InitRequest) -> None:
    """Plans every file, writes them, installs, formats and records them."""
    root, name = _resolve_root(request.name)
    if request.install and not request.dry_run and find_tool("uv") is None:
        raise UsageError(
            "uv is not installed: https://docs.astral.sh/uv/getting-started/installation/ "
            "(or pass --no-install to only write the files)."
        )
    options = _collect_options(name, request)
    dependencies = dependencies_for(options)
    plan = FilePlan(root)
    for file in render_project(options).values():
        plan.add(file.path, file.content)
    generated_paths = list(plan.files)
    replaced = _plan_pyproject(plan, options, list_dependencies=not request.install)
    if replaced and not request.force:
        raise UsageError(
            f"pyproject.toml already has its own {', '.join(replaced)}, which init would "
            "replace. Remove them, or use --force."
        )

    if request.dry_run:
        print_plan(plan, f"Would create {name.distribution} ({options.type.slug}) in {root}")
        print_packages(dependencies)
        if not request.force:
            refuse_conflicts(plan)
        return
    if request.force:
        refuse_uncommitted(root, plan.conflicts() + (["pyproject.toml"] if replaced else []))

    root.mkdir(parents=True, exist_ok=True)
    plan.write(force=request.force)
    console.print(f"{OK} Wrote {len(plan.files)} files in {escape(str(root))}")
    manifest = ProjectManifest(options)
    # Recorded before installing, so a failed install still leaves a usable project.
    _record(root, manifest, generated_paths)
    if request.install:
        add_packages(root, dependencies)
        run([*RUFF, "check", "--fix", "--quiet", "--exit-zero", "."], cwd=root)
        run([*RUFF, "format", "--quiet", "."], cwd=root)
        _record(root, manifest, generated_paths)
    if find_tool("git") is not None and not is_in_git(root):
        run(["git", "init", "--quiet"], cwd=root)
        console.print(f"{OK} Started a git repository")
    _print_next_steps(root, options, request)


def _resolve_root(raw_name: str | None) -> tuple[Path, ProjectName]:
    """A new folder called [raw_name], or the current folder without one."""
    if raw_name:
        name = ProjectName.parse(raw_name)
        root = Path.cwd() / name.distribution
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise UsageError(
                f"{root} already exists and is not empty. Run `moarch-ai init` inside it, "
                "or pick another name."
            )
        return root, name
    root = Path.cwd()
    if (root / MANIFEST_FILE).exists():
        raise UsageError(f"{root} is already a moarch-ai project ({MANIFEST_FILE} exists).")
    if root in (Path.home(), Path(root.anchor)):
        raise UsageError(f"{root} is not a project folder. Name one: moarch-ai init <name>")
    return root, ProjectName.parse(read_project_field(root, "name") or root.name)


def _collect_options(name: ProjectName, request: InitRequest) -> ProjectOptions:
    can_ask = sys.stdin.isatty() and not request.take_defaults
    project_type = _project_type(request.type_slug, can_ask=can_ask)
    _refuse_unused_flags(project_type, request)
    asked_keys: frozenset[str] = frozenset()
    if can_ask:
        asked_keys = ask_options(options_for(project_type), default_keys() | request.option_keys)
    keys = (asked_keys if can_ask else default_keys()) | request.option_keys

    tracking = request.tracking or Tracking.NONE
    if tracking is not Tracking.NONE:
        keys |= {"tracking"}
    elif "tracking" in keys:
        tracking = ask_tracking() if can_ask else Tracking.MLFLOW

    tracing = request.tracing or Tracing.NONE
    if tracing is not Tracing.NONE:
        keys |= {"tracing"}
    elif "tracing" in keys:
        tracing = ask_tracing() if can_ask else Tracing.LANGFUSE

    framework = request.framework or AgentFramework.NONE
    if framework is not AgentFramework.NONE:
        keys |= {"agent"}
    elif request.framework is None and can_ask and keys & {"agent", "mcp-server", "mcp-client"}:
        framework = ask_framework()

    provider_slug = request.provider_slug or "claude"
    if project_type.asks_provider and request.provider_slug is None and can_ask:
        provider_slug = ask_provider()
    target = request.target or Target.CLASSES
    if project_type.asks_target and request.target is None and can_ask:
        target = ask_target()
    vector_store = request.vector_store or VectorStore.QDRANT
    if keys & {"rag", "hybrid-search"} and request.vector_store is None and can_ask:
        vector_store = ask_vector_store()

    try:
        options = ProjectOptions(
            name=name,
            type=project_type,
            keys=keys,
            torch_build=request.torch_build or TorchBuild.CPU,
            tracking=tracking,
            provider_slug=provider_slug,
            vector_store=vector_store,
            framework=framework,
            tracing=tracing,
            target=target,
        )
        if options.uses_torch and request.torch_build is None and can_ask:
            has_gpu = find_tool("nvidia-smi") is not None
            return options.with_torch_build(ask_torch_build(has_gpu=has_gpu))
    except OptionsError as error:
        raise UsageError(str(error)) from error
    return options


def _project_type(slug: str | None, *, can_ask: bool) -> ProjectType:
    if slug is None:
        if can_ask:
            return ask_project_type()
        raise UsageError("Say what to build: --type <type>. `moarch-ai types` lists them.")
    if slug not in TYPES_BY_SLUG:
        raise UsageError(f"No project type '{slug}'. `moarch-ai types` lists them.")
    return TYPES_BY_SLUG[slug]


def _refuse_unused_flags(project_type: ProjectType, request: InitRequest) -> None:
    """Stops on a flag this type ignores, which would hide a misunderstanding."""
    if request.provider_slug is not None:
        if request.provider_slug not in PROVIDERS_BY_SLUG:
            raise UsageError(
                f"No provider '{request.provider_slug}'. Choose: {', '.join(PROVIDERS_BY_SLUG)}."
            )
        if not project_type.asks_provider:
            raise UsageError("--provider is only for projects that call an LLM.")
    if request.target is not None and not project_type.asks_target:
        raise UsageError("--target is only for projects of type tabular.")
    if request.vector_store is not None and "rag" not in project_type.options:
        raise UsageError("--vector-store is only for projects of type llm-app.")
    if request.framework is not None and "agent" not in project_type.options:
        raise UsageError("--framework is only for projects of type llm-app.")
    if request.tracing is not None and "tracing" not in project_type.options:
        raise UsageError("--tracing is only for projects of type llm-app.")


def _plan_pyproject(
    plan: FilePlan, options: ProjectOptions, *, list_dependencies: bool
) -> list[str]:
    """Plans pyproject.toml and returns the tables of yours it would replace."""
    path = plan.root / "pyproject.toml"
    existing = read_project_text(path) if path.exists() else None
    content = build_pyproject(
        existing, options, dependencies_for(options), list_dependencies=list_dependencies
    )
    plan.edit("pyproject.toml", content)
    return replaced_settings(existing, content) if existing else []


def _record(root: Path, manifest: ProjectManifest, paths: list[str]) -> None:
    manifest.record({path: read_project_text(root / path) for path in paths})
    manifest.save(root)


def _print_next_steps(root: Path, options: ProjectOptions, request: InitRequest) -> None:
    console.print("\n[bold]Next:[/]")
    if request.name:
        console.print(f"  cd {root.name}", highlight=False)
    if not request.install:
        console.print("  uv sync")
    if options.provider is not None:
        console.print("  copy .env.example to .env and fill it in")
    if "data/raw/.gitkeep" in render_project(options):
        console.print("  put your data in data/raw/")
    console.print("  open README.md: it lists the files in the order to write them")

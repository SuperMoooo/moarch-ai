"""The `moarch-ai` command line, with the same words as moarch and moarch-py."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import typer
from rich.markup import escape

from moarch_ai import __version__
from moarch_ai.create_command import (
    CreateModelRequest,
    CreateOptionRequest,
    run_create_model,
    run_create_option,
)
from moarch_ai.doctor_command import DoctorRequest, run_doctor
from moarch_ai.file_plan import AnchorNotFoundError, FileConflictError
from moarch_ai.init_command import InitRequest, run_init
from moarch_ai.manifest import NotAMoarchProjectError, UnreadableManifestError, WrittenByNewerError
from moarch_ai.naming import InvalidNameError
from moarch_ai.options import (
    AgentFramework,
    Target,
    TorchBuild,
    Tracing,
    Tracking,
    VectorStore,
)
from moarch_ai.project_files import ProjectFileError
from moarch_ai.project_types import PROJECT_TYPES
from moarch_ai.project_writer import UsageError
from moarch_ai.providers import PROVIDERS
from moarch_ai.release_command import ReleaseBumpRequest, VersionPart, run_release_bump
from moarch_ai.terminal import FAILED, console, error_console, make_output_safe
from moarch_ai.update_command import UpdateRequest, run_update
from moarch_ai.uv_runner import CommandFailedError, ToolMissingError
from moarch_ai.wizard import WizardCancelledError

app = typer.Typer(
    name="moarch-ai",
    help="Scaffold AI, machine learning and deep learning projects on uv.",
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)
create_app = typer.Typer(help="Add a model or an option to a project.", no_args_is_help=True)
app.add_typer(create_app, name="create")
release_app = typer.Typer(help="Release the project: raise its version.", no_args_is_help=True)
app.add_typer(release_app, name="release")

_EXPECTED_ERRORS = (
    UsageError,
    InvalidNameError,
    FileConflictError,
    AnchorNotFoundError,
    NotAMoarchProjectError,
    UnreadableManifestError,
    WrittenByNewerError,
    ProjectFileError,
    ToolMissingError,
    CommandFailedError,
)

_ProjectFolder = Annotated[
    Path, typer.Option("--project", "-p", help="The project's folder, if not the current one.")
]
_DryRun = Annotated[
    bool, typer.Option("--dry-run", help="List what would be written; write nothing.")
]
_Install = Annotated[
    bool, typer.Option("--install/--no-install", help="Install packages with uv after writing.")
]


def _show_version(requested: bool) -> None:
    if requested:
        typer.echo(f"moarch-ai {__version__}")
        raise typer.Exit


@app.callback()
def _root(
    version: Annotated[
        bool,
        typer.Option("--version", callback=_show_version, is_eager=True, help="Show the version."),
    ] = False,
) -> None:
    """Scaffold AI, machine learning and deep learning projects on uv."""


@app.command()
def init(
    name: Annotated[
        str | None,
        typer.Argument(help="Create this folder. Leave out to scaffold the current folder."),
    ] = None,
    project_type: Annotated[
        str | None,
        typer.Option("--type", "-t", help="What to build. `moarch-ai types` lists them."),
    ] = None,
    take_defaults: Annotated[
        bool, typer.Option("--all", help="Take every default without questions; needs --type.")
    ] = False,
    rag: Annotated[bool, typer.Option("--rag", help="llm-app: answer from documents.")] = False,
    agent: Annotated[
        bool, typer.Option("--agent", help="llm-app: let the model call your functions.")
    ] = False,
    hybrid_search: Annotated[
        bool, typer.Option("--hybrid-search", help="llm-app: RAG with keywords and reranking.")
    ] = False,
    mcp_server: Annotated[
        bool, typer.Option("--mcp-server", help="llm-app: let other AI apps use your tools.")
    ] = False,
    mcp_client: Annotated[
        bool, typer.Option("--mcp-client", help="llm-app: use the tools of other MCP servers.")
    ] = False,
    guardrails: Annotated[
        bool, typer.Option("--guardrails", help="llm-app: check messages and answers.")
    ] = False,
    agent_sdk: Annotated[
        bool, typer.Option("--agent-sdk", help="agent-harness: also on the Claude Agent SDK.")
    ] = False,
    framework: Annotated[
        AgentFramework | None, typer.Option("--framework", help="llm-app: what runs the agent.")
    ] = None,
    tracing: Annotated[
        Tracing | None, typer.Option("--tracing", help="llm-app: record every step in this tool.")
    ] = None,
    api: Annotated[bool, typer.Option("--api", help="Add a FastAPI endpoint.")] = False,
    docker: Annotated[
        bool, typer.Option("--docker", help="Add a Docker image that serves the API.")
    ] = False,
    notebook: Annotated[
        bool, typer.Option("--notebook", help="Add a starter 01-eda.ipynb.")
    ] = False,
    tracking: Annotated[
        Tracking | None, typer.Option("--tracking", help="Record experiments in this tool.")
    ] = None,
    provider: Annotated[
        str | None,
        typer.Option(
            "--provider", help="Which LLM: " + ", ".join(provider.slug for provider in PROVIDERS)
        ),
    ] = None,
    vector_store: Annotated[
        VectorStore | None, typer.Option("--vector-store", help="llm-app: where RAG keeps chunks.")
    ] = None,
    target: Annotated[
        Target | None, typer.Option("--target", help="tabular: what it predicts.")
    ] = None,
    torch_build: Annotated[
        TorchBuild | None,
        typer.Option("--torch", help="PyTorch for the CPU or an NVIDIA GPU (cuda)."),
    ] = None,
    dry_run: _DryRun = False,
    force: Annotated[bool, typer.Option("--force", help="Overwrite existing files.")] = False,
    install: _Install = True,
) -> None:
    """Scaffold a project: structure, typed empty functions, configs and tooling."""
    flags = {
        "rag": rag,
        "hybrid-search": hybrid_search,
        "agent": agent,
        "mcp-server": mcp_server,
        "mcp-client": mcp_client,
        "guardrails": guardrails,
        "agent-sdk": agent_sdk,
        "api": api,
        "docker": docker,
        "notebook": notebook,
    }
    request = InitRequest(
        name=name,
        type_slug=project_type,
        take_defaults=take_defaults,
        option_keys=frozenset(key for key, is_ticked in flags.items() if is_ticked),
        target=target,
        provider_slug=provider,
        vector_store=vector_store,
        framework=framework,
        tracing=tracing,
        tracking=tracking,
        torch_build=torch_build,
        dry_run=dry_run,
        force=force,
        install=install,
    )
    _run(lambda: run_init(request))


@app.command("types")
def list_types() -> None:
    """List the project types."""
    area = None
    for project_type in PROJECT_TYPES:
        if project_type.area != area:
            area = project_type.area
            console.print(f"[bold]{area}[/]")
        console.print(f"  {project_type.slug:<24} {project_type.summary}", highlight=False)


@create_app.command("model")
def create_model(
    name: Annotated[str, typer.Argument(help="Such as efficientnet_b0, or an LLM's own ID.")],
    project: _ProjectFolder = Path("."),
    dry_run: _DryRun = False,
) -> None:
    """A model: an item in the YAML config and an empty builder in model.py."""
    request = CreateModelRequest(name=name, project_root=project, dry_run=dry_run)
    _run(lambda: run_create_model(request))


@create_app.command("rag")
def create_rag(
    vector_store: Annotated[
        VectorStore, typer.Option("--vector-store", help="Where the chunks are kept.")
    ] = VectorStore.QDRANT,
    project: _ProjectFolder = Path("."),
    dry_run: _DryRun = False,
    install: _Install = True,
) -> None:
    """RAG for an llm-app: ingest.py, retrieval.py, a prompt and their settings."""
    _create_option("rag", project, dry_run, install, vector_store=vector_store)


@create_app.command("agent")
def create_agent(
    framework: Annotated[
        AgentFramework, typer.Option("--framework", help="Your own loop, or LangGraph.")
    ] = AgentFramework.NONE,
    project: _ProjectFolder = Path("."),
    dry_run: _DryRun = False,
    install: _Install = True,
) -> None:
    """An agent for an llm-app: tools.py, agent.py, a prompt and its settings."""
    _create_option("agent", project, dry_run, install, framework=framework)


@create_app.command("hybrid-search")
def create_hybrid_search(
    project: _ProjectFolder = Path("."), dry_run: _DryRun = False, install: _Install = True
) -> None:
    """Better RAG search: keywords, merged results and a reranker. Adds RAG when missing."""
    _create_option("hybrid-search", project, dry_run, install)


@create_app.command("mcp-server")
def create_mcp_server(
    project: _ProjectFolder = Path("."), dry_run: _DryRun = False, install: _Install = True
) -> None:
    """Offer your tools to other AI apps: mcp_server.py. Adds the agent when missing."""
    _create_option("mcp-server", project, dry_run, install)


@create_app.command("mcp-client")
def create_mcp_client(
    project: _ProjectFolder = Path("."), dry_run: _DryRun = False, install: _Install = True
) -> None:
    """Use other servers' tools: mcp_client.py. Adds the agent when missing."""
    _create_option("mcp-client", project, dry_run, install)


@create_app.command("guardrails")
def create_guardrails(
    project: _ProjectFolder = Path("."), dry_run: _DryRun = False, install: _Install = True
) -> None:
    """Checks for messages and answers, and attacks that test them."""
    _create_option("guardrails", project, dry_run, install)


@create_app.command("tracing")
def create_tracing(
    tool: Annotated[Tracing, typer.Option("--tool", help="langfuse or phoenix.")] = (
        Tracing.LANGFUSE
    ),
    project: _ProjectFolder = Path("."),
    dry_run: _DryRun = False,
    install: _Install = True,
) -> None:
    """Record every step of an llm-app, with its time and cost: tracing.py."""
    _create_option("tracing", project, dry_run, install, tracing=tool)


@create_app.command("agent-sdk")
def create_agent_sdk(
    project: _ProjectFolder = Path("."), dry_run: _DryRun = False, install: _Install = True
) -> None:
    """The same agent on the Claude Agent SDK, for an agent-harness."""
    _create_option("agent-sdk", project, dry_run, install)


@create_app.command("api")
def create_api(
    project: _ProjectFolder = Path("."), dry_run: _DryRun = False, install: _Install = True
) -> None:
    """A FastAPI endpoint: api.py and `make serve`."""
    _create_option("api", project, dry_run, install)


@create_app.command("docker")
def create_docker(
    project: _ProjectFolder = Path("."), dry_run: _DryRun = False, install: _Install = True
) -> None:
    """A Docker image that serves the API, which is added when missing."""
    _create_option("docker", project, dry_run, install)


@create_app.command("tracking")
def create_tracking(
    tool: Annotated[Tracking, typer.Option("--tool", help="mlflow or wandb.")] = Tracking.MLFLOW,
    project: _ProjectFolder = Path("."),
    dry_run: _DryRun = False,
    install: _Install = True,
) -> None:
    """Experiment tracking: tracking.py for MLflow or Weights & Biases."""
    _create_option("tracking", project, dry_run, install, tracking=tool)


@create_app.command("notebook")
def create_notebook(
    project: _ProjectFolder = Path("."), dry_run: _DryRun = False, install: _Install = True
) -> None:
    """A starter notebook: notebooks/01-eda.ipynb."""
    _create_option("notebook", project, dry_run, install)


@app.command()
def update(
    name: Annotated[
        str | None, typer.Argument(help="A file or a group; leave out for all. See --list.")
    ] = None,
    show_list: Annotated[bool, typer.Option("--list", help="List every file and group.")] = False,
    show_diff: Annotated[
        bool, typer.Option("--diff", help="Show what would change; write nothing.")
    ] = False,
    dry_run: _DryRun = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="Also replace edited tooling files. Your code is kept."),
    ] = False,
    project: _ProjectFolder = Path("."),
) -> None:
    """Refresh generated files you have not edited. Never touches code you wrote."""
    request = UpdateRequest(
        name=name,
        project_root=project,
        show_list=show_list,
        show_diff=show_diff,
        dry_run=dry_run,
        force=force,
    )
    _run(lambda: run_update(request))


@app.command()
def doctor(
    fix: Annotated[
        bool, typer.Option("--fix", help="Repair what needs no decision, then check again.")
    ] = False,
    project: _ProjectFolder = Path("."),
) -> None:
    """Check the project: files, YAML config, .env, packages and uv.lock."""
    _run(lambda: run_doctor(DoctorRequest(project_root=project, fix=fix)))


@release_app.callback()
def _release() -> None:
    """Release the project: raise its version."""


@release_app.command("bump")
def release_bump(
    part: Annotated[VersionPart, typer.Argument(help="The part of the version to raise.")],
    changelog: Annotated[
        bool, typer.Option("--changelog", help="Add an entry for the version to CHANGELOG.md.")
    ] = False,
    project: _ProjectFolder = Path("."),
) -> None:
    """Raise the version in pyproject.toml; never commits or tags."""
    request = ReleaseBumpRequest(part=part, project_root=project, changelog=changelog)
    _run(lambda: run_release_bump(request))


def main() -> None:
    """The `moarch-ai` console script."""
    make_output_safe()
    app()


def _create_option(
    key: str,
    project: Path,
    dry_run: bool,
    install: bool,
    *,
    tracking: Tracking = Tracking.NONE,
    tracing: Tracing = Tracing.NONE,
    framework: AgentFramework = AgentFramework.NONE,
    vector_store: VectorStore | None = None,
) -> None:
    request = CreateOptionRequest(
        key=key,
        project_root=project,
        dry_run=dry_run,
        install=install,
        tracking=tracking,
        tracing=tracing,
        framework=framework,
        vector_store=vector_store,
    )
    _run(lambda: run_create_option(request))


def _run(command: Callable[[], None]) -> None:
    """Runs [command], turning an expected failure into a message and exit code 1."""
    try:
        command()
    except _EXPECTED_ERRORS as error:
        error_console.print(f"{FAILED} {escape(str(error))}")
        raise typer.Exit(code=1) from error
    except WizardCancelledError:
        error_console.print("Cancelled; nothing was written.")
        raise typer.Exit(code=1) from None

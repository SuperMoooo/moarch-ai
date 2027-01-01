"""The commands, run without installing packages."""

from pathlib import Path

import pytest
import yaml
from projects import every_option_of, options_with
from typer.testing import CliRunner

from moarch_ai.cli import app
from moarch_ai.manifest import ProjectManifest
from moarch_ai.project_types import LLM_APP, PROJECT_TYPES, TYPES_BY_SLUG
from moarch_ai.scaffold import render_project

runner = CliRunner()


def _invoke(*arguments: str, exit_code: int = 0) -> str:
    result = runner.invoke(app, list(arguments))
    assert result.exit_code == exit_code, result.output
    return " ".join(result.output.split())


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _init(folder: Path, project_type: str, *flags: str) -> Path:
    _invoke("init", "demo-project", "--type", project_type, "--all", "--no-install", *flags)
    return folder / "demo-project"


@pytest.mark.parametrize("flag", ["-h", "--help"])
@pytest.mark.parametrize(
    "command",
    [
        [],
        ["init"],
        ["types"],
        ["create"],
        ["create", "model"],
        ["create", "rag"],
        ["update"],
        ["doctor"],
        ["release", "bump"],
    ],
)
def test_every_command_answers_to_both_help_flags(command: list[str], flag: str) -> None:
    assert "Usage:" in _invoke(*command, flag)


def test_types_lists_every_project_type() -> None:
    output = _invoke("types")
    assert all(project_type.slug in output for project_type in PROJECT_TYPES)


def test_init_writes_the_project_and_its_manifest(folder: Path) -> None:
    project = _init(folder, "image-classification")
    config = yaml.safe_load((project / "configs/train.yaml").read_text(encoding="utf-8"))
    assert [model["name"] for model in config["models"]] == ["resnet18", "convnext_tiny"]
    assert "raise NotImplementedError" in (project / "demoproject/train.py").read_text("utf-8")
    assert not (project / "tests").exists()
    assert ProjectManifest.load(project).options.type.slug == "image-classification"


def test_dry_run_writes_nothing(folder: Path) -> None:
    output = _invoke("init", "demo-project", "-t", "tabular", "--all", "--dry-run")
    assert "+ demoproject/train.py" in output
    assert not (folder / "demo-project").exists()


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["init", "demo", "--all"], "--type"),
        (["init", "demo", "-t", "nope", "--all"], "No project type 'nope'"),
        (["init", "torch", "-t", "tabular", "--all"], "already exists"),
        (["init", "demo", "-t", "tabular", "--all", "--provider", "claude"], "only for"),
        (["init", "demo", "-t", "tabular", "--all", "--rag"], "cannot have: rag"),
        (["init", "demo", "-t", "llm-app", "--all", "--target", "numbers"], "only for"),
        (["init", "demo", "-t", "mcp-server", "--all", "--api"], "cannot have: api"),
        (["init", "demo", "-t", "tabular", "--all", "--framework", "langgraph"], "only for"),
        (["init", "demo", "-t", "tabular", "--all", "--tracing", "phoenix"], "only for"),
        (["create", "api"], "not a moarch-ai project"),
        (["doctor"], "not a moarch-ai project"),
    ],
)
def test_a_wrong_call_is_explained_and_writes_nothing(
    folder: Path, arguments: list[str], message: str
) -> None:
    assert message in _invoke(*arguments, exit_code=1)
    assert list(folder.iterdir()) == []


def test_init_keeps_files_that_are_already_there(folder: Path) -> None:
    (folder / "README.md").write_text("mine", encoding="utf-8")
    (folder / "pyproject.toml").write_text('[project]\nname = "my-leaf"\n', encoding="utf-8")
    flags = ["--type", "tabular", "--all", "--no-install"]
    assert "README.md" in _invoke("init", *flags, exit_code=1)
    assert (folder / "README.md").read_text(encoding="utf-8") == "mine"
    assert not (folder / "myleaf").exists()


@pytest.mark.parametrize(
    "order",
    [
        ("rag", "hybrid-search", "agent", "mcp-client", "mcp-server", "guardrails", "tracing"),
        ("tracing", "guardrails", "mcp-server", "mcp-client", "hybrid-search"),
    ],
)
def test_options_added_later_end_like_ones_ticked_at_init(
    folder: Path, order: tuple[str, ...]
) -> None:
    project = _init(folder, "llm-app")
    for option in (*order, "tracking", "docker", "notebook"):
        _invoke("create", option, "--no-install", "-p", str(project))

    expected = render_project(options_with(LLM_APP, every_option_of(LLM_APP)))
    for path, file in expected.items():
        written = (project / path).read_text(encoding="utf-8")
        assert sorted(written.splitlines()) == sorted(file.content.splitlines()), path


def test_create_shows_what_it_could_not_add_to_an_edited_file(folder: Path) -> None:
    project = _init(folder, "llm-app")
    llm = project / "demoproject/llm.py"
    llm.write_text("# mine\n", encoding="utf-8")
    output = _invoke("create", "agent", "--no-install", "-p", str(project))
    assert "You edited demoproject/llm.py" in output
    assert "+def ask_with_tools(" in output
    assert llm.read_text(encoding="utf-8") == "# mine\n"


@pytest.mark.parametrize(
    ("command", "choice", "package"),
    [
        (["agent", "--framework", "langgraph"], "framework: langgraph", '"langgraph"'),
        (["tracing", "--tool", "phoenix"], "tracing: phoenix", '"arize-phoenix-otel"'),
        (["rag", "--vector-store", "chroma"], "vector_store: chroma", '"chromadb"'),
    ],
)
def test_create_records_the_library_that_was_chosen(
    folder: Path, command: list[str], choice: str, package: str
) -> None:
    project = _init(folder, "llm-app")
    _invoke("create", *command, "--no-install", "-p", str(project))
    assert choice in (project / ".moarch-ai.yaml").read_text(encoding="utf-8")
    assert package in (project / "pyproject.toml").read_text(encoding="utf-8")


def test_an_agent_harness_can_add_the_sdk_version(folder: Path) -> None:
    project = _init(folder, "agent-harness", "--provider", "openai")
    _invoke("create", "agent-sdk", "--no-install", "-p", str(project))
    assert (project / "sdk_version/agent_sdk.py").exists()
    assert "ANTHROPIC_API_KEY=" in (project / ".env.example").read_text(encoding="utf-8")


def test_a_project_from_before_frameworks_can_still_be_read(folder: Path) -> None:
    project = _init(folder, "llm-app", "--agent")
    manifest = project / ".moarch-ai.yaml"
    text = manifest.read_text(encoding="utf-8")
    manifest.write_text(
        text.replace("framework: none\n", "").replace("tracing: none\n", ""), encoding="utf-8"
    )
    _invoke("create", "mcp-server", "--no-install", "-p", str(project))
    assert ProjectManifest.load(project).options.has("mcp-server")


def test_create_model_adds_a_yaml_item_and_an_empty_builder(folder: Path) -> None:
    project = _init(folder, "image-classification")
    model_file = project / "demoproject/model.py"
    edited = model_file.read_text(encoding="utf-8").replace(
        "raise NotImplementedError", "return nn.Identity()", 1
    )
    model_file.write_text(edited, encoding="utf-8")

    _invoke("create", "model", "efficientnet-b0", "-p", str(project))

    config = yaml.safe_load((project / "configs/train.yaml").read_text(encoding="utf-8"))
    assert config["models"][2]["name"] == "efficientnet_b0"
    assert config["models"][2].keys() == config["models"][0].keys()
    source = model_file.read_text(encoding="utf-8")
    assert "return nn.Identity()" in source
    assert "def build_efficientnet_b0(" in source
    assert "already lists" in _invoke(
        "create", "model", "efficientnet_b0", "-p", str(project), exit_code=1
    )


def test_create_model_keeps_an_llm_id_as_written(folder: Path) -> None:
    project = _init(folder, "llm-app", "--provider", "ollama")
    _invoke("create", "model", "llama3.2:3b", "-p", str(project))
    config = yaml.safe_load((project / "configs/app.yaml").read_text(encoding="utf-8"))
    assert config["models"][2]["name"] == "llama3.2:3b"


def test_a_lost_anchor_stops_create_before_anything_is_written(folder: Path) -> None:
    project = _init(folder, "llm-app")
    config = project / "configs/app.yaml"
    config.write_text(
        config.read_text(encoding="utf-8").replace("# moarch:settings\n", ""), encoding="utf-8"
    )
    output = _invoke("create", "rag", "--no-install", "-p", str(project), exit_code=1)
    assert "moarch:settings" in output
    assert not (project / "demoproject/ingest.py").exists()
    assert not ProjectManifest.load(project).options.has("rag")


def test_create_rag_is_refused_outside_an_llm_app(folder: Path) -> None:
    project = _init(folder, "tabular")
    assert "cannot have: rag" in _invoke("create", "rag", "-p", str(project), exit_code=1)


def test_a_project_from_a_newer_version_is_left_alone(folder: Path) -> None:
    project = _init(folder, "tabular")
    manifest = project / ".moarch-ai.yaml"
    text = manifest.read_text(encoding="utf-8")
    version = ProjectManifest.load(project).version
    manifest.write_text(
        text.replace(f"version: {version}", "version: 99.0.0", 1).replace(
            "type: tabular", "type: from-the-future"
        ),
        encoding="utf-8",
    )
    assert "uv tool upgrade" in _invoke("create", "api", "-p", str(project), exit_code=1)


def test_every_type_can_be_read_back_from_its_manifest(folder: Path) -> None:
    for slug in TYPES_BY_SLUG:
        _invoke("init", f"demo-{slug}", "-t", slug, "--all", "--no-install")
        options = ProjectManifest.load(folder / f"demo-{slug}").options
        assert options.type.slug == slug

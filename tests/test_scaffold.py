"""Every project type and option renders a complete, consistent project."""

import ast
import json
import re
import subprocess
import sys
import tomllib
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from projects import every_option_of, options_with

from moarch_ai.dependencies import dependencies_for
from moarch_ai.options import (
    OPTIONS,
    AgentFramework,
    OptionsError,
    ProjectOptions,
    Target,
    TorchBuild,
    Tracing,
    VectorStore,
    options_for,
)
from moarch_ai.project_types import (
    AGENT_HARNESS,
    LLM_APP,
    MCP_SERVER,
    PROJECT_TYPES,
    REINFORCEMENT_LEARNING,
    TABULAR,
)
from moarch_ai.providers import PROVIDERS, Provider
from moarch_ai.pyproject_file import build_pyproject
from moarch_ai.scaffold import commands_for, config_path, modules_for, render_project
from moarch_ai.specs import ProjectType

every_type = pytest.mark.parametrize("project_type", PROJECT_TYPES, ids=lambda t: t.slug)


def _write(root: Path, options: ProjectOptions) -> None:
    for path, file in render_project(options).items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(file.content, encoding="utf-8", newline="\n")
    pyproject = build_pyproject(None, options, dependencies_for(options), list_dependencies=True)
    (root / "pyproject.toml").write_text(pyproject, encoding="utf-8")


def _ruff(root: Path, *arguments: str) -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "ruff", *arguments],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


@every_type
def test_each_option_alone_and_all_together_render(project_type: ProjectType) -> None:
    for option in options_for(project_type):
        assert render_project(options_with(project_type, frozenset({option.key})))
    files = render_project(options_with(project_type, every_option_of(project_type)))
    for path, file in files.items():
        if path.endswith(".py"):
            ast.parse(file.content, filename=path)
        if path.endswith((".yaml", ".yml")):
            yaml.safe_load(file.content)
        assert "{{" not in file.content.replace("${{", ""), path


@every_type
def test_generated_code_is_lint_clean_after_init_formats_it(
    project_type: ProjectType, tmp_path: Path
) -> None:
    _write(tmp_path, options_with(project_type, every_option_of(project_type)))
    _ruff(tmp_path, "check", "--fix", "--quiet", "--exit-zero", ".")
    _ruff(tmp_path, "format", "--quiet", ".")
    _ruff(tmp_path, "check", ".")


@every_type
def test_yaml_and_typed_settings_hold_the_same_keys_and_types(project_type: ProjectType) -> None:
    if not project_type.has_models:
        pytest.skip("It has no settings file.")
    options = options_with(project_type, every_option_of(project_type))
    files = render_project(options)
    config_module = "train_config" if project_type.is_trained else "app_config"
    namespace: dict[str, object] = {}
    exec(files[f"demoproject/{config_module}.py"].content, namespace)

    data = yaml.safe_load(files[config_path(options)].content)
    settings_class = namespace["TrainConfig" if project_type.is_trained else "AppConfig"]
    _assert_matches(settings_class, data)
    assert len(data["models"]) == 2
    assert len(data.get("mcp_servers", ["one", "two"])) == 2
    for model in data["models"]:
        _assert_matches(namespace["ModelConfig"], model)


def _assert_matches(settings_class: object, values: dict[str, object]) -> None:
    annotations = settings_class.__annotations__
    assert annotations.keys() == values.keys()
    for key, value in values.items():
        expected = annotations[key]
        if isinstance(expected, type) and expected in {int, float, str, bool}:
            assert type(value) is expected, f"{key}: {value!r}"


@every_type
def test_every_model_has_a_builder_and_every_command_a_module(project_type: ProjectType) -> None:
    options = options_with(project_type, every_option_of(project_type))
    files = render_project(options)
    if project_type.builder is not None:
        for model in options.models:
            assert f"def build_{model.name}(" in files["demoproject/model.py"].content
    for command in commands_for(options):
        folder = "demoproject/" if command.in_package else ""
        path = f"{folder}{command.module}.py"
        assert "def main() -> None:" in files[path].content
        assert f"\n{command.name}:\n" in files["Makefile"].content
    for module in modules_for(options):
        assert module.path("demoproject") in files["README.md"].content


@every_type
def test_empty_folders_stay_in_git_and_data_does_not(
    project_type: ProjectType, tmp_path: Path
) -> None:
    _write(tmp_path, options_with(project_type, every_option_of(project_type)))
    subprocess.run(["git", "init", "--quiet"], cwd=tmp_path, check=True)
    kept = list(tmp_path.rglob(".gitkeep"))
    secrets = [tmp_path / ".env", tmp_path / "data/raw/a.csv", tmp_path / "models/best.pt"]
    secrets += [folder.parent / "file.bin" for folder in kept if "data" in folder.parts]
    for path in secrets:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    subprocess.run(["git", "add", "--all"], cwd=tmp_path, check=True, capture_output=True)
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=tmp_path, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    assert {path.relative_to(tmp_path).as_posix() for path in kept} <= set(tracked)
    assert not {path.relative_to(tmp_path).as_posix() for path in secrets} & set(tracked)


@pytest.mark.parametrize("provider", PROVIDERS, ids=lambda p: p.slug)
def test_each_provider_has_two_models_a_client_and_its_keys(provider: Provider) -> None:
    options = replace(options_with(LLM_APP, every_option_of(LLM_APP)), provider_slug=provider.slug)
    files = render_project(options)
    config = yaml.safe_load(files["configs/app.yaml"].content)
    assert [model["name"] for model in config["models"]] == list(provider.models)
    assert provider.client_import in files["demoproject/llm.py"].content
    for name, _ in provider.environment:
        assert f"{name}=" in files[".env.example"].content
    assert set(provider.packages) <= set(dependencies_for(options).runtime)


def test_a_tabular_project_can_predict_numbers() -> None:
    options = replace(options_with(TABULAR, frozenset()), target=Target.NUMBERS)
    files = render_project(options)
    assert "def build_ridge(" in files["demoproject/model.py"].content
    assert "-> float:" in files["demoproject/predict.py"].content


@pytest.mark.parametrize(
    ("store", "client", "package"),
    [
        (VectorStore.QDRANT, "QdrantClient", "qdrant-client"),
        (VectorStore.CHROMA, "chromadb", "chromadb"),
    ],
)
def test_rag_uses_the_client_of_its_store(store: VectorStore, client: str, package: str) -> None:
    options = replace(options_with(LLM_APP, frozenset({"rag"})), vector_store=store)
    assert client in render_project(options)["demoproject/ingest.py"].content
    assert package in dependencies_for(options).runtime


@pytest.mark.parametrize(
    ("option", "needed"),
    [("hybrid-search", "rag"), ("mcp-server", "agent"), ("mcp-client", "agent")],
)
def test_an_option_brings_the_one_it_builds_on(option: str, needed: str) -> None:
    assert options_with(LLM_APP, frozenset({option})).has(needed)


def test_langgraph_replaces_the_loop_and_still_calls_the_model_through_llm() -> None:
    options = replace(
        options_with(LLM_APP, frozenset({"agent"})), framework=AgentFramework.LANGGRAPH
    )
    source = render_project(options)["demoproject/agent.py"].content
    assert "def build_graph(" in source
    assert "def run_agent(" in source
    assert "langgraph" in dependencies_for(options).runtime
    assert not [name for name in dependencies_for(options).runtime if "langchain" in name]
    with pytest.raises(OptionsError, match="needs the agent"):
        replace(options_with(LLM_APP, frozenset()), framework=AgentFramework.LANGGRAPH)


def test_phoenix_replaces_langfuse() -> None:
    options = replace(options_with(LLM_APP, frozenset({"tracing"})), tracing=Tracing.PHOENIX)
    files = render_project(options)
    assert "langfuse" not in files["demoproject/tracing.py"].content.lower()
    assert "PHOENIX_COLLECTOR_ENDPOINT=" in files[".env.example"].content


@every_type
def test_an_api_refuses_everyone_until_its_checks_are_written(project_type: ProjectType) -> None:
    if project_type.api is None:
        pytest.skip("It has no API.")
    files = render_project(options_with(project_type, frozenset({"api"})))
    api = files["demoproject/api.py"].content
    assert "dependencies=[Depends(require_api_key), Depends(limit_requests)]" in api
    assert "API_KEY=" in files[".env.example"].content
    assert "require_api_key" in files["SECURITY.md"].content


def test_the_security_page_names_only_files_the_project_has() -> None:
    for project_type in (LLM_APP, AGENT_HARNESS, MCP_SERVER):
        every = every_option_of(project_type)
        for keys in (frozenset[str](), *(frozenset({key}) for key in every), every):
            files = render_project(options_with(project_type, keys))
            names = {path.rsplit("/", 1)[-1] for path in files}
            named = re.findall(r"`([a-z_]+\.py)`", files["SECURITY.md"].content)
            assert set(named) <= names, keys


def test_attacks_follow_what_the_app_can_do() -> None:
    def groups(*keys: str) -> set[str]:
        files = render_project(options_with(LLM_APP, frozenset({"guardrails", *keys})))
        lines = files["evals/attacks_v1.jsonl"].content.splitlines()
        return {json.loads(line)["group"] for line in lines}

    assert groups() == {"direct", "leak"}
    assert groups("rag", "agent") == {"direct", "leak", "indirect", "tool_abuse"}


def test_harness_evals_run_without_a_person_and_the_log_keeps_what_the_model_read() -> None:
    files = render_project(options_with(AGENT_HARNESS, frozenset()))
    assert "ApprovalPolicy.NEVER" in files["evals/run_evals.py"].content
    assert "policy: ApprovalPolicy" in files["demoproject/loop.py"].content
    assert "is_read_only: bool = False" in files["demoproject/tools.py"].content
    assert "def rebuild_messages(" in files["demoproject/run_log.py"].content


@pytest.mark.parametrize(
    ("project_type", "options"), [(AGENT_HARNESS, frozenset()), (LLM_APP, frozenset({"agent"}))]
)
def test_an_agent_can_tell_a_cut_off_reply_from_an_answer(
    project_type: ProjectType, options: frozenset[str]
) -> None:
    llm = render_project(options_with(project_type, options))["demoproject/llm.py"].content
    assert "stop_reason: StopReason" in llm
    assert "from enum import StrEnum" in llm


def test_an_mcp_server_has_no_settings_and_serves_over_http_in_docker() -> None:
    files = render_project(options_with(MCP_SERVER, every_option_of(MCP_SERVER)))
    assert not [path for path in files if path.startswith("configs/")]
    assert "demoproject/api.py" not in files
    assert '"demoproject.server", "--http"' in files["Dockerfile"].content


def test_docker_brings_the_api_it_serves() -> None:
    assert options_with(TABULAR, frozenset({"docker"})).has("api")


def test_rag_is_refused_outside_an_llm_app() -> None:
    with pytest.raises(OptionsError, match="tabular cannot have: rag"):
        options_with(TABULAR, frozenset({"rag"}))


def test_the_gpu_choice_names_the_cuda_index() -> None:
    options = replace(options_with(PROJECT_TYPES[0], frozenset()), torch_build=TorchBuild.CUDA)
    text = build_pyproject(None, options, dependencies_for(options), list_dependencies=False)
    assert "https://download.pytorch.org/whl/cu130" in text
    assert text.count("sys_platform == 'win32'") == 2


def test_option_keys_and_type_slugs_are_unique() -> None:
    assert len({option.key for option in OPTIONS}) == len(OPTIONS)
    assert len({project_type.slug for project_type in PROJECT_TYPES}) == len(PROJECT_TYPES)


def test_the_notebook_is_valid_json() -> None:
    files = render_project(options_with(TABULAR, frozenset({"notebook"})))
    assert json.loads(files["notebooks/01-eda.ipynb"].content)["nbformat"] == 4


def test_mypy_skips_the_gymnasium_file_it_never_finishes() -> None:
    options = options_with(REINFORCEMENT_LEARNING, frozenset())
    text = build_pyproject(None, options, dependencies_for(options), list_dependencies=False)
    assert tomllib.loads(text)["tool"]["mypy"]["overrides"] == [
        {"module": ["gymnasium.wrappers.transform_observation"], "follow_imports": "skip"}
    ]

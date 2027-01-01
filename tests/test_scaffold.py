"""Every project type and option renders a complete, consistent project."""

import ast
import json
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
    OptionsError,
    ProjectOptions,
    Target,
    TorchBuild,
    VectorStore,
    options_for,
)
from moarch_ai.project_types import (
    LLM_APP,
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
    options = options_with(project_type, every_option_of(project_type))
    files = render_project(options)
    config_module = "train_config" if project_type.is_trained else "app_config"
    namespace: dict[str, object] = {}
    exec(files[f"demoproject/{config_module}.py"].content, namespace)

    data = yaml.safe_load(files[config_path(options)].content)
    settings_class = namespace["TrainConfig" if project_type.is_trained else "AppConfig"]
    _assert_matches(settings_class, data)
    assert len(data["models"]) == 2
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


def test_rag_with_qdrant_uses_its_client() -> None:
    options = replace(options_with(LLM_APP, frozenset({"rag"})), vector_store=VectorStore.QDRANT)
    assert "QdrantClient" in render_project(options)["demoproject/ingest.py"].content
    assert "qdrant-client" in dependencies_for(options).runtime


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
    assert len({project_type.slug for project_type in PROJECT_TYPES}) == 17


def test_the_notebook_is_valid_json() -> None:
    files = render_project(options_with(TABULAR, frozenset({"notebook"})))
    assert json.loads(files["notebooks/01-eda.ipynb"].content)["nbformat"] == 4


def test_mypy_skips_the_gymnasium_file_it_never_finishes() -> None:
    options = options_with(REINFORCEMENT_LEARNING, frozenset())
    text = build_pyproject(None, options, dependencies_for(options), list_dependencies=False)
    assert tomllib.loads(text)["tool"]["mypy"]["overrides"] == [
        {"module": ["gymnasium.wrappers.transform_observation"], "follow_imports": "skip"}
    ]

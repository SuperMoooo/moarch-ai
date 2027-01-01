"""Installs real projects and runs their own checks. Slow, needs network: `-m scaffold`."""

import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from moarch_ai.cli import app
from moarch_ai.options import options_for
from moarch_ai.project_types import PROJECT_TYPES, TYPES_BY_SLUG

pytestmark = pytest.mark.scaffold
runner = CliRunner()


def _invoke(*arguments: str, exit_code: int = 0) -> str:
    result = runner.invoke(app, list(arguments))
    assert result.exit_code == exit_code, result.output
    return result.output


def _python(project: Path, *arguments: str) -> None:
    completed = subprocess.run(
        ["uv", "run", "python", "-m", *arguments],
        cwd=project,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


@pytest.mark.parametrize("slug", [project_type.slug for project_type in PROJECT_TYPES])
def test_a_real_project_passes_its_own_checks(
    slug: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _invoke("init", "demo-project", "--type", slug, "--all", *_every_flag_of(slug))
    _assert_passes_its_own_checks(tmp_path / "demo-project")


@pytest.mark.parametrize(
    "flags",
    [
        pytest.param(
            (
                *("--provider", "openai", "--vector-store", "chroma"),
                *("--framework", "langgraph", "--tracing", "phoenix"),
                *("--hybrid-search", "--mcp-client"),
            ),
            id="llm-app-on-langgraph",
        ),
        pytest.param(("--provider", "gemini", "--agent"), id="llm-app-on-gemini"),
        pytest.param(("--provider", "ollama", "--agent"), id="llm-app-on-ollama"),
        pytest.param(("--provider", "huggingface", "--agent"), id="llm-app-on-huggingface"),
    ],
)
def test_the_other_choices_pass_their_own_checks(
    flags: tuple[str, ...], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _invoke("init", "demo-project", "--type", "llm-app", "--all", *flags)
    _assert_passes_its_own_checks(tmp_path / "demo-project")


def _every_flag_of(slug: str) -> list[str]:
    choices = {"tracing": "langfuse", "tracking": "mlflow"}
    flags: list[str] = []
    for option in options_for(TYPES_BY_SLUG[slug]):
        if option.is_default:
            continue
        flags.append(f"--{option.key}")
        if option.key in choices:
            flags.append(choices[option.key])
    return flags


def _assert_passes_its_own_checks(project: Path) -> None:
    _python(project, "ruff", "format", "--check", ".")
    _python(project, "ruff", "check", ".")
    _python(project, "mypy")
    assert "healthy" in _invoke("doctor", "-p", str(project))


def test_a_project_grows_and_updates_without_losing_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _invoke("init", "demo-project", "--type", "tabular", "--all")
    project = tmp_path / "demo-project"
    at_project = ("-p", str(project))
    assert "Wrote" not in _invoke("update", *at_project)

    train = project / "demoproject/train.py"
    train.write_text("# my own work\n", encoding="utf-8")
    _invoke("create", "api", *at_project)
    _invoke("create", "model", "random_forest", *at_project)
    _invoke("update", "--force", *at_project)
    assert train.read_text(encoding="utf-8") == "# my own work\n"
    assert "make serve" in (project / "README.md").read_text(encoding="utf-8")

    (project / "Makefile").unlink()
    (project / "uv.lock").unlink()
    _invoke("doctor", *at_project, exit_code=1)
    assert "healthy" in _invoke("doctor", "--fix", *at_project)
    assert "Wrote" not in _invoke("update", *at_project)

    _invoke("release", "bump", "minor", "--changelog", *at_project)
    assert "## 0.2.0" in (project / "CHANGELOG.md").read_text(encoding="utf-8")

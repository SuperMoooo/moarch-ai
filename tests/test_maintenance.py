"""`update`, `doctor` and `release bump`, with uv and ruff replaced. Real runs: `-m scaffold`."""

import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from moarch_ai import doctor_command, release_command, update_command
from moarch_ai.cli import app
from moarch_ai.manifest import ProjectManifest
from moarch_ai.scaffold import GeneratedFile

runner = CliRunner()


def _invoke(*arguments: str, exit_code: int = 0) -> str:
    result = runner.invoke(app, list(arguments))
    assert result.exit_code == exit_code, result.output
    return " ".join(result.output.split())


def _unformatted(root: Path, files: dict[str, GeneratedFile]) -> dict[str, str]:
    return {path: file.content for path, file in files.items()}


def _fake_uv(command: list[str], *, cwd: Path) -> str:
    if command[:2] == ["uv", "lock"]:
        (cwd / "uv.lock").touch()
    if command[:3] == ["uv", "version", "--bump"]:
        pyproject = cwd / "pyproject.toml"
        text = pyproject.read_text(encoding="utf-8")
        pyproject.write_text(text.replace('"0.1.0"', '"0.2.0"'), encoding="utf-8")
    return ""


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for module in (doctor_command, update_command):
        monkeypatch.setattr(module, "format_like_the_project", _unformatted)
    for module in (doctor_command, release_command):
        monkeypatch.setattr(module, "run", _fake_uv)
    monkeypatch.setattr(doctor_command, "find_tool", lambda name: name)
    monkeypatch.chdir(tmp_path)
    _invoke("init", "demo-project", "-t", "llm-app", "--all", "--no-install")
    monkeypatch.chdir(tmp_path / "demo-project")
    return tmp_path / "demo-project"


def _pretend_an_older_version_wrote(project: Path, path: str) -> None:
    """Leaves [path] untouched since a template that has changed since."""
    (project / path).write_text("# an older template\n", encoding="utf-8")
    manifest = ProjectManifest.load_writable(project)
    manifest.record({path: "# an older template\n"})
    manifest.save(project)


def _edit_after_an_older_version_wrote(project: Path, path: str) -> None:
    _pretend_an_older_version_wrote(project, path)
    (project / path).write_text("# mine\n", encoding="utf-8")


def _save_in_git(project: Path) -> None:
    identity = ["-c", "user.name=Test", "-c", "user.email=test@example.com"]
    for command in (["add", "-A"], [*identity, "commit", "-qm", "work"]):
        subprocess.run(["git", *command], cwd=project, check=True, capture_output=True)


def test_update_refreshes_a_file_nobody_edited(project: Path) -> None:
    fresh = (project / "Makefile").read_text(encoding="utf-8")
    _pretend_an_older_version_wrote(project, "Makefile")
    assert "Would write (1) Makefile" in _invoke("update", "--dry-run")
    assert "-# an older template" in _invoke("update", "--diff")
    assert "Wrote (1) Makefile" in _invoke("update")
    assert (project / "Makefile").read_text(encoding="utf-8") == fresh
    assert "Wrote" not in _invoke("update")


@pytest.mark.parametrize("path", ["demoproject/llm.py", "configs/app.yaml"])
def test_update_never_replaces_the_owners_work(project: Path, path: str) -> None:
    _edit_after_an_older_version_wrote(project, path)
    assert f"Yours, kept (1) {path}" in _invoke("update", "--force")
    assert (project / path).read_text(encoding="utf-8") == "# mine\n"


def test_update_replaces_edited_tooling_only_with_force(project: Path) -> None:
    _edit_after_an_older_version_wrote(project, "Makefile")
    assert "Needs review" in _invoke("update", exit_code=1)
    assert "not committed" in _invoke("update", "--force", exit_code=1)
    assert (project / "Makefile").read_text(encoding="utf-8") == "# mine\n"
    _save_in_git(project)
    assert "Wrote (1) Makefile" in _invoke("update", "--force")


def test_update_takes_the_names_it_lists(project: Path) -> None:
    assert "demoproject/llm.py" in _invoke("update", "--list")
    assert "1 up to date" in _invoke("update", "Makefile")
    assert "No file or group 'nope'" in _invoke("update", "nope", exit_code=1)


def test_update_needs_the_projects_environment(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.undo()
    assert "uv sync" in _invoke("update", "-p", str(project), exit_code=1)


def test_doctor_restores_what_is_missing(project: Path) -> None:
    (project / "Makefile").unlink()
    output = _invoke("doctor", exit_code=1)
    assert "Missing: Makefile" in output
    assert "uv.lock is missing" in output
    assert "healthy" in _invoke("doctor", "--fix")
    assert (project / "Makefile").exists()
    assert (project / ".env").exists()


@pytest.mark.parametrize(
    ("config", "problem"),
    [
        ("models: [", "not valid YAML"),
        ("models: []\n", "lists no models"),
        ("models:\n  - max_tokens: 1\n", "has no name"),
        ("models:\n  - name: a\n  - name: a\n", "lists a more than once"),
    ],
)
def test_doctor_explains_a_broken_config(project: Path, config: str, problem: str) -> None:
    (project / "configs/app.yaml").write_text(config, encoding="utf-8")
    assert problem in _invoke("doctor", exit_code=1)


def test_doctor_warns_about_a_lost_anchor_and_an_unset_key(project: Path) -> None:
    (project / "uv.lock").touch()
    (project / ".env").touch()
    makefile = project / "Makefile"
    text = makefile.read_text(encoding="utf-8")
    makefile.write_text(text.replace("# moarch:commands\n", ""), encoding="utf-8")
    output = _invoke("doctor")
    assert "Makefile lost its" in output
    assert ".env has no ANTHROPIC_API_KEY" in output


def test_release_bump_raises_the_version_and_starts_its_entry(project: Path) -> None:
    assert "git tag v0.2.0" in _invoke("release", "bump", "minor", "--changelog")
    assert "## 0.2.0" in (project / "CHANGELOG.md").read_text(encoding="utf-8")


def test_release_bump_needs_a_pyproject(tmp_path: Path) -> None:
    assert "No pyproject.toml" in _invoke(
        "release", "bump", "patch", "-p", str(tmp_path), exit_code=1
    )

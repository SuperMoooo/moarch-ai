"""`init` in a terminal asks only what the chosen type needs."""

from pathlib import Path

import pytest

from moarch_ai import init_command
from moarch_ai.init_command import InitRequest, run_init
from moarch_ai.manifest import ProjectManifest
from moarch_ai.options import AgentFramework, Target, TorchBuild, Tracing, Tracking, VectorStore
from moarch_ai.project_types import TYPES_BY_SLUG


def _request() -> InitRequest:
    return InitRequest(
        name="demo-project",
        type_slug=None,
        take_defaults=False,
        option_keys=frozenset(),
        target=None,
        provider_slug=None,
        vector_store=None,
        framework=None,
        tracing=None,
        tracking=None,
        torch_build=None,
        dry_run=False,
        force=False,
        install=False,
    )


@pytest.mark.parametrize(
    ("slug", "ticked", "expected_questions"),
    [
        ("tabular", {"ci"}, ["type", "options", "target"]),
        ("image-classification", {"tracking"}, ["type", "options", "tracking", "torch"]),
        ("llm-app", {"ci"}, ["type", "options", "provider"]),
        ("llm-app", {"rag"}, ["type", "options", "provider", "store", "torch"]),
        ("llm-app", {"agent", "tracing"}, ["type", "options", "tracing", "framework", "provider"]),
        ("agent-harness", {"ci"}, ["type", "options", "provider"]),
        ("mcp-server", {"ci"}, ["type", "options"]),
    ],
)
def test_init_asks_what_the_type_needs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    slug: str,
    ticked: set[str],
    expected_questions: list[str],
) -> None:
    asked: list[str] = []

    def answer(question: str, value: object) -> object:
        def ask(*_: object, **__: object) -> object:
            asked.append(question)
            return value

        return ask

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    for function, question, value in (
        ("ask_project_type", "type", TYPES_BY_SLUG[slug]),
        ("ask_options", "options", frozenset(ticked)),
        ("ask_target", "target", Target.NUMBERS),
        ("ask_provider", "provider", "ollama"),
        ("ask_vector_store", "store", VectorStore.QDRANT),
        ("ask_framework", "framework", AgentFramework.LANGGRAPH),
        ("ask_tracing", "tracing", Tracing.PHOENIX),
        ("ask_tracking", "tracking", Tracking.WANDB),
        ("ask_torch_build", "torch", TorchBuild.CUDA),
    ):
        monkeypatch.setattr(init_command, function, answer(question, value))

    run_init(_request())

    assert asked == expected_questions
    assert ProjectManifest.load(tmp_path / "demo-project").options.keys == ticked

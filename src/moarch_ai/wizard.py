"""The questions `moarch-ai init` asks in a terminal."""

from __future__ import annotations

from collections.abc import Iterable

import questionary

from moarch_ai.options import (
    AgentFramework,
    Option,
    Target,
    TorchBuild,
    Tracing,
    Tracking,
    VectorStore,
)
from moarch_ai.project_types import PROJECT_TYPES, TYPES_BY_SLUG
from moarch_ai.providers import PROVIDERS
from moarch_ai.specs import ProjectType


class WizardCancelledError(Exception):
    """Raised when the user presses Ctrl+C in a question."""


def ask_project_type() -> ProjectType:
    """Asks what is being built, grouped by kind of data."""
    choices: list[questionary.Choice | questionary.Separator] = []
    area = None
    for project_type in PROJECT_TYPES:
        if project_type.area != area:
            area = project_type.area
            choices.append(questionary.Separator(f"── {area} ──"))
        label = f"{project_type.slug:<24} {project_type.summary}"
        choices.append(questionary.Choice(label, value=project_type.slug))
    return TYPES_BY_SLUG[_select("What are you building?", choices)]


def ask_options(options: Iterable[Option], ticked: frozenset[str]) -> frozenset[str]:
    """Asks which options to add."""
    choices = [
        questionary.Choice(option.label, value=option.key, checked=option.key in ticked)
        for option in options
    ]
    question = questionary.checkbox("Add (space to tick, enter to confirm):", choices=choices)
    return frozenset(_answered(question.ask()))


def ask_target() -> Target:
    """Asks whether a tabular project predicts classes or numbers."""
    return Target(
        _select(
            "What does it predict?",
            [
                questionary.Choice("Classes, such as fraud or not", value=Target.CLASSES.value),
                questionary.Choice("Numbers, such as a price", value=Target.NUMBERS.value),
            ],
        )
    )


def ask_provider() -> str:
    """Asks which LLM the app calls."""
    choices = [questionary.Choice(provider.label, value=provider.slug) for provider in PROVIDERS]
    return _select("Which LLM?", choices)


def ask_vector_store() -> VectorStore:
    """Asks where RAG keeps its chunks."""
    return VectorStore(
        _select(
            "Vector database:",
            [
                questionary.Choice("Qdrant", value=VectorStore.QDRANT.value),
                questionary.Choice("Chroma", value=VectorStore.CHROMA.value),
            ],
        )
    )


def ask_framework() -> AgentFramework:
    """Asks what runs the agent's loop."""
    return AgentFramework(
        _select(
            "The agent's loop:",
            [
                questionary.Choice("Written by you", value=AgentFramework.NONE.value),
                questionary.Choice("LangGraph", value=AgentFramework.LANGGRAPH.value),
            ],
        )
    )


def ask_tracing() -> Tracing:
    """Asks which tool records the app's steps."""
    return Tracing(
        _select(
            "Tracing:",
            [
                questionary.Choice("Langfuse, online or self-hosted", value=Tracing.LANGFUSE.value),
                questionary.Choice("Phoenix, on this computer", value=Tracing.PHOENIX.value),
            ],
        )
    )


def ask_tracking() -> Tracking:
    """Asks which tool records the experiments."""
    return Tracking(
        _select(
            "Experiment tracking:",
            [
                questionary.Choice("MLflow, on this computer", value=Tracking.MLFLOW.value),
                questionary.Choice("Weights & Biases, online", value=Tracking.WANDB.value),
            ],
        )
    )


def ask_torch_build(*, has_gpu: bool) -> TorchBuild:
    """Asks which PyTorch to install, suggesting the one this computer can use."""
    default = TorchBuild.CUDA if has_gpu else TorchBuild.CPU
    return TorchBuild(
        _select(
            "PyTorch for:",
            [
                questionary.Choice("CPU", value=TorchBuild.CPU.value),
                questionary.Choice("NVIDIA GPU (a large download)", value=TorchBuild.CUDA.value),
            ],
            default=default.value,
        )
    )


def _select(
    message: str,
    choices: list[questionary.Choice | questionary.Separator] | list[questionary.Choice],
    default: str | None = None,
) -> str:
    return str(_answered(questionary.select(message, choices=choices, default=default).ask()))


def _answered[AnswerT](answer: AnswerT | None) -> AnswerT:
    # questionary returns None when the question is cancelled.
    if answer is None:
        raise WizardCancelledError
    return answer

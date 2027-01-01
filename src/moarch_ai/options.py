"""Every answer `init` collects, and the options a project can have on top of its type."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import StrEnum

from moarch_ai.naming import ProjectName
from moarch_ai.providers import PROVIDERS_BY_SLUG, Provider
from moarch_ai.specs import ModelEntry, ProjectType


class OptionsError(ValueError):
    """Raised when the answers do not fit together."""


class TorchBuild(StrEnum):
    """Which build of PyTorch uv installs."""

    CPU = "cpu"
    CUDA = "cuda"


class Tracking(StrEnum):
    """Where experiment results are recorded."""

    NONE = "none"
    MLFLOW = "mlflow"
    WANDB = "wandb"


class VectorStore(StrEnum):
    """Where RAG keeps the embedded chunks."""

    QDRANT = "qdrant"
    CHROMA = "chroma"


class AgentFramework(StrEnum):
    """What runs the agent's loop: the owner's own code, or a library."""

    NONE = "none"
    LANGGRAPH = "langgraph"


class Tracing(StrEnum):
    """Where an app's steps are recorded, with their time and cost."""

    NONE = "none"
    LANGFUSE = "langfuse"
    PHOENIX = "phoenix"


class Target(StrEnum):
    """What a tabular project predicts."""

    CLASSES = "classes"
    NUMBERS = "numbers"


@dataclass(frozen=True)
class Option:
    """One thing a project can have on top of its base."""

    key: str
    label: str
    is_default: bool = False
    needs: tuple[str, ...] = ()


OPTIONS: tuple[Option, ...] = (
    Option("rag", "RAG: answer from your own documents"),
    Option("hybrid-search", "Hybrid search: RAG with keywords and reranking", needs=("rag",)),
    Option("agent", "Agent: the model can call your functions"),
    Option("mcp-server", "MCP server: other AI apps can use your tools", needs=("agent",)),
    Option("mcp-client", "MCP client: your agent can use other servers' tools", needs=("agent",)),
    Option("guardrails", "Guardrails: check messages and answers, and attack your own app"),
    Option("tracing", "Tracing: record every step, with Langfuse or Phoenix"),
    Option("agent-sdk", "Claude Agent SDK: the same agent on a ready-made harness"),
    Option("ci", "CI: lint and types on GitHub Actions", is_default=True),
    Option("guide", "AGENTS.md: rules for AI coding agents", is_default=True),
    Option("tracking", "Experiment tracking: MLflow or Weights & Biases"),
    Option("api", "API: a FastAPI endpoint"),
    Option("docker", "Docker: an image that serves the API", needs=("api",)),
    Option("notebook", "Notebook: a starter 01-eda.ipynb"),
)
OPTIONS_BY_KEY = {option.key: option for option in OPTIONS}
_TYPE_ONLY_OPTIONS = frozenset(
    {
        "rag",
        "hybrid-search",
        "agent",
        "mcp-server",
        "mcp-client",
        "guardrails",
        "tracing",
        "agent-sdk",
    }
)


def options_for(project_type: ProjectType) -> tuple[Option, ...]:
    """The options a project of [project_type] can have."""
    return tuple(
        option
        for option in OPTIONS
        if option.key in project_type.options
        or option.key not in _TYPE_ONLY_OPTIONS | set(project_type.unavailable_options)
    )


def default_keys() -> frozenset[str]:
    """The options ticked when nothing is asked."""
    return frozenset(option.key for option in OPTIONS if option.is_default)


@dataclass(frozen=True)
class ProjectOptions:
    """Everything that decides what a project's generated files contain."""

    name: ProjectName
    type: ProjectType
    keys: frozenset[str] = field(default_factory=default_keys)
    torch_build: TorchBuild = TorchBuild.CPU
    tracking: Tracking = Tracking.NONE
    provider_slug: str = "claude"
    vector_store: VectorStore = VectorStore.QDRANT
    framework: AgentFramework = AgentFramework.NONE
    tracing: Tracing = Tracing.NONE
    target: Target = Target.CLASSES
    added_models: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Adds the options others need and refuses answers that do not fit."""
        available = {option.key for option in options_for(self.type)}
        needed = {need for key in self.keys for need in OPTIONS_BY_KEY[key].needs}
        object.__setattr__(self, "keys", frozenset(self.keys | (needed & available)))
        if unavailable := sorted(self.keys - available):
            raise OptionsError(
                f"A project of type {self.type.slug} cannot have: {', '.join(unavailable)}."
            )
        if ("tracking" in self.keys) != (self.tracking is not Tracking.NONE):
            raise OptionsError("Experiment tracking needs a tool: mlflow or wandb.")
        if ("tracing" in self.keys) != (self.tracing is not Tracing.NONE):
            raise OptionsError("Tracing needs a tool: langfuse or phoenix.")
        if self.framework is not AgentFramework.NONE and "agent" not in self.keys:
            raise OptionsError("A framework needs the agent option.")

    def has(self, key: str) -> bool:
        """Whether the project has the option [key]."""
        return key in self.keys

    def with_added(
        self,
        key: str,
        *,
        tracking: Tracking = Tracking.NONE,
        tracing: Tracing = Tracing.NONE,
        framework: AgentFramework = AgentFramework.NONE,
        vector_store: VectorStore | None = None,
    ) -> ProjectOptions:
        """These options with [key] added, as if `init` had ticked it."""
        return replace(
            self,
            keys=self.keys | {key},
            tracking=tracking if key == "tracking" else self.tracking,
            tracing=tracing if key == "tracing" else self.tracing,
            framework=framework if key == "agent" else self.framework,
            vector_store=vector_store or self.vector_store,
        )

    def with_torch_build(self, torch_build: TorchBuild) -> ProjectOptions:
        """These options with another build of PyTorch."""
        return replace(self, torch_build=torch_build)

    @property
    def provider(self) -> Provider | None:
        """The LLM provider, for the types that call one."""
        return PROVIDERS_BY_SLUG[self.provider_slug] if self.type.asks_provider else None

    @property
    def models(self) -> tuple[ModelEntry, ...]:
        """The two models a new project of these options starts with."""
        if self.provider is not None:
            return tuple(ModelEntry(name, {"max_tokens": 1024}) for name in self.provider.models)
        if self.target is Target.NUMBERS:
            return self.type.number_models
        return self.type.models

    @property
    def uses_torch(self) -> bool:
        """Whether PyTorch is installed, directly or for the embeddings."""
        provider_packages = self.provider.packages if self.provider else ()
        return self.type.uses_torch or self.has("rag") or "torch" in provider_packages

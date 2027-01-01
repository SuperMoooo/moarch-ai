"""The shapes a project type is described with: its modules, models, commands and API."""

from __future__ import annotations

from dataclasses import dataclass, field

type ParamValue = bool | int | float | str
type SettingValue = ParamValue | dict[str, ParamValue]


@dataclass(frozen=True)
class Module:
    """One generated Python file, listed in the order its owner should write it."""

    name: str
    """Path without `.py`, inside the package (or the project when not [in_package])."""

    purpose: str
    template: str | None = None
    """Template under `templates/code/`; None looks in the project type's own folder."""

    in_package: bool = True

    def path(self, package: str) -> str:
        """The project-relative path of the file."""
        return f"{package}/{self.name}.py" if self.in_package else f"{self.name}.py"

    def import_path(self, package: str) -> str:
        """What `python -m` takes to run the file."""
        return self.path(package).removesuffix(".py").replace("/", ".")


@dataclass(frozen=True)
class ModelEntry:
    """One item of the `models:` list in the YAML config."""

    name: str
    settings: dict[str, SettingValue]


@dataclass(frozen=True)
class Builder:
    """The signature every `build_<model>` function of a project type shares."""

    arguments: str
    returns: str


@dataclass(frozen=True)
class MakeCommand:
    """One `make <name>` target that runs a module."""

    name: str
    module: str
    purpose: str
    argument: str | None = None
    """The make variable passed to the module, such as `INPUT`."""

    example: str = ""
    in_package: bool = True

    @property
    def usage(self) -> str:
        """How to type it: `make predict INPUT=leaf.jpg`."""
        return f"make {self.name}" + (f" {self.argument}={self.example}" if self.argument else "")


@dataclass(frozen=True)
class Api:
    """The one endpoint the API option adds; no [request] means a file upload."""

    path: str
    function: str
    purpose: str
    response: dict[str, str]
    request: dict[str, str] | None = None


@dataclass(frozen=True)
class ProjectType:
    """One kind of problem a generated project solves; it decides which files exist."""

    slug: str
    area: str
    summary: str
    modules: tuple[Module, ...]
    commands: tuple[MakeCommand, ...]
    models: tuple[ModelEntry, ...]
    api: Api | None = None
    """The endpoint of the API option; None for a type that has no HTTP API."""

    packages: tuple[str, ...] = ()
    settings: dict[str, SettingValue] = field(default_factory=dict)
    builder: Builder | None = None
    number_models: tuple[ModelEntry, ...] = ()
    """The models that replace [models] when a tabular project predicts a number."""

    split_format: str | None = None
    """The extension of the train, validation and test files; None without splits."""

    best_model: str | None = None
    """File or folder name of the best model under `models/`."""

    folders: tuple[str, ...] = ()
    """Extra folders kept in Git while empty."""

    asks_provider: bool = False
    options: tuple[str, ...] = ()
    """Options only some types have, beside those every type has."""

    unavailable_options: tuple[str, ...] = ()
    """Options every other type has, that make no sense here."""

    @property
    def is_trained(self) -> bool:
        """Whether the project trains a model, rather than calling a finished one."""
        return self.slug not in {"llm-app", "embedding-search", "agent-harness", "mcp-server"}

    @property
    def has_models(self) -> bool:
        """Whether a YAML config lists models; an MCP server calls none."""
        return bool(self.models) or self.asks_provider

    @property
    def uses_torch(self) -> bool:
        """Whether PyTorch is installed whatever the options are."""
        return "torch" in self.packages

    @property
    def asks_target(self) -> bool:
        """Whether the project predicts either classes or numbers."""
        return bool(self.number_models)

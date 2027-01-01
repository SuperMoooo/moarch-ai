"""The names a project and a model are known by in each place they appear."""

from __future__ import annotations

import keyword
import re
import sys
from dataclasses import dataclass

_VALID_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9 _-]*$")
_WORD_SEPARATORS = re.compile(r"[ _-]+")
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_MODEL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]*$")
_WINDOWS_DEVICES = frozenset(
    {"aux", "con", "nul", "prn"}
    | {f"{port}{number}" for port in ("com", "lpt") for number in range(1, 10)}
)
# Folders a project has beside its package, and packages it may import.
_TAKEN_PACKAGES = frozenset(
    {
        "accelerate", "anthropic", "bm25s", "chromadb", "configs", "data", "datasets", "docs",
        "dotenv", "evals", "fastapi", "google", "gymnasium", "jiwer", "joblib", "langfuse",
        "langgraph", "librosa", "matplotlib", "mcp", "mlflow", "mlruns", "models", "mypy",
        "notebooks", "notes", "numpy", "ollama", "openai", "pandas", "peft", "phoenix", "pil",
        "pycocotools", "pydantic", "qdrant", "reports", "ruff", "runs", "sandbox", "scipy",
        "sklearn", "soundfile", "tests", "tokenizers", "torch", "torchmetrics", "torchvision",
        "transformers", "trl", "uvicorn", "wandb", "yaml",
    }
)  # fmt: skip


class InvalidNameError(ValueError):
    """Raised when a project or model name cannot be used in the generated code."""


@dataclass(frozen=True)
class ProjectName:
    """A project's name: `leaf-doctor` on disk, `leafdoctor` in imports."""

    words: tuple[str, ...]

    @classmethod
    def parse(cls, raw_name: str) -> ProjectName:
        """The name in [raw_name]; InvalidNameError when it cannot name a package."""
        name = cls(tuple(_words(raw_name)))
        package = name.package
        if keyword.iskeyword(package) or package in _WINDOWS_DEVICES:
            raise InvalidNameError(f"'{raw_name}' is a reserved word and cannot name a package.")
        if package in _TAKEN_PACKAGES or package in sys.stdlib_module_names:
            raise InvalidNameError(
                f"'{raw_name}' would name the package `{package}`, which already exists. "
                "Pick a name of your own, such as 'leaf-doctor'."
            )
        return name

    @classmethod
    def of_existing(cls, saved_name: str) -> ProjectName:
        """The name of a project that exists, even when `init` would refuse it today."""
        return cls(tuple(_words(saved_name)))

    @property
    def distribution(self) -> str:
        """The folder and pyproject name: `leaf-doctor`."""
        return "-".join(self.words)

    @property
    def package(self) -> str:
        """The import name, short and without separators: `leafdoctor`."""
        return "".join(self.words)


def parse_model_function_name(raw_name: str) -> str:
    """A model's name as `build_<name>` needs it: `efficientnet_b0`."""
    return "_".join(_words(raw_name))


def parse_model_id(raw_name: str) -> str:
    """A hosted model's own ID, kept as written: `Qwen/Qwen3-4B`, `gemma3:4b`."""
    model_id = raw_name.strip()
    if not _MODEL_ID.match(model_id):
        raise InvalidNameError(
            f"'{raw_name}' is not a model ID: use letters, digits, '.', '_', ':', '/' or '-'."
        )
    return model_id


def _words(raw_name: str) -> list[str]:
    name = raw_name.strip()
    if not _VALID_NAME.match(name):
        raise InvalidNameError(
            f"'{raw_name}' is not a valid name: start with a letter and use only "
            "letters, digits, '-', '_' or spaces."
        )
    spaced = _CAMEL_BOUNDARY.sub(" ", name)
    return [word.lower() for word in _WORD_SEPARATORS.split(spaced) if word]

"""`.moarch-ai.yaml`: what moarch-ai generated, so later commands know the project."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import yaml

from moarch_ai import __version__
from moarch_ai.naming import InvalidNameError, ProjectName
from moarch_ai.options import (
    OPTIONS_BY_KEY,
    AgentFramework,
    OptionsError,
    ProjectOptions,
    Target,
    TorchBuild,
    Tracing,
    Tracking,
    VectorStore,
)
from moarch_ai.project_files import read_project_text, write_project_text
from moarch_ai.project_types import TYPES_BY_SLUG
from moarch_ai.providers import PROVIDERS_BY_SLUG

MANIFEST_FILE = ".moarch-ai.yaml"


class NotAMoarchProjectError(Exception):
    """Raised when a folder has no moarch-ai manifest."""

    def __init__(self, root: Path) -> None:
        super().__init__(
            f"{root} is not a moarch-ai project ({MANIFEST_FILE} is missing). "
            "Run this inside one, or pass --project."
        )


class UnreadableManifestError(Exception):
    """Raised when the manifest is not one this version can read."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"{MANIFEST_FILE} cannot be read: {reason}. Restore it from git.")


class WrittenByNewerError(Exception):
    """Raised when a newer moarch-ai last wrote the project."""

    def __init__(self, version: str) -> None:
        super().__init__(
            f"moarch-ai {version} last wrote this project; this is {__version__}. "
            "Upgrade first: uv tool upgrade moarch-ai"
        )


def hash_content(content: str) -> str:
    """A hash of a file's text that ignores CRLF versus LF."""
    normalised = content.replace("\r\n", "\n")
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()[:16]


@dataclass
class ProjectManifest:
    """The project's options, and the hash of each file as moarch-ai wrote it."""

    options: ProjectOptions
    version: str = __version__
    generated_with: str = __version__
    files: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, root: Path) -> ProjectManifest:
        """The manifest of the project in [root]."""
        path = root / MANIFEST_FILE
        if not path.exists():
            raise NotAMoarchProjectError(root)
        try:
            data = yaml.safe_load(read_project_text(path))
        except yaml.YAMLError as error:
            raise UnreadableManifestError("it is not valid YAML") from error
        if not isinstance(data, dict):
            raise UnreadableManifestError("it holds no settings")
        version = str(data.get("version", ""))
        try:
            options = _read_options(data)
        except (KeyError, TypeError, ValueError, InvalidNameError, OptionsError) as error:
            # A newer version may record a type or option this one does not know.
            if _version_parts(version) > _version_parts(__version__):
                raise WrittenByNewerError(version) from error
            raise UnreadableManifestError(f"unknown value {error}") from error
        files = data.get("files") or {}
        if not isinstance(files, dict):
            raise UnreadableManifestError("`files` is not a mapping")
        return cls(
            options=options,
            version=version,
            generated_with=str(data.get("generated_with", version)),
            files={str(path): str(recorded) for path, recorded in files.items()},
        )

    @classmethod
    def load_writable(cls, root: Path) -> ProjectManifest:
        """The manifest, for a command that will change the project."""
        manifest = cls.load(root)
        if manifest.is_written_by_newer():
            raise WrittenByNewerError(manifest.version)
        return manifest

    def is_written_by_newer(self) -> bool:
        """Whether a newer moarch-ai than this one last wrote the project."""
        return _version_parts(self.version) > _version_parts(__version__)

    def record(self, files: dict[str, str]) -> None:
        """Remembers the hash of each file a command just wrote."""
        for relative_path, content in files.items():
            self.files[relative_path] = hash_content(content)

    def save(self, root: Path) -> None:
        """Writes the manifest into the project, stamped with this version."""
        self.version = __version__
        write_project_text(root, MANIFEST_FILE, self.render())

    def render(self) -> str:
        """The manifest as YAML."""
        options = self.options
        body = {
            "version": self.version,
            "generated_with": self.generated_with,
            "updated_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
            "name": options.name.distribution,
            "type": options.type.slug,
            "options": [key for key in OPTIONS_BY_KEY if options.has(key)],
            "torch": options.torch_build.value,
            "tracking": options.tracking.value,
            "provider": options.provider_slug,
            "vector_store": options.vector_store.value,
            "framework": options.framework.value,
            "tracing": options.tracing.value,
            "target": options.target.value,
            "added_models": list(options.added_models),
            "files": dict(sorted(self.files.items())),
        }
        header = (
            "# Written by moarch-ai: https://pypi.org/project/moarch-ai/\n"
            "# Lets `moarch-ai update` tell untouched files from edited ones.\n"
            "# Do not edit by hand.\n"
        )
        return header + yaml.safe_dump(body, sort_keys=False)


def _read_options(data: dict[str, object]) -> ProjectOptions:
    provider_slug = str(data["provider"])
    if provider_slug not in PROVIDERS_BY_SLUG:
        raise ValueError(provider_slug)
    return ProjectOptions(
        name=ProjectName.of_existing(str(data["name"])),
        type=TYPES_BY_SLUG[str(data["type"])],
        keys=frozenset(_text_list(data, "options")),
        torch_build=TorchBuild(str(data["torch"])),
        tracking=Tracking(str(data["tracking"])),
        provider_slug=provider_slug,
        vector_store=VectorStore(str(data["vector_store"])),
        # Projects written before 0.2.0 recorded neither.
        framework=AgentFramework(str(data.get("framework", "none"))),
        tracing=Tracing(str(data.get("tracing", "none"))),
        target=Target(str(data["target"])),
        added_models=tuple(_text_list(data, "added_models")),
    )


def _text_list(data: dict[str, object], key: str) -> list[str]:
    value = data.get(key) or []
    if not isinstance(value, list):
        raise TypeError(f"`{key}` is not a list")
    return [str(item) for item in value]


def _version_parts(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", version)[:3])

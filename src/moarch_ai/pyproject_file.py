"""Builds the project's `pyproject.toml`, keeping what is already in it."""

from __future__ import annotations

import re
from pathlib import Path

import tomlkit
from tomlkit.items import Table

from moarch_ai.dependencies import Dependencies
from moarch_ai.options import ProjectOptions, TorchBuild
from moarch_ai.project_files import parse_project_toml, read_project_toml
from moarch_ai.scaffold import PYTHON_VERSION

# The newest CUDA index that carries current PyTorch releases:
# https://docs.astral.sh/uv/guides/integration/pytorch/
_TORCH_INDEXES = {TorchBuild.CPU: "cpu", TorchBuild.CUDA: "cu130"}
_TORCH_PACKAGES = ("torch", "torchvision")
# PyTorch publishes no CUDA build for macOS.
_HAS_CUDA_BUILD = "sys_platform == 'linux' or sys_platform == 'win32'"
_MYPY_HANGS_ON = "gymnasium.wrappers.transform_observation"


def build_pyproject(
    existing: str | None,
    options: ProjectOptions,
    dependencies: Dependencies,
    *,
    list_dependencies: bool,
) -> str:
    """The `pyproject.toml` text. [list_dependencies] when `uv add` will not write them."""
    path = Path("pyproject.toml")
    document = parse_project_toml(existing, path) if existing else tomlkit.document()
    project = _table(document, "project")
    project.setdefault("name", options.name.distribution)
    project.setdefault("version", "0.1.0")
    project.setdefault("description", f"{options.type.summary}.")
    project.setdefault("readme", "README.md")
    project["requires-python"] = f">={PYTHON_VERSION}"
    project.setdefault("dependencies", [])

    tool = _table(document, "tool")
    # Run with `python -m` from the project folder, so it is never built or installed.
    _table(tool, "uv")["package"] = False
    tool["ruff"] = _ruff_config()
    tool["mypy"] = _mypy_config(options)
    text = set_torch_build(tomlkit.dumps(document), options)
    return add_requirements(text, dependencies) if list_dependencies else _spaced(text)


def add_requirements(source: str, dependencies: Dependencies) -> str:
    """[source] listing the packages by name, for when uv does not add them."""
    document = parse_project_toml(source, Path("pyproject.toml"))
    runtime = _table(document, "project").setdefault("dependencies", [])
    runtime.extend([name for name in dependencies.runtime if name not in runtime])
    development = _table(document, "dependency-groups").setdefault("dev", [])
    development.extend([name for name in dependencies.development if name not in development])
    return _spaced(tomlkit.dumps(document))


def set_torch_build(source: str, options: ProjectOptions) -> str:
    """[source] with the package index PyTorch comes from, when the project uses it."""
    if not options.uses_torch:
        return source
    document = parse_project_toml(source, Path("pyproject.toml"))
    uv = _table(_table(document, "tool"), "uv")
    sources = _table(uv, "sources")
    if "torch" in sources:
        return source
    suffix = _TORCH_INDEXES[options.torch_build]
    index_name = f"pytorch-{suffix}"
    for package in _TORCH_PACKAGES:
        if package not in options.type.packages and package != "torch":
            continue
        entry = tomlkit.inline_table()
        entry["index"] = index_name
        if options.torch_build is TorchBuild.CUDA:
            entry["marker"] = _HAS_CUDA_BUILD
        sources[package] = entry
    index = tomlkit.table()
    index["name"] = index_name
    index["url"] = f"https://download.pytorch.org/whl/{suffix}"
    index["explicit"] = True
    indexes = uv.setdefault("index", tomlkit.aot())
    indexes.append(index)
    return _spaced(tomlkit.dumps(document))


def replaced_settings(existing: str, generated: str) -> list[str]:
    """The tables of [existing] that [generated] would overwrite with other values."""
    path = Path("pyproject.toml")
    before = parse_project_toml(existing, path).unwrap().get("tool", {})
    after = parse_project_toml(generated, path).unwrap()["tool"]
    return [
        f"[tool.{name}]"
        for name in ("ruff", "mypy")
        if name in before and before[name] != after[name]
    ]


def read_project_field(root: Path, field: str) -> str | None:
    """One `[project]` value of the pyproject.toml in [root], or None."""
    path = root / "pyproject.toml"
    if not path.exists():
        return None
    project = read_project_toml(path).get("project")
    return str(project[field]) if project is not None and field in project else None


def _spaced(source: str) -> str:
    """[source] with a blank line before each table, which tomlkit leaves out."""
    return re.sub(r"(?<!\n)\n(?=\[+[A-Za-z])", "\n\n", source)


def _table(parent: tomlkit.TOMLDocument | Table, key: str) -> Table:
    if key not in parent:
        parent[key] = tomlkit.table()
    table = parent[key]
    assert isinstance(table, Table)
    return table


def _ruff_config() -> Table:
    lint = tomlkit.table()
    # ANN: every function declares its types, and `Any` is refused.
    lint["select"] = ["E", "F", "I", "UP", "B", "ANN"]
    ruff = tomlkit.table(is_super_table=True)
    ruff["lint"] = lint
    return ruff


def _mypy_config(options: ProjectOptions) -> Table:
    mypy = tomlkit.table()
    mypy["strict"] = True
    mypy["files"] = ["."]
    # Several AI libraries ship no types.
    mypy["ignore_missing_imports"] = True
    if "gymnasium" in options.type.packages:
        override = tomlkit.table()
        override.add(tomlkit.comment("mypy 2.5 never finishes checking this gymnasium 1.4 file."))
        override["module"] = [_MYPY_HANGS_ON]
        override["follow_imports"] = "skip"
        overrides = tomlkit.aot()
        overrides.append(override)
        mypy["overrides"] = overrides
    return mypy

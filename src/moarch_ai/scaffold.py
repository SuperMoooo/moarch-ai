"""Turns a project's options into its files. Pure: nothing here touches the disk."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from moarch_ai.file_plan import insert_at_anchor
from moarch_ai.options import ProjectOptions, Tracking
from moarch_ai.render import render
from moarch_ai.specs import MakeCommand, ModelEntry, Module, ParamValue, SettingValue

PYTHON_VERSION = "3.13"


class FileGroup(StrEnum):
    """What `moarch-ai update <group>` refreshes together."""

    CODE = "code"
    """The owner writes these, so an edited one is never replaced."""

    CONTENT = "content"
    """Configs, prompts, data and the README: also the owner's once edited."""

    PROJECT = "project"
    """Tooling: Makefile, .gitignore, CI, Docker and the agent guide."""


@dataclass(frozen=True)
class GeneratedFile:
    """One file of a project, with its options' snippets already in it."""

    path: str
    content: str
    group: FileGroup

    @property
    def belongs_to_owner(self) -> bool:
        """Whether the owner's edits always win over a newer template."""
        return self.group is not FileGroup.PROJECT


@dataclass(frozen=True)
class AnchorInsert:
    """A snippet an option or a model adds above a `# moarch:<anchor>` line."""

    path: str
    anchor: str
    snippet: str


def config_path(options: ProjectOptions) -> str:
    """The YAML file that lists the models."""
    return "configs/train.yaml" if options.type.is_trained else "configs/app.yaml"


def render_project(options: ProjectOptions) -> dict[str, GeneratedFile]:
    """Every file of a project with [options], by path."""
    files = {file.path: file for file in _base_files(options)}
    for insert in inserts_for(options):
        file = files[insert.path]
        content = insert_at_anchor(
            file.content, insert.anchor, insert.snippet, relative_path=insert.path
        )
        files[insert.path] = GeneratedFile(file.path, content, file.group)
    return files


def modules_for(options: ProjectOptions) -> tuple[Module, ...]:
    """The project's Python files, in the order to write them."""
    modules = list(options.type.modules)
    names = [module.name for module in modules]
    if options.has("agent"):
        after_answer = names.index("answer") + 1
        modules[after_answer:after_answer] = [
            Module("tools", "The functions the model can call"),
            Module("agent", "Call the model, run its tools, repeat"),
        ]
    if options.has("rag"):
        before_answer = names.index("answer")
        modules[before_answer:before_answer] = [
            Module("ingest", "Documents to chunks, vectors and the store"),
            Module("retrieval", "One question to the closest chunks"),
        ]
    if options.has("tracking"):
        after_config = next(i for i, name in enumerate(names) if name.endswith("_config")) + 1
        modules.insert(after_config, Module("tracking", "Record each run", "shared/tracking.py.j2"))
    if options.has("api"):
        modules.append(Module("api", "The project over HTTP", "shared/api.py.j2"))
    return tuple(modules)


def commands_for(options: ProjectOptions) -> tuple[MakeCommand, ...]:
    """The `make` targets that run a module of the project."""
    commands = list(options.type.commands)
    if options.has("rag"):
        commands.append(MakeCommand("ingest", "ingest", "Chunk, embed and store data/docs/"))
    if options.has("agent"):
        commands.append(
            MakeCommand("agent", "agent", "Give the agent one task", "INPUT", '"order 1042?"')
        )
    return tuple(commands)


def inserts_for(options: ProjectOptions) -> list[AnchorInsert]:
    """Every snippet the options and the added models put in shared files."""
    package = options.name.package
    context = _context(options)
    inserts = []
    for option, path, anchor in (
        ("rag", f"{package}/config.py", "paths"),
        ("rag", f"{package}/app_config.py", "settings"),
        ("rag", "configs/app.yaml", "settings"),
        ("rag", "Makefile", "commands"),
        ("agent", f"{package}/app_config.py", "settings"),
        ("agent", "configs/app.yaml", "settings"),
        ("agent", "Makefile", "commands"),
        ("api", "Makefile", "commands"),
    ):
        if options.has(option):
            file_name = path.rsplit("/", 1)[-1].removeprefix(".")
            snippet = render(f"inserts/{option}/{file_name}.j2", context)
            inserts.append(AnchorInsert(path, anchor, snippet))
    if options.tracking is Tracking.WANDB:
        inserts.append(AnchorInsert(".env.example", "keys", "WANDB_API_KEY=\n"))
    for name in options.added_models:
        inserts += _model_inserts(options, name)
    return inserts


def _model_inserts(options: ProjectOptions, name: str) -> list[AnchorInsert]:
    entry = ModelEntry(name, _blank_params(options.models[0].settings))
    inserts = [AnchorInsert(config_path(options), "models", model_yaml(entry))]
    if options.type.builder is not None:
        builder = render("inserts/model/builder.py.j2", {**_context(options), "model": entry})
        path = f"{options.name.package}/model.py"
        inserts.append(AnchorInsert(path, "builders", f"{builder}\n\n"))
    return inserts


def _blank_params(settings: dict[str, SettingValue]) -> dict[str, SettingValue]:
    """[settings] without the first model's own hyperparameters, which another may not take."""
    return {key: {} if isinstance(value, dict) else value for key, value in settings.items()}


def _base_files(options: ProjectOptions) -> list[GeneratedFile]:
    context = _context(options)
    package = options.name.package
    files = [
        GeneratedFile(path, render(template, context), FileGroup.PROJECT)
        for path, template in _project_templates(options)
    ]
    files += [
        GeneratedFile(path, render(template, context), FileGroup.CONTENT)
        for path, template in _content_templates(options)
    ]
    files.append(
        GeneratedFile(
            f"{package}/config.py", render("code/shared/config.py.j2", context), FileGroup.CODE
        )
    )
    for module in modules_for(options):
        template = module.template or f"{options.type.slug}/{module.name}.py.j2"
        files.append(
            GeneratedFile(module.path(package), render(f"code/{template}", context), FileGroup.CODE)
        )
    files += [GeneratedFile(path, "", FileGroup.CODE) for path in _package_markers(options)]
    files += [GeneratedFile(path, "", FileGroup.PROJECT) for path in _kept_folders(options)]
    return files


def _project_templates(options: ProjectOptions) -> list[tuple[str, str]]:
    templates = [
        ("Makefile", "project/Makefile.j2"),
        (".gitignore", "project/gitignore.j2"),
        (".python-version", "project/python-version.j2"),
        (".env.example", "project/env.example.j2"),
        (".pre-commit-config.yaml", "project/pre-commit-config.yaml.j2"),
        ("LICENSE", "project/LICENSE.j2"),
    ]
    if options.has("ci"):
        templates.append((".github/workflows/ci.yml", "project/ci.yml.j2"))
    if options.has("guide"):
        templates += [("AGENTS.md", "project/AGENTS.md.j2"), ("CLAUDE.md", "project/CLAUDE.md.j2")]
    if options.has("docker"):
        templates += [
            ("Dockerfile", "project/Dockerfile.j2"),
            (".dockerignore", "project/dockerignore.j2"),
        ]
    return templates


def _content_templates(options: ProjectOptions) -> list[tuple[str, str]]:
    templates = [
        ("README.md", "project/README.md.j2"),
        (config_path(options), "project/settings.yaml.j2"),
    ]
    prompts = f"{options.name.package}/prompts"
    if options.type.slug == "llm-app":
        templates += [
            (f"{prompts}/answer_v1.md", "content/answer_v1.md.j2"),
            ("evals/golden_v1.jsonl", "content/golden_answers.jsonl.j2"),
        ]
    if options.type.slug == "embedding-search":
        templates.append(("evals/golden_v1.jsonl", "content/golden_search.jsonl.j2"))
    if options.type.slug == "llm-fine-tuning":
        templates.append((f"{prompts}/few_shot_v1.md", "content/few_shot_v1.md.j2"))
    if options.has("rag"):
        templates.append((f"{prompts}/answer_rag_v1.md", "content/answer_rag_v1.md.j2"))
    if options.has("agent"):
        templates.append((f"{prompts}/agent_v1.md", "content/agent_v1.md.j2"))
    if options.has("notebook"):
        templates.append(("notebooks/01-eda.ipynb", "content/01-eda.ipynb.j2"))
    return templates


def _package_markers(options: ProjectOptions) -> list[str]:
    package = options.name.package
    folders = {package}
    for module in modules_for(options):
        folders.add(module.path(package).rsplit("/", 1)[0])
    return [f"{folder}/__init__.py" for folder in sorted(folders)]


def _kept_folders(options: ProjectOptions) -> list[str]:
    """Empty folders a fresh clone must still have."""
    folders = set(options.type.folders)
    if options.type.is_trained:
        folders |= {"models", "notebooks", "reports/figures"}
    if options.type.split_format or options.type.slug == "clustering":
        folders |= {"data/raw", "data/processed"}
    if options.type.slug == "image-generation":
        folders.add("data/raw")
    if options.has("rag"):
        folders.add("data/docs")
    return [f"{folder}/.gitkeep" for folder in sorted(folders)]


def _context(options: ProjectOptions) -> dict[str, object]:
    settings = options.type.settings
    return {
        "package": options.name.package,
        "project": options.name.distribution,
        "type": options.type,
        "options": options,
        "models": options.models,
        "settings": settings,
        "settings_yaml": "".join(
            f"{key}: {yaml_scalar(_scalar(settings[key]))}\n" for key in settings
        ),
        "models_yaml": "".join(model_yaml(model) for model in options.models),
        "setting_types": {key: _type_name(value) for key, value in settings.items()},
        "model_setting_types": {
            key: _type_name(value) for key, value in options.models[0].settings.items()
        },
        "config_class": "TrainConfig" if options.type.is_trained else "AppConfig",
        "config_module": "train_config" if options.type.is_trained else "app_config",
        "config_path": config_path(options),
        "modules": modules_for(options),
        "commands": commands_for(options),
        "python_version": PYTHON_VERSION,
        "provider": options.provider,
    }


def model_yaml(model: ModelEntry) -> str:
    """[model] as one item of the `models:` list."""
    lines = [f"  - name: {model.name}"]
    for key, value in model.settings.items():
        if not isinstance(value, dict):
            lines.append(f"    {key}: {yaml_scalar(value)}")
        elif not value:
            lines.append(f"    {key}: {{}}")
        else:
            lines.append(f"    {key}:")
            lines += [f"      {name}: {yaml_scalar(param)}" for name, param in value.items()]
    return "\n".join(lines) + "\n"


def yaml_scalar(value: ParamValue) -> str:
    """[value] as YAML reads it back with the same type."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        # PyYAML reads `1e-05` as text, so small numbers are written out.
        return f"{value:.10f}".rstrip("0") if value < 1 and value else str(value)
    return str(value)


def _scalar(value: SettingValue) -> ParamValue:
    if isinstance(value, dict):
        raise TypeError("Top-level settings are single values.")
    return value


def _type_name(value: SettingValue) -> str:
    return "dict[str, ParamValue]" if isinstance(value, dict) else type(value).__name__

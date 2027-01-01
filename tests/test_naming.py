"""Names become folders, packages and functions."""

import pytest
from projects import every_option_of, options_with

from moarch_ai.naming import (
    InvalidNameError,
    ProjectName,
    parse_model_function_name,
    parse_model_id,
)
from moarch_ai.project_types import PROJECT_TYPES
from moarch_ai.scaffold import render_project
from moarch_ai.specs import ProjectType


@pytest.mark.parametrize("raw", ["leaf-doctor", "leaf_doctor", "Leaf Doctor", "LeafDoctor"])
def test_one_project_name_has_one_folder_and_one_package(raw: str) -> None:
    name = ProjectName.parse(raw)
    assert (name.distribution, name.package) == ("leaf-doctor", "leafdoctor")


@pytest.mark.parametrize("raw", ["", "1st", "../up", "class", "con", "json", "torch", "mcp"])
def test_a_name_that_would_break_imports_is_refused(raw: str) -> None:
    with pytest.raises(InvalidNameError):
        ProjectName.parse(raw)


@pytest.mark.parametrize("project_type", PROJECT_TYPES, ids=lambda item: item.slug)
def test_no_project_can_be_named_like_a_folder_beside_its_package(
    project_type: ProjectType,
) -> None:
    options = options_with(project_type, every_option_of(project_type))
    paths = render_project(options)
    folders = {path.split("/")[0] for path in paths if "/" in path and not path.startswith(".")}
    package_like_folders = {folder for folder in folders if "_" not in folder}
    for folder in package_like_folders - {options.name.package}:
        with pytest.raises(InvalidNameError):
            ProjectName.parse(folder)


def test_an_existing_project_keeps_a_name_that_was_taken_later() -> None:
    assert ProjectName.of_existing("notes").package == "notes"


def test_model_names() -> None:
    assert parse_model_function_name("EfficientNet-b0") == "efficient_net_b0"
    assert parse_model_id("Qwen/Qwen3-4B") == "Qwen/Qwen3-4B"
    with pytest.raises(InvalidNameError):
        parse_model_id("x: [1]")

"""Names become folders, packages and functions."""

import pytest

from moarch_ai.naming import (
    InvalidNameError,
    ProjectName,
    parse_model_function_name,
    parse_model_id,
)


@pytest.mark.parametrize("raw", ["leaf-doctor", "leaf_doctor", "Leaf Doctor", "LeafDoctor"])
def test_one_project_name_has_one_folder_and_one_package(raw: str) -> None:
    name = ProjectName.parse(raw)
    assert (name.distribution, name.package) == ("leaf-doctor", "leafdoctor")


@pytest.mark.parametrize("raw", ["", "1st", "../up", "class", "con", "json", "torch", "Tests"])
def test_a_name_that_would_break_imports_is_refused(raw: str) -> None:
    with pytest.raises(InvalidNameError):
        ProjectName.parse(raw)


def test_model_names() -> None:
    assert parse_model_function_name("EfficientNet-b0") == "efficient_net_b0"
    assert parse_model_id("Qwen/Qwen3-4B") == "Qwen/Qwen3-4B"
    with pytest.raises(InvalidNameError):
        parse_model_id("x: [1]")

"""Builds option sets for the tests."""

from moarch_ai.naming import ProjectName
from moarch_ai.options import ProjectOptions, Tracking, options_for
from moarch_ai.specs import ProjectType

EVERY_OPTION = frozenset({"ci", "guide", "tracking", "api", "docker", "notebook"})


def every_option_of(project_type: ProjectType) -> frozenset[str]:
    """Every option a project of this type can have."""
    return frozenset(option.key for option in options_for(project_type))


def options_with(
    project_type: ProjectType, keys: frozenset[str], name: str = "demo-project"
) -> ProjectOptions:
    """Options with [keys], recording experiments in MLflow when tracking is one of them."""
    tracking = Tracking.MLFLOW if "tracking" in keys else Tracking.NONE
    return ProjectOptions(ProjectName.parse(name), project_type, keys, tracking=tracking)

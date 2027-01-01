"""Builds option sets for the tests."""

from moarch_ai.naming import ProjectName
from moarch_ai.options import ProjectOptions, Tracing, Tracking, options_for
from moarch_ai.specs import ProjectType


def every_option_of(project_type: ProjectType) -> frozenset[str]:
    """Every option a project of this type can have."""
    return frozenset(option.key for option in options_for(project_type))


def options_with(
    project_type: ProjectType, keys: frozenset[str], name: str = "demo-project"
) -> ProjectOptions:
    """Options with [keys]; MLflow for tracking and Langfuse for tracing when they are in."""
    tracking = Tracking.MLFLOW if "tracking" in keys else Tracking.NONE
    tracing = Tracing.LANGFUSE if "tracing" in keys else Tracing.NONE
    return ProjectOptions(
        ProjectName.parse(name), project_type, keys, tracking=tracking, tracing=tracing
    )

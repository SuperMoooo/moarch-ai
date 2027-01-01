"""Renders the Jinja templates shipped inside the package (`moarch_ai/templates/`)."""

from __future__ import annotations

from functools import cache

from jinja2 import Environment, PackageLoader, StrictUndefined


@cache
def _environment() -> Environment:
    return Environment(
        loader=PackageLoader("moarch_ai", "templates"),
        # A misspelt variable fails the render instead of writing an empty string.
        undefined=StrictUndefined,
        keep_trailing_newline=True,
        trim_blocks=True,
        lstrip_blocks=True,
        autoescape=False,
    )


def render(template_name: str, context: dict[str, object]) -> str:
    """Renders `templates/<template_name>` with [context]."""
    return _environment().get_template(template_name).render(**context)

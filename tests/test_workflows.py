"""The workflows keep up with the project types and with each other."""

import re
from pathlib import Path

import yaml

from moarch_ai.project_types import PROJECT_TYPES

ROOT = Path(__file__).resolve().parents[1]
CI = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")


def test_ci_installs_every_project_type_once() -> None:
    groups = yaml.safe_load(CI)["jobs"]["scaffold"]["strategy"]["matrix"]["types"]
    words = [word for group in groups for word in group.split(" or ")]
    for project_type in PROJECT_TYPES:
        matching = [word for word in words if word in project_type.slug]
        assert len(matching) == 1, project_type.slug


def test_generated_projects_pin_the_same_actions() -> None:
    template = ROOT / "src/moarch_ai/templates/project/ci.yml.j2"
    pins = re.compile(r"uses: (\S+)")
    assert set(pins.findall(template.read_text(encoding="utf-8"))) <= set(pins.findall(CI))

"""The SDK must not resolve to the FastAPI releases that 500 on every request.

FastAPI 0.163.0 through 0.165.1 call ``opentelemetry._logs.get_logger()`` with
positional arguments that opentelemetry-api 1.46 made keyword-only, so an agent
node installed next to a current opentelemetry-api fails every request
(fastapi/fastapi#16871, fixed in 0.165.2). See Agent-Field/agentfield#1271.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from packaging.requirements import Requirement

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


def _fastapi_requirement() -> Requirement:
    pyproject = tomllib.loads(
        (Path(__file__).parents[1] / "pyproject.toml").read_text()
    )
    matches = [
        Requirement(dep)
        for dep in pyproject["project"]["dependencies"]
        if Requirement(dep).name == "fastapi"
    ]
    assert len(matches) == 1
    return matches[0]


@pytest.mark.parametrize(
    "version", ["0.163.0", "0.163.2", "0.164.0", "0.164.9", "0.165.0", "0.165.1"]
)
def test_fastapi_releases_with_the_telemetry_crash_are_excluded(version):
    assert not _fastapi_requirement().specifier.contains(version)


@pytest.mark.parametrize("version", ["0.136.0", "0.162.9", "0.165.2", "0.166.0"])
def test_fastapi_releases_around_the_broken_range_stay_allowed(version):
    assert _fastapi_requirement().specifier.contains(version)

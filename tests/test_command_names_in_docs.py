"""Guard: the README tells the user to type ``portopt`` and ``optimizer``, nothing else.

The host installs two commands. The ``fund``, ``fund-tui`` and ``fund-worker`` scripts
exist only inside the fund container, so a README code block that starts a line with
``fund`` sends the user to a command their shell does not have. The rules below read
the README as text (no Markdown parser, no Docker) and assert the rules, not the prose,
so a reworded paragraph does not fail them.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import tomllib

_REPO_ROOT = Path(__file__).resolve().parents[1]
_README = _REPO_ROOT / "README.md"
_PYPROJECTS = (
    "pyproject.toml",
    "ingestion/pyproject.toml",
    "fund/pyproject.toml",
    "packages/portopt-db/pyproject.toml",
)

# The one place the README may name the container's own entry points.
_CONTAINER_HEADING = "Inside the fund container"
_QUICK_START_HEADING = "Quick start"

_HOST_COMMANDS = frozenset({"portopt", "optimizer"})
_UUID = re.compile(
    r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}|[0-9a-fA-F]{32}"
)
_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_CODE_SPAN = re.compile(r"`([^`\n]+)`")


def _fenced_commands(text: str) -> list[str]:
    """Return the code-block lines as a shell would start them, prompt removed."""
    commands: list[str] = []
    inside = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            inside = not inside
        elif inside and line.strip():
            commands.append(line.strip().removeprefix("$ "))
    return commands


def _split_section(text: str, title: str) -> tuple[str | None, str]:
    """Split ``text`` into the section whose heading contains ``title`` and the rest.

    The section ends at the next heading of the same or a higher level and keeps its
    code fences; the heading line itself belongs to neither part. A ``#`` line inside
    a code block is a shell comment, not a heading.

    Returns:
        The section body (``None`` when no heading matches) and the remaining text.
    """
    section: list[str] = []
    rest: list[str] = []
    inside = False
    level = 0
    found = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            inside = not inside
            heading = None
        else:
            heading = None if inside else _HEADING.match(line)
        if heading and not found and title in heading.group(2):
            level, found = len(heading.group(1)), True
            continue
        if heading and level and len(heading.group(1)) <= level:
            level = 0
        (section if level else rest).append(line)
    return ("\n".join(section) if found else None), "\n".join(rest)


def _other_console_scripts() -> set[str]:
    """Return the console scripts the workspace declares besides the host commands."""
    declared: set[str] = set()
    for name in _PYPROJECTS:
        data = tomllib.loads((_REPO_ROOT / name).read_text(encoding="utf-8"))
        declared |= set(data.get("project", {}).get("scripts", {}))
    return declared - _HOST_COMMANDS


def _names_script(text: str, script: str) -> bool:
    """Whether ``text`` uses ``script`` as a command rather than as a word.

    A hyphenated script (``fund-tui``) is a command wherever it appears. The bare
    ``fund`` is also the name of the component, so it counts only as the first word of
    a code line or of an inline code span that carries a subcommand.
    """
    if "-" in script:
        return re.search(rf"(?<![\w-]){re.escape(script)}(?![\w-])", text) is not None
    starts_a_line = any(
        re.match(rf"{re.escape(script)}\s", line) for line in _fenced_commands(text)
    )
    starts_a_span = any(
        re.match(rf"{re.escape(script)}\s+\S", span)
        for span in _CODE_SPAN.findall(text)
    )
    return starts_a_line or starts_a_span


def _fund_lines(text: str) -> list[str]:
    """Return the code-block lines that start with the container-only ``fund``."""
    return [line for line in _fenced_commands(text) if re.match(r"fund(\s|$)", line)]


def _optimizer_lines_with_an_argument(text: str) -> list[str]:
    """Return the ``optimizer`` code lines whose argument is not a portfolio UUID."""
    lines = []
    for line in _fenced_commands(text):
        match = re.match(r"optimizer\s+(?!#)(\S+)", line)
        if match and not _UUID.fullmatch(match.group(1)):
            lines.append(line)
    return lines


@pytest.fixture(scope="module")
def readme() -> str:
    """The README text."""
    return _README.read_text(encoding="utf-8")


@pytest.mark.criterion("REQ-ING-036")
def test_no_readme_code_block_starts_a_command_with_fund(readme: str) -> None:
    """Validates ``README.md``: no code-block line starts with ``fund``, because only
    ``portopt fund <command>`` exists on the host."""
    offenders = _fund_lines(readme)
    assert not offenders, f"start these with `portopt fund`: {offenders}"


@pytest.mark.criterion("REQ-ING-035")
def test_optimizer_takes_only_a_portfolio_id_in_the_readme(readme: str) -> None:
    """Validates ``README.md``: a code-block line that starts with ``optimizer`` has no
    argument, or a portfolio UUID; ``optimizer status`` or ``optimizer <placeholder>``
    would be refused by the command."""
    offenders = _optimizer_lines_with_an_argument(readme)
    assert not offenders, f"optimizer takes a UUID or nothing: {offenders}"


@pytest.mark.criterion("REQ-ING-035")
def test_the_quick_start_runs_setup_then_optimizer(readme: str) -> None:
    """Validates ``README.md``: the quick start's code shows ``portopt setup`` and,
    after it, ``optimizer``."""
    quick_start, _ = _split_section(readme, _QUICK_START_HEADING)
    assert quick_start is not None, f"no '{_QUICK_START_HEADING}' section"

    commands = _fenced_commands(quick_start)
    setup = [i for i, line in enumerate(commands) if re.match(r"portopt setup\b", line)]
    opened = [i for i, line in enumerate(commands) if re.match(r"optimizer\b", line)]
    assert setup, "the quick start never runs `portopt setup`"
    assert opened, "the quick start never runs `optimizer`"
    assert setup[0] < opened[0], "`optimizer` must come after `portopt setup`"


@pytest.mark.criterion("REQ-ING-035")
def test_the_container_scripts_are_named_only_in_the_container_section(
    readme: str,
) -> None:
    """Validates ``README.md``: ``fund``, ``fund-tui`` and ``fund-worker`` (the console
    scripts ``pyproject.toml`` declares besides ``portopt`` and ``optimizer``) are
    named as commands only under the explicit container heading."""
    container, elsewhere = _split_section(readme, _CONTAINER_HEADING)
    assert container is not None, f"no '{_CONTAINER_HEADING}' section"
    assert "fund-tui" in container, "the container section must name the cockpit"

    scripts = _other_console_scripts()
    assert {"fund", "fund-tui", "fund-worker"} <= scripts
    named = sorted(s for s in scripts if _names_script(elsewhere, s))
    assert not named, f"{named} named outside the '{_CONTAINER_HEADING}' section"


@pytest.mark.criterion("REQ-ING-035")
def test_the_rules_flag_the_old_command_forms_and_pass_the_new_ones() -> None:
    """Validates the helpers of this module: the launcher-era forms are flagged and
    ``portopt fund``, a bare ``optimizer`` and ``optimizer <uuid>`` are not, so a
    rule that stops matching cannot pass silently."""
    old = (
        "```bash\nfund run <portfolio_id>\noptimizer status\n"
        "optimizer <portfolio_id>\n```\nUse `fund approve`, or fund-tui."
    )
    assert _fund_lines(old) == ["fund run <portfolio_id>"]
    assert _optimizer_lines_with_an_argument(old) == [
        "optimizer status",
        "optimizer <portfolio_id>",
    ]
    assert _names_script(old, "fund")
    assert _names_script(old, "fund-tui")

    new = (
        "The `fund` bridge: `portopt fund approve`.\n"
        "```bash\n$ portopt fund run X\noptimizer\n"
        "optimizer f47ac10b-58cc-4372-a567-0e02b2c3d479  # one portfolio\n```"
    )
    assert _fund_lines(new) == []
    assert _optimizer_lines_with_an_argument(new) == []
    assert not _names_script(new, "fund")
    assert not _names_script(new, "fund-tui")

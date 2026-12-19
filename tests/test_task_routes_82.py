"""Task routes (issue #82, part D of #84): a menu of tasks, one bounded page
per task, and the skill's route table generated from the same registry."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import mboostrs
from mboostrs.__main__ import main
from mboostrs.agent_docs import TOPICS
from mboostrs.agent_docs.routes import (
    MENU_LIMIT,
    PAGE_LIMIT,
    ROUTES,
    route_page,
    route_table,
    task_menu,
)
from mboostrs.api_card import api_card

ROOT = Path(__file__).resolve().parents[1]


def test_menu_is_short_and_lists_every_task():
    menu = mboostrs.agent.agent_guide("tasks")
    assert menu == task_menu()
    assert len(menu) <= MENU_LIMIT
    for name in ROUTES:
        assert f"  {name} " in menu


@pytest.mark.parametrize("task", list(ROUTES))
def test_each_page_is_bounded_and_resolves(task):
    route = ROUTES[task]
    for name in route.calls:
        api_card(name)  # raises KeyError when a call does not resolve
    for topic in route.topics:
        assert topic in TOPICS, topic
    page = mboostrs.agent.agent_guide(task=task)
    assert page == route_page(task)
    assert len(page) <= PAGE_LIMIT
    for line in route.decisions:
        assert line in page
    for name in route.calls:
        assert name in page


@pytest.mark.parametrize("task", list(ROUTES))
def test_entry_calls_name_real_symbols(task):
    for code in re.findall(r"`([^`]+)`", ROUTES[task].entry):
        name = code.split("(")[0].removeprefix("mb.")
        if " " not in name:
            api_card(name)


@pytest.mark.parametrize("copy", [
    "python/mboostrs/agent_docs/SKILL.md",
    "docs/skills/analyzing-data-with-mboostrs/SKILL.md",
])
def test_skill_route_table_is_generated(copy):
    text = (ROOT / copy).read_text(encoding="utf-8")
    start = text.index("<!-- routes:start -->\n") + len("<!-- routes:start -->\n")
    end = text.index("<!-- routes:end -->")
    assert text[start:end] == route_table()


def test_unknown_task_names_the_tasks():
    with pytest.raises(ValueError, match="score-audit"):
        mboostrs.agent.agent_guide(task="nope")


def test_task_and_topic_together_is_refused():
    with pytest.raises(ValueError):
        mboostrs.agent.agent_guide("causal", task="panel")
    with pytest.raises(ValueError):
        mboostrs.agent.agent_guide("tasks", path_only=True)


def test_cli_prints_the_menu_and_a_page(capsys):
    assert main(["guide", "tasks"]) == 0
    assert capsys.readouterr().out == task_menu()
    assert main(["guide", "task:panel", "causal-panel"]) == 0
    out = capsys.readouterr().out
    assert out.startswith(route_page("panel").rstrip("\n"))
    assert "\n---\n" in out


def test_index_points_at_the_tasks():
    assert 'agent_guide("tasks")' in mboostrs.agent.agent_guide("index")

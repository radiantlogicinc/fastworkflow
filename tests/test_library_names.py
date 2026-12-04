"""The library's name checks and its list-all searches (bd fix-wsnf).

A name, title, author or branch that some name holds stands (a fragment is a search); one close to names is refused
naming the closest to confirm, never replaced; one close to none stands and finds nothing. find_member, find_book and
list_branches list everything when no name (or a word for "all") is given. Run by code on a copy of the library
(``fastworkflow.planning.run_code``, no model)."""
from __future__ import annotations


import pytest

from fastworkflow.planning import run_code
from tests.test_run_code import LIBRARY, _copy  # noqa: F401
from tests.test_approval_binding import annotated_library, no_live_model, todo  # noqa: F401
from tests.test_round1_gate import gated  # noqa: F401
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401


@pytest.fixture
def library(tmp_path) -> str:
    return _copy(LIBRARY, tmp_path / "library")


@pytest.mark.parametrize("command, given, offered", [
    ("find_member", {"query": "Rja Patel"}, "Raj Patel"),
    ("find_book", {"query": "Hebert"}, "Frank Herbert"),
    ("find_book", {"query": "Persuasoin"}, "Persuasion"),
    ("list_branches", {"query": "Rivreside"}, "Riverside"),
    ("author_books", {"author": "Jane Austin"}, "Jane Austen"),
    ("member_report", {"member": "Mia Chn"}, "Mia Chen"),
])
def test_a_misspelt_name_is_refused_with_the_closest_names(library, command, given, offered):
    with pytest.raises(Exception) as refused:
        run_code(library, command, given)
    assert f"did you mean {offered}" in str(refused.value)


def test_a_misspelt_branch_names_the_closest_branch(library):
    with pytest.raises(Exception) as refused:
        run_code(library, "count_overdue", {"branch": "Centrl"})
    assert "did you mean Central" in str(refused.value)


@pytest.mark.parametrize("command", ["Library/count_overdue", "Library/loans_by_branch", "Library/overdue_summary"])
def test_a_misspelt_branch_offers_the_closest_branch_as_data(library, command):
    """bd fix-bu7d: the shared branch check refuses a misspelt branch on its field with the closest branches as
    ``suggestions`` (what a review or a client offers to pick), as a misspelt member or book does; a value close to no
    branch is refused as before, with nothing offered."""
    from fastworkflow.parameters import validate as one_driver
    from fastworkflow.planning import planning_commands

    found = (planning_commands.planning_command(library, command)
             or planning_commands.execution_command(library, command))
    refusal = one_driver.validate(found.input_model, {"branch": "Centrl"}, command_text="overdue loans at Centrl",
                                  workflow=None, command_name=command).refusal
    assert refusal.fields == ("branch",) and dict(refusal.suggestions) == {"branch": ("Central",)}
    assert "did you mean Central?" in refusal.message and "the branches are Central, Riverside" in refusal.message
    far = one_driver.validate(found.input_model, {"branch": "Zanzibar"}, command_text="overdue loans at Zanzibar",
                              workflow=None, command_name=command).refusal
    assert far.fields == ("branch",) and dict(far.suggestions) == {}
    assert "which is not a branch of the library" in far.message


@pytest.mark.parametrize("command, given, total", [
    ("find_member", {"query": "Lee"}, 1),          # a fragment some name holds is a search
    ("find_member", {"query": "Zorro"}, 0),        # close to no name: it stands and finds nothing
    ("find_member", {}, 3),                         # no name: every member
    ("find_member", {"query": "all members"}, 3),  # a word for every member
    ("find_book", {}, 4),
    ("find_book", {"query": "everything"}, 4),
    ("list_branches", {"query": "River"}, 1),
    ("list_branches", {"query": "all"}, 2),
])
def test_a_fragment_searches_and_no_name_lists_everything(library, command, given, total):
    result = run_code(library, command, given)
    assert result.output.total == total


# ---- with an agent model the user confirms the name before the part runs ------------------------------------------

def test_with_an_agent_model_a_misspelt_name_is_asked_at_the_gate(gated, monkeypatch):
    """bd fix-wsnf: a confident find_member part whose drafted name is refused is put to the user (the closest names)
    before it runs; before, the refused value fell to the default ('' = every member) and the agent picked one."""
    from fastworkflow.core.turn import TurnStatus
    from tests.scripted_extractor import script_extractor
    from tests.conftest import script_matcher
    from tests.test_round1_gate import _split_into

    request = "find the member Rja Patel"
    monkeypatch.setenv("LLM_AGENT", "scripted/agent")
    _split_into(monkeypatch, [request])
    script_matcher(monkeypatch, {request: {"Library/find_member": 0.95, "none": 0.05}})
    script_extractor(monkeypatch, *[{"reasoning": "", "query": "Rja Patel"}] * 6)
    out = gated.ctx.process_turn(request)
    assert out.status is TurnStatus.AWAITING_USER, out.answer
    assert "did you mean Raj Patel?" in out.answer

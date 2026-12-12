"""``context_navigation.code_path``: the one shortest no-value path to a command's context.

The path finder a part bound to an execution command uses to go to the command's context first
(``engine.bound_command_step``); its end-to-end cases, reaching the context by a no-value path, a path that needs a
value, and the context already open, are in ``tests/test_bound_execution_answer.py``.
"""
from __future__ import annotations

from types import SimpleNamespace


def test_code_path_takes_only_one_shortest_no_value_path(monkeypatch):
    from fastworkflow.core import context_navigation
    from fastworkflow.core.context_navigation import DescendEdge, code_path

    wf = SimpleNamespace(_current_command_context_name="Shelf", folderpath="/x")
    monkeypatch.setattr(context_navigation, "live_route_chain",
                        lambda workflow: ("Shelf", "Library", "*"))
    homes = {"find": ["Catalog"], "two": ["Catalog", "Archive"], "deep": ["Book"]}
    monkeypatch.setattr(context_navigation, "home_contexts", lambda workflow, token: homes[token])
    edges = (DescendEdge("Library", "open_catalog", "Catalog"),
             DescendEdge("Library", "open_archive", "Archive"),
             DescendEdge("Catalog", "open_book_by_uid", "Book", needs=("book_uid",)))
    monkeypatch.setattr(context_navigation, "collect_descend_edges", lambda path: edges)

    assert code_path(wf, "find") == ["go_up", "open_catalog"]
    assert code_path(wf, "two") is None          # two equal homes
    assert code_path(wf, "deep") is None         # the path needs a uid

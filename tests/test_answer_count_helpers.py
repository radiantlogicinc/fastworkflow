"""``count`` and ``count_and_names_read``: the answer-text helpers application code writes an answer with, exported
by ``fastworkflow`` itself (``fastworkflow.utils.answer_text``)."""
from __future__ import annotations

import fastworkflow
from fastworkflow import count, count_and_names_read


def test_count_and_names_read_wording():
    assert count_and_names_read([], 0, "group") == "none (0 groups)"
    assert count_and_names_read([], 4, "book") == "4 books, none of them read"
    assert count_and_names_read(["a"], 3, "group") == "3 groups (a; 1 of 3 shown)"
    assert count_and_names_read(["a", "b"], 2, "right", ("names as above", ["b", "a"])) == \
        "2 rights (the same names as above)"
    assert count_and_names_read(["a"], 1, "person", plural="people") == "1 person (a)"
    assert count(1, "book") == "1 book" and count(3, "copy", "copies") == "3 copies"


def test_the_answer_text_helpers_are_exported_by_fastworkflow():
    assert {"count", "count_and_names_read"} <= set(fastworkflow.__all__)
    from fastworkflow.utils import answer_text

    assert fastworkflow.count is answer_text.count
    assert fastworkflow.count_and_names_read is answer_text.count_and_names_read

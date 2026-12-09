"""The execution side reads the numbers a request writes: the thousands separator and the minus sign
(``rules.written_numbers``).
"""

from __future__ import annotations

from fastworkflow.parameters import rules


def test_the_execution_side_reads_the_same_two_numbers():
    assert {1000, 1, 0} <= rules.written_numbers("Add 1,000 copies of Dune", [])
    assert -5 in rules.written_numbers("Remove -5 copies of Dune", [])

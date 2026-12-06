"""The local intent head's answer, scripted for listed requests (bd fix-9lcf, fix-s6q8; for the fix-z4l5 sweep).

The library example's trained head is a local, gitignored artifact: each machine trains its own, so a test that
needs the head to be UNSURE about a request ("note it": add_note or show_notes), or to find NOTHING that fits it, goes
red on a machine whose head answers otherwise. Such a test should not depend on the head's answer; it should say what
the head answers.

The seam is the narrowest one there is: the head's probability for every label of the workflow, for one request
(``embedding_head.EmbeddingHeadPipeline.probabilities``). Only that is scripted, and only for the listed texts.
Everything from there on is real: each context's mask and threshold (``embedding_head.decide``), the router
(``EmbeddingHeadRouter``, ``CommandRouter``), the classifier engine and its hand-on of outside commands
(``intent_detector.ClassifierEngine``), the chain and the remote link (``ChainEngine``; script that with
``tests.conftest.script_matcher``), the intent loop (``intent_loop.resolve``) and everything below it: the
which-command question, the plan path's resolution, the review, the run. A text that is not listed is answered by the
real head. So a scripted answer means what the same probabilities from a trained head would mean in each context.

Use (the fixture checks at teardown that every listed text was asked: a seam that was not reached fails the test
instead of passing it for the wrong reason)::

    from tests.scripted_head import scripted_head  # noqa: F401 - the fixture

    def test_x(scripted_head):
        scripted_head({"note it": {"Record/add_note": 0.45, "Record/show_notes": 0.40}})   # unsure: two candidates
        scripted_head({"plan a trip to Mars": NOTHING_FITS})                              # not here, in every context

An answer is ``{label: probability}`` over the head's labels (qualified command names such as ``Record/add_note``,
a global command's bare name, ``parameter_value`` for a bare value, ``wildcard`` for the vague-reply class, which every
context reads as "not here"). The labels not named share what is left of 1 equally, as a softmax would leave them.
A label the head does not have fails at once, naming the labels it has. The head must be trained (the scripted
answer is read through its real masks and threshold); a test that uses this needs the head as it did before.
"""
from __future__ import annotations

from typing import Callable, Mapping

import numpy as np
import pytest

#: "Nothing fits": the head's best label is its vague-reply class, which every context reads as "not here".
NOTHING_FITS: Mapping[str, float] = {"wildcard": 0.9}


class ScriptedHead:
    """The scripted answers of one test, and the texts the head was asked."""

    def __init__(self) -> None:
        self.answers: dict[str, dict[str, float]] = {}
        self.asked: list[str] = []

    def __call__(self, answers: Mapping[str, Mapping[str, float]]) -> "ScriptedHead":
        for text, scores in answers.items():
            scores = {str(label): float(score) for label, score in dict(scores).items()}
            if any(score < 0 for score in scores.values()) or sum(scores.values()) > 1.0 + 1e-9:
                raise ValueError(f"the scripted head answer for {text!r} is not a probability distribution: {scores}")
            self.answers[text] = scores
        return self

    def probabilities(self, labels: list[str], text: str) -> np.ndarray | None:
        """The scripted probability vector over *labels* for *text*, or None when *text* is not scripted."""
        scores = self.answers.get(text)
        if scores is None:
            return None
        self.asked.append(text)
        unknown = sorted(set(scores) - set(labels))
        if unknown:
            raise KeyError(f"the scripted head answer for {text!r} names labels the head does not have: {unknown}; "
                           f"it has {labels}")
        rest = [label for label in labels if label not in scores]
        share = (1.0 - sum(scores.values())) / len(rest) if rest else 0.0
        return np.array([scores.get(label, share) for label in labels], dtype=np.float64)

    def check(self) -> None:
        if never := [text for text in self.answers if text not in self.asked]:
            pytest.fail(f"the local head was never asked about the scripted text(s) {never}: the scripted answer "
                        f"did not reach the decision, so the test proves nothing about it", pytrace=False)


@pytest.fixture
def scripted_head(monkeypatch) -> Callable[[Mapping[str, Mapping[str, float]]], ScriptedHead]:
    """Script the local intent head's answer for listed texts; returns the ``ScriptedHead`` (call it with
    ``{text: {label: probability}}``, as often as needed). Every other text is answered by the real head. Fails at
    teardown when a scripted text was never asked."""
    from fastworkflow.train import embedding_head

    scripted = ScriptedHead()
    real = embedding_head.EmbeddingHeadPipeline.probabilities

    def probabilities(self, text: str) -> np.ndarray:
        vector = scripted.probabilities(self.labels, text)
        return real(self, text) if vector is None else vector

    monkeypatch.setattr(embedding_head.EmbeddingHeadPipeline, "probabilities", probabilities)
    yield scripted
    scripted.check()

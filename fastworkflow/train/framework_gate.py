"""The publish gate of a framework workflow's head (bd fix-w8oo.4).

A framework workflow (``intent_model_layout.is_framework_workflow``) is retrained by any ``fastworkflow train``, on any
machine, so a retrain must either reproduce its reviewed head or refuse to publish. Its folder holds the gate's data
as source, beside the committed rows (``train.committed_rows``):

- ``gate.json``: the context the head is read in, the test set's file and the bar: ``min_right`` replies answered
  right, ``min_class_rate`` for every label, at most ``max_confident_wrong`` confident wrong answers.
- the test set (``heldout_reply_testset.jsonl`` for the plan workflow): ``{"text", "label"}`` replies that were never
  used to choose seeds or rows (the older ``heldout_reply_corpus.jsonl`` is the selection set: seed experiments read
  it, this gate never does). A command reply is right when the head's top answer is its command; a ``vague`` reply is
  right when the head does not act on it (not confident, or its answer is the vague-reply class). A confident answer
  that is not right is a confident wrong answer.
- ``reference_answers.json``: the reviewed head's ``(top label, confident)`` for every recorded reply.

A new head publishes only when (a) it meets the bar on the test set and (b) it gives every reference reply its
reference answer. (b) is waived by ``fastworkflow train --accept-changed-framework-answers``, for a maintainer who changed the
rows on purpose (and then records the new answers: ``python -m fastworkflow.train.framework_gate record <workflow>``,
and the reader tests' recordings with ``pytest --record-review-router``); (a) is never waived. A failed gate raises
`FrameworkHeadGateError` before publication, so the current head stays current, and the message lists what failed.
A framework workflow without ``gate.json`` (the command metadata extraction workflow) has no gate.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Optional, Sequence

GATE_FILENAME = "gate.json"
REFERENCE_FILENAME = "reference_answers.json"
VAGUE_LABEL = "vague"
_GATE_KEYS = {"context", "testset", "min_right", "min_class_rate", "max_confident_wrong"}


class FrameworkHeadGateError(ValueError):
    """A retrained framework head failed its publish gate; nothing was published."""


@dataclass
class GateResult:
    right: int = 0
    rows: int = 0
    class_rates: dict = field(default_factory=dict)
    confident_wrong: list = field(default_factory=list)
    changed_answers: list = field(default_factory=list)
    problems: list = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.problems


def gate_settings(workflow_folderpath: str) -> Optional[dict]:
    """The workflow's ``gate.json``, or None when it has no gate. Raises `FrameworkHeadGateError` when it is not the
    documented shape."""
    path = os.path.join(workflow_folderpath, GATE_FILENAME)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as handle:
        settings = json.load(handle)
    if not isinstance(settings, dict) or set(settings) != _GATE_KEYS:
        raise FrameworkHeadGateError(f"{path}: must hold exactly {', '.join(sorted(_GATE_KEYS))}")
    return settings


def _top(router, text: str) -> tuple[str, bool]:
    _labels, details = router.predict_with_details(text)
    return str(details.get("top_label", "")), bool(details.get("confident"))


def _short(label: str) -> str:
    return label.split("/")[-1]


def _answer_is_right(label: str, top_label: str, confident: bool) -> bool:
    if label == VAGUE_LABEL:
        return not confident or _short(top_label) == "wildcard"
    return _short(top_label) == label


def read_testset(workflow_folderpath: str, settings: dict) -> list[dict]:
    path = os.path.join(workflow_folderpath, settings["testset"])
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_reference(workflow_folderpath: str) -> dict:
    """``{reply: {"top_label", "confident"}}`` of the reviewed head, or {} when the workflow records none."""
    path = os.path.join(workflow_folderpath, REFERENCE_FILENAME)
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)["answers"]


def evaluate(workflow_folderpath: str, context_folder: str, *, accept_changed_answers: bool = False) -> GateResult:
    """The gate's verdict on the head read through *context_folder* (a context folder of the version to publish)."""
    from fastworkflow.intent.router import CommandRouter

    settings = gate_settings(workflow_folderpath)
    result = GateResult()
    if settings is None:
        return result
    router = CommandRouter(context_folder)
    per_class: dict[str, list[bool]] = {}
    for row in read_testset(workflow_folderpath, settings):
        top_label, confident = _top(router, row["text"])
        right = _answer_is_right(row["label"], top_label, confident)
        per_class.setdefault(row["label"], []).append(right)
        result.rows += 1
        result.right += right
        if confident and not right:
            result.confident_wrong.append(f"{row['text']!r} ({row['label']}) answered {_short(top_label)} confidently")
    result.class_rates = {label: sum(hits) / len(hits) for label, hits in sorted(per_class.items())}
    if result.right < settings["min_right"]:
        result.problems.append(f"{result.right} of {result.rows} test replies answered right, the bar is "
                               f"{settings['min_right']}")
    for label, rate in result.class_rates.items():
        if rate < settings["min_class_rate"]:
            result.problems.append(f"{label}: {rate:.2f} of its test replies right, the bar is "
                                   f"{settings['min_class_rate']:.2f}")
    if len(result.confident_wrong) > settings["max_confident_wrong"]:
        result.problems.append(f"{len(result.confident_wrong)} confident wrong answers, at most "
                               f"{settings['max_confident_wrong']}: " + "; ".join(result.confident_wrong))
    for reply, reference in read_reference(workflow_folderpath).items():
        now = _top(router, reply)
        if (_short(now[0]), now[1]) != (_short(reference["top_label"]), bool(reference["confident"])):
            result.changed_answers.append(
                f"{reply!r}: reviewed head {_short(reference['top_label'])} "
                f"({'confident' if reference['confident'] else 'not confident'}), new head {_short(now[0])} "
                f"({'confident' if now[1] else 'not confident'})")
    if result.changed_answers and not accept_changed_answers:
        result.problems.append(
            f"{len(result.changed_answers)} recorded replies are answered differently from the reviewed head (pass "
            f"--accept-changed-framework-answers only when the rows were changed on purpose, then record the new answers): "
            + "; ".join(result.changed_answers))
    return result


def require_gate(workflow_folderpath: str, version_id: str, *, accept_changed_answers: bool = False) -> GateResult:
    """Raise `FrameworkHeadGateError` when the head of *version_id* fails the workflow's gate; the result otherwise."""
    settings = gate_settings(workflow_folderpath)
    if settings is None:
        return GateResult()
    context_folder = os.path.join(workflow_folderpath, "___command_info", "versions", version_id, settings["context"])
    result = evaluate(workflow_folderpath, context_folder, accept_changed_answers=accept_changed_answers)
    if not result.passed:
        raise FrameworkHeadGateError(
            f"The retrained head of {os.path.basename(os.path.normpath(workflow_folderpath))} failed its publish "
            f"gate, so the current head stays current and version {version_id} is not published:\n- "
            + "\n- ".join(result.problems))
    return result


def record_reference(workflow_folderpath: str, context_folder: Optional[str] = None,
                     replies: Optional[Sequence[str]] = None) -> int:
    """Write ``reference_answers.json`` from the head read through *context_folder* (default: the current head), for
    *replies* (default: the replies it records now). Returns how many replies it records."""
    settings = gate_settings(workflow_folderpath)
    if settings is None:
        raise FrameworkHeadGateError(f"{workflow_folderpath} has no {GATE_FILENAME}")
    from fastworkflow.intent.router import CommandRouter
    from fastworkflow.train import artifact_versioning

    context_folder = context_folder or os.path.join(workflow_folderpath, "___command_info", settings["context"])
    router = CommandRouter(context_folder)
    replies = list(replies if replies is not None else read_reference(workflow_folderpath))
    answers = {}
    for reply in replies:
        top_label, confident = _top(router, reply)
        answers[reply] = {"top_label": top_label, "confident": confident}
    with open(os.path.join(workflow_folderpath, REFERENCE_FILENAME), "w", encoding="utf-8") as handle:
        json.dump({"head_version_id": artifact_versioning.resolve_current_version(workflow_folderpath),
                   "answers": dict(sorted(answers.items()))}, handle, indent=1, ensure_ascii=False)
        handle.write("\n")
    return len(answers)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m fastworkflow.train.framework_gate",
                                     description="Check or record a framework workflow's publish gate.")
    sub = parser.add_subparsers(dest="action", required=True)
    check = sub.add_parser("check", help="score the current head against the gate")
    check.add_argument("workflow_folderpath")
    record = sub.add_parser("record", help="write reference_answers.json from the current head")
    record.add_argument("workflow_folderpath")
    args = parser.parse_args(argv)
    folder = os.path.abspath(args.workflow_folderpath)
    settings = gate_settings(folder)
    if settings is None:
        print(f"{folder} has no {GATE_FILENAME}", file=sys.stderr)
        return 2
    if args.action == "record":
        print(f"recorded {record_reference(folder)} reference answers in {os.path.join(folder, REFERENCE_FILENAME)}")
        return 0
    result = evaluate(folder, os.path.join(folder, "___command_info", settings["context"]))
    print(f"{result.right}/{result.rows} right; per label {result.class_rates}; "
          f"{len(result.confident_wrong)} confident wrong; {len(result.changed_answers)} changed recorded answers")
    for problem in result.problems:
        print(f"- {problem}")
    return 0 if result.passed else 1


if __name__ == "__main__":
    sys.exit(main())

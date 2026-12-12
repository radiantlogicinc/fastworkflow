"""Score the free-text reader of a sub-task review against a labelled corpus of real review replies (bd fix-9cip).

No model is called, in any mode. The corpus is JSONL, one row per free-text reply to a review (built outside this repo
from a workflow's run store and its answerer's files); the labels are a JSON object keyed by row id (written by hand).
Neither holds anything this script needs to know about the workflow: the script takes their paths as arguments.

  python scripts/experiments/score_review_reader.py CORPUS --labels LABELS --set selection
  python scripts/experiments/score_review_reader.py CORPUS --labels LABELS --set selection --replay --workflow PATH

Corpus row (the fields read here): ``id``, ``set`` (selection | sealed), ``state``, ``reply``, ``proposal`` and
``next_proposal`` (the steps as the review showed them: ``n``, ``goal``, ``inputs`` {name: value}, ``command`` or None,
``ad_hoc``, ``open`` [names]), ``outcome`` (how the system answered, from the next question), ``read.reader_calls``
(the reader's recorded calls: ``kind`` read | repair, ``proposal`` as the model saw it, ``edits`` it returned),
``typed_followup`` (the next typed reply in the same channel, with the proposal it answered and the one it produced),
and the corpus-level facts ``workflow`` and ``answerer`` when present.

Label: ``class`` (the edit class, from the proposal's structure), ``expected`` (a list of ops, or None when no
structured edit states the intent; ``class: ambiguous`` rows are excluded), ``alternatives`` (other op lists that are
equally right), ``src`` (typed | reading). Ops: ``set`` (step, field, value; value "none" also matches a clear),
``clear``, ``drop``, ``add`` (count), ``split`` (step, parts), ``merge`` and ``keep_one`` (steps: one of them stays,
the others go), ``goal``, ``command``, ``handover``,
``unsplit``, ``none`` (an accept with a comment: nothing should change).

Verdicts, one per scored row:
  exact     every expected op applied and nothing else changed
  partial   some expected ops applied, or all of them plus other changes
  wrong     no expected op applied but something changed (another field or step, a wrong value, an invented step)
  left_out  a value the reply stated was not set while that step still has an open value (takes precedence over
            partial and wrong)
  unread    nothing applied and the reply was asked about again (could not tell, which step, refused, a read-back
            that changes nothing)
  accepted  read as an accept and run as shown although it asked for a change
Rows whose label has no ``expected`` are counted as unread / accepted / changed only.

``--replay`` re-runs the framework's post-model layers on each row's RECORDED reader output, against the proposal the
model was shown (rebuilt from its recorded text): ``review_proposals._validated_reader_edits`` (``_proposed_edits_to_engine``
and its guards, ``_engine_edit``, ``_edited_input_name``, ``_check_input_names``, ``apply_edits``, the declared-choice
check) and, when the first edits fail it, the recorded repair edits through ``_proposed_edits_to_engine``, then
``review_engine._validate_edits_decision`` and ``apply_edits``. So a change to those layers is measured offline. Rows
without a recorded reader call (read by the review head's own commands) are not replayable and are left out of the
replay table. ``--workflow`` points at the workflow folder: it is COPIED to a temporary folder (command files only) and
loaded from there, so the workflow folder is never written. Without it the input names and choices are not checked.
"""

from __future__ import annotations

import argparse
import collections
import difflib
import json
import os
import re
import shutil
import sys
import tempfile

PART = "part"     # an op applied in part (fewer steps added or split off than asked)
UNREAD_OUTCOMES = {"unclear", "which_step", "refused", "refused_or_other", "readback_same", "shown_same",
                   "needs_yes", "blocked", "other"}
VERDICTS = ["exact", "partial", "wrong", "left_out", "unread", "accepted"]
CLASS_ORDER = ["set_missing", "change_choice", "change_input", "drop", "add", "split", "unsplit", "handover",
               "accept_comment", "other", "multi"]


# ----------------------------------------------------------------------------------------------------------------------
# what changed between two proposals
# ----------------------------------------------------------------------------------------------------------------------

def _norm(value) -> str:
    return " ".join(str(value if value is not None else "").strip().strip("\"'`").split()).casefold()


def _similarity(b: dict, a: dict) -> float:
    goal = difflib.SequenceMatcher(None, _norm(b["goal"]), _norm(a["goal"])).ratio()
    same_command = 0.3 if (b.get("command") or "") == (a.get("command") or "") else 0.0
    shared = set((k, _norm(v)) for k, v in b["inputs"].items()) & set((k, _norm(v)) for k, v in a["inputs"].items())
    return goal + same_command + 0.15 * min(len(shared), 2)


def align(before: list, after: list, threshold: float = 0.6) -> list:
    """Order-preserving pairs (i, j) of before/after steps (dynamic programming on step similarity)."""
    n, m = len(before), len(after)
    score = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            s = _similarity(before[i], after[j])
            take = s + score[i + 1][j + 1] if s >= threshold else -1.0
            score[i][j] = max(take, score[i + 1][j], score[i][j + 1])
    pairs, i, j = [], 0, 0
    while i < n and j < m:
        s = _similarity(before[i], after[j])
        if s >= threshold and abs(score[i][j] - (s + score[i + 1][j + 1])) < 1e-9:
            pairs.append((i, j))
            i, j = i + 1, j + 1
        elif score[i][j] == score[i + 1][j]:
            i += 1
        else:
            j += 1
    return pairs


def changes(before: list, after: list) -> list:
    """The atomic changes from *before* to *after*, numbered by the BEFORE steps (an added step by its position)."""
    pairs = align(before, after)
    paired_b = {i for i, _ in pairs}
    paired_a = {j for _, j in pairs}
    out = []
    for i, j in pairs:
        b, a = before[i], after[j]
        n = b["n"]
        for field in sorted(set(b["inputs"]) | set(a["inputs"])):
            bv, av = b["inputs"].get(field), a["inputs"].get(field)
            if bv is not None and av is None:
                out.append(("clear", n, field))
            elif av is not None and _norm(av) != _norm(bv):
                out.append(("set", n, field, av))
        if (b.get("command") or None) != (a.get("command") or None):
            if a.get("ad_hoc") and not b.get("ad_hoc"):
                out.append(("handover", n))
            else:
                out.append(("command", n, a.get("command")))
        if _norm(b["goal"]) != _norm(a["goal"]):
            out.append(("goal", n))
    for i, b in enumerate(before):
        if i not in paired_b:
            out.append(("drop", b["n"]))
    for j, a in enumerate(after):
        if j not in paired_a:
            out.append(("add", j + 1, a.get("command")))
    return out


# ----------------------------------------------------------------------------------------------------------------------
# a verdict
# ----------------------------------------------------------------------------------------------------------------------

def _match(expected: list, diff: list, before: list, after: list) -> tuple[list, set]:
    """Which expected ops the diff satisfies (a bool each) and which diff entries they explain."""
    used: set = set()
    adds = [k for k, c in enumerate(diff) if c[0] == "add"]
    drops = {c[1]: k for k, c in enumerate(diff) if c[0] == "drop"}
    hit = []
    for op in expected:
        kind = op["op"]
        ok = False
        if kind in ("set", "clear"):
            want = _norm(op.get("value", "none"))
            for k, c in enumerate(diff):
                if c[1] != op["step"] or c[0] not in ("set", "clear") or c[2] != op["field"]:
                    continue
                if (c[0] == "set" and _norm(c[3]) == want) or (c[0] == "clear" and want in ("none", "")):
                    ok = True
                    used.add(k)
        elif kind == "drop":
            if op["step"] in drops:
                ok = True
                used.add(drops[op["step"]])
        elif kind in ("goal", "handover"):
            for k, c in enumerate(diff):
                if c[0] == kind and c[1] == op["step"]:
                    ok = True
                    used.add(k)
        elif kind == "command":
            for k, c in enumerate(diff):
                if c[0] == "command" and c[1] == op["step"] and c[2] == op["value"]:
                    ok = True
                    used.add(k)
            if not ok and op["step"] in drops:        # the step replaced by one running that command
                for k in adds:
                    if k not in used and diff[k][2] == op["value"]:
                        ok = True
                        used.update({k, drops[op["step"]]})
                        break
        elif kind == "add":
            free = [k for k in adds if k not in used]
            if free:
                ok = True if len(free) >= op["count"] else PART      # fewer steps added than asked: in part
                used.update(free[:op["count"]])
        elif kind == "split":
            free = [k for k in adds if k not in used]
            need = op["parts"] - (0 if op["step"] in drops else 1)
            if free:
                ok = True if len(free) >= need else PART
                used.update(free[:need])
                if op["step"] in drops:
                    used.add(drops[op["step"]])
                used.update(k for k, c in enumerate(diff) if c[1] == op["step"] and c[0] != "add")
        elif kind in ("merge", "keep_one"):
            # one of the steps stays (any one: they are one job) and the others go; some gone is the op in part
            gone = [s for s in op["steps"] if s in drops]
            if gone:
                ok = True if len(gone) == len(op["steps"]) - 1 else PART
                used.update(drops[s] for s in gone)
                used.update(k for k, c in enumerate(diff) if c[0] != "add" and c[1] in op["steps"])
        elif kind == "unsplit":
            ok = len(after) == 1 and bool(after[0].get("ad_hoc"))
            if ok:
                used.update(range(len(diff)))
        elif kind == "none":
            ok = not diff
        hit.append(ok)
    # a step whose command changed (or was handed over) is redrafted by the framework: its inputs follow
    touched = {op["step"] for op, ok in zip(expected, hit) if ok is True and op["op"] in ("command", "handover")}
    used.update(k for k, c in enumerate(diff) if c[0] in ("set", "clear") and c[1] in touched)
    return hit, used


def _left_out(expected: list, hit: list, before: list, after: list) -> bool:
    pairs = dict(align(before, after))
    index = {s["n"]: i for i, s in enumerate(before)}
    for op, ok in zip(expected, hit):
        if ok or op["op"] != "set" or op["step"] not in index:
            continue
        b = before[index[op["step"]]]
        j = pairs.get(index[op["step"]])
        if j is None:
            continue
        step = after[j]
        if (step.get("command") or None) != (b.get("command") or None):
            continue                      # bound to another command: a wrong reading, not a value left out
        if step.get("open") or op["field"] not in step["inputs"]:
            return True
    return False


def verdict(label: dict, outcome: str, before: list | None, after: list | None) -> tuple[str, dict]:
    if outcome == "ended":
        expected = label.get("expected") or []
        return ("exact" if [op["op"] for op in expected] == ["none"] else "accepted"), {}
    if outcome in UNREAD_OUTCOMES or after is None or before is None:
        return "unread", {}
    diff = changes(before, after)
    if not diff:
        return "unread", {}
    if not label.get("expected"):
        return "changed", {}
    best = None
    for expected in [label["expected"], *label.get("alternatives", [])]:
        hit, used = _match(expected, diff, before, after)
        extra = [c for k, c in enumerate(diff) if k not in used]
        if all(h is True for h in hit) and not extra:
            v = "exact"
        elif _left_out(expected, hit, before, after):
            v = "left_out"
        elif any(hit):
            v = "partial"
        else:
            v = "wrong"
        facts = {"extra": extra, "missed": [op for op, ok in zip(expected, hit) if ok is not True]}
        rank = VERDICTS.index(v)
        if best is None or rank < best[0]:
            best = (rank, v, facts)
    return best[1], best[2]


# ----------------------------------------------------------------------------------------------------------------------
# replay of the post-model layers
# ----------------------------------------------------------------------------------------------------------------------

_INPUT_PIECE = re.compile(r",\s*(?=[A-Za-z_]\w*\s*=)")


class Replayer:
    """The framework's post-model layers, run on recorded reader edits (no model call)."""

    def __init__(self, workflow: str | None):
        import logging

        logging.disable(logging.WARNING)
        os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
        sys.dont_write_bytecode = True
        import fastworkflow
        # imported whole before the command files load in parallel (their imports race otherwise)
        import openai  # noqa: F401,E402
        import litellm  # noqa: F401,E402
        import dspy  # noqa: F401,E402

        fastworkflow.init(env_vars={})
        from fastworkflow.review import review_engine, review_proposals

        self.rp, self.re = review_proposals, review_engine
        self.folder = None
        self._tmp = None
        if workflow:
            self._tmp = tempfile.mkdtemp(prefix="score_review_reader_")
            name = os.path.basename(os.path.normpath(workflow))
            self.folder = os.path.join(self._tmp, name)
            shutil.copytree(workflow, self.folder, ignore=shutil.ignore_patterns(
                "___*", "*.env", "*.env.*", "__pycache__", "*.sqlite3*"))
            fastworkflow.RoutingRegistry.get_definition(self.folder)

    def close(self) -> None:
        if self._tmp:
            shutil.rmtree(self._tmp, ignore_errors=True)

    def proposal_from_text(self, text: str):
        rp = self.rp
        items = []
        for line in text.split("\n"):
            if not re.match(r"^\d+\.\s", line):
                continue
            goal, _pieces, means, outcome = rp._clean_goal_value(line)
            m = re.search(r"\(\s*inputs:\s*(.*?)\s*;\s*means:", line)
            raw = (m.group(1) if m else "").strip()
            inputs = [] if raw in ("", "none") else [p.strip() for p in _INPUT_PIECE.split(raw) if p.strip()]
            means = (means or "from_scratch").strip()
            if ":" in means and not means.startswith("plain:"):
                means = "plain:" + means.split(":", 1)[1]      # an older run state's ``planning:NAME``
            items.append(rp.SubTask(goal=goal, outcome="" if outcome in (None, "not stated") else outcome,
                                    inputs=inputs, means=means))
        return rp.SubTaskProposal(items=items)

    def with_open_facts(self, proposal, open_before: dict):
        """*proposal* with each bound step's recorded open (missing) names as its check facts, as the live review's
        items carry them (``rechecked``), so the layers that read ``open_values`` see what the user saw."""
        items = []
        for n, item in enumerate(proposal.items, 1):
            names = list(open_before.get(n) or [])
            if names and item.means.kind == "plain":
                item = item.model_copy(update={"check_missing": names, "drafted_means": item.means.name})
            items.append(item)
        return proposal.model_copy(update={"items": items})

    @staticmethod
    def _current_means(edit: dict) -> dict:
        """A recorded edit as the current reader would write it: an older run state's ``planning:NAME`` means is
        ``plain:NAME`` now (the planning commands became execution commands of the same name)."""
        value = edit.get("value")
        if edit.get("field") == "means" and isinstance(value, str) and value.strip().startswith("planning:"):
            return {**edit, "value": "plain:" + value.strip()[len("planning:"):]}
        return edit

    def steps_of(self, proposal, open_before: dict) -> list:
        out = []
        for n, item in enumerate(proposal.items, 1):
            inputs = {each.name: (each.value if each.from_subtask is None else f"from sub-task {each.from_subtask}")
                      for each in item.inputs if each.name}
            command = item.means.name if item.means.kind == "plain" else None
            still_open = [f for f in open_before.get(n, []) if f not in inputs]
            out.append({"n": n, "goal": item.goal, "inputs": inputs, "command": command,
                        "ad_hoc": command is None, "open": still_open})
        return out

    def replay(self, row: dict) -> tuple[str, list | None, list | None]:
        """(outcome, before, after) for one row from its recorded reader calls, or ("n/a", ...) when none."""
        calls = (row.get("read") or {}).get("reader_calls") or []
        if not calls or calls[0].get("edits") is None:
            return "n/a", None, None
        rp, re_ = self.rp, self.re
        open_before = {s["n"]: list(s.get("open") or []) for s in (row.get("proposal") or [])}
        proposal = self.with_open_facts(self.proposal_from_text(calls[0]["proposal"]), open_before)
        before = self.steps_of(proposal, open_before)
        text = row["reply"]
        with rp.workflow_scope(self.folder):
            try:
                proposed = [rp.ProposedEdit.model_validate(self._current_means(e)) for e in calls[0]["edits"]]
                if not proposed:
                    raise rp.NoEditsRead("no edits")
                try:
                    edits = rp._validated_reader_edits(proposal, proposed, text)
                except rp._Unappliable as failed:
                    repairs = [c for c in calls[1:] if c.get("kind") == "repair" and c.get("edits") is not None]
                    if not repairs or not repairs[0]["edits"]:
                        raise failed.error from None
                    repaired = [rp.ProposedEdit.model_validate(self._current_means(e)) for e in repairs[0]["edits"]]
                    edits = rp._proposed_edits_to_engine(proposal, repaired, reply_text=text)
            except rp.PendingItemSlot:
                return "which_step", before, None
            except rp.EditRefused:
                return "refused", before, None
            except rp.EditParseError as exc:
                if isinstance(exc, rp.NoEditsRead) and re_._accept_lead(text):
                    return "ended", before, None
                return "unclear", before, None
            workflow = rp._FolderOnly(self.folder) if self.folder else None
            decision = re_._validate_edits_decision(proposal, tuple(edits), reason=re_.READ_REASON, text=text,
                                                    workflow=workflow)
            name = getattr(decision.verdict, "name", str(decision.verdict))
            if name == "CONFIRM":
                return "ended", before, None
            if name != "EDIT":
                return "unclear" if name == "REPROMPT" else "refused", before, None
            after_proposal = re_.apply_edits(proposal, list(edits))
        return "readback_changed", before, self.steps_of(after_proposal, open_before)


# ----------------------------------------------------------------------------------------------------------------------
# the label-free check on pairs
# ----------------------------------------------------------------------------------------------------------------------

def _signature(base: list, proposal: list) -> tuple:
    """Step count, and the inputs of the steps that came from *base* (added steps are compared by count only)."""
    pairs = dict((j, i) for i, j in align(base, proposal))
    kept = tuple(sorted((base[pairs[j]]["n"], tuple(sorted((k, _norm(v)) for k, v in s["inputs"].items())))
                        for j, s in enumerate(proposal) if j in pairs))
    return len(proposal), kept


def metamorphic(rows: list) -> dict:
    """On pairs where a typed reply IMMEDIATELY followed the free one: did the typed restatement change what the free
    reply produced? The typed reply is code-read, so a change means the free reply left out or got wrong something
    the user then had to type. Uses only recorded data: the typed reply's own next proposal."""
    total = agree = unknown = 0
    for row in rows:
        typed = row.get("typed_followup")
        if not typed or typed.get("n") != row.get("ask", 0) + 1:
            continue
        base = row.get("proposal")
        produced = base if row.get("outcome") in UNREAD_OUTCOMES else row.get("next_proposal")
        final = typed.get("next_proposal")
        if base is None or produced is None:
            continue
        total += 1
        if final is None:
            unknown += 1          # the typed reply ran at once (values only): what it changed is not shown
            continue
        if _signature(base, produced) == _signature(base, final):
            agree += 1
    return {"pairs": total, "agree": agree, "changed_by_typed": total - agree - unknown, "ran_at_once": unknown}


# ----------------------------------------------------------------------------------------------------------------------

def table(results: list, title: str) -> list[str]:
    lines = [title, f"  {'class':15} {'n':>4} " + " ".join(f"{v:>8}" for v in VERDICTS) + f" {'changed*':>8}"]
    by = collections.defaultdict(collections.Counter)
    for cls, v in results:
        by[cls][v] += 1
        by["ALL"][v] += 1
    for cls in [c for c in CLASS_ORDER if c in by] + ["ALL"]:
        c = by[cls]
        n = sum(c.values())
        lines.append(f"  {cls:15} {n:>4} " + " ".join(f"{c[v]:>8}" for v in VERDICTS) + f" {c['changed']:>8}")
    lines.append("  * changed: rows whose label states no structured edit (scored only as unread / accepted / changed)")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("corpus")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--set", choices=["selection", "sealed"], required=True)
    ap.add_argument("--replay", action="store_true", help="re-run the post-model layers on the recorded reader output")
    ap.add_argument("--workflow", help="the workflow folder (copied, never written), for --replay")
    ap.add_argument("--rows", action="store_true", help="list each row's verdict (refused with --set sealed)")
    args = ap.parse_args()
    if args.rows and args.set == "sealed":
        ap.error("the sealed set is scored by class only; per-row output is refused")

    rows = [json.loads(line) for line in open(args.corpus)]
    labels = json.load(open(args.labels))
    chosen = [r for r in rows if r.get("set") == args.set]
    ambiguous = sum(1 for r in chosen if labels.get(r["id"], {}).get("class") == "ambiguous")
    unlabelled = sum(1 for r in chosen if r["id"] not in labels)
    scored = [r for r in chosen if r["id"] in labels and labels[r["id"]]["class"] != "ambiguous"]

    workflows = sorted({r.get("workflow", "unnamed") for r in rows})
    answerers = sorted({r.get("answerer", "not recorded") for r in rows})
    states = collections.Counter(r.get("state") for r in chosen)
    src = collections.Counter(labels[r["id"]]["src"] for r in scored)
    print("Review reader score (bd fix-9cip). Every number is bound to this corpus's composition:")
    print(f"  workflows: {len(workflows)}; answerer: {'; '.join(answerers)}")
    print(f"  set: {args.set}; {len(chosen)} free-text replies from {len(states)} run states "
          f"({', '.join(f'{s}: {n}' for s, n in sorted(states.items()))})")
    print(f"  scored: {len(scored)}; ambiguous (excluded): {ambiguous}; unlabelled: {unlabelled}; "
          f"label source: {src.get('typed', 0)} from the typed reply that followed, {src.get('reading', 0)} by reading")
    print()

    results = []
    per_row = []
    for r in scored:
        label = labels[r["id"]]
        v, facts = verdict(label, r["outcome"], r.get("proposal"), r.get("next_proposal"))
        results.append((label["class"], v))
        per_row.append((r, v, facts))
    for line in table(results, "Recorded (what the review did at the time):"):
        print(line)
    if args.set == "selection":
        goal_only = sum(1 for _r, v, f in per_row if v == "partial" and f.get("extra")
                        and all(c[0] == "goal" for c in f["extra"]) and not f.get("missed"))
        print(f"  of the partial rows, {goal_only} are exact except a goal rewrite")
    print()

    m = metamorphic(chosen)
    print("Label-free check on pairs (a typed reply immediately after the free one, same channel):")
    print(f"  pairs: {m['pairs']}; the typed reply changed what the free reply produced: {m['changed_by_typed']}; "
          f"left it as it was: {m['agree']}; ran at once (not shown): {m['ran_at_once']}")
    print()

    if args.replay:
        rep = Replayer(args.workflow)
        try:
            replayed = []
            na = 0
            agree = 0
            for r in scored:
                outcome, before, after = rep.replay(r)
                if outcome == "n/a":
                    na += 1
                    continue
                label = labels[r["id"]]
                v, _ = verdict(label, outcome, before, after)
                rec, _ = verdict(label, r["outcome"], r.get("proposal"), r.get("next_proposal"))
                agree += v == rec
                replayed.append((label["class"], v))
                if args.rows:
                    print(f"    replay {r['id']} {label['class']:14} {v:9} (recorded {rec})")
            for line in table(replayed, f"Replay of the post-model layers on the recorded reader output "
                                        f"({len(replayed)} rows; {na} without a recorded reader call):"):
                print(line)
            print(f"  replay verdict equals the recorded verdict on {agree} of {len(replayed)}")
        finally:
            rep.close()
        print()

    if args.rows:
        for r, v, facts in per_row:
            label = labels[r["id"]]
            print(f"{r['id']} {label['class']:14} {v:9} {r['outcome']:16} {r['reply'][:90]!r}")
            if facts.get("missed"):
                print(f"    missed: {facts['missed']}")
            if facts.get("extra"):
                print(f"    extra:  {facts['extra']}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""What the real intent decision does on the library benchmarks with NO remote model (bd fix-v9wp).

Measures, on the four library intent benchmarks (``tests/fixtures/intent_benchmarks/library*.json``, 827 cases) and
the library example's own trained head, how often a request is answered outright (right or wrong), asked with the
expected command among the choices, asked without it, or not served, on the plan path and on the deterministic "/"
path; and, on the plan path, the ambiguities with ONE candidate: bound as drafted (``resolution._bind_only_candidate``)
or, for a lone candidate only the local model scored below the 0.2 floor (``resolution.weak_lone_candidate``), asked
with it listed first. Use it before and after a change to the local link, the walk or the plan path's binding.

Read-only, no model call: ``JEV_API_KEY`` is dropped and the run stops if the remote link is available. For every
case it builds a stand-in workflow standing in the case's context (``real_walk_check``'s records, the library's scope
paths, the root at the end of the path) and runs ``intent_loop.resolve`` (``core=False``, the plan path's decision,
and ``core=True``, the deterministic "/" path's), recording the outcome, the command, the choices a question would
offer, and whether the expected command (an escalation case: its ancestor command) is the answer or among the
choices. ``compare`` pairs two such files case by case. About 40 s a run on CPU.

    python scripts/experiments/local_floor_check.py run --out before.json
    python scripts/experiments/local_floor_check.py compare before.json after.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

LIBRARY = REPO / "fastworkflow" / "examples" / "library"
BENCHMARKS = [REPO / "tests" / "fixtures" / "intent_benchmarks" / f"library{s}.json" for s in ("", "_v2", "_v3", "_v4")]
PATHS = {"*": ["*"], "Library": ["Library"], "Book": ["Book", "Library"], "Member": ["Member", "Library"],
         "Record": ["Record", "Library"]}


def _verdict(intent, expected: str, normalize) -> dict:
    from fastworkflow._workflows.plan_metadata_extraction import resolution

    command = normalize(intent.command) if intent.command else None
    choices = [normalize(name) for name in (intent.ambiguous or ())]
    if intent.outcome == "match":
        verdict = "right" if command == expected else "wrong"
    elif intent.outcome == "ambiguous":
        verdict = "asked_with_right" if expected in choices else "asked_without_right"
    else:
        verdict = "none"
    lone = intent.outcome == "ambiguous" and len(choices) == 1
    try:
        weak = resolution.weak_lone_candidate(intent)
    except AttributeError:      # a tree before bd fix-v9wp: every lone candidate is bound
        weak = False
    if not lone:
        binding = "-"
    elif weak:
        binding = "lone_weak_asked_" + ("right" if choices == [expected] else "wrong")
    else:
        binding = "lone_bound_" + ("right" if choices == [expected] else "wrong")
    return {"outcome": intent.outcome, "command": command, "choices": choices, "verdict": verdict,
            "decided_by": intent.decided_by, "binding": binding,
            "lone_local_score": max((float(a.scores[intent.ambiguous[0]]) for a in intent.answers
                                     if lone and intent.ambiguous[0] in a.scores), default=None)}


def cmd_run(args) -> int:
    from dotenv import dotenv_values

    env = {**dotenv_values(LIBRARY / "fastworkflow.env"), **dotenv_values(LIBRARY / "fastworkflow.passwords.env")}
    env.pop("JEV_API_KEY", None)
    import fastworkflow
    from fastworkflow.intent import intent_detector as idt
    from fastworkflow.intent import intent_loop
    from fastworkflow.train import heldout_evaluation as he
    from real_walk_check import _stand_in

    os.environ.pop("JEV_API_KEY", None)
    os.environ.pop("FW_REQUIRE_HEADS", None)
    fastworkflow.init(env_vars=env)
    if idt.matcher_available():
        print("STOP: the remote decision model is available", file=sys.stderr)
        return 2
    rows = []
    folder = str(LIBRARY)
    for file in BENCHMARKS:
        for index, case in enumerate(he.load_benchmark_file(str(file))):
            expected = he.normalize_label((case.expected_label if case.kind == "routing"
                                           else case.expected_ancestor_command) or "")
            stand = _stand_in(folder, PATHS[case.context], "chain-end")
            row = {"id": f"{file.stem}|{index}", "kind": case.kind, "context": case.context,
                   "utterance": case.utterance, "expected": expected}
            for core in (False, True):
                row["cme" if core else "plan"] = _verdict(intent_loop.resolve(stand, case.utterance, core=core),
                                                          expected, he.normalize_label)
            rows.append(row)
    Path(args.out).write_text(json.dumps(rows, indent=0), encoding="utf-8")
    for path in ("plan", "cme"):
        print(path, len(rows), dict(Counter(row[path]["verdict"] for row in rows)))
    return 0


def cmd_compare(args) -> int:
    before = {row["id"]: row for row in json.loads(Path(args.before).read_text())}
    after = {row["id"]: row for row in json.loads(Path(args.after).read_text())}
    for path in ("plan", "cme"):
        print(f"== {path} path ({len(before)} cases)")
        b = Counter(row[path]["verdict"] for row in before.values())
        a = Counter(row[path]["verdict"] for row in after.values())
        for verdict in ("right", "wrong", "asked_with_right", "asked_without_right", "none"):
            print(f"  {verdict:22s} before {b[verdict]:4d}  after {a[verdict]:4d}")
        print("  one-candidate ambiguities: before", dict(Counter(r[path].get("binding", "-") for r in before.values()
                                                                 if r[path].get("binding", "-") != "-")),
              "after", dict(Counter(r[path].get("binding", "-") for r in after.values()
                                    if r[path].get("binding", "-") != "-")))
        moves = Counter((before[i][path]["verdict"], after[i][path]["verdict"]) for i in before
                        if before[i][path] != after[i][path])
        for (old, new), count in sorted(moves.items(), key=lambda item: -item[1]):
            print(f"  changed {old} -> {new}: {count}")
        if args.list:
            for i in before:
                if before[i][path] != after[i][path]:
                    print(f"    [{before[i]['context']}] {before[i]['utterance']!r} expected {before[i]['expected']}:"
                          f" {before[i][path]['outcome']} {before[i][path]['command'] or before[i][path]['choices']}"
                          f" -> {after[i][path]['outcome']} {after[i][path]['command'] or after[i][path]['choices']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_run)
    s = sub.add_parser("compare")
    s.add_argument("before")
    s.add_argument("after")
    s.add_argument("--list", action="store_true")
    s.set_defaults(func=cmd_compare)
    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

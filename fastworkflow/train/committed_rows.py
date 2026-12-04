"""The committed training rows of the framework's own workflows (bd fix-w8oo.1).

A framework workflow (``intent_model_layout.is_framework_workflow``: the plan metadata extraction workflow and the
command metadata extraction workflow) is shared by every application and retrained by any ``fastworkflow train``, on
any machine. Its head must not depend on a local utterance cache or on the trainer's generator model, so its commands'
training rows are SOURCE: ``<workflow>/training_rows.jsonl``, one ``{"command": <qualified label>, "text": <row>}``
per line, in the order the head is fitted on them (a text may repeat). The trainer reads them in place of generation
(``model_pipeline_training.cache_context_command_utterances``) and never calls a generator for such a workflow. The
reserved rows (the bare values, the built-in vague replies), each command's name and description rows and the seed
weights are added by the trainer from the code, as for every workflow, so the file holds the command rows only.

The parameter examples of its commands with parameters are committed the same way, in ``<workflow>/param_examples/``
(``param_examples``): ``fastworkflow train`` copies them into ``___command_info`` and calls no generator.

Editing the file is a reviewed code change: its digest is a training-signature input (``digest``), so an edit
retrains the head. ``fastworkflow`` never writes it during a train. ``python -m fastworkflow.train.committed_rows``
freezes the rows of a trained version (``freeze``) and drafts new rows of one command for a maintainer to review
(``draft``, written outside the workflow).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from typing import Iterable, Mapping, Optional, Sequence

#: The file of a framework workflow's committed command rows, in the workflow folder (beside its held-out corpus).
ROWS_FILENAME = "training_rows.jsonl"
#: What the training signature records in place of the generator digest and persona source for a framework
#: workflow: no generator is read, so editing one retrains nothing.
NO_GENERATOR = "committed rows (no generator)"


#: The folder of a framework workflow's committed parameter examples, one ``<command>_param_labeled.json`` per command
#: with parameters, in the shape ``fastworkflow train`` writes into ``___command_info`` for an application (bd
#: fix-w8oo.1): ``train`` copies each into place and calls no generator.
PARAM_EXAMPLES_DIRNAME = "param_examples"


class CommittedRowsError(ValueError):
    """A framework workflow's committed rows file is missing or does not describe its commands."""


def rows_path(workflow_folderpath: str) -> str:
    return os.path.join(workflow_folderpath, ROWS_FILENAME)


def uses_committed_rows(workflow_folderpath: str) -> bool:
    """Whether *workflow_folderpath* trains from committed rows: exactly the framework's own workflows."""
    from fastworkflow.train import intent_model_layout

    return intent_model_layout.is_framework_workflow(workflow_folderpath)


def read_rows(workflow_folderpath: str) -> dict[str, list[str]]:
    """``{qualified command: [row text, ...]}`` in file order. Raises `CommittedRowsError` naming the file and the
    line when the file is missing, a line is not a ``{"command", "text"}`` object, or a text is empty."""
    path = rows_path(workflow_folderpath)
    if not os.path.isfile(path):
        raise CommittedRowsError(
            f"{path} is missing: a framework workflow trains from its committed rows and never generates them. "
            f"Restore the file from git, or freeze it from a trained version with "
            f"`python -m fastworkflow.train.committed_rows freeze {workflow_folderpath} <version id>`.")
    by_command: dict[str, list[str]] = {}
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise CommittedRowsError(f"{path}:{number}: not JSON ({error.msg})") from None
            if not isinstance(row, dict) or set(row) != {"command", "text"}:
                raise CommittedRowsError(f"{path}:{number}: a row is {{\"command\": ..., \"text\": ...}} and nothing else")
            command, text = row["command"], row["text"]
            if not isinstance(command, str) or not command.strip():
                raise CommittedRowsError(f"{path}:{number}: the command must be a qualified command name")
            if not isinstance(text, str) or not text.strip():
                raise CommittedRowsError(f"{path}:{number}: the text of a row of {command} is empty")
            by_command.setdefault(command, []).append(text)
    return by_command


def rows_for(workflow_folderpath: str, commands: Iterable[str]) -> dict[str, list[str]]:
    """The committed rows of each of *commands* (the labels one context trains). Raises `CommittedRowsError` when a
    command has no rows, naming it; rows of a command the workflow no longer trains are reported by `check`."""
    committed = read_rows(workflow_folderpath)
    wanted = list(commands)
    missing = [command for command in wanted if not committed.get(command)]
    if missing:
        raise CommittedRowsError(
            f"{rows_path(workflow_folderpath)} has no rows for {', '.join(missing)}: every command a framework "
            f"workflow trains needs committed rows. Draft them with `python -m fastworkflow.train.committed_rows "
            f"draft {workflow_folderpath} <command>`, review them and add them to the file.")
    return {command: list(committed[command]) for command in wanted}


def check(workflow_folderpath: str, trained_commands: Iterable[str]) -> list[str]:
    """The problems of the committed rows against the commands the workflow trains: a command with no rows, a
    command in the file the workflow does not train. Empty when they agree."""
    try:
        committed = read_rows(workflow_folderpath)
    except CommittedRowsError as error:
        return [str(error)]
    trained = set(trained_commands)
    problems = [f"{command}: no committed rows" for command in sorted(trained - set(committed))]
    problems += [f"{command}: has committed rows but is not a command this workflow trains"
                 for command in sorted(set(committed) - trained)]
    return problems


def digest(workflow_folderpath: str) -> Optional[str]:
    """The sha256 of the rows file's bytes (a training-signature input), or None when there is no file."""
    path = rows_path(workflow_folderpath)
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def param_examples_path(workflow_folderpath: str, command_name: str) -> str:
    return os.path.join(workflow_folderpath, PARAM_EXAMPLES_DIRNAME, f"{command_name}_param_labeled.json")


def param_examples(workflow_folderpath: str, command_name: str) -> dict:
    """The committed parameter examples of *command_name* (``{command_name, valid_examples, rejected_examples}``).
    Raises `CommittedRowsError` when the file is missing or is not that shape."""
    path = param_examples_path(workflow_folderpath, command_name)
    if not os.path.isfile(path):
        raise CommittedRowsError(
            f"{path} is missing: a framework workflow's parameter examples are committed and never generated. "
            f"Restore it from git, or freeze the current ones with `python -m fastworkflow.train.committed_rows "
            f"freeze-param-examples {workflow_folderpath}`.")
    with open(path, encoding="utf-8") as handle:
        try:
            data = json.load(handle)
        except json.JSONDecodeError as error:
            raise CommittedRowsError(f"{path}: not JSON ({error.msg})") from None
    if not isinstance(data, dict) or data.get("command_name") != command_name or \
            not isinstance(data.get("valid_examples"), list) or not isinstance(data.get("rejected_examples"), list):
        raise CommittedRowsError(f"{path}: must be {{\"command_name\": {command_name!r}, \"valid_examples\": [...], "
                                 f"\"rejected_examples\": [...]}}")
    return data


def freeze_param_examples(workflow_folderpath: str) -> list[str]:
    """Copy the ``___command_info/<command>_param_labeled.json`` files the runtime reads now into the committed
    folder. Returns the command names copied."""
    import glob
    import shutil

    target = os.path.join(workflow_folderpath, PARAM_EXAMPLES_DIRNAME)
    os.makedirs(target, exist_ok=True)
    copied = []
    for source in sorted(glob.glob(os.path.join(workflow_folderpath, "___command_info", "*_param_labeled.json"))):
        shutil.copyfile(source, os.path.join(target, os.path.basename(source)))
        copied.append(os.path.basename(source)[:-len("_param_labeled.json")])
    return copied


def write_rows(path: str, by_command: Mapping[str, Sequence[str]]) -> int:
    """Write *by_command* as a rows file at *path* (commands sorted, each command's rows in order). Returns the rows
    written."""
    count = 0
    with open(path, "w", encoding="utf-8") as handle:
        for command in sorted(by_command):
            for text in by_command[command]:
                handle.write(json.dumps({"command": command, "text": text}, ensure_ascii=False) + "\n")
                count += 1
    return count


def rows_of_version(workflow_folderpath: str, version_id: str) -> dict[str, list[str]]:
    """The command rows a trained embedding-layout version was fitted on, from its ``rows.npz``: the workflow's own
    rows (kinds 0 and 1), without the reserved labels and without the name and description rows (kind 2), which the
    trainer adds from the code."""
    from fastworkflow.train import embedding_head, intent_model_layout
    from fastworkflow.train.embedding_head import RESERVED_LABELS

    model_dir = os.path.join(workflow_folderpath, "___command_info", "versions", version_id,
                             intent_model_layout.WORKFLOW_MODEL_DIRNAME)
    stored = embedding_head.read_row_store(model_dir)
    if stored is None:
        raise CommittedRowsError(f"version {version_id} of {workflow_folderpath} has no row store ({model_dir})")
    with open(os.path.join(model_dir, intent_model_layout.SCOPES_FILENAME), encoding="utf-8") as handle:
        labels = json.load(handle)["labels"]
    by_command: dict[str, list[str]] = {}
    for text, target, kind in zip(stored["texts"], stored["targets"], stored["kinds"]):
        label = labels[int(target)]
        if int(kind) == 2 or label in RESERVED_LABELS:
            continue
        by_command.setdefault(label, []).append(text)
    return by_command


def draft_rows(workflow_folderpath: str, command: str) -> list[str]:
    """A fresh draft of *command*'s rows, generated as an application's command's utterances are (its seeds, then the
    generator's utterances; one model call per persona batch on ``LLM_SYNDATA_GEN``), for a maintainer to review.
    Never read by the trainer."""
    import fastworkflow
    from fastworkflow.core.command_routing import RoutingRegistry

    crd = RoutingRegistry.get_definition(workflow_folderpath, load_cached=False)
    metadata = crd.command_directory.get_utterance_metadata(command)
    generate = metadata.get_generated_utterances_func(workflow_folderpath)
    workflow = fastworkflow.Workflow.create(workflow_folderpath, workflow_id_str=f"draft_rows_{command}")
    try:
        return list(generate(workflow, command))
    finally:
        workflow.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m fastworkflow.train.committed_rows",
                                     description="Freeze or draft a framework workflow's committed training rows.")
    sub = parser.add_subparsers(dest="action", required=True)
    freeze = sub.add_parser("freeze", help="write <workflow>/training_rows.jsonl from a trained version's rows.npz")
    freeze.add_argument("workflow_folderpath")
    freeze.add_argument("version_id")
    freeze_examples = sub.add_parser("freeze-param-examples",
                                     help="copy ___command_info/*_param_labeled.json into <workflow>/param_examples/")
    freeze_examples.add_argument("workflow_folderpath")
    draft = sub.add_parser("draft", help="generate a draft of one command's rows into a file for review "
                                         "(needs the env of `fastworkflow train`)")
    draft.add_argument("workflow_folderpath")
    draft.add_argument("command", help="the qualified command name, e.g. ProposalReview/drop")
    draft.add_argument("--out", required=True, help="the draft file to write; never inside the workflow folder")
    draft.add_argument("--env-file-path", default=None)
    draft.add_argument("--passwords-file-path", default=None)
    args = parser.parse_args(argv)
    folder = os.path.abspath(args.workflow_folderpath)
    if args.action == "freeze-param-examples":
        copied = freeze_param_examples(folder)
        print(f"copied the parameter examples of {', '.join(copied) or 'no command'} into "
              f"{os.path.join(folder, PARAM_EXAMPLES_DIRNAME)}")
        return 0
    if args.action == "freeze":
        count = write_rows(rows_path(folder), rows_of_version(folder, args.version_id))
        print(f"wrote {count} rows to {rows_path(folder)}")
        return 0
    out = os.path.abspath(args.out)
    if os.path.commonpath([out, folder]) == folder:
        print(f"--out must be outside {folder}: the trainer reads only the reviewed {ROWS_FILENAME}", file=sys.stderr)
        return 2
    from fastworkflow.utils.env import init_from_env_files

    init_from_env_files(folder, args.env_file_path, args.passwords_file_path)
    count = write_rows(out, {args.command: draft_rows(folder, args.command)})
    print(f"wrote a draft of {count} rows of {args.command} to {out}; review it, then copy the rows you keep into "
          f"{rows_path(folder)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

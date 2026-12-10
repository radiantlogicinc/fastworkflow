"""A workflow's load problems and the checks of ``fastworkflow check``: ``load_problems`` (what ``fastworkflow
run_cli``, ``train`` and the servers stop on), ``missing_startup_action_problem``, ``field_source_check_problems``
(the ``from_command_output`` sources that are not found), the warnings and notices ``check`` prints, and the two
commands, ``check_main`` and ``object_model_main``.

``fastworkflow check`` writes nothing and fails on a load problem, a field source that is not found, or an object model
page that is not current. ``fastworkflow object_model`` writes the workflow's object model page (``object_model_view``)
to ``<out>/<workflow>.md``.
"""
from __future__ import annotations

import os
import re
from typing import Any, Optional

from fastworkflow.core import object_model_view
from fastworkflow.core.command_context_model import CommandContextModelValidationError


def default_object_model_dir(workflow_folder: str) -> str:
    """``docs/object_models`` next to the workflow folder (``<workflow_folder>/../docs/object_models``), where the
    object model page is written (``<out>/<workflow>.md``) when no ``--out`` is given."""
    return os.path.join(os.path.dirname(os.path.abspath(workflow_folder)), "docs", "object_models")


class LoadProblem(str):
    """One line of ``load_problems``: the text, and whether it stops the workflow.

    ``workflow_wide`` True: a mistake in something the whole workflow shares (``context_inheritance_model.json``, a
    context class file, ``startup_action.json``, ``_workflow.py``, a retired ``_skills`` folder, the runtime problem of
    no agent model and no Jev key): the workflow does not run (``fastworkflow run_cli`` exits 1, the server refuses to
    start, ``train`` stops). False: one command's own mistake: that command does not load and the rest of the
    workflow runs (``run`` prints it, the server logs it, ``train`` still stops). A ``str``, so a caller that only
    prints or compares the lines reads them as before."""

    workflow_wide: bool

    def __new__(cls, text: str, *, workflow_wide: bool) -> "LoadProblem":
        problem = super().__new__(cls, text)
        problem.workflow_wide = workflow_wide
        return problem


def _workflow_wide(lines: list[str]) -> list[LoadProblem]:
    return [LoadProblem(line, workflow_wide=True) for line in lines]


def _of_one_command(lines: list[str]) -> list[LoadProblem]:
    return [LoadProblem(line, workflow_wide=False) for line in lines]


def load_problems(workflow_folder: str, *, runtime: bool = False) -> list[LoadProblem]:
    """The workflow's load problems, one line each. Empty when everything loads. One function for the places a
    developer looks: ``fastworkflow run_cli`` prints them before its first prompt, ``fastworkflow train`` stops on them
    before training, the FastAPI server logs them at startup, and ``fastworkflow check`` fails on them.

    Two classes of mistake, one effect each (bd fix-ftdl.2). A mistake inside ONE command file (it does not parse
    or import, or any check of its classes, fields or declarations fails) is ``<command>: <file>: <message>``: that command does not load and the rest of the workflow does. A
    mistake in something the workflow shares (``context_inheritance_model.json``, a context class file
    ``_<Context>.py``, ``startup_action.json``, ``_workflow.py``, a retired ``_skills`` folder, an underscore file of
    ``_commands/`` that is none of these: helpers live in ``_commands/_shared/``) is one line that names the file: the
    workflow does not load. Each line says which it is (``LoadProblem.workflow_wide``).

    ``runtime=True`` (a process that serves turns, called after ``fastworkflow.init`` so the env files are loaded) adds
    the no-agent-mode startup problem (``no_agent_mode.runtime_problems``: neither ``LLM_AGENT`` nor ``JEV_API_KEY``).
    ``fastworkflow train`` never asks for it: training does not need the agent.
    """
    if runtime:
        # The problems only a process that serves turns has (no agent model and no Jev key); training does not.
        from fastworkflow.core import no_agent_mode

        return load_problems(workflow_folder) + _workflow_wide(no_agent_mode.runtime_problems())
    from fastworkflow.agent import workflow_agent
    from fastworkflow.core.command_directory import check_no_skills_folder, helper_file_problems

    folder = os.path.abspath(workflow_folder)
    try:
        check_no_skills_folder(folder)
    except ValueError as error:
        return _workflow_wide([str(error)])
    root = os.path.join(folder, "_commands")
    if not os.path.isdir(root):
        return []
    definition, definition_lines = _definition_problems(folder)
    split = _workflow_wide(helper_file_problems(folder) + _settings_problems(folder)
                           + workflow_agent.split_file_problems(folder))
    if definition is None:
        return _workflow_wide(definition_lines) + split
    unread = [f"{name}: {error}" for name, error in sorted(definition.command_directory.load_errors.items())]
    return (_of_one_command(unread + _execution_load_problems(definition))
            + _workflow_wide(_context_load_problems(definition) + _startup_problems(folder, definition)) + split)


def _settings_problems(folder: str) -> list[str]:
    """The workflow settings file (``_commands/_workflow.py``, or the removed ``_split.py``) when it does not load: it
    does not import, or its ``class Context`` is malformed (``workflow_agent.split_settings``, whose message names the
    file). Nothing when it loads or there is none."""
    from fastworkflow.agent import workflow_agent

    try:
        workflow_agent.split_settings(folder)
    except Exception as error:  # noqa: BLE001 - a problem line, never a raise
        return [str(error)]
    return []


def _startup_problems(folder: str, definition: Any) -> list[str]:
    """The workflow's ``startup_action.json`` when it cannot start the workflow: it does not parse, names no command
    of the workflow, or names a command that does not load. Nothing when the folder has no such file."""
    import fastworkflow
    from fastworkflow.core.command_directory import command_load_errors

    try:
        action = fastworkflow.workflow_startup_action(folder)
    except ValueError as error:
        return [str(error)]
    if action is None:
        return []
    name = action.command_name
    directory = definition.command_directory
    if name in directory.load_errors or (name in directory.map_command_2_metadata
                                         and command_load_errors(directory, name)):
        return [f"startup_action.json: its command {name!r} does not load (see its own problem), so the workflow "
                "has no startup"]
    if name not in directory.map_command_2_metadata:
        return [f"startup_action.json: command_name {name!r} is no command of this workflow; name the command "
                "that starts it, by its file name in _commands/ (such as \"startup\" for _commands/startup.py)"]
    return []


def missing_startup_action_problem(workflow_folder: str) -> Optional[str]:
    """Why the workflow cannot start, when a process resolved no startup action at all (no ``--startup_action``, no
    ``--startup_command`` and no ``startup_action.json``) and the workflow has a command with no ``Signature``: such a
    command runs only as an action (``CommandDirectory.runs_only_as_action``), so nothing would ever run it and the
    workflow would stand on no record. None when it has no such command. Not a ``load_problems`` line: a server
    session may still pass its own startup action."""
    from fastworkflow.core.command_routing import RoutingRegistry

    directory = RoutingRegistry.get_definition(os.path.abspath(workflow_folder)).command_directory
    core = set(directory.core_command_names)
    names = sorted(name for name in directory.get_execution_commands()
                   if name not in core and directory.runs_only_as_action(name))
    if not names:
        return None
    return (f"{', '.join(names)} has no Signature, so it runs only as the workflow's startup action, and nothing "
            f"names it: write startup_action.json in the workflow folder holding {{\"command_name\": \"{names[0]}\"}}, "
            "or pass --startup_action")


_PY_FILE = re.compile(r"([^\s'\"]+\.py)")


#: A line that opens with the file it is about (a context class file, the removed inheritance file).
_LEADING_FILE = re.compile(r"([^\s'\"]+\.(?:py|json)): ")


def _definition_problems(folder: str) -> tuple[Any, list[str]]:
    """The workflow's routing definition, or None with its load error as problem lines. Building the
    definition imports every command file and checks the retired declarations, so a file that does not
    import or a retired spelling fails it. Such a failure is reported here rather than raised."""
    from fastworkflow.core.command_routing import RoutingRegistry

    try:
        return RoutingRegistry.get_definition(folder), []
    except Exception as error:  # noqa: BLE001 - a problem line, never a raise: run, train and the server print it
        kind = type(error).__name__
        lines = []
        for text in str(error).strip().splitlines() or [""]:
            match = _LEADING_FILE.match(text) or _PY_FILE.search(text)
            if match is None:
                lines.append(f"the workflow's commands do not load: {kind}: {text}")
                continue
            file_name = match.group(1)
            label = os.path.relpath(file_name, folder) if os.path.isabs(file_name) else file_name
            rest = text[len(file_name) + 2:] if text.startswith(file_name + ": ") else text
            lines.append(f"{label}: {kind}: {rest}")
        return None, lines


def _context_load_problems(definition: Any) -> list[str]:
    """Each context callback class that does not load, as its load error: a removed ``instance_label``
    classmethod, or a ``command_context_object`` parameter (``command_context_model.context_class_problems``), and a
    state hook whose partner is missing (``serialization_hooks.hook_pair_problems``)."""
    import fastworkflow
    from fastworkflow.session import serialization_hooks

    problems = []
    for name, metadata in sorted(definition.command_directory.map_context_2_metadata.items()):
        try:
            context_class = definition.context_model.get_context_class(name, fastworkflow.ModuleType.CONTEXT_CLASS)
        except Exception as error:  # noqa: BLE001 - the load error is what the developer needs to see
            problems.append(f"{name}: {error}")
            continue
        if context_class is None:
            # The file exists (a context folder with no callback file is not registered) but its class is not named
            # Context, so every callback of the context was silently ignored (bd fix-qjne.16).
            problems.append(
                f"{name}: {metadata.context_module_path} is the context class file of {name} but defines no class "
                f"{metadata.context_class}; write the callbacks (get_parent, get_displayname, ...) as methods of a "
                f"class named exactly {metadata.context_class}")
            continue
        # a state hook whose partner is missing could never be used (bd fix-ftdl.7.17)
        problems += [f"{name}: {problem}" for problem in serialization_hooks.hook_pair_problems(context_class)]
    return problems


def _execution_load_problems(definition: Any) -> list[str]:
    """Each execution command that does not load, as its load error: every problem found in its file
    (``command_directory.command_load_errors``) and the checks of its Signature's Input (the removed
    ``validate_extracted_parameters``, a retired ``db_lookup``)."""
    import fastworkflow

    problems = []
    for name, metadata in sorted(definition.command_directory.map_command_2_metadata.items()):
        if metadata.framework:
            continue
        try:
            definition.get_command_class(name, fastworkflow.ModuleType.INPUT_FOR_PARAM_EXTRACTION_CLASS)
        except Exception as error:  # noqa: BLE001 - the load error is what the developer needs to see
            problems.append(f"{name}: {error}")
    return problems


def check_kind_list_warnings(workflow_folder: str) -> list[str]:
    """Warnings (not failures) for a ``str`` input field of a command whose
    description lists two or more kind words: the kind-selector detection of
    ``workflow_vocabulary.description_kind_options``. A fixed set of kinds is a ``Literal``. Nothing here
    changes extraction or the vocabulary."""
    from fastworkflow.core.command_directory import CommandDirectory
    from fastworkflow.parameters import workflow_vocabulary as wv

    folder = os.path.abspath(workflow_folder)
    try:
        kinds = wv.kind_words_of(wv.gather_metadata(folder))
        directory = CommandDirectory.load(folder)
    except Exception:  # noqa: BLE001 - without the command metadata there is nothing to check
        return []
    core = set(directory.core_command_names)
    warnings: list[str] = []
    for name in sorted(directory.map_command_2_metadata):
        if name in core:
            continue
        for field, (annotation, description) in wv._input_fields(directory, name).items():
            if annotation is not str:
                continue
            listed = wv.description_kind_options(description, kinds)
            if listed:
                warnings.append(
                    f"warning: {name} input {field!r} is a str field whose description lists kind words "
                    f"({', '.join(sorted(listed))}); if that set is fixed, type it as a Literal of those "
                    "words, so the planner and the screens see the choices")
    return warnings


def check_ungrouped_list_notices(workflow_folder: str) -> list[str]:
    """Notices (not warnings, not failures) for a command whose ``Signature.Output`` has two or more visible
    list-of-scalar fields in no ``table`` group: the page draws them as separate lists. Printed by
    ``fastworkflow check`` only; nothing is read from a field's name and nothing at run time changes."""
    from fastworkflow.parameters import command_arguments
    from fastworkflow.observation_offloading.facts import workflow_signatures

    try:
        signatures = workflow_signatures(os.path.abspath(workflow_folder))
    except Exception:  # noqa: BLE001 - without signatures no command is known
        return []
    notices: list[str] = []
    for name, signature in sorted(signatures.items()):
        output_cls = getattr(signature, "Output", None)
        if not (isinstance(output_cls, type) and hasattr(output_cls, "model_fields")):
            continue
        try:
            notices.extend(command_arguments.ungrouped_list_notices(output_cls, name))
        except Exception:  # noqa: BLE001 - a notice never fails the check
            continue
    return notices


def check_matcher_example_notices(workflow_folder: str) -> list[str]:
    """Notices (never failures) for a command with more ``plain_utterances`` than the matcher shows.

    The remote matcher lists the first ``workflow_agent.MATCHER_EXAMPLES`` of each candidate's utterances;
    the rest still train the local model. Printed by ``fastworkflow check`` only."""
    from fastworkflow.observation_offloading.facts import workflow_signatures
    from fastworkflow.agent.workflow_agent import MATCHER_EXAMPLES

    try:
        signatures = workflow_signatures(os.path.abspath(workflow_folder))
    except Exception:  # noqa: BLE001 - without signatures no command is known
        return []
    notices: list[str] = []
    for name, signature in sorted(signatures.items()):
        try:
            count = len(getattr(signature, "plain_utterances", None) or ())
        except Exception:  # noqa: BLE001 - a notice never fails the check
            continue
        if count > MATCHER_EXAMPLES:
            notices.append(
                f"notice: {name} has {count} plain_utterances; the matcher shows the first "
                f"{MATCHER_EXAMPLES} of {count}. Examples {MATCHER_EXAMPLES + 1}+ train the local model "
                "but the remote matcher does not see them, so the order of the first "
                f"{MATCHER_EXAMPLES} decides how this command is matched.")
    return notices


def check_param_example_notices(workflow_folder: str) -> list[str]:
    """Notices (never failures) for a command whose generated parameter examples were all rejected at its last
    train (bd fix-74k3), read from its ``___command_info/<command>_param_labeled.json``: no accepted example and
    at least one rejected one. The text is the trainer's (``param_example_cache.all_rejected_notice``). Printed by
    ``fastworkflow check`` only; a file that does not read is skipped."""
    import glob
    import json

    from fastworkflow.train.param_example_cache import all_rejected_notice

    info = os.path.join(os.path.abspath(workflow_folder), "___command_info")
    notices: list[str] = []
    for path in sorted(glob.glob(os.path.join(info, "**", "*_param_labeled.json"), recursive=True)):
        try:
            with open(path, encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict) or payload.get("valid_examples"):
            continue
        rejected = payload.get("rejected_examples")
        name = payload.get("command_name")
        if isinstance(rejected, list) and rejected and isinstance(name, str):
            notices.append(all_rejected_notice(name, rejected))
    return notices


def check_main(args) -> int:
    """``fastworkflow check``: write nothing; print the workflow's load problems, the kind-list warnings and the
    notices, then the field sources that are not found and, when a page is expected, whether the object model page is
    current. A page is expected when ``--out`` is given or the page exists at the default place
    (``default_object_model_dir``): a workflow that keeps no page is not failed for it. 1 on any problem, else 0."""
    folder = args.workflow_folder
    command_problems = load_problems(folder)
    if command_problems:
        print("command files that do not load (fastworkflow run_cli, train and the server stop on them):")
        for problem in command_problems:
            print(f"  {problem}")
    for warning in check_kind_list_warnings(folder):
        print(warning)
    for notice in check_ungrouped_list_notices(folder):
        print(notice)
    for notice in check_matcher_example_notices(folder):
        print(notice)
    for notice in check_param_example_notices(folder):
        print(notice)
    if command_problems:
        return 1
    sources = field_source_check_problems(folder, [])
    if sources:
        print("a command's field source is not found:")
        for problem in sources:
            print(f"  {problem}")
    out_dir = args.out or default_object_model_dir(folder)
    page = object_model_view.object_model_path(folder, out_dir)
    page_problems: list[str] = []
    if args.out or os.path.isfile(page):
        try:
            page_problems = object_model_view.check_object_model(folder, out_dir)
        except CommandContextModelValidationError:   # declarations that do not read are a load problem
            page_problems = []
        if page_problems:
            print(f"the object model page is not current (run: fastworkflow object_model {folder}"
                  f"{' --out ' + args.out if args.out else ''}):")
            for problem in page_problems:
                print(f"  {problem}")
        else:
            print(f"the object model page {page} is current")
    if sources or page_problems:
        return 1
    print("no problems found")
    return 0


def object_model_main(args) -> int:
    """``fastworkflow object_model``: write the workflow's object model page to ``<out>/<workflow>.md`` (default
    ``default_object_model_dir``). 1 when the context declarations do not read, else 0."""
    out_dir = args.out or default_object_model_dir(args.workflow_folder)
    try:
        written = object_model_view.write_object_model(args.workflow_folder, out_dir)
    except CommandContextModelValidationError as error:   # declarations that do not read are a load problem
        print(f"the object model cannot be written: {error}")
        return 1
    print(f"object model: {object_model_view.object_model_path(args.workflow_folder, out_dir)} "
          f"({'written' if written else 'unchanged'})")
    return 0


def field_source_check_problems(workflow_folder: str, problems: list[str]) -> list[str]:
    """*problems* followed by every ``from_command_output`` error ``field_sources.resolve_field_sources`` reports
    across the workflow's commands, each once."""
    from fastworkflow.parameters import field_sources

    problems = list(problems)
    folder = os.path.abspath(workflow_folder)
    for err in field_sources.resolve_field_sources(folder).errors:
        formatted = err.format()
        if formatted not in problems:
            problems.append(formatted)
    return problems

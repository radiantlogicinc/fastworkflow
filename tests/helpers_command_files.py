"""Shared test helpers: write a workflow's ``_commands`` folder (the files a test gives), read why a command does not
load, and state a command's ``Input`` as the shared checks read it."""
from __future__ import annotations


def _write(tmp_path, commands: dict[str, str]) -> str:
    """A workflow at *tmp_path* whose ``_commands`` folder holds *commands* (file name without ``.py`` -> text)."""
    folder = tmp_path / "_commands"
    folder.mkdir(parents=True, exist_ok=True)
    for command, text in commands.items():
        (folder / f"{command}.py").write_text(text)
    return str(tmp_path)


def execution_module(field: str, *, doc: str = "Weigh one title.", imports: str = "") -> str:
    """An execution command file whose ``Input`` has one field, as *field* writes it."""
    return (f'{imports}from pydantic import BaseModel, Field\n\n\nclass Signature:\n    """{doc}"""\n\n'
            f'    class Input(BaseModel):\n        {field}\n\n\n'
            'class ResponseGenerator:\n    def __call__(self, workflow, command, command_parameters):\n'
            '        return "done"\n')


def load_error(folder: str, command: str = "bad") -> str:
    """Why *command* of the workflow at *folder* does not load: its lines of ``workflow_checks.load_problems``
    (the rest of the workflow still loads)."""
    from fastworkflow.core.workflow_checks import load_problems
    from fastworkflow.parameters.field_sources import resolve_field_sources

    from fastworkflow.core.command_routing import RoutingRegistry

    resolve_field_sources.cache_clear()
    RoutingRegistry.clear_registry()   # a folder a test writes twice is read again
    lines = [line for line in load_problems(folder) if line.startswith(f"{command}: ")]
    assert lines, f"{command} loads: {load_problems(folder)}"
    return "\n".join(lines)


def stated_command(folder: str, name: str, *, identifiers: tuple = ()):
    """The command *name* of the workflow at *folder*, its ``Input`` stated as ``Param`` records for the shared
    checks (``command_arguments.check_arguments`` and friends), every field parsed (a field the grammar cannot state
    raises ``CommandFormatError``)."""
    import os

    from fastworkflow.parameters import command_arguments as pc
    from fastworkflow.utils import python_utils

    path = os.path.join(folder, "_commands", f"{name}.py")
    module = python_utils.get_module(path, folder)
    model = module.Signature.Input
    params = tuple(pc._parse_param(field, pc._spec_from_field(field, info, path), path)
                   for field, info in model.model_fields.items())
    # the path is the command file's, as the checks read it to find the workflow's vocabulary (its screens)
    return pc.StatedCommand(name=name, description=" ".join((module.Signature.__doc__ or "").split()),
                                     params=params, path=path, identifiers=identifiers, input_model=model)


def stated_commands(folder: str) -> dict:
    """Every command of the workflow at *folder* whose ``Input`` the shared checks can state, by qualified name (a
    command with no ``Input``, or one that does not load, is left out)."""
    from pathlib import Path

    from fastworkflow.parameters import command_arguments as pc

    commands = {}
    root = Path(folder) / "_commands"
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        if any(part.startswith("_") for part in relative.parts):
            continue
        name = relative.with_suffix("").as_posix()
        try:
            commands[name] = stated_command(folder, name)
        except (AttributeError, ImportError, SyntaxError, pc.CommandFormatError):
            continue
    return commands


def refusal_question(command, refusal) -> str:
    """The question put to a person for a refused call of the shared checks (``parameters.ask.word``)."""
    from fastworkflow.parameters import ask

    return ask.word(form=ask.FORM_REFUSAL, command=command, refusal=refusal).text


def refusal_parameter_request(command, refusal):
    """The refused inputs of a call of the shared checks as data (``parameters.ask.word``'s ``request``)."""
    from fastworkflow.parameters import ask

    return ask.word(form=ask.FORM_REFUSAL, command=command, refusal=refusal).request


def refusal_names_an_input(command, refusal) -> bool:
    """Whether a refusal of the shared checks names one of the command's inputs (a value a person can be asked for)."""
    if refusal.fields or (refusal.gaps is not None and refusal.gaps.names):
        return True
    return refusal.gap is not None and any(p.name == refusal.gap.name for p in command.params)

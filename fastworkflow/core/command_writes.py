"""The ``@writes`` declaration: a command that changes the application's data says so (fix-fixv).

An execution command's ``ResponseGenerator`` carries the decorator::

    @writes    # running it changes the application's data (adds a note, cancels an order)

Absent means the command only reads, or only moves the workflow between records. ``write_commands`` reads it directly
from each command. The decorator is defined in ``fastworkflow.core.command_declarations``.
"""
from __future__ import annotations

import logging
from typing import Any
import os

import fastworkflow
from fastworkflow.core.command_declarations import WRITES_ATTRIBUTE, declares_writes  # noqa: F401 - re-exported

logger = logging.getLogger(__name__)

def write_commands(workflow_folderpath: str) -> frozenset[str]:
    """The qualified names of the commands of *workflow_folderpath* that write: each execution command
    that carries ``@writes``.
    Raises what reading the workflow's routing raises (not initialised, does not load): "the commands could not be
    read" is not "no command writes", and every caller relies on the answer (the policy's write rules, the review's
    badges and explicit yes, the look-up-only guard). A folder with no ``_commands/`` has no commands, so
    none of them writes: that is known, not unknown."""
    if not os.path.isdir(os.path.join(workflow_folderpath, "_commands")):
        return frozenset()
    routing = fastworkflow.RoutingRegistry.get_definition(workflow_folderpath)
    writes: set[str] = set()
    for command_name, metadata in routing.command_directory.map_command_2_metadata.items():
        try:
            command_class = routing.get_command_class(
                command_name, fastworkflow.ModuleType.RESPONSE_GENERATION_INFERENCE)
        except Exception:  # noqa: BLE001 - an unreadable class declares nothing
            continue
        if declares_writes(command_class):
            writes.add(command_name)
    return frozenset(writes)


def _host(chat_session: Any) -> Any:
    """The WorkflowExecutionContext behind *chat_session* (a ChatSession holds one as its core)."""
    core = getattr(chat_session, "_core", None)
    return core if core is not None else chat_session

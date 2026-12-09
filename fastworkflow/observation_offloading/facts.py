"""What a command run read: the paging parameters of a command's ``Input``, whether an ``Output`` is a page and which
page a run read, the ``Signature`` of each command of a workflow, and when a run's parameter counts as given.

The paging parameters are the Input parameters named as a row position: ``start`` (``PAGING_PARAMETERS``), typed
``int`` or ``Optional[int]``. An ``Output`` is a page when its ``total`` is an int and its list fields share one length.

A parameter counts as NOT GIVEN (``_given``) when its value is ``None``, text that is empty or spells ``none``/``null``
(what an extractor writes for a missing value), or the "not given" sentinel parameter extraction fills in (the
``NOT_FOUND`` env value) or its invalid-number marker (``INVALID_INT_VALUE`` / ``INVALID_FLOAT_VALUE``).
"""
from __future__ import annotations

import types
import typing
from typing import Any, Iterable, Mapping, Optional

from pydantic import BaseModel


#: Input parameters taken as a row position (a page of the same query).
PAGING_PARAMETERS = ("start",)


def _is_int_annotation(annotation: Any) -> bool:
    """Whether a field annotation is ``int`` or ``Optional[int]`` (not ``bool``, not ``datetime``)."""
    if annotation is int:
        return True
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        args = [arg for arg in typing.get_args(annotation) if arg is not type(None)]
        return len(args) == 1 and args[0] is int
    return False


def paging_parameters(input_model: Any) -> tuple[str, ...]:
    """The paging parameters of a command's ``Input`` (design 2.49, 3.14): the fields named ``start``,
    whose type is ``int`` or ``Optional[int]``, in ``PAGING_PARAMETERS`` order.

    ``()`` for no ``Input`` or no such field: a ``start`` that is a ``datetime`` or a ``skip`` that is
    a ``bool`` is an ordinary field. Every reader of ``PAGING_PARAMETERS`` for a command asks this.
    """
    fields = getattr(input_model, "model_fields", None)
    if not isinstance(fields, Mapping):
        return ()
    return tuple(name for name in PAGING_PARAMETERS
                 if name in fields and _is_int_annotation(fields[name].annotation))


def output_page(output: Any) -> Optional[tuple[int, int]]:
    """``(rows, total)`` of an ``Output`` (a model or its dict) that is a page (design 3.14): its
    ``total`` is an int and its list fields share one length, the rows of one page. None otherwise."""
    values = output.model_dump() if isinstance(output, BaseModel) else output
    if not isinstance(values, Mapping):
        return None
    total = values.get("total")
    if not isinstance(total, int) or isinstance(total, bool):
        return None
    lengths = {len(value) for name, value in values.items()
               if name != "total" and isinstance(value, (list, tuple))}
    if len(lengths) != 1:
        return None
    return lengths.pop(), total


def page_read(run: Any, paging: Iterable[str]) -> Optional[tuple[str, int, int, int]]:
    """``(name, start, rows, total)`` of a run that wrote a page (3.14): the paging parameter it
    was read by (the one its Input gives, else the first of *paging*), the position it started at,
    the rows it listed and the total. None when the run has no Output, or the Output is no page."""
    paging = tuple(paging)
    if not paging or not isinstance(run, Mapping) or not isinstance(run.get("output"), Mapping):
        return None
    page = output_page(run["output"])
    if page is None:
        return None
    given = run["input"] if isinstance(run.get("input"), Mapping) else {}
    name = next((n for n in paging if n in given), paging[0])
    start = given.get(name)
    if not isinstance(start, int) or isinstance(start, bool):
        start = 0
    return name, start, page[0], page[1]


def workflow_signatures(workflow_folderpath: str) -> dict[str, Any]:
    """Each command of the workflow at *workflow_folderpath*, mapped to its ``Signature`` class.

    Commands without a ``Signature`` are left out.
    """
    import fastworkflow
    from fastworkflow.core.command_routing import RoutingRegistry

    routing = RoutingRegistry.get_definition(workflow_folderpath)
    names = {name for commands in routing.contexts.values() for name in commands}
    signatures: dict[str, Any] = {}
    for name in sorted(names):
        try:
            signature = routing.get_command_class(
                name, fastworkflow.ModuleType.INPUT_FOR_PARAM_EXTRACTION_CLASS)
        except Exception:  # noqa: BLE001 - a command with no Signature module
            signature = None
        if signature is not None:
            signatures[name] = signature
    return signatures


def _not_given_sentinels() -> tuple[Any, ...]:
    from fastworkflow.parameters.signatures import INVALID_FLOAT_VALUE, INVALID_INT_VALUE, NOT_FOUND

    return (NOT_FOUND, INVALID_INT_VALUE, INVALID_FLOAT_VALUE)


def _given(value: Any, sentinels: tuple[Any, ...]) -> bool:
    if value is None:
        return False
    if isinstance(value, str) and value.strip().strip("\"'`").lower() in ("", "none", "null"):
        return False
    return not any(_same(value, sentinel) for sentinel in sentinels)


def _same(value: Any, other: Any) -> bool:
    try:
        return bool(value == other)
    except Exception:  # noqa: BLE001 - values that cannot be compared differ
        return False


__all__ = [
    "PAGING_PARAMETERS",
    "output_page",
    "page_read",
    "paging_parameters",
    "workflow_signatures",
]

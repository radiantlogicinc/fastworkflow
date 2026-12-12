"""A classifier check does not choose again, in the same turn, what a refused call of the command ran with (bd fix-9a84).

A field marked ``classifier_confirms`` or ``classifier_decides`` gets its value from the remote check whenever the check
is sure (``check_verdicts``), over the value the caller gave or left out. When that choice makes the command refuse, the
caller's retry with the field left out (or written as its default) is checked again, from nearly the same text, and the
check chooses the same value again: the call is refused again, and an agent can loop on it for the whole turn.

The rule, determinate and with no model call. Within one logical turn, the check's choice for a field is withheld (the
field keeps what the caller gave, a field not given its default) when:

- the command refused, at validation or while it ran, a call whose refusal named that field with that value (a
  ``fastworkflow.Refused`` with ``field=``): ``(command, field, value)``; or
- the command refused a call whose refusal named no field, and the check's choices would make this call's values
  exactly the values that call was checked with (every field, the caller's included): the refused call again. Then
  every choice the check made in this call is withheld.

A value the caller wrote is never withheld (the check did not choose it; the command refuses it as before), a
different value the check chooses is kept, and the memory is emptied when a logical turn begins (``begin_turn``,
called by ``WorkflowExecutionContext._begin_turn``). What is remembered is JSON-safe and saved with the session
(``to_state``, ``load_state``), so a turn suspended on a question keeps it.

Recorded only for a command the framework dispatched: a refusal at the dispatch's validation (the CME's parameter
stage, ``note_validation``) or a ``Refused`` raised while the dispatched command ran (``note_refused``, from
``command_executor._run_response_generator``). A plan part's draft and a composite's sibling calls record nothing.
The values a call was checked with are noted by ``InputForParamExtraction`` at its check stage (``note_checked``)."""
from __future__ import annotations

import json
from typing import Any, Iterable, Mapping, Optional

#: The app workflow's attribute holding what was refused in this turn (a list of JSON-safe dicts).
_MEMORY_ATTR = "_refused_check_calls"
#: The app workflow's attribute holding the values of the last call checked (never saved).
_CHECKED_ATTR = "_last_checked_call"


def _canonical(value: Any) -> str:
    """One text for one value, so values read on different paths compare equal (``True`` and ``True``, ``"a"`` and
    ``"a"``)."""
    return json.dumps(value, sort_keys=True, default=str)


def _leaf(command: str) -> str:
    return str(command or "").split("/")[-1]


def _memory(workflow: Any) -> Optional[list]:
    if workflow is None:
        return None
    memory = getattr(workflow, _MEMORY_ATTR, None)
    if memory is None:
        memory = []
        try:
            setattr(workflow, _MEMORY_ATTR, memory)
        except AttributeError:
            return None
    return memory


def begin_turn(workflow: Any) -> None:
    """A logical turn begins: nothing is refused yet."""
    if workflow is None:
        return
    for attr in (_MEMORY_ATTR, _CHECKED_ATTR):
        try:
            setattr(workflow, attr, [] if attr == _MEMORY_ATTR else None)
        except AttributeError:
            return


def to_state(workflow: Any) -> Optional[list]:
    """What was refused in this turn, JSON-safe; None when nothing was."""
    memory = getattr(workflow, _MEMORY_ATTR, None) if workflow is not None else None
    return [dict(entry) for entry in memory] if memory else None


def load_state(workflow: Any, state: Optional[Iterable]) -> None:
    """Restore what ``to_state`` saved (None or nothing: an empty memory)."""
    if workflow is None:
        return
    entries = [dict(entry) for entry in (state or []) if isinstance(entry, Mapping)]
    try:
        setattr(workflow, _MEMORY_ATTR, entries)
    except AttributeError:
        return


def forget_checked(workflow: Any) -> None:
    """A new validation starts: the values of an earlier check are not this call's."""
    if workflow is not None:
        try:
            setattr(workflow, _CHECKED_ATTR, None)
        except AttributeError:
            return


def note_checked(workflow: Any, command: str, values: Mapping[str, Any]) -> None:
    """The values (every field of the ``Input``) a call of *command* was checked with, after its classifier checks."""
    if workflow is None:
        return
    try:
        setattr(workflow, _CHECKED_ATTR, {"command": str(command),
                                          "values": {name: _canonical(value) for name, value in values.items()}})
    except AttributeError:
        return


def note_refused(workflow: Any, command: str, fields: Iterable[str] = ()) -> None:
    """The dispatched call of *command* whose values were checked last was refused, naming *fields* (none: the call as
    a whole). Remembered for the rest of the turn. Never raises."""
    try:
        checked = getattr(workflow, _CHECKED_ATTR, None) if workflow is not None else None
        if not checked or _leaf(checked["command"]) != _leaf(command):
            return
        setattr(workflow, _CHECKED_ATTR, None)
        memory = _memory(workflow)
        if memory is None:
            return
        values = checked["values"]
        named = [name for name in (fields or ()) if name in values]
        entries = ([{"command": checked["command"], "field": name, "value": values[name]} for name in named]
                   if named else [{"command": checked["command"], "values": dict(values)}])
        for entry in entries:
            if entry not in memory:
                memory.append(entry)
    except Exception:  # noqa: BLE001 - bookkeeping never fails the command
        return


def note_validation(workflow: Any, command: str, diagnostics: Mapping[str, Any]) -> None:
    """After a dispatch's validation: when the ``Input``'s validators refused the values (``validation_hook``, not a
    validator that raised), remember the call, by the fields the refusal named or as a whole."""
    hook = (diagnostics or {}).get("validation_hook") or {}
    if hook.get("message") is None or hook.get("raised"):
        return
    note_refused(workflow, command, hook.get("refused_fields") or ())


def withheld(workflow: Any, command: str, values: Mapping[str, Any], chosen: Mapping[str, Any]) -> dict:
    """``{field: value}``: of the values the check *chosen* in this call of *command* (the fields whose value the check
    set over the caller's), those it may not set (see the module's rule). *values* are every field of the call with
    the check's choices in."""
    memory = getattr(workflow, _MEMORY_ATTR, None) if workflow is not None else None
    if not memory or not chosen:
        return {}
    leaf = _leaf(command)
    canonical = {name: _canonical(value) for name, value in values.items()}
    out = {}
    for entry in memory:
        if _leaf(entry.get("command", "")) != leaf:
            continue
        if "field" in entry:
            name = entry["field"]
            if name in chosen and _canonical(chosen[name]) == entry.get("value"):
                out[name] = chosen[name]
        elif entry.get("values") == canonical:
            out.update(chosen)
    return out

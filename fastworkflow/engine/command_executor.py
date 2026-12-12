import contextlib
import contextvars
import dataclasses
import inspect
import logging
import time
from collections.abc import Mapping

import fastworkflow
from pydantic import BaseModel
from fastworkflow.observability import tracing
from fastworkflow.review import approval_binding
from fastworkflow.core import command_writes, waiting
from fastworkflow.intent import intent_loop
from fastworkflow.core.command_interfaces import CommandExecutorInterface
from fastworkflow.core.command_declarations import (UserApproval, approval_at_least, declared_approval,
                                                    declared_descend, declares_writes)

from fastworkflow import Action, CommandOutput, ChatSession
from fastworkflow.observability.execution_recorder import record_execution, recorder_for
from fastworkflow import ModuleType
from fastworkflow.utils.python_utils import legacy_module_names
from fastworkflow.parameters.signatures import InputForParamExtraction, parameters_with_unfilled
from pathlib import Path
from fastworkflow.core.command_routing import RoutingDefinition
from typing import Optional
from fastworkflow.core.command_context_model import CommandContextModel
from fastworkflow.core.command_directory import CommandDirectory
from fastworkflow.core.workflow import running_command


def _declared_output_model(response_generator_class) -> type | None:
    """The command's own ``Signature.Output`` class, or None when its module declares none.

    Read from the globals of the ``__call__`` that the class defines, so it does not depend on the
    module being registered in ``sys.modules``.
    """
    call = getattr(response_generator_class, "__call__", None)
    namespace = getattr(call, "__globals__", None) or {}
    signature = namespace.get("Signature")
    if signature is None:
        signature = getattr(inspect.getmodule(response_generator_class), "Signature", None)
    output = getattr(signature, "Output", None)
    return output if inspect.isclass(output) and issubclass(output, BaseModel) else None


def paging_line(output, command_parameters) -> str:
    """The paging line a framework-written response ends with when rows remain (design 3.14): the
    rows read, their total and the next page's paging value, e.g. ``Rows 1-20 of 57; next page:
    start=20.`` Empty when the Output is not a page, the command has no paging parameter, or no rows remain.
    """
    from fastworkflow.observation_offloading.facts import output_page, paging_parameters

    paging = paging_parameters(type(command_parameters)) if command_parameters is not None else ()
    page = output_page(output)
    if not paging or page is None or page[0] == 0:
        return ""
    rows, total = page
    given = command_parameters.model_dump(exclude_unset=True) if command_parameters is not None else {}
    name = next((n for n in paging if n in given), paging[0])
    start = getattr(command_parameters, name, None) or 0
    if not isinstance(start, int) or isinstance(start, bool):
        start = 0
    after = start + rows
    if after >= total:
        return ""
    return f"Rows {start + 1}-{after} of {total}; next page: {name}={after}."


def _declared_output_message(command_name: str, returned: str, returned_by: str | None = None) -> str:
    """The call error for a command that declares Signature.Output and returned something else."""
    verb = f"its {returned_by} returned" if returned_by else "returned"
    return (f"{command_name} declares an Output but {verb} {returned}; return the Output, "
            "or CommandResponse(response=..., output=<Output>)")


def command_response_of(result, *, command_name: str, output_model: type | None,
                        returned_by: str | None = None) -> fastworkflow.CommandResponse:
    """The one rule for what a command may return, as a ``CommandResponse`` (design 3.14).

    Applied to a ``ResponseGenerator.__call__`` (by ``frame_command_result``). The short forms, and only these:

    - the command's own ``Signature.Output``, exactly that class: ``response`` is the Output as JSON and
      ``output`` the instance;
    - a ``str``: the text of the response;
    - a ``CommandResponse``: itself (its artifacts and next actions), with ``success`` left to the framework. A
      ``CommandResponse`` with ``success=False`` is a call error: a refusal is ``raise fastworkflow.Refused(message)``.

    A command that declares ``Signature.Output`` must return it, directly or as
    ``CommandResponse(response=..., output=<Output>)``, and the class is exact in both forms (a subclass instance is
    another model, as a different model is). A str, or a CommandResponse without that output, is a call error
    (fix-3rsq.declared-output-required). Anything else, a hand-built ``CommandOutput`` included, fails the call,
    naming the command and the type it returned. A ``TypeError`` is raised for each.
    """
    if isinstance(result, fastworkflow.CommandResponse):
        if result.success is False:
            raise TypeError(
                f"{command_name} returned a CommandResponse with success=False: success is the framework's "
                "to set. Refuse with raise fastworkflow.Refused(message)"
            )
        if output_model is not None and type(result.output) is not output_model:
            returned = "CommandResponse without output" if result.output is None else (
                f"CommandResponse(output={type(result.output).__qualname__})")
            raise TypeError(_declared_output_message(command_name, returned, returned_by))
        return result
    if isinstance(result, str):
        if output_model is not None:
            raise TypeError(_declared_output_message(command_name, "str", returned_by))
        return fastworkflow.CommandResponse(response=result)
    if output_model is not None and type(result) is output_model:
        return fastworkflow.CommandResponse(response=result.model_dump_json(), output=result)
    # the module as the workflow's name for it (a namespace digest written back to the bare basename)
    returned = legacy_module_names(f"{type(result).__module__}.{type(result).__qualname__}")
    if output_model is not None:
        raise TypeError(_declared_output_message(command_name, type(result).__qualname__, returned_by))
    declared = "it declares no Signature.Output" if returned_by else "its ResponseGenerator declares no Signature.Output"
    source = f"its {returned_by}" if returned_by else "its ResponseGenerator"
    raise TypeError(
        f"{command_name} returned {returned}, which is not a short form {source} may return "
        f"({declared}): return that Output, a str or a CommandResponse (artifacts or next actions), "
        "or raise fastworkflow.Refused(message)"
    )


def frame_command_result(result, *, command_name: str, output_model: type | None,
                         command_parameters=None) -> CommandOutput:
    """Wrap what a ``ResponseGenerator.__call__`` returned in a CommandOutput (design 3.14).

    What may be returned is judged by ``command_response_of``. What is
    specific to an execution command is added here: a directly returned Output gets the paging line (``paging_line``)
    after its JSON.
    """
    response = command_response_of(result, command_name=command_name, output_model=output_model)
    if response is result or not isinstance(result, BaseModel):
        return CommandOutput(command_response=response)
    line = paging_line(result, command_parameters)
    if line:
        response.response = f"{response.response}\n{line}"
    return CommandOutput(command_response=response)


def _end_round(chat_session) -> None:
    """The "/" round ends (the one place a command's run clears the mark)."""
    waiting.port_of(chat_session.cme_workflow.context).end_round()


#: The refusal of a command that writes while a part the user asked only to look up runs (bd fix-ftdl.4.3).
LOOK_UP_ONLY_REFUSAL = (
    "{command} was not run: it changes the application's data, and you asked for this part only to be looked up.")


def _look_up_only_refusal(chat_session, workflow_folderpath: str, command_name: str) -> Optional[str]:
    """The refusal for running *command_name* now, or None: a command that writes (``command_writes.write_commands``),
    called while the turn's part that runs is marked read-only (``SubTask.read_only``: the user answered the review
    with "look it up"). Code only, and only as complete as the ``@writes`` marks: a command that writes without the
    mark is not known to write."""
    host = command_writes._host(chat_session)
    running = getattr(host, "_running_part_item", None)
    item = running() if callable(running) else None
    if item is None or not getattr(item, "read_only", False):
        return None
    if command_name not in command_writes.write_commands(workflow_folderpath):
        return None
    return LOOK_UP_ONLY_REFUSAL.format(command=command_name)


def _pending_before_cme_reply(workflow) -> dict:
    """What the CME workflow was in the middle of, read before the router runs (an abort clears it): what it was
    waiting for (``intent_loop.waiting_for``), the command text being processed and the command whose parameters were
    being extracted. Empty when nothing."""
    try:
        from fastworkflow.intent import intent_loop

        context = workflow.context
        pending = {"waiting_for": intent_loop.waiting_for(context),
                   "command": context.get("command"), "command_name": context.get("command_name")}
        return {key: value for key, value in pending.items() if value is not None}
    except Exception:  # noqa: BLE001
        return {}


def _cme_reply_artifacts(output, pending: dict | None) -> dict:
    """Artifacts of the CME replies that were text only: ``aborted`` (what ``abort`` ended, from *pending*, taken before
    it ran) and ``command_choices`` (the command names ``you_misunderstood`` offers, in the order it lists them);
    ``capabilities`` for ``what_can_i_do``. Read from the nested command's typed Output."""
    from fastworkflow.agent.capability_answer import CapabilityListing

    if isinstance(output, CapabilityListing):
        return {"capabilities": output.model_dump(mode="json")}
    if getattr(output, "command_name", None) == "abort" and hasattr(output, "command"):
        return {"aborted": dict(pending or {})}
    if isinstance(getattr(output, "valid_command_names", None), list):
        return {"command_choices": list(output.valid_command_names)}
    return {}


def _no_agent_note(route, workflow) -> str:
    """One plain sentence on a request the deterministic path could not route (an ambiguous intent, or no command), when
    the session has no agent model (``no_agent_mode``): why it was not planned and what to do. Added here, not in the
    router's command file, so the internal workflow's training fingerprint (a hash of those files) does not move.
    Empty in agent mode, for an agent's own call, and for any reply that is not an unrouted request."""
    if workflow is None or route.handled or route.routed or route.command_name is not None \
            or route.parameter_request is not None or route.command_choice:
        return ""    # a reply that offers candidate commands needs a pick, not an explanation of the mode
    try:
        context = workflow.context
        app_workflow = context.get("app_workflow")
        agentic = (not waiting.port_of(context).assistant
                   and app_workflow is not None and bool(app_workflow.context.get("run_as_agent")))
        if agentic or not context.get("no_agent_mode"):
            return ""
    except Exception:  # noqa: BLE001 - a note is never worth failing a reply
        return ""
    from fastworkflow.core.no_agent_mode import NOT_PLANNED_NOTE
    return f"\n{NOT_PLANNED_NOTE}"


def _wildcard_command_output(framed: CommandOutput, pending: dict | None = None, workflow=None) -> CommandOutput:
    """The turn's CommandOutput for the CME router, built from its typed routing result (fix-3rsq.12.3).

    The router (``_workflows/command_metadata_extraction/_commands/wildcard.py``) returns its
    ``Signature.Output``; the framework frames it here. ``success`` is ``routed``; a handled answer
    carries the artifact ``command_handled``; a routed answer carries the extraction the turn reads
    (``command``, ``command_name``, ``cmd_parameters`` and, when the command ran on an enclosing
    record, ``ran_on_context_name`` / ``ran_on_context_clause``). This is what the router returned
    before it returned its Output: the same response text, success and artifacts.
    """
    route = framed.command_response.output
    if route is None or not all(hasattr(route, name) for name in ("handled", "routed", "response")):
        raise TypeError(
            "wildcard must return its Signature.Output (the routing result), "
            f"not {type(route).__qualname__}"
        )
    artifacts: dict = {}
    if route.handled:
        artifacts["command_handled"] = True
    if route.command_name is not None:
        artifacts["command"] = route.command
        artifacts["command_name"] = route.command_name
        artifacts["cmd_parameters"] = route.cmd_parameters
    if route.ran_on_context_clause is not None:
        artifacts["ran_on_context_name"] = route.ran_on_context_name
        artifacts["ran_on_context_clause"] = route.ran_on_context_clause
    if route.reply_intent is not None:
        artifacts["reply_intent"] = route.reply_intent
    if route.parameter_request is not None:
        artifacts["parameter_request"] = route.parameter_request
        # Tagged as the same kind the waiting record of a parameters question has everywhere (``waiting.TABLE``).
        artifacts["question_kind"] = waiting.TABLE[waiting.KIND_PARAMETERS].question_kind
    if route.command_choice:
        # The which-command question, in the one shape every path asks it (`intent_loop.prompt_artifacts`).
        artifacts["question_kind"] = "command_choice"
        artifacts["command_choice"] = route.command_choice
    artifacts.update(_cme_reply_artifacts(route.output, pending))
    return CommandOutput(
        command_response=fastworkflow.CommandResponse(
            response=route.response + _no_agent_note(route, workflow),
            # A which-command question that is out is not a success: nothing ran and the user has still to answer (the
            # one rule of the plan path's question and of the ambiguous one: ``success`` False, the question as data).
            success=route.routed and not route.command_choice,
            artifacts=artifacts,
            output=route.output,
        )
    )


@dataclasses.dataclass(frozen=True)
class _OuterCommand:
    """The command the framework dispatched, which the ``call_response_generator`` calls made while it runs are checked
    against: its name, its marks and its workflow."""
    name: str
    writes: bool
    approval: Optional[UserApproval]
    workflow: object
    #: True for a command the framework dispatched (``_dispatch_response_generator``), False for a direct
    #: ``call_response_generator`` call made with nothing running: only under a dispatched command does a nested call
    #: pick its record (``_owner_record``); under a direct one it keeps the binding its caller made.
    dispatched: bool = False


#: The outermost command running in this context: set by the framework's own dispatch of a command
#: (``_dispatch_response_generator``), never by a ``call_response_generator`` call, so in A calls B calls C, C is checked
#: against A's marks. A ``call_response_generator`` made with no dispatched command running is itself the outermost
#: command: it is not checked, and it is set here for the calls nested in it.
_OUTER_COMMAND: contextvars.ContextVar[Optional[_OuterCommand]] = contextvars.ContextVar(
    "fw_outer_command", default=None)


def _outer_command(response_generator, workflow, command_name: str, *, dispatched: bool = False) -> _OuterCommand:
    generator_class = type(response_generator)
    return _OuterCommand(command_name or _command_name_of(generator_class) or generator_class.__qualname__,
                         declares_writes(generator_class), declared_approval(generator_class), workflow, dispatched)


def _command_name_of(generator_class) -> str:
    """The qualified command name of a command's generator class, read from its file: ``<Context>/<name>`` for
    ``_commands/<Context>/<name>.py``, ``<name>`` for ``_commands/<name>.py``. Empty for a class defined elsewhere."""
    file = getattr(inspect.getmodule(generator_class), "__file__", None)
    parts = Path(file).with_suffix("").parts if file else ()
    if "_commands" not in parts:
        return ""
    at = len(parts) - 1 - parts[::-1].index("_commands")
    return "/".join(parts[at + 1:])


def _declared_input_model(response_generator_class) -> type | None:
    """The command's own ``Signature.Input`` class, or None when it declares none: the ``Signature`` defined beside the
    generator class in its command file, found the way ``_declared_output_model`` finds the Output."""
    call = getattr(response_generator_class, "__call__", None)
    namespace = getattr(call, "__globals__", None) or {}
    signature = namespace.get("Signature")
    if signature is None:
        signature = getattr(inspect.getmodule(response_generator_class), "Signature", None)
    model = getattr(signature, "Input", None)
    return model if inspect.isclass(model) and issubclass(model, BaseModel) else None


def _guard_marks(outer: Optional[_OuterCommand], response_generator, command_name: str) -> None:
    """Refuse a call whose command carries a mark the outer command does not. Each mark is
    checked on its own: ``@writes`` needs an outer ``@writes``; ``@user_approval_for_execution`` needs an outer
    ``@user_approval_for_execution`` of the same level or a stricter one (``approval_at_least``: REQUIRED_ALWAYS is
    stricter than REQUIRED_UNTIL_DELEGATED), since a standing grant on a weaker outer would let an always-ask command
    run unasked. With no outer command, nothing is checked."""
    if outer is None:
        return
    generator_class = type(response_generator)
    missing = []
    if declares_writes(generator_class) and not outer.writes:
        missing.append("@writes")
    needed = declared_approval(generator_class)
    called = command_name or _command_name_of(generator_class) or generator_class.__qualname__
    if needed is not None and outer.approval is not None and not approval_at_least(outer.approval, needed):
        weaker = (f"{outer.name} calls {called}, which is marked @user_approval_for_execution(UserApproval."
                  f"{needed.name}), but {outer.name} is marked @user_approval_for_execution(UserApproval."
                  f"{outer.approval.name}), a weaker level: mark {outer.name}'s ResponseGenerator UserApproval."
                  f"{needed.name} too, so a standing approval of it cannot run {called} unasked")
        raise RuntimeError(weaker if not missing else f"{weaker}; and it is marked @writes, but {outer.name} is not")
    if needed is not None and outer.approval is None:
        missing.append("@user_approval_for_execution")
    if not missing:
        return
    marks = " and ".join(missing)
    raise RuntimeError(
        f"{outer.name} calls {called}, which is marked {marks}, but {outer.name} is not: mark {outer.name}'s "
        f"ResponseGenerator {marks} too, so what it may do is reviewed and approved as {called}'s own run would be")


def call_response_generator(response_generator, workflow, command, command_parameters=None, *,
                            command_name: str = ""):
    """Run another command of the workflow from inside a command, and get its ``CommandOutput`` (public as
    ``fastworkflow.call_response_generator``).

    The command called is named by its generator: ``response_generator`` is an instance of its ``ResponseGenerator``
    class, imported from its command file (``from .lend_book import ResponseGenerator as LendBook`` in a root command,
    ``from ..Member.add_note import ResponseGenerator as AddNote`` in a context folder), never by a string. Its
    ``Input`` is the ``Signature.Input`` defined beside that class in the same file.

    - ``workflow``: the workflow the calling command received.
    - ``command``: the CALLING command's text, as it received it. It is forwarded as it is, never replaced: the called
      command's validators read it as ``command_text``, and a validator that skips itself on an empty text skips for
      the called command as it does for the caller (over MCP or ``/perform_action`` that text can be empty).
    - ``command_parameters``: the called command's values as a ``dict``, which are VALIDATED first with
      ``fastworkflow.parameters.validate.validate`` (the field types, ``Field(pattern=...)`` and the ``Input``'s
      validators, with the validation context ``{"command_text": command, "workflow": workflow, "command":
      <the called command's name>, "given_by_code": True}``), and the command receives the validated ``Input``
      instance: its field defaults, and every value its validators rewrote or set. The values are code's, not a
      model's: no rule that exists only to catch a model inventing a value applies to them (the written-in-the-request
      check of a field marked ``copied_from_command_text`` or ``record_named_in_command_text``, its duplicate-count rule,
      the template-token, pronoun and field-name-echo screens: the extraction's guards, which this path does not run),
      so a value the calling command read from an earlier command's output passes a marked field although the text
      does not write it. Everything that judges the value itself runs. An ``Input``'s own validator that checks a value
      against ``command_text`` reads ``info.context.get("given_by_code")`` to skip that check; never append values to
      ``command`` for it. A key that is no field of the ``Input`` raises ``TypeError``. A
      refusal raises ``fastworkflow.Refused`` with the validator's message and the fields it named (and its
      suggestions, for one field): the calling command never carries on with a refused value, and when it does not
      catch it, the refusal is its own answer. An ``Input`` instance is taken as it is, unvalidated, and ``None`` means a
      command with no ``Input`` (an empty dict is validated, so required fields are refused).
    - ``command_name``: the called command's qualified name for messages and the validation context; by default it is
      read from the file of its generator (``<Context>/<name>``).

    What it returns is what the command's run gives the framework: a ``CommandOutput``. A ``fastworkflow.Refused`` the
    called command raises while it runs is a failed output (``success`` False, the refusal's message), as it is for any
    dispatched command, so check ``output.success``; any other exception propagates.

    Guard: a command marked ``@writes`` may be called only while the command the framework dispatched carries
    ``@writes``, and one marked ``@user_approval_for_execution`` only while it carries ``@user_approval_for_execution``
    at the same level or a stricter one (REQUIRED_ALWAYS is stricter than REQUIRED_UNTIL_DELEGATED); each mark is
    checked on its own, and a call that breaks one raises ``RuntimeError`` naming both commands and the mark (both
    levels, for a weaker approval). The command checked against is the OUTERMOST one: in A calls B calls C, C is checked against
    A, the command the user reviewed or approved. With no dispatched command running (a test, a script or a harness
    calling this directly, as the framework's own dispatch would) the call is itself the outermost command: it is not
    checked (nothing it could be checked against was reviewed or approved, and such a caller could call the
    application directly anyway), and the calls nested in it are checked against ITS marks. The called command is not
    gated, reviewed, policy-checked or traced on its own: to the runtime it is part of the calling command (one
    ``fw.command`` span); a direct call with nothing running is not gated either, as before.

    The record: inside a running command, the called command runs on the record a dispatch of it would pick NOW
    (``_owner_record``: the nearest scope of the current position's lookup path that owns the command, the root for a
    global command), not on the record the calling command was invoked on (which is what ``workflow.record`` reads
    inside the caller until it returns). So after a sibling opened a member, a member command runs on that member and
    a command of an enclosing context on the enclosing record; its validators read the same record. Open first, then
    call the opened record's commands. A move the called command makes is checked as any command's
    (``@descends_to``), and stays: the calling command must then declare that move itself, or make the calls inside
    ``preserve_record(workflow)`` to end where it started. A direct call with nothing running keeps the record the
    caller bound (``workflow._command_context_for_response_generation``), as before, and so do the calls nested in it
    (no ``_owner_record`` lookup: only a command the framework dispatched picks the record of a nested call); inside a
    dispatched command, a call whose owner cannot be resolved keeps the binding in force rather than raise.

    The name is the one this function always had in this module (the executor's own dispatch now goes through
    ``_dispatch_response_generator``); a caller that passes an ``Input`` instance or None gets what it got before.

    Traced as a count, not a span (bd fix-9mb7): under a ``fw.command`` span the call is timed and counted on that
    span's ``sibling_calls`` (``tracing.SiblingLedger``: refused when its values were refused, failed when its output
    failed or it raised, nothing for an ``ask_user`` suspension); with no span open (a direct call, tracing off) nothing
    is recorded.
    """
    ledger = tracing.sibling_ledger()
    if ledger is None:
        return _call_response_generator(response_generator, workflow, command, command_parameters,
                                        command_name=command_name)
    generator_class = type(response_generator)
    name = command_name or _command_name_of(generator_class) or generator_class.__qualname__
    at = ledger.begin(name, declares_writes(generator_class))
    started = time.perf_counter()
    try:
        output = _call_response_generator(response_generator, workflow, command, command_parameters,
                                          command_name=command_name)
    except fastworkflow.Refused as refusal:
        ledger.end(name, at, (time.perf_counter() - started) * 1000, refused=True, message=str(refusal))
        raise
    except BaseException as exc:
        if not tracing.is_control_signal(exc):
            ledger.end(name, at, (time.perf_counter() - started) * 1000, failed=True, message=type(exc).__name__)
        raise
    ok = bool(getattr(output, "success", True))
    response = getattr(getattr(output, "command_response", None), "response", "") or ""
    ledger.end(name, at, (time.perf_counter() - started) * 1000, failed=not ok, message="" if ok else str(response))
    return output


def _call_response_generator(response_generator, workflow, command, command_parameters, *, command_name: str = ""):
    """``call_response_generator`` itself: the guard, the record, the validation and the run."""
    outer = _OUTER_COMMAND.get()
    _guard_marks(outer, response_generator, command_name)
    bind = None
    qualified = command_name or _command_name_of(type(response_generator))
    if outer is not None and outer.dispatched and outer.workflow is workflow and workflow is not None and qualified:
        record = _owner_record_or_current(workflow, qualified)
        if record is not _UNRESOLVED:
            bind = (workflow, record)
    token = _OUTER_COMMAND.set(_outer_command(response_generator, workflow, command_name)) if outer is None else None
    try:
        if isinstance(command_parameters, Mapping):
            command_parameters = _validated_input(response_generator, workflow, command, dict(command_parameters),
                                                  command_name, bind)
        return _run_response_generator(response_generator, workflow, command, command_parameters,
                                       command_name=command_name, bind=bind)
    finally:
        if token is not None:
            _OUTER_COMMAND.reset(token)


def _validated_input(response_generator, workflow, command, values: dict, command_name: str, bind):
    """The called command's ``Input`` built from *values* by its validators (``validate``), on the record it will run
    on; a refusal raises ``fastworkflow.Refused``."""
    from fastworkflow.parameters.validate import RAISED, validate

    generator_class = type(response_generator)
    name = command_name or _command_name_of(generator_class) or generator_class.__qualname__
    input_model = _declared_input_model(generator_class)
    if input_model is None:
        if values:
            raise TypeError(f"{name} declares no Signature.Input, but call_response_generator was given values "
                            f"{sorted(values)}: pass None")
        return None
    unknown = sorted(set(values) - set(input_model.model_fields))
    if unknown:
        raise TypeError(f"{name}: {', '.join(unknown)} {'is no field' if len(unknown) == 1 else 'are no fields'} of "
                        f"its Input (fields: {', '.join(input_model.model_fields)})")
    with running_command(*bind) if bind is not None else running_command():
        checked = validate(input_model, values, command_text=command, workflow=workflow, command_name=name,
                           given_by_code=True)
    refusal = checked.refusal
    if refusal is not None:
        message = f"{refusal.raised}: {refusal.message}" if refusal.kind == RAISED and refusal.raised else \
            refusal.message
        fields = list(refusal.fields) or None
        suggestions = refusal.suggestions.get(fields[0]) if fields and len(fields) == 1 else None
        raise fastworkflow.Refused(message, field=fields, suggestions=list(suggestions) if suggestions else None)
    return checked.instance


def _dispatch_response_generator(response_generator, workflow, command, command_parameters, *,
                                 command_name: str = ""):
    """The framework's own run of a command it dispatched: ``_run_response_generator``, with the command recorded as
    the outer command its ``call_response_generator`` calls are checked against (``_OUTER_COMMAND``)."""
    token = _OUTER_COMMAND.set(_outer_command(response_generator, workflow, command_name, dispatched=True))
    try:
        return _run_response_generator(response_generator, workflow, command, command_parameters,
                                       command_name=command_name, dispatched=True)
    finally:
        _OUTER_COMMAND.reset(token)


def _run_response_generator(response_generator, workflow, command, command_parameters, *, command_name: str = "",
                            bind: Optional[tuple] = None, dispatched: bool = False):
    """Call ``response_generator(workflow, command, command_parameters)`` and frame its result.

    ``command_parameters`` is the filled ``Input``, or None for a command with no ``Input``. A
    ``fastworkflow.Refused`` the call raises is its answer: a failed CommandOutput with the refusal's
    message, and the fields it named as the artifact ``refused_fields`` (``Refused.as_output``; the command ran, so
    nothing is asked again). Any other return is framed by ``frame_command_result``. *bind* is ``(workflow, record)``:
    ``workflow.record`` is *record* while the command runs (``running_command``); None reads the record the dispatch
    bound. *dispatched*: the framework dispatched the command (``_dispatch_response_generator``), so a refusal is noted
    for the turn's classifier checks (``withheld_checks``, bd fix-9a84).
    """
    before = getattr(workflow, "_current_command_context", None)
    assignments = getattr(workflow, "_record_assignments", 0)
    try:
        # workflow.record is the invoked record while the command runs
        with running_command(*bind) if bind is not None else running_command():
            result = response_generator(workflow, command, command_parameters)
    except fastworkflow.Refused as refusal:
        _restore_record(workflow, before)
        if dispatched:
            # the command the framework dispatched refused the values it was called with: its classifier checks do not
            # choose them again in this turn (bd fix-9a84)
            from fastworkflow.parameters import withheld_checks
            withheld_checks.note_refused(workflow, command_name or type(response_generator).__qualname__,
                                         refusal.fields)
        return refusal.as_output()
    except Exception:
        # a command that fails leaves the record where it was; an ask_user suspension (a BaseException) resumes
        # where the command stood, so it keeps its move
        _restore_record(workflow, before)
        raise
    if (refused_move := _check_move(workflow, response_generator, command_name, before, assignments)) is not None:
        return refused_move
    framed = frame_command_result(
        result,
        command_name=command_name or type(response_generator).__qualname__,
        output_model=_declared_output_model(type(response_generator)),
        command_parameters=command_parameters,
    )
    if command_name.endswith(WHAT_CAN_I_DO_COMMAND) and isinstance(result, str):
        _attach_capability_listing(framed, workflow)
    return framed


@contextlib.contextmanager
def preserve_record(workflow):
    """Put the session back where it stood when the block was entered, on a normal exit and on an exception (public as
    ``fastworkflow.preserve_record``).

    For a command that visits several records (assigns ``workflow.record``, or calls a command that moves) and should
    leave the session where it found it: the block's moves are undone, so the command's own move check (a command may
    move the session only onto a context its ``@descends_to`` declares) sees no move. What is saved is the current
    position (inside a command, ``workflow.record`` reads the record the command was invoked on, not the position) and
    the count of record assignments the move check reads.
    """
    position = workflow._current_command_context
    assignments = workflow._record_assignments
    try:
        yield
    finally:
        if workflow._current_command_context is not position:
            workflow.record = position
        workflow._record_assignments = assignments


#: The CME command whose listing is also data. Its command file is part of the internal workflow's training
#: fingerprint, so the data is attached here and not in the file (fix-szfq).
WHAT_CAN_I_DO_COMMAND = "IntentDetection/what_can_i_do"


def _attach_capability_listing(framed: CommandOutput, workflow) -> None:
    """Give a ``what_can_i_do`` answer its listing as data: ``CommandResponse.output`` (a ``CapabilityListing``) and the
    artifact ``capabilities``. The response text is untouched. Best effort: a listing that cannot be built is absent."""
    try:
        from fastworkflow.agent.capability_answer import what_can_i_do_data

        agent_mode = False
        with contextlib.suppress(Exception):
            agent_mode = bool(fastworkflow.chat_session and fastworkflow.chat_session.run_as_agent)
        listing = what_can_i_do_data(workflow, for_agents=agent_mode)
        framed.command_response.output = listing
        framed.command_response.artifacts["capabilities"] = listing.model_dump(mode="json")
    except Exception:  # noqa: BLE001 - never fails the command
        logging.getLogger(__name__).debug("capability listing not attached", exc_info=True)


logger = logging.getLogger(__name__)

def _restore_record(workflow, before) -> None:
    """Put *workflow* back on the record it stood on before a command that moved it failed."""
    if workflow is not None and getattr(workflow, "_current_command_context", before) is not before:
        workflow.record = before


def _check_move(workflow, response_generator, command_name: str, before,
                assignments: int) -> Optional[CommandOutput]:
    """The check of a command that moved the session, after it returned: the failed output, or None.

    A command moved the session when it assigned ``workflow.record`` (``Workflow._record_assignments`` changed while it
    ran) and the session no longer stands on the record it stood on before. Setting ``workflow.root`` (the startup
    command) is a different statement and is no move; a command that declares a move and does not make it has not
    moved. A move to no record (the global scope) is onto no context. A move onto a record fails the command, and the
    record is put back, when:
    - the record's class is no context of the workflow (no ``_commands/<ClassName>/`` folder, no entry of the
      inheritance file);
    - the command's ``@descends_to``, read from the generator class that ran, does not name the record's context or a
      context that context inherits from in ``context_inheritance_model.json`` (a PremiumUser is a User): one rule,
      "a command may move the session only onto a context it declares";
    - the workflow has a root, the record is not it, and its context has no ``get_parent``
      (``Workflow.missing_get_parent``), so the next climb could not go on.
    The framework's own navigation (go_up, reset_context: the core commands, known by name from the command metadata
    extraction workflow, ``_core_command_names``) is not an author's move and is not checked against a declaration.
    """
    if workflow is None or getattr(workflow, "_record_assignments", assignments) == assignments:
        return None
    after = getattr(workflow, "_current_command_context", before)
    if after is before or after is None:
        return None
    target = type(after).__name__
    short = command_name.split("/")[-1] or type(response_generator).__module__.rsplit(".", 1)[-1]
    try:
        folder = workflow.folderpath
        model = fastworkflow.CommandContextModel.load(folder)
        if not workflow.is_context(target, model):
            problem = (f"{short} moved the workflow onto a {target} record, but {target} is no context of the "
                       f"workflow: a context is the folder _commands/{target}/, named exactly as the record's class")
        elif command_name in _core_command_names():
            return None
        elif (declared := declared_descend(type(response_generator))) is None:
            problem = (f'{short} moved the workflow onto a {target} record but declares no @descends_to: a command may '
                       f'move the session only onto a context it declares. Declare @descends_to("{target}") on its '
                       f'ResponseGenerator')
        elif declared != target and declared not in model.inherited_base_contexts(target):
            problem = (f'{short} moved the workflow onto a {target} record but declares @descends_to("{declared}"), '
                       f'and {target} is not {declared} nor a context that inherits from it: a command may move the '
                       f'session only onto a context it declares')
        elif (missing := workflow.missing_get_parent(after)) is not None:
            problem = f"{short} moved the workflow onto a {target} record, but {missing}"
        else:
            return None
    except Exception as error:  # noqa: BLE001 - a move that cannot be checked is not taken on trust (fails closed)
        logger.warning("move check: the contexts of %r could not be read; %r fails", getattr(workflow, "folderpath", None),
                       command_name, exc_info=True)
        problem = (f"{short} moved the workflow onto a {target} record, but the move could not be checked: the "
                   f"workflow's contexts could not be read ({type(error).__name__})")
    _restore_record(workflow, before)
    return CommandOutput(command_response=fastworkflow.CommandResponse(
        response=f"{problem}. The move was undone", success=False))


def _owner_record(workflow, command_name: str):
    """The record a command reached by name runs on: the record of the nearest scope of the lookup path that owns it,
    the root for a global command, the current position for a framework command (``intent_loop.choose``, the decision a
    message's chosen command takes). A command no scope of the path has keeps the current position."""
    chosen = intent_loop.choose(workflow, command_name)
    return chosen.record if chosen is not None else workflow._current_command_context


_UNRESOLVED = object()


def _owner_record_or_current(workflow, command_name: str):
    """``_owner_record`` for a ``call_response_generator`` call inside a dispatched command, or ``_UNRESOLVED`` when the
    owner cannot be worked out (a workflow object without the folder or contexts the lookup reads): the call then keeps
    the binding in force, as a direct call does, rather than fail the calling command over the lookup."""
    try:
        return _owner_record(workflow, command_name)
    except Exception:  # noqa: BLE001 - the lookup is a refinement; the binding in force is the safe answer
        logger.debug("call_response_generator: the record that owns %s could not be resolved; the current binding "
                     "is kept", command_name, exc_info=True)
        return _UNRESOLVED


def _ran_on(workflow, record) -> Optional[tuple[str, str]]:
    """``(context name, clause)`` of the record a command runs on when it is not the current position, else None: what
    the CME's walk reports for a message (``wildcard``), so a direct action is filed the same way."""
    if record is workflow._current_command_context:
        return None
    from fastworkflow.core.context_identity import identity_of
    from fastworkflow.observation_offloading.labels import context_clause

    name, label = identity_of(workflow, record)
    return name, (context_clause(name, label) if record is not None else "")


def _file_under(command_output: CommandOutput, ran_on: Optional[tuple[str, str]]) -> None:
    """File a run on an enclosing record (or the root, for a global command) under that record, as the message path
    does (``_invoke_command_impl``)."""
    if ran_on is None:
        return
    name, clause = ran_on
    command_output.context = name or "global"
    command_output.ran_in_context_name = name
    command_output.ran_in_context_clause = clause


def _core_command_names() -> frozenset[str]:
    # Lazy: workflow_agent imports this module.
    from fastworkflow.agent.workflow_agent import core_command_names

    return core_command_names()


# ------------------------------------------------------------------
# Module-level delegation configuration and exceptions
# ------------------------------------------------------------------

MAX_DELEGATION_DEPTH: int = 10  # Safety limit for delegation hops


class CommandNotFoundError(Exception):
    """Raised when a command cannot be resolved in any accessible context."""


class AlreadyInContextError(CommandNotFoundError):
    """The command enters the context the caller is already in."""


def _annotate_exception(exc: BaseException, **fields) -> None:
    """Stamp routed identity onto an in-flight exception, first writer wins.

    An exception unwinds outward, so the innermost frame that knew the identity
    is the one that owns it; an enclosing dispatch must not overwrite what a
    nested one already stamped. Attribute setting is best-effort — an exception
    with __slots__ refuses it — because losing the annotation is survivable and
    masking the original exception is not.
    """
    for name, value in fields.items():
        # The READ is inside the guard too, not just the write. An exception
        # whose type defines a __getattr__ that raises something other than
        # AttributeError would otherwise propagate out of here and destroy the
        # command's real exception — the precise failure this function's
        # docstring says must never happen, reintroduced by the probe meant to
        # avoid it.
        try:
            if getattr(exc, name, None) is None:
                setattr(exc, name, value)
        except Exception:
            pass


def _policy_rewrite(chat_session, command_name: str, input_obj) -> Optional[str]:
    """The policy guard's rewrite for this command, or None to run it.

    The guard belongs to the agent serving the session right now, looked up at
    each call: distillation swaps agents mid-session, so a reference taken
    earlier could ask the wrong one. None whenever no policy is enabled.
    """
    from fastworkflow.policy.policy_runtime import policy_of

    policy = policy_of(getattr(chat_session, "workflow_tool_agent", None))
    if policy is None:
        return None
    if input_obj is None:
        params = {}
    elif hasattr(input_obj, "model_dump"):
        try:
            params = input_obj.model_dump()
        except Exception:  # noqa: BLE001 - the guard is still consulted
            params = {}
    else:
        params = dict(input_obj) if isinstance(input_obj, dict) else {}
    return policy.guard(command_name, params)


def _annotation(exc: BaseException, name: str):
    """Read an annotation without letting a hostile __getattr__ escape.

    Same reason the write is guarded: this runs while an exception is already
    unwinding, and anything raised here replaces the failure the caller is
    trying to report with one about the reporting.
    """
    try:
        return getattr(exc, name, None)
    except Exception:
        return None


def _resolution_attributes(resolved: dict, *, answered_question: bool, failed: bool) -> dict:
    """The ``fw.command`` keys of how the command was resolved and its values read (noted by the CME's stages:
    ``intent_detection.traced_decision``, ``parameter_extraction.traced_extraction``), each set on every exit (bd
    fix-w2h4). What no stage noted: ``resolved_by`` is ``reply`` when the message answered the question pending before
    it (*answered_question*: a which-command or parameter question, whose reply is read by that question's reader), else
    ``none``; ``parameters_read_by`` is ``none`` (no values were read: a core command, a question asked before any
    command was settled); ``parameters_valid`` is false when the call ended in an error before its values were checked
    (*failed*), else true (nothing was missing or refused)."""
    valid = resolved.get("parameters_valid")
    return {"resolved_by": resolved.get("resolved_by") or ("reply" if answered_question else "none"),
            "parameters_read_by": resolved.get("parameters_read_by") or "none",
            "parameters_valid": (not failed) if valid is None else bool(valid)}


class CommandExecutor(CommandExecutorInterface):
    @classmethod
    def invoke_command(
        cls,
        chat_session: 'fastworkflow.ChatSession',
        command: str,
    ) -> fastworkflow.CommandOutput:
        claim_check = getattr(
            chat_session, "assert_experiment_claim_current", None
        )
        if claim_check is not None:
            claim_check()
        # Whitespace-only text is the same empty command (fix-wfxt): it has no command for intent
        # detection to route, and predict_single_sentence raises on it.
        if not command or not command.strip():
            return CommandOutput(
                command_response=
                    fastworkflow.CommandResponse(
                        response="You just hit the <Enter> key. How about a command or some feedback instead?"
                    )
            )

        # One id per command execution, minted before the span so both sides
        # carry it (arch §12.0 delta 1). This is the join key between the
        # CommandOutput that lands in the turn's record_json and the span that
        # produced it; before it there was none.
        call_id = tracing.new_command_call_id()
        parent_call_id = tracing.current_call_id()

        # fw.command boundary span (observability design §3.1, D3; bd fix-qjne.34).
        # chat_session is duck-typed (WEC, or ChatSession delegating to its
        # core); with no sink or open turn the helpers no-op.
        span = tracing.start_span(
            chat_session,
            tracing.SPAN_COMMAND,
            kind=tracing.KIND_TOOL,
            attributes={
                "raw_command": command,
                tracing.ATTR_COMMAND_CALL_ID: call_id,
                tracing.ATTR_PARENT_CALL_ID: parent_call_id,
            },
        )

        # Context type BEFORE execution (arch §12.0 delta 2). Gated on a span
        # having actually opened, for the same reason the attribute prep below
        # is: with tracing off this work must not run at all.
        context_before = (
            tracing.context_type(cls._active_workflow(chat_session))
            if span is not None
            else None
        )

        # Bound before the try so the error path can still file this dispatch's
        # inner hops when call_scope itself is what raised.
        child_calls: list = []
        resolved: dict = {}
        # Whether the message answers the CME's pending question (its ``resolved_by`` is then ``reply`` unless a stage
        # noted another), read before the dispatch settles it; only when a span is open (bd fix-w2h4). Observation never
        # raises into the dispatch: a read that fails is "no question was pending".
        answered_question = False
        if span is not None:
            try:
                answered_question = intent_loop.waiting_for(chat_session.cme_workflow.context) is not None
            except Exception:
                answered_question = False
        # The command's calls through call_response_generator (bd fix-9mb7), counted while a span is open.
        siblings = tracing.SiblingLedger()
        try:
            # Bind the trace host for the deep NLU emission sites
            # (fw.intent / fw.parameters) — they run several
            # frames down with no reference to the session ([R28]; D3 as
            # amended). call_scope additionally makes this dispatch the parent
            # of every perform_action hop underneath it.
            # How the command was resolved and its values read, noted by the CME's stages (``tracing.note``).
            with tracing.host_scope(chat_session), tracing.call_scope(
                call_id
            ) as child_calls, tracing.facts_for(tracing.SPAN_COMMAND) as resolved, tracing.sibling_scope(
                span is not None
            ) as siblings:
                command_output = cls._invoke_command_impl(chat_session, command)
        except BaseException as exc:
            # CommandCancelledError/AskUserSuspend are BaseException control
            # signals — close the span and always re-raise untouched. Which
            # exceptions those are lives in `tracing`, not here, so this site
            # and the four others cannot drift apart (fix-ajv.19); the local
            # imports that used to name them are gone with the isinstance.
            is_control_signal = tracing.is_control_signal(exc)
            tracing.end_span(
                chat_session,
                span,
                # One mapping, shared with every other dispatch site so they
                # cannot drift apart again. fix-ajv.19.
                status=tracing.status_for_dispatch_exception(exc),
                # Routing usually got far enough to bind these before the
                # generator raised; _invoke_command_impl stamps what it had.
                # Without them the error span was the only one in the taxonomy
                # that could not say which command it covered. fix-ajv.16 FW-3.
                command_name=_annotation(exc, "_fw_command_name"),
                context=_annotation(exc, "_fw_context"),
                attributes={
                    "error_type": type(exc).__name__,
                    # A control signal is not a failure, so it records no outcome.
                    **({} if is_control_signal else {"success": False}),
                    # A suspension is not a failure either: its values were not refused.
                    **_resolution_attributes(resolved, answered_question=answered_question,
                                             failed=not is_control_signal),
                    **tracing.sibling_attributes(siblings),
                },
            )
            if not is_control_signal:
                # A failure is still a dispatch that happened. Without the id,
                # the outcome the caller builds from `exc` cannot be joined to
                # this span or to the record below. fix-ajv.16 FW-1.
                _annotate_exception(exc, _fw_call_id=call_id)
                # Paired with the stamp rather than with the span: an outcome
                # carrying a command_call_id must have an ExecutionRecordRef to
                # join to (tests/test_dispatch_path_conformance.py). Control
                # signals yield no outcome, so they stay unrecorded as before.
                try:
                    record_execution(
                        recorder_for(chat_session),
                        command_call_id=call_id,
                        parent_call_id=parent_call_id,
                        span_id=span.span_id if span is not None else None,
                        child_calls=child_calls,
                    )
                except Exception:
                    # Every other observation site on this path is wrapped so
                    # it cannot mask the command's exception; this one was
                    # bare. Recording is best-effort, unwinding is not.
                    pass
            raise

        # Attribute prep stays inside the never-raise boundary and runs only
        # when a span was actually opened: a user-authored parameters model
        # whose model_dump() raises must not fail the turn, and with tracing
        # off this work must not run at all.
        params_dict = None
        if span is not None:
            try:
                params = command_output.command_parameters
                if hasattr(params, "model_dump"):
                    params_dict = params.model_dump()
                elif isinstance(params, dict):
                    params_dict = params
            except Exception:
                params_dict = None

        # Stamped unconditionally, not only when a span opened: the id is what
        # makes the outcome joinable, and a turn recorded with tracing off can
        # still be read back through a public API.
        command_output.command_call_id = call_id

        context_after = None
        if span is not None:
            workflow = cls._active_workflow(chat_session)
            context_after = tracing.context_type(workflow)
            # The direct ("/") path's command opened before its run stage did: it is filed under the part it ran for
            # (the run part once the CME bound it, else the resolve part that asked).
            if parent_call_id is None and (part := tracing.direct_part_id(chat_session)) is not None:
                span.parent_span_id = part

        tracing.end_span(
            chat_session,
            span,
            status=(
                tracing.STATUS_OK if command_output.success else tracing.STATUS_ERROR
            ),
            command_name=command_output.command_name or None,
            context=command_output.context or None,
            attributes={
                "parameters": params_dict,
                "response_text": command_output.command_response.response or "",
                "success": bool(command_output.success),
                tracing.ATTR_CONTEXT_BEFORE: context_before,
                tracing.ATTR_CONTEXT_AFTER: context_after,
                # The internal CME/core hops this dispatch made, each naming its
                # parent (arch §12.1 item 5). They have no spans of their own, so
                # this ledger is where their correlation lives. An empty list is
                # recorded rather than omitted: "this dispatch made no inner
                # calls" and "nothing captured them" are different facts, and an
                # absent key cannot tell them apart.
                tracing.ATTR_CHILD_CALLS: list(child_calls),
                **_resolution_attributes(resolved, answered_question=answered_question, failed=False),
                **tracing.sibling_attributes(siblings),
            },
        )
        record_execution(
            recorder_for(chat_session),
            command_call_id=call_id,
            parent_call_id=parent_call_id,
            span_id=span.span_id if span is not None else None,
            child_calls=child_calls,
        )
        return command_output

    @staticmethod
    def _active_workflow(chat_session: 'fastworkflow.ChatSession'):
        """The workflow whose command context this dispatch acts on, or None.

        Duck-typed and never raising, like the rest of the tracing seam: this is
        called only to build capture attributes, and a host that cannot answer
        must degrade to an absent context type rather than fail the command.
        """
        try:
            return chat_session.get_active_workflow()
        except Exception:
            return None

    @classmethod
    def _invoke_command_impl(
        cls,
        chat_session: 'fastworkflow.ChatSession',
        command: str,
    ) -> fastworkflow.CommandOutput:
        command_output = cls.perform_action(
            chat_session.cme_workflow, 
            Action(
                command_name = "wildcard",
                command = command)
        )

        if command_output.command_handled:       
            # important to clear the current command mode from the workflow context. A handled output
            # that still holds the CME's question (the nothing-matched which-command question) keeps
            # the round: the next message is the reply to it, as for the other questions.
            if intent_loop.waiting_for(chat_session.cme_workflow.context) is None:
                _end_round(chat_session)
            return command_output
        elif not command_output.success:       
            return command_output

        # The direct ("/") path's command is bound: its run begins (``tracing.enter_direct_run``; nothing on any other path).
        command_name = command_output.command_response.artifacts["command_name"]
        tracing.enter_direct_run(chat_session, command_name)
        input_obj = command_output.command_response.artifacts["cmd_parameters"]
        # Set by the CME walk when the command runs on an enclosing record (None otherwise).
        ran_on_name = command_output.command_response.artifacts.get("ran_on_context_name")
        ran_on_clause = command_output.command_response.artifacts.get("ran_on_context_clause")

        workflow = chat_session.get_active_workflow()
        workflow_name = workflow.folderpath.split('/')[-1]
        context = workflow._current_command_context_displayname

        # A command that writes is refused unrun while a part the user asked only to look up runs (bd fix-ftdl.4.3).
        refusal = _look_up_only_refusal(chat_session, workflow.folderpath, command_name)
        if refusal is not None:
            _end_round(chat_session)
            # Marked so the agent loop neither logs it as an executed action nor lets the policy
            # remember it as run (workflow_agent._execute_workflow_query skips both, as for policy_blocked).
            refused = CommandOutput(
                command_response=fastworkflow.CommandResponse(
                    response=refusal, success=False, artifacts={"write_refused": True}),
                command_name=command_name)
            refused.workflow_name = workflow_name
            refused.context = context
            return refused

        command_routing_definition = fastworkflow.RoutingRegistry.get_definition(
            workflow.folderpath
        )

        response_generation_class = command_routing_definition.get_command_class(
            command_name,
            ModuleType.RESPONSE_GENERATION_INFERENCE,
        )
        if not response_generation_class:
            raise ValueError(
                f"Response generation class not found for command name '{command_name}' "
            )
        # Approval gate (ADR-EXP-025): the one choke point the agent's calls reach. Unannotated and user-originated calls pass straight through.
        held = approval_binding.gate(chat_session, workflow, command_name, input_obj, command)
        if held is not None:
            return held

        response_generation_object = response_generation_class()

        raw_user_message = command
        if "raw_user_message" in workflow.context:
            raw_user_message = workflow.context['raw_user_message']
        if workflow.context.get("by_code") and workflow.context.get("by_code_text"):
            # A step code runs for a bound part: the command's text is the part's checked text, the text its validators
            # read (so a composite's ``call_response_generator`` passes its callees that text, never the whole turn's).
            raw_user_message = workflow.context["by_code_text"]

        # The policy verifier's guard (fastworkflow.policy.policy_runtime), consulted
        # here because only here does the command exist in canonical form: its
        # real name and validated parameters, whatever wording the agent used.
        # A block returns the rewrite as a failed output and nothing executes.
        # All policy logic lives with the guard; this is only the call point.
        if (rewrite := _policy_rewrite(chat_session, command_name, input_obj)) is not None:
            blocked = CommandOutput(
                command_response=fastworkflow.CommandResponse(
                    response=rewrite,
                    success=False,
                    artifacts={"policy_blocked": True},
                )
            )
            blocked.workflow_name = workflow_name
            blocked.context = context
            blocked.command_name = command_name
            blocked.command_parameters = input_obj or None
            _end_round(chat_session)
            return blocked

        try:
            # command_parameters is the filled Input, or None for a command with no Input (3.14).
            command_parameters_class = command_routing_definition.get_command_class(
                command_name, ModuleType.COMMAND_PARAMETERS_CLASS
            )
            command_output = _dispatch_response_generator(
                response_generation_object, workflow, raw_user_message,
                input_obj if command_parameters_class else None,
                command_name=command_name,
            )
        except BaseException as exc:
            # Routing resolved this identity above; the assignments that would
            # publish it onto the CommandOutput sit below the raise, so on
            # failure it died with the frame and every caller had to report the
            # command as unnamed. Carry it out on the exception instead, and
            # re-raise unconditionally — this seam observes, it never handles.
            # fix-ajv.16 FW-2.
            _annotate_exception(
                exc,
                _fw_command_name=command_name,
                _fw_workflow_name=workflow_name,
                _fw_context=context,
                # The command's own code raised (not the framework): the "/" path reports it as the command's failed
                # output (``WorkflowExecutionContext._process_message``), not as a failed turn.
                _fw_raised_by_command=True,
            )
            raise


        # Set the additional attributes
        command_output.workflow_name = workflow_name
        command_output.context = context
        command_output.command_name = command_name
        command_output.command_parameters = input_obj or None
        # A command the walk ran on an enclosing record is filed under that record.
        _file_under(command_output, (ran_on_name or "", ran_on_clause) if ran_on_clause is not None else None)
        # An agent's write the gate let run with no question (code's bound dispatch included), or a call a standing grant
        # let run, is recorded as run in this turn (bd fix-75nj, fix-71h4): the agent's same call again is not run.
        approval_binding.note_agent_run(chat_session, workflow, command_output)

        # important to clear the current command mode from the workflow context
        _end_round(chat_session)

        return command_output

    @classmethod
    def perform_action(
        cls,
        workflow: fastworkflow.Workflow,
        action: fastworkflow.Action,
    ) -> fastworkflow.CommandOutput:
        # The command runs on the record of the scope that owns it, as a message's does (bd fix-ftdl.3); the current
        # position does not move. Its validators and its code both read that record as workflow.record.
        with running_command():
            return cls._perform_action(workflow, action)

    @classmethod
    def _perform_action(
        cls,
        workflow: fastworkflow.Workflow,
        action: fastworkflow.Action,
    ) -> fastworkflow.CommandOutput:  # sourcery skip: extract-method
        workflow._command_context_for_response_generation = _owner_record(workflow, action.command_name)
        ran_on = _ran_on(workflow, workflow._command_context_for_response_generation)

        # One id per dispatch through this method (arch §12.0 delta 1). It is
        # the outermost id on the direct-action, startup-action and MCP paths,
        # and a child id on the internal CME hop that invoke_command makes — in
        # which case call_scope files it under the enclosing command call.
        call_id = tracing.new_command_call_id()
        pending = _pending_before_cme_reply(workflow) if action.command_name == "wildcard" else None

        workflow_name = workflow.folderpath.split('/')[-1]
        context = workflow._current_command_context_displayname

        command_routing_definition = fastworkflow.RoutingRegistry.get_definition(workflow.folderpath)

        response_generation_class = (
            command_routing_definition.get_command_class(
                action.command_name,
                ModuleType.RESPONSE_GENERATION_INFERENCE,
            )
        )
        if not response_generation_class:
            raise ValueError(
                f"Response generation class not found for command name '{action.command_name}'"
            )

        response_generation_object = response_generation_class()

        command_parameters_class = (
            command_routing_definition.get_command_class(
                action.command_name, ModuleType.COMMAND_PARAMETERS_CLASS
            )
        )
        if not command_parameters_class:
            if action.command_name != "wildcard":
                # No values to check, so none were refused (``fw.command`` ``parameters_valid``, bd fix-w2h4).
                tracing.note(tracing.SPAN_COMMAND, parameters_valid=True)
                held = approval_binding.gate(tracing.current_host(), workflow, action.command_name,
                                             None, action.command)
                if held is not None:
                    held.command_call_id = call_id
                    return held
            try:
                with tracing.call_scope(call_id, command_name=action.command_name):
                    command_output = _dispatch_response_generator(
                        response_generation_object, workflow, action.command, None,
                        command_name=action.command_name,
                    )
            except BaseException as exc:
                # Same seam as `_invoke_command_impl`, for the entry point the
                # other one never reaches: perform_action is the direct-action,
                # startup-action and MCP path, and it is also the CME hop
                # invoke_command makes with command_name="wildcard". Routing is
                # already decided here — `action.command_name` names it, and
                # `workflow_name`/`context` were bound above — but the assignments
                # that publish them onto the CommandOutput sit below the raise, so
                # on failure they died with the frame. Carry them out on the
                # exception and re-raise unconditionally: this seam observes, it
                # never handles. First-writer-wins means a nested dispatch that
                # already stamped a more specific identity keeps it. fix-ajv.16
                # FW-2, extended to this path.
                _annotate_exception(
                    exc,
                    _fw_command_name=action.command_name,
                    _fw_workflow_name=workflow_name,
                    _fw_context=context,
                )
                raise
            
            if action.command_name == "wildcard":
                command_output = _wildcard_command_output(command_output, pending, workflow)

            # Validate that response_generation_object returns a CommandOutput, not a string
            if not isinstance(command_output, CommandOutput):
                raise TypeError(f"Response generation object for command '{action.command_name}' did not return a CommandOutput. This indicates an implementation error in the response generator.")

            # Set the additional attributes
            command_output.workflow_name = workflow_name
            command_output.context = context
            command_output.command_name = action.command_name
            command_output.command_call_id = call_id
            _file_under(command_output, ran_on)
            return command_output

        # Always resolve the command's Signature class via create() so
        # the Input's model validators run on the direct-action
        # path the same way they do on the NLU path. Validate even when
        # action.parameters is empty/falsy — context preconditions still apply.
        # A required field the caller leaves out is asked for, as on the NLU path (fix-3rsq.plain-required).
        input_obj = parameters_with_unfilled(command_parameters_class, action.parameters or {})

        input_for_param_extraction = InputForParamExtraction.create(
            workflow, action.command_name, action.command
        )
        is_valid, error_msg, _, _ = input_for_param_extraction.validate_parameters(
            workflow, action.command_name, input_obj
        )
        if not is_valid:
            raise ValueError(
                f"Invalid action parameters for command '{action.command_name}'\n{error_msg}"
            )

        if action.command_name != "wildcard":
            # The caller's values passed validation: whatever the call raises from here on, they were valid
            # (``fw.command`` ``parameters_valid``, bd fix-w2h4).
            tracing.note(tracing.SPAN_COMMAND, parameters_valid=True)
            held = approval_binding.gate(tracing.current_host(), workflow, action.command_name,
                                         input_obj, action.command)
            if held is not None:
                held.command_call_id = call_id
                return held

        try:
            with tracing.call_scope(call_id, command_name=action.command_name):
                command_output = _dispatch_response_generator(
                    response_generation_object, workflow, action.command, input_obj,
                    command_name=action.command_name,
                )
        except BaseException as exc:
            # Same seam as `_invoke_command_impl`, for the entry point the
            # other one never reaches: perform_action is the direct-action,
            # startup-action and MCP path, and it is also the CME hop
            # invoke_command makes with command_name="wildcard". Routing is
            # already decided here — `action.command_name` names it, and
            # `workflow_name`/`context` were bound above — but the assignments
            # that publish them onto the CommandOutput sit below the raise, so
            # on failure they died with the frame. Carry them out on the
            # exception and re-raise unconditionally: this seam observes, it
            # never handles. First-writer-wins means a nested dispatch that
            # already stamped a more specific identity keeps it. fix-ajv.16
            # FW-2, extended to this path.
            _annotate_exception(
                exc,
                _fw_command_name=action.command_name,
                _fw_workflow_name=workflow_name,
                _fw_context=context,
            )
            raise
        
        if action.command_name == "wildcard":
            command_output = _wildcard_command_output(command_output, pending, workflow)

        # Validate that response_generation_object returns a CommandOutput, not a string
        if not isinstance(command_output, CommandOutput):
            raise TypeError(f"Response generation object for command '{action.command_name}' did not return a CommandOutput. This indicates an implementation error in the response generator.")

        # Set the additional attributes
        command_output.workflow_name = workflow_name
        command_output.context = context
        command_output.command_name = action.command_name
        command_output.command_parameters = input_obj or None
        command_output.command_call_id = call_id
        _file_under(command_output, ran_on)

        return command_output

    # MCP-compliant methods
    @classmethod
    def perform_mcp_tool_call(
        cls,
        workflow: fastworkflow.Workflow,
        tool_call: fastworkflow.MCPToolCall,
        command_context: str = '*'
    ) -> fastworkflow.MCPToolResult:
        """
        MCP-compliant tool execution method.
        
        Args:
            workflow: FastWorkflow workflow
            tool_call: MCP tool call request
            workitem_path: The context in which to execute the command. If None, it must be in the arguments.
            
        Returns:
            MCPToolResult: MCP-compliant result format
        """
        try:
            context = tool_call.arguments.get('workitem_path', command_context)
            if not context:
                raise ValueError("Context ('workitem_path') must be provided for an MCP tool call.")

            # Convert MCP tool call to FastWorkflow Action using helper method
            action = fastworkflow.Action(
                command_name=tool_call.name,
                command=tool_call.arguments.get('command', ''),
                parameters=dict(tool_call.arguments.items()),
            )

            # Execute using existing perform_action method. An MCP tool call is agent-originated
            # (owner answer 3); the MCP caller cannot be suspended, so an ask returns its prompt.
            with approval_binding.origin_scope(approval_binding.Origin.AGENT_DIRECT):
                command_output = cls.perform_action(workflow, action)

            # Convert to MCP format
            return command_output.to_mcp_result()

        except Exception as e:
            # Return error in MCP format
            return fastworkflow.MCPToolResult(
                content=[fastworkflow.MCPContent(type="text", text=f"Error: {str(e)}")],
                isError=True
            )

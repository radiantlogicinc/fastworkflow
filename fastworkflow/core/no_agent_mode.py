"""No-agent mode: the framework run without the ReAct agent model (``LLM_AGENT`` not specified).

For a deployment whose client is itself an agent (an MCP or HTTP client). The agent model is the only role
that is absent: routing, parameter extraction, the planner and splitter (``LLM_PLANNER``) and the Jev matcher
are all still used. In this mode:

- a single command runs as always;
- an ad hoc part (no command matched, the means ``from_scratch``) is not planned here: it ends the part as not run and
  comes back as a COMPLETED turn that carries a stop (``fw_not_run``) with a suggested plan.

``agent_model_specified`` is the one place that decides the mode. Everything else reads it through
``WorkflowExecutionContext.no_agent_mode``. With ``LLM_AGENT`` set, nothing in this module is consulted.
"""
from __future__ import annotations

from typing import Any, Optional

import fastworkflow

AGENT_MODEL_ENV = "LLM_AGENT"
PLANNER_MODEL_ENV = "LLM_PLANNER"
JEV_KEY_ENV = "JEV_API_KEY"

#: The artifact key under which a turn lists its stopped or refused parts (a list, one entry per part).
NOT_RUN_ARTIFACT = "fw_not_run"

#: The ``kind`` of a stop entry.
KIND_NOT_RUN_HERE = "not_run_here"

#: The reply that declines a question (which command, a parameter): the part is then not run.
DECLINE_REPLY = "cancel"
#: The sentence a question put to a person ends with (which command, a parameter): a reply is read
#: by that question's reader for its answer and nothing else in it is acted on (bd fix-rpio).
ANSWER_ONLY_NOTE = "Only your answer is read; anything else in the reply is ignored."
#: A question about a command's missing arguments is asked again once after a reply that gives none of them; this
#: many replies in a row with no progress end the part.
MAX_NO_PROGRESS = 2

MODE_BANNER = ("No agent model is set (LLM_AGENT): running in deterministic mode. Ad hoc requests are not planned "
               "here; a request a command fits runs that command.")
MODE_LOG_LINE = ("no-agent mode: LLM_AGENT is not set, so a request a command fits runs that command, and an ad hoc "
                 "request is returned as not run here with a suggested plan.")
#: Added to the reply of a request the deterministic path could not route, when no agent model is configured.
NOT_PLANNED_NOTE = ("This request was not planned because no agent model is configured (LLM_AGENT): name a command "
                    "to run it, or configure the agent model.")
STARTUP_PROBLEM = ("no agent model is set (LLM_AGENT) and no Jev key is set (JEV_API_KEY): one of them is needed. "
                   "Set LLM_AGENT to run the ReAct agent as before, or set JEV_API_KEY to run without an "
                   "agent model (Jev then matches each sub-task to a command).")
#: No base model: every model role falls back to ``LLM_AGENT``, else ``LLM_PLANNER`` (``dspy_utils.resolve_role``).
BASE_MODEL_PROBLEM = ("no model is set: set LLM_AGENT (the agent model, which every other model role falls back to), "
                      "or, to run without an agent model, LLM_PLANNER and JEV_API_KEY.")


def agent_model_specified() -> bool:
    """Whether the ReAct agent model (``LLM_AGENT``) is specified: set and not empty. The one decision of the mode."""
    return bool(str(fastworkflow.get_env_var(AGENT_MODEL_ENV, default="") or "").strip())


def jev_key_specified() -> bool:
    return bool(str(fastworkflow.get_env_var(JEV_KEY_ENV, default="") or "").strip())


def base_model_specified() -> bool:
    """Whether a base model is set: ``LLM_AGENT``, else ``LLM_PLANNER`` (``model_roles.base_role``)."""
    from fastworkflow.utils import model_roles

    return model_roles.base_role(fastworkflow.raw_env_var) is not None


def startup_problem() -> Optional[str]:
    """The startup problem of no-agent mode: neither the agent model nor the Jev key is set. None otherwise."""
    return None if agent_model_specified() or jev_key_specified() else STARTUP_PROBLEM


def runtime_problems() -> list[str]:
    """The problems only a process that serves turns reports (``fastworkflow run_cli``, the server), not training: no
    base model (neither ``LLM_AGENT`` nor ``LLM_PLANNER``), and no agent model with no Jev key."""
    problems = [] if base_model_specified() else [BASE_MODEL_PROBLEM]
    if problem := startup_problem():
        problems.append(problem)
    return problems


def startup_line() -> Optional[str]:
    """The one INFO line naming the mode, or None when the agent model is specified."""
    return None if agent_model_specified() else MODE_LOG_LINE


def run_mode(assistant_requested: bool) -> tuple[bool, Optional[str]]:
    """``(run_as_agent, banner)`` for ``fastworkflow run_cli``: the agent unless ``--assistant`` was asked for or no agent
    model is specified, in which case the run falls back to deterministic (assistant) mode and the banner says so
    plainly (None when nothing fell back)."""
    if assistant_requested:
        return False, None
    if agent_model_specified():
        return True, None
    return False, MODE_BANNER


def numbered(lines: list[str]) -> str:
    """Plan lines as a numbered list, from 1."""
    return "\n".join(f"{index}. {line}" for index, line in enumerate(lines, 1))


def stop_entry(*, command: Optional[str], suggested_plan: str, means: str, sub_task: Optional[int] = None,
               reason: Optional[str] = None, available_commands: Optional[list[dict[str, Any]]] = None,
               request: Optional[str] = None) -> dict[str, Any]:
    """One part not run here, the shape a client reads (``fw_not_run`` is a list of these).

    ``command`` is the bound command (None for an ad hoc part); ``suggested_plan`` numbered text a client may carry
    out; ``means`` the sub-task's means kind; ``sub_task`` the part's number in a split turn; ``reason`` why the part
    was not run. ``available_commands`` is only for an ad hoc part: the execution commands available here, ``{name,
    description, closest}`` each (the closest ones to the part first, see ``available_commands``), and ``request`` the part's own request text.
    """
    entry: dict[str, Any] = {
        "kind": KIND_NOT_RUN_HERE,
        "command": command,
        "suggested_plan": suggested_plan,
        "means": means,
        "sub_task": sub_task,
    }
    if reason:
        entry["reason"] = reason
    if available_commands is not None:
        entry["available_commands"] = list(available_commands)
    if request is not None:
        entry["request"] = request
    return entry


#: The most commands an ad hoc part's answer text lists (the data, ``available_commands``, lists them all).
AD_HOC_LIST_CAP = 12


def available_commands(workflow: Any, distribution: Optional[dict[str, float]] = None) -> list[dict[str, Any]]:
    """The execution commands available here, each ``{name, description, closest}`` (``fw_not_run``'s ``available_commands``
    and the which-command question's ``command_choice`` choices): the application commands of the request's scope path (``intent_loop.scope_path``: the current
    context, its bases and the global scope; the framework's core commands and its own review commands are not
    application commands and are left out, as the which-command question leaves them out). The closest ones to the part
    come first: the commands of *distribution* (the part's decision's scores, ``resolution.command_scores``) at or above
    ``run_listing.UNSURE_CANDIDATE_FLOOR``, at most ``review_proposals.MAX_PLAN_ALTERNATIVES``, most probable first; then
    the rest by name. No command is filtered out. Empty when none is available here."""
    from fastworkflow.agent import run_listing
    from fastworkflow.intent import intent_loop
    from fastworkflow.intent.nlu_labels import is_non_routable
    from fastworkflow.review import review_proposals

    if workflow is None:
        return []
    core = intent_loop._core_names()
    names: list[str] = []
    for context in intent_loop.scope_path(workflow)[0]:
        for name in intent_loop._scope_names(workflow, context, core):
            if name not in names and not is_non_routable(name.split("/")[-1]):
                names.append(name)
    if not names:
        return []
    ranked = sorted(((name, float(p)) for name, p in (distribution or {}).items() if name in names),
                    key=lambda pair: (-pair[1], pair[0]))
    closest = [name for name, p in ranked if p >= run_listing.UNSURE_CANDIDATE_FLOOR][
        :review_proposals.MAX_PLAN_ALTERNATIVES]
    rest = sorted(name for name in names if name not in closest)
    ordered = closest + rest
    descriptions = intent_loop.describe(workflow, ordered)
    return [{"name": name, "description": descriptions.get(name, ""), "closest": name in closest}
            for name in ordered]


def _plan_line(plan: dict[str, Any]) -> str:
    return f"- `{plan['name']}`" + (f": {plan['description']}" if plan.get("description") else "")


def ad_hoc_explanation(entry: dict[str, Any], listed_in: Optional[int] = None) -> str:
    """The code-written answer text of an ad hoc part (no command fits it): that no matching command was found, that
    free planning is not available here, then the commands available here (markdown lists, the closest first and
    labelled, the rest after, at most ``AD_HOC_LIST_CAP`` in all), and the pointer to the suggested plan. *listed_in*:
    the number of an earlier part of the turn that already lists the same commands in full; this part then lists only
    its own closest ones and points there."""
    plans = entry.get("available_commands") or []
    lines = ["No matching command was found for this part. Free planning is not available on this server, because no "
             "agent model is set (LLM_AGENT)."]
    closest = [plan for plan in plans if plan.get("closest")]
    rest = [plan for plan in plans if not plan.get("closest")]
    if not plans:
        lines.append("No commands are available here.")
    else:
        if closest:
            lines.append("The closest commands available here:\n" + "\n".join(map(_plan_line, closest)))
        if rest and listed_in is not None:
            lines.append(f"The other commands available here are listed under part {listed_in}.")
        elif rest:
            shown = rest[:max(AD_HOC_LIST_CAP - len(closest), 0)]
            head = "Other commands available here:" if closest else "Commands available here:"
            block = head + "\n" + "\n".join(map(_plan_line, shown))
            if len(rest) > len(shown):
                block += (f"\n\nand {len(rest) - len(shown)} more; `what can i do` lists everything.")
            lines.append(block)
    lines.append("A suggested plan is in the data (fw_not_run)." if entry.get("suggested_plan")
                 else "No plan could be suggested.")
    return "\n\n".join(lines)


def ran_note(answer: str, command: str) -> str:
    """*answer* of a part that ran bound, with a closing line naming the command that was run (no-agent mode only: the
    client reads the answer text, and the command is otherwise only in the artifacts)."""
    return f"{answer}\n\n(Ran {command}.)" if answer else f"Ran {command}."


def explanation(entry: dict[str, Any], listed_in: Optional[int] = None) -> str:
    """The short, plain, code-written answer text of a part not run here: why, and whether a suggested plan is in the
    data. An ad hoc part lists the commands available here (``ad_hoc_explanation``). The wording of the final answer
    is the client's."""
    command = entry.get("command")
    if command is None and "available_commands" in entry:
        return ad_hoc_explanation(entry, listed_in)
    reason = entry.get("reason") or ("this part needs free planning, which is not run without an agent model "
                                     "(LLM_AGENT)")
    subject = command or "This part"
    suffix = (" A suggested plan is in the data (fw_not_run)." if entry.get("suggested_plan")
              else " No plan could be suggested.")
    return f"{subject} was not run here: {reason}.{suffix}"


def partial_read_sentence(limit: str) -> str:
    """The one sentence that says a paged read stopped at *limit* (``step limit``) with rows still to read, so a count
    in the answer is of the rows read and not of the whole list."""
    return (f"The read stopped at the {limit} with rows still to read: any count above is of a partial read, not of "
            "the whole list.")


def step_limit_note(command: str, read: dict[str, Any]) -> str:
    """The note a run that ran out of steps while paging *command* ends its answer with: the rows read of the total
    the command reported (``read`` is ``{"pages", "rows_read", "total", "rows"}``) and the partial-read sentence."""
    return (f"{command}: {read.get('rows_read')} rows read of {read.get('total')} the command reported.\n"
            f"{partial_read_sentence('step limit')}")


# ---- yes, no and decline: the readers of a reply that consents, confirms or declines ---------------------------------

#: THE words that say yes (owner decision 2026-11-23), read as the whole reply by ``is_yes``: the one reader of every yes
#: that consents or confirms (the approval question, the turn's review, "Did you mean the command 'X'?").
YES_WORDS = frozenset({"yes", "true", "ok", "agreed", "accept", "go"})
_NO = frozenset({"no", "n", "false"})
_DECLINE = frozenset({"cancel", "abort", "stop", "decline", "never mind", "nevermind"})


def _bare(reply: str) -> str:
    """*reply* lower-cased, trimmed, and without trailing sentence punctuation."""
    return " ".join(str(reply or "").lower().split()).strip(" .!")


def is_yes(reply: str) -> bool:
    """Whether *reply* is a yes: the WHOLE reply, case and a trailing ``.`` or ``!`` ignored, is one of ``YES_WORDS``
    (yes, true, ok, agreed, accept, go). The one reader of a yes that consents or confirms; strict on purpose, so
    ``yes please``, ``go ahead`` or ``y`` is no yes."""
    return _bare(reply) in YES_WORDS


def read_yes_no(reply: str) -> Optional[bool]:
    """True for a yes (``is_yes``), False for no / n / false, None for anything else. Strict on purpose: the review
    engine's cues also read ``no changes`` and ``go ahead`` as an accept, which answer a different question."""
    return True if is_yes(reply) else False if _bare(reply) in _NO else None


def declines(reply: str) -> bool:
    """Whether the whole reply declines to decide: cancel, abort, stop, decline, never mind."""
    return _bare(reply) in _DECLINE



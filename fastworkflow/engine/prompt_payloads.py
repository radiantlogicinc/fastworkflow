"""The client-visible description of the question a turn is waiting on (bd fix-fpyb.8, ``docs/pending_state_design.md``).

``payload_of(ctx, held)`` returns ``(question_kind, payload)`` for the turn's waiting record *held*: the kind is the
record's (``waiting.TABLE``), the payload is what its kind's builder reads from the record and the records it points at
(the approval store's record of an approval or a review, the plan resolution's question, the paused decision step).
``("", {})`` when the kind has no payload (the agent's own question). Raises on a lookup failure; the caller
(``WorkflowExecutionContext._describe_pending_prompt``) tags "unknown" then.
"""
from __future__ import annotations

import json
from typing import Any

from fastworkflow.core import no_agent_mode
from fastworkflow.core import waiting as waiting_module


def _json_safe(value):
    return json.loads(json.dumps(value, default=str))


def _approval(ctx, held) -> dict[str, Any]:
    from fastworkflow.core import approval_annotations
    from fastworkflow.review import approval_grants, review_engine

    store = review_engine.store_for(ctx._app_workflow)
    record = store.get(held.payload["record_id"])
    # A REQUIRED_ALWAYS command asks every time: no standing approval is offered for it (bd fix-qjne.11).
    can_always = (record.annotation != approval_annotations.REQUIRED_ALWAYS
                  and approval_grants.identity_key(store.surface, store.channel) is not None)
    return {"approval": _json_safe({
        "command": record.command,
        "parameters": dict(record.binding.get("params") or {}),
        "origin": record.origin,
        # No "irreversible": whether a change can be undone is the author's to say (bd fix-ftdl.7.6).
        "can_always": bool(can_always),
    })}


def _review(ctx, held) -> dict[str, Any]:
    from fastworkflow.review import review_engine, review_proposals

    record = review_engine.store_for(ctx._app_workflow).get(held.payload["record_id"])
    proposal = review_engine.proposal_of(record)
    # The one definition of each part's badge (``SubTaskProposal.badges``): the text shows the same.
    badges = (proposal.badges(ctx._app_workflow.folderpath if ctx._app_workflow else None)
              if isinstance(proposal, review_proposals.SubTaskProposal) else [""] * len(proposal.items))
    # True for a part that needs the explicit yes: it changes data, or (ad hoc) may change it.
    changes_data = [badge in (review_proposals.CHANGES_DATA_BADGE, review_proposals.MAY_CHANGE_DATA_BADGE)
                    for badge in badges]
    items_data = [item.model_dump(mode="json") for item in proposal.items]
    sub_tasks = isinstance(proposal, review_proposals.SubTaskProposal)
    for data, item in zip(items_data, proposal.items):
        # A step's starting plan (bd fix-5puk): the raw fields leave the item, which carries ``starting_plan`` =
        # {text, by, editable, note} instead, absent when the step shows no plan.
        for name in ("planner_plan", "user_plan", "plan_key"):
            data.pop(name, None)
        if sub_tasks and (plan := _starting_plan_data(item, no_agent=ctx.no_agent_mode is True)):
            data["starting_plan"] = plan
    if ctx.no_agent_mode:
        # No agent model: an ad hoc item (means from_scratch) will not be run here; it carries the planner's text
        # plan (``plan_preview``: its starting plan's text, "" when there is none) so the client can carry it out.
        # Others run.
        for data, item in zip(items_data, proposal.items):
            ad_hoc = item.means.kind == "from_scratch"
            data["not_run_here"] = ad_hoc
            if ad_hoc:
                data["plan_preview"] = (data.get("starting_plan") or {}).get("text", "")
    turn_keys = _sub_task_review_keys(ctx, proposal, items_data)
    return {"review": _json_safe({
        "kind": record.kind,
        "title": proposal.title,
        "revision": record.revision,
        "items": items_data,
        "changes_data": changes_data,
        "badges": badges,
        # The replies the shown prompt's hint promises (the text stays as it is).
        "reply_forms": review_engine.reply_forms(
            getattr(record, "rendering", "") or "", proposal, structured=record.turns_seen >= 1,
            no_agent=ctx.no_agent_mode is True),
        **turn_keys,
    })}


def _starting_plan_data(item, *, no_agent: bool) -> dict[str, Any]:
    """The ``starting_plan`` key of a review item (bd fix-5puk): ``text`` (the user's plan, else the planner's), ``by``
    (``you`` or ``planner``), ``editable`` (a ``starting plan N: <steps>`` reply changes it) and ``note`` (what the plan
    is for); {} when the step shows none (``review_proposals.starting_plan_offered`` and a plan text). A step that goes
    to the agent and reads an earlier step's output, with an agent model, gets only the review's line about it as
    ``note`` (``text`` and ``by`` "", ``editable`` False; ``review_proposals.starting_plan_lines``), which the chat card
    shows as a line with no box."""
    from fastworkflow.review import review_proposals

    text = review_proposals.starting_plan_text(item)
    if not text or not review_proposals.starting_plan_offered(item):
        if not no_agent and (lines := review_proposals.starting_plan_lines(0, item, no_agent=False)):
            return {"text": "", "by": "", "editable": False, "note": lines[0]}
        return {}
    note = "not run here" if no_agent else "the agent starts here and revises it as it goes"
    return {"text": text, "by": review_proposals.starting_plan_by(item), "editable": True, "note": note}


def _sub_task_review_keys(ctx, proposal, items_data: list[dict]) -> dict[str, Any]:
    """The additive keys of a sub-task review (bd fix-tlny.7), built here and never in the item dump (``binding`` and
    ``fingerprint`` must not move). The turn's: ``request`` (the message the split made the steps of, "" when the review
    did not come from a split), ``split``, ``unsplit_reply`` (the "don't split" reply, None when it is not offered),
    ``no_agent`` (so a client words the hand-over and don't split by their effect) and ``ad_hoc_badge`` (the badge a step
    handed to the agent would carry). Each item gets, in *items_data* in place: ``bound``, ``command``, ``as_written``,
    ``handed_from`` (only when set), ``blocking`` (``review_proposals.blocks``), ``blocking_text`` (the server's sentence
    for a blocking step, else ""), ``refusal`` (a refusal that names no field, else "") and ``fields``
    (``review_proposals.item_fields``). The facts are worked out again first (``rechecked``, no model call), as the
    accept check does, so the payload, the accept and the review text agree. {} for any other proposal."""
    from fastworkflow.review import review_engine, review_proposals

    if not isinstance(proposal, review_proposals.SubTaskProposal):
        return {}
    workflow = ctx._app_workflow
    folder = workflow.folderpath if workflow is not None else None
    no_agent = getattr(ctx, "no_agent_mode", False) is True
    with review_proposals.workflow_scope(folder):
        fresh = [review_proposals.rechecked(workflow, item) for item in proposal.items]
        for index, (data, item) in enumerate(zip(items_data, fresh), 1):
            bound = item.means.kind != review_proposals.MEANS_FROM_SCRATCH
            blocking = review_proposals.blocks(item, no_agent=no_agent)
            data.update({
                "bound": bound,
                "command": item.means.name if bound and item.means.name else None,
                "as_written": bool(item.as_written),
                "blocking": blocking,
                "blocking_text": (review_proposals.blocked_step_sentence(index, item, no_agent=no_agent)
                                  if blocking else ""),
                "refusal": item.refused_without_field if bound else "",
                "fields": review_proposals.item_fields(workflow, item, no_agent=no_agent) if bound else [],
            })
            if item.handed_from:
                data["handed_from"] = item.handed_from
    request = proposal.request or ""
    return {
        "request": request,
        "split": bool(request),
        "unsplit_reply": (review_engine.UNSPLIT_FORM["reply"]
                          if review_proposals.offers_unsplit(proposal) else None),
        "no_agent": no_agent,
        "ad_hoc_badge": review_proposals.ad_hoc_badge(folder),
    }


def _decision(ctx, held) -> dict[str, Any]:
    """A planning command paused at a step a client decides (no-agent mode, ``_suspend_for_decision``)."""
    decision = held.payload["decision"]
    return {no_agent_mode.PHASE_STEP_ARTIFACT: _json_safe(
        no_agent_mode.phase_step_payload(decision["stop"], decision, decision.get("facts")))}


def payload_of(ctx, held) -> tuple[str, dict[str, Any]]:
    """``(question_kind, payload)`` of *held*; ``("", {})`` when its kind has none."""
    if held.kind in (waiting_module.KIND_INTENT, waiting_module.KIND_PARAMETERS):
        # A question of the turn's resolution: which command a part gets, or a bound plan's missing values.
        from fastworkflow._workflows.plan_metadata_extraction import resolution

        kind, payload = resolution.prompt(held)
        return kind, _json_safe(payload)
    builder = {waiting_module.KIND_APPROVAL: _approval, waiting_module.KIND_REVIEW: _review,
               waiting_module.KIND_DECISION: _decision}.get(held.kind)
    return (held.question_kind, builder(ctx, held)) if builder is not None else ("", {})

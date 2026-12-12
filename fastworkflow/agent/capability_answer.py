"""The ``what_can_i_do`` listing as data (``CapabilityListing``, ``what_can_i_do_data``)."""
from __future__ import annotations

from pydantic import BaseModel

from fastworkflow.core.command_metadata_api import CommandMetadataAPI, _approval_marker


class CapabilityListing(BaseModel):
    """The listing ``IntentDetection/what_can_i_do`` writes as text, as data (fix-szfq).

    ``workflow``: ``{name, contexts, context_inheritance}`` as the "Workflow Definition:" block shows them (``global``
    for ``*``; only contexts with parents in ``context_inheritance``). ``context``: the display name of the current
    context. ``commands``: one entry per command the text lists, in its order, each ``{name, qualified_name, context,
    approval_marker, description, parameters, outputs, sample_utterances}``: ``name`` without the approval
    marker the text appends to it (that is ``approval_marker``, "" for none), ``description`` the docstring line the text prints ("" when the command has none), ``parameters``/``outputs`` lists of ``{name, type, description, examples, available_from}`` (a parameter
    also ``pattern`` in agent mode, as the text; an output's ``examples`` are in this data but not in the text, which
    renders only a parameter's, fix-xj0x), ``sample_utterances`` the first two."""
    workflow: dict = {}
    context: str = ""
    commands: list[dict] = []


def what_can_i_do_data(workflow, for_agents: bool) -> CapabilityListing:
    """The listing of the CME command ``what_can_i_do`` run on *workflow* (the CME workflow), from the metadata its
    text is rendered from (``CommandMetadataAPI.get_enhanced_command_info``, the same sort and filter)."""
    from fastworkflow.core.command_context_model import get_workflow_info

    app_workflow = workflow.context["app_workflow"]
    active = app_workflow._current_command_context_name
    info = get_workflow_info(app_workflow.folderpath)

    def shown(name: str) -> str:
        return "global" if name == "*" else name

    inheritance = {shown(ctx): [shown(p) for p in parents]
                   for ctx, parents in sorted((info.get("context_inheritance_model") or {}).items()) if parents}
    meta = CommandMetadataAPI.get_enhanced_command_info(
        subject_workflow_path=app_workflow.folderpath, cme_workflow_path=workflow.folderpath,
        active_context_name=active)

    def fields(items: list[dict], with_pattern: bool = False) -> list[dict]:
        listed = []
        for item in items or []:
            entry = {"name": item.get("name", ""),
                     "type": CommandMetadataAPI._simplify_type_str(item.get("type", "")),
                     "description": item.get("description", "") or "",
                     "examples": list(item.get("examples", []) or []),
                     "available_from": item.get("available_from")}
            if with_pattern and (pattern := item.get("pattern")):
                entry["pattern"] = str(getattr(pattern, "pattern", pattern))
            listed.append(entry)
        return listed

    commands = []
    for cmd in sorted(meta.get("commands", []), key=lambda x: x.get("name", "")):
        qualified = cmd.get("qualified_name", "")
        doc = " ".join(str(cmd.get("doc_string") or "").split())
        marker = _approval_marker(app_workflow.folderpath, qualified)
        commands.append({
            "name": cmd["name"], "qualified_name": qualified, "context": shown(active),
            "approval_marker": marker,
            "description": doc,
            "parameters": fields(cmd.get("inputs"), with_pattern=for_agents),
            "outputs": fields(cmd.get("outputs")),
            "sample_utterances": list(cmd.get("plain_utterances", []) or [])[:2],
        })
    return CapabilityListing(
        workflow={"name": info.get("workflow_name"),
                  "contexts": [shown(ctx) for ctx in info.get("available_contexts") or []],
                  "context_inheritance": inheritance},
        context=shown(active), commands=commands)

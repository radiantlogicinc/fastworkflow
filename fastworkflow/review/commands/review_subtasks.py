"""review_subtasks: review the sub-tasks of a request with the user, then return the accepted ones.

A framework execution command (global scope, lowest precedence; ``framework=True``, so it is in no listing, head
label, training input or load check). It makes one ``review_proposal`` call (``fastworkflow.call_response_generator``):
the framework's review loop builds the round-1 proposal from the sub-tasks the request names, asks the user (the call
suspends the turn on the prompt, ``AskUserSuspend``), applies their edits and returns only on accept or decline. On
accept the framework runs this command again under the accepted record (``review_engine.approved_review``), and the
accepted proposal is this command's typed Output. Started by the engine, never by the agent
(``WorkflowExecutionContext.run_framework_command``; design 6.2).
"""
import json

import fastworkflow
from pydantic import BaseModel, Field

from fastworkflow.review.commands.review_proposal import ResponseGenerator as ReviewProposal
from fastworkflow.review.review_proposals import SubTask


class Signature:
    """Review the sub-tasks of a request with the user before they run."""

    plain_utterances = ["review the sub-tasks with me first", "split this request and let me check it"]

    class Input(BaseModel):
        subtasks: str = Field(description="the sub-tasks of the request, separated by semicolons (or the draft token "
                                          "the sub-task gate passes, whose draft it holds)")

    class Output(BaseModel):
        items: list[SubTask] = Field(description="the sub-tasks the user accepted")


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 command_parameters: Signature.Input) -> Signature.Output:
        # The framework file is not under ``_commands/``: the called command's name is given, not read from its path.
        output = fastworkflow.call_response_generator(
            ReviewProposal(), workflow, command, {"items": command_parameters.subtasks},
            command_name="review_proposal")
        if not output.success:
            raise fastworkflow.Refused(output.command_response.response or "the review did not return a proposal")
        accepted = output.command_response.output
        text = accepted["accepted"] if isinstance(accepted, dict) else accepted.accepted
        return Signature.Output(items=[SubTask(**item) for item in json.loads(text)["items"]])

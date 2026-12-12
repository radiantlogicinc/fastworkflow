"""fine_rate: the late fee per day. A global command: it is found from every context.

It is also the library's one example of the older Signature members `template_utterances` and
`generate_utterances`. A new command writes only `plain_utterances`, and the framework trains on the command's
name in words and the generated variants of the seeds. Write `generate_utterances` only when the training requests
need code: here it fills the templates once for each branch, so a new branch in the application trains with no
edit. The first template is the command's sample in the which-command listing.
"""
import fastworkflow
from pydantic import BaseModel, Field

from ..application.library import FINE_PER_DAY, HOURS, TODAY
from ._shared import answer, listed


class Signature:
    """Say how much the late fee is for each day a book is overdue."""

    class Output(BaseModel):
        per_day: float = Field(description="the late fee for each day a loan is overdue, in US dollars",
                               json_schema_extra={"ui": {"hero": True, "format": "currency", "currency": "USD"}})
        counted_to: str = Field(description="the day fees are counted up to, as an ISO date (YYYY-MM-DD)",
                                examples=["2026-11-01"])

    plain_utterances = [
        "what is the late fee",
        "how much do you charge for a late book",
        "fine per day for an overdue loan?",
        "what does it cost if I return a book late",
        "late return charges",
        "how are overdue fines worked out",
        "is there a daily fee for overdue books",
        "how much will a week late cost me",
    ]

    #: Requests with a branch in braces: generate_utterances fills them once per branch.
    template_utterances = [
        "what is the late fee at {branch}",
        "does {branch} charge for late returns",
    ]

    @staticmethod
    def generate_utterances(workflow: fastworkflow.Workflow, command_name: str) -> list[str]:
        from fastworkflow.train.generate_synthetic import generate_diverse_utterances

        filled = [template.format(branch=branch) for template in Signature.template_utterances for branch in HOURS]
        # The default's rows (the name in words, the seeds' generated variants), with the filled templates as seeds.
        return [command_name.split("/")[-1].replace("_", " ")] + \
            generate_diverse_utterances(Signature.plain_utterances + filled, command_name)


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: None) -> fastworkflow.CommandResponse:
        return answer(f"The late fee is ${FINE_PER_DAY:,.2f} for each day a loan is overdue, counted up to {TODAY}.",
                      Signature.Output(per_day=FINE_PER_DAY, counted_to=TODAY))

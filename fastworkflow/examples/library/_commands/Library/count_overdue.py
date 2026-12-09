"""count_overdue: how many loans are overdue, in one branch or in all."""
import fastworkflow
from pydantic import BaseModel, Field, field_validator

from ...application.library import Library
from .._shared.branches import branch_name
from .._shared import answer, listed, more_rows, plural_verb


class Signature:
    """Count the overdue loans, in one branch or across the library."""

    class Input(BaseModel):
        branch: str = Field(default="", description="one branch's name; empty for every branch",
                            examples=["Central", "Riverside"])

        @field_validator("branch")
        @classmethod
        def a_branch_of_the_library(cls, value: str) -> str:
            return branch_name(value)

    class Output(BaseModel):
        total: int = Field(description="how many loans are overdue")

    plain_utterances = [
        "how many loans are overdue",
        "count the overdue loans at Central",
        "how many books are past their due date",
        "number of overdue loans at Riverside",
        "tally the late loans across all branches",
        "how many of our loans are late",
        "give me the late-loan count for Riverside",
        "are there overdue books at Central",
    ]


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        library: Library = workflow.record
        total = library.overdue_count(input.branch)
        where = f" at the {input.branch} branch" if input.branch else ""
        if not total:
            return answer(f"No loan is overdue{where}.", Signature.Output(total=0))
        return answer(f"{fastworkflow.count(total, 'loan')} {plural_verb(total)} overdue{where}.",
                      Signature.Output(total=total))

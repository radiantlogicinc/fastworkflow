"""loans_by_branch: the library's open loans, in one branch or in every branch."""
import fastworkflow
from pydantic import BaseModel, Field, field_validator

from ...application.library import Library
from .._shared.branches import branch_name


class Signature:
    """List the open loans of one branch or of every branch."""

    class Input(BaseModel):
        branch: str = Field(default="", description="one branch's name; empty for every branch",
                            examples=["Central", "Riverside"])

        @field_validator("branch")
        @classmethod
        def a_branch_of_the_library(cls, value: str) -> str:
            return branch_name(value)

    class Output(BaseModel):
        branches: list[str] = Field(description="branch", json_schema_extra={"ui": {"table": "loans"}})
        titles: list[str] = Field(description="title", json_schema_extra={"ui": {"table": "loans"}})
        borrowers: list[str] = Field(description="borrower", json_schema_extra={"ui": {"table": "loans"}})
        due_dates: list[str] = Field(description="due date",
                                     json_schema_extra={"ui": {"table": "loans"}})
        overdue: list[bool] = Field(description="overdue", json_schema_extra={"ui": {"table": "loans"}})
        total: int = Field(description="how many loans")

    plain_utterances = [
        "list loans at each branch",
        "which books are out on loan at Central",
        "show every open loan in the library, by branch",
        "who has books borrowed from Riverside",
        "all current loans with their due dates",
        "loans per branch",
        "what's checked out at each location",
        "list the library's loans and which ones are overdue",
    ]


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> Signature.Output:
        library: Library = workflow.record
        rows = library.loans_by_branch(input.branch)
        return Signature.Output(branches=[r[0] for r in rows], titles=[r[1] for r in rows],
                                borrowers=[r[2] for r in rows], due_dates=[r[3] for r in rows],
                                overdue=[r[4] for r in rows], total=len(rows))

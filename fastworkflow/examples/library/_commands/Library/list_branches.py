"""list_branches: the library's branches, or those whose name holds a query."""
import fastworkflow
from pydantic import BaseModel, Field, field_validator, model_validator

from ...application.library import Library
from .._shared.branches import EVERY_BRANCH
from .._shared.names import branch_names, refuse_misspelt
from .._shared import answer, listed, more_rows, plural_verb


class Signature:
    """List the library's branches, or find them by name."""

    class Input(BaseModel):
        query: str = Field(default="", description="words of the branch's name; empty for every branch",
                           examples=["Central", "River"], json_schema_extra={"copied_from_command_text": True})

        @field_validator("query")
        @classmethod
        def every_branch(cls, value: str) -> str:
            # Words for every branch are no name to match (bd fix-wsnf): they list them all.
            return "" if value.strip().casefold() in EVERY_BRANCH else value

        @model_validator(mode="after")
        def a_known_branch(self, info):
            # A misspelt branch is offered back as the closest branches to confirm (bd fix-wsnf, _shared/names.py).
            refuse_misspelt(self.query, branch_names(), field="query", kind="branch")
            return self

    class Output(BaseModel):
        names: list[str] = Field(description="the branch names",
                                 examples=[["Central", "Riverside"]])
        total: int = Field(description="how many branches there are")

    plain_utterances = [
        "which branches does the library have",
        "list the branches",
        "what branches do you have",
        "name every branch of the library",
        "how many branches are there",
        "which locations make up the library",
        "tell me the branch names",
        "is there more than one site, and what are they called",
        # Finding a branch by name (bd fix-wsnf).
        "is there a branch called Central",
        "find the branch with River in its name",
    ]


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        library: Library = workflow.record
        query = (input.query if input is not None else "").casefold()
        names = [name for name in library.branches if query in name.casefold()]
        output = Signature.Output(names=names, total=len(names))
        if not names:
            return answer("No branch matches.", output)
        return answer(f"{fastworkflow.count(len(names), 'branch', 'branches')}: {listed(names)}.", output)

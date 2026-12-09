"""overdue_summary: the library's branches, then how many loans are overdue.

One optional input: list_branches names the branches; count_overdue counts the overdue loans in the branch the
request names (in every branch when it names none); the answer names the branches and the count.
"""
import fastworkflow
from fastworkflow import call_response_generator
from pydantic import BaseModel, Field, ValidationInfo, field_validator

from ..application import library
from .count_overdue import ResponseGenerator as CountOverdue
from .list_branches import ResponseGenerator as ListBranches


class Signature:
    """Name the branches, then say how many loans are overdue, in one branch or in all."""

    class Input(BaseModel):
        branch: str = Field(default="", description="the branch asked about, if named (such as Central "
                                                    "or Riverside); empty for all",
                            json_schema_extra={"copied_from_command_text": {"ignore": ["the", "branch"]}})

        @field_validator("branch")
        @classmethod
        def a_branch_of_the_library(cls, value: str, info: ValidationInfo) -> str:
            if not value.strip() or not (info.context or {}).get("command_text"):
                return value      # no branch, or no request text to read it from
            if value.strip().casefold() in EVERY_BRANCH:
                return ""
            for name in library.BRANCHES:
                if value.strip().casefold() == name.casefold():
                    return name
            raise ValueError(f"branch is {value!r}, which is not a branch of the library; the branches "
                             f"are {', '.join(library.BRANCHES)}, or leave it empty for every branch")

    class Output(BaseModel):
        branches: list[str] = Field(description="the branch names")
        overdue: int = Field(description="how many loans are overdue where the request asks")

    plain_utterances = ["give me the library overview", "how many loans are overdue overall"]


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        branches = call_response_generator(ListBranches(), workflow, command, None).command_response.output
        overdue = call_response_generator(CountOverdue(), workflow, command,
                                          {"branch": input.branch}).command_response.output
        where = f"at {input.branch}" if input.branch else "across the library"
        return fastworkflow.CommandResponse(
            response=f"The branches are {', '.join(branches.names)}; {overdue.total} loans are overdue {where}.",
            output=Signature.Output(branches=branches.names, overdue=overdue.total))


#: Words that name every branch, not one: the whole library.
EVERY_BRANCH = {"all", "all branches", "every branch", "each branch", "any branch", "the library",
                "the whole library", "library", "overall"}

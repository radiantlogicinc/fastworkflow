"""overdue_summary: the library's branches, and how many loans are overdue in each.

An execution command: it names every branch and counts the overdue loans of each (``Library.overdue_count``), then
gives every branch's count and the library's total, or, when the request names a branch, that branch's count and the
total. The numbers are the ones counted.
"""
from pydantic import BaseModel, Field, field_validator

import fastworkflow

from ...application.library import Library
from .._shared import answer, listed
from .._shared.branches import EVERY_BRANCH, branch_name  # noqa: F401 - EVERY_BRANCH is read by tests


class Signature:
    """Name the branches, then say how many loans are overdue, in one branch or in all."""

    plain_utterances = [
        "give me the library overview",
        "how is the library doing",
        "a status report on the library: branches and overdue loans",
        "summarize the branches and how many loans are late",
        "overall picture of the library, please",
        "run the library summary",
        "branches and overdue count for the whole library",
        "how is everything at the library, including late loans",
        # It counts every branch (bd fix-i438.15): a per-branch question is its job, not count_overdue's (one branch).
        "how many loans are overdue in each branch",
        "overdue count per branch",
        "break down the late loans by branch",
        "which branch has the most overdue books",
    ]

    class Input(BaseModel):
        branch: str = Field(default="", description="the branch asked about, if named (such as Central "
                                                    "or Riverside); empty for all",
                            json_schema_extra={"copied_from_command_text": {"ignore": ["the", "branch"]}})

        @field_validator("branch")
        @classmethod
        def a_branch_of_the_library(cls, value: str) -> str:
            return branch_name(value) if value.strip() else value

    class Output(BaseModel):
        branch: str = Field(default="", description="the branch asked about; empty for all")
        branches: list[str] = Field(description="every branch of the library",
                                    examples=[["Central", "Riverside"]],
                                    json_schema_extra={"ui": {"table": "overdue"}})
        overdue: list[int] = Field(description="how many loans are overdue in each branch, in branch order",
                                   examples=[[1, 1]], json_schema_extra={"ui": {"table": "overdue"}})
        total: int = Field(description="how many loans are overdue across the library",
                           json_schema_extra={"ui": {"hero": True}})


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        library: Library = workflow.record
        counted = {name: library.overdue_count(name) for name in library.branches}
        total = sum(counted.values())
        output = Signature.Output(branch=input.branch, branches=list(counted), overdue=list(counted.values()),
                                  total=total)
        named = (f"The library has {fastworkflow.count(len(counted), 'branch', 'branches')}: "
                 f"{listed(counted)}.")
        if input.branch:
            return answer(f"{named} {input.branch} has "
                          f"{fastworkflow.count(counted.get(input.branch, 0), 'overdue loan')} "
                          f"({total} across the library).", output)
        each = ", ".join(f"{name} {number}" for name, number in counted.items())
        return answer(f"{named} Overdue loans: {each}; {total} across the library.", output)

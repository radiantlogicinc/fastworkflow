"""overdue_summary: the library's branches, then how many loans are overdue in each.

Two phases and one optional input: branches lists the branches and hands them on; overdue runs once
per branch (a fan-out), each its own count_overdue for that branch; __result__ writes the answer in
code: every branch's count and the library's total, or, when the request names a branch, that
branch's count and the total. No step is left to a model, so the numbers are the ones counted.
"""
from pydantic import BaseModel, Field, ValidationInfo, field_validator

from fastworkflow.planning import count, phase, run

from .._shared.branches import EVERY_BRANCH, branch_name  # noqa: F401 - EVERY_BRANCH is read by tests
from .count_overdue import Signature as CountOverdue
from .list_branches import Signature as ListBranches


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
                            examples=["Central", "Riverside", "riverside"],
                            json_schema_extra={"copied_from_command_text": {"ignore": ["the", "branch"]}})

        @field_validator("branch")
        @classmethod
        def a_branch_of_the_library(cls, value: str, info: ValidationInfo) -> str:
            if not value.strip() or not (info.context or {}).get("command_text"):
                return value      # no branch, or a placeholder of the template
            return branch_name(value)


class PlanGenerator:
    def branches(self) -> ListBranches.Output:
        return [run("list_branches")]

    @phase(over="branches.names", noun="branches", bind=False)  # a branch name, not a record
    def overdue(self, name) -> CountOverdue.Output:
        return [run("count_overdue", branch=name)]

    def __result__(self, input, branches, overdue):
        counted = dict(zip(branches.names, (each.total for each in overdue)))
        total = sum(counted.values())
        if input.branch:
            return (f"{input.branch} has {count(counted.get(input.branch, 0), 'overdue loan')} "
                    f"({total} across the library).")
        each = ", ".join(f"{name} {number}" for name, number in counted.items())
        return f"Overdue loans: {each}; {total} across the library."

"""library_hours: when each branch is open. A global command: it is found from every context."""
import fastworkflow
from pydantic import BaseModel, Field

from ..application.library import HOURS
from ._shared import answer, listed


class Signature:
    """Say when the library's branches are open, or one branch's hours."""

    class Input(BaseModel):
        branch: str = Field(default="", description="one branch's name; empty for every branch",
                            examples=["Central", "Riverside", "riverside"])

    class Output(BaseModel):
        branches: list[str] = Field(description="each branch named, in row order",
                                    examples=[["Central", "Riverside"], ["Central"]],
                                    json_schema_extra={"ui": {"table": "hours"}})
        hours: list[str] = Field(description="each branch's opening hours as text such as "
                                             "'9:00-18:00, Monday to Saturday', in row order",
                                 examples=[["9:00-18:00, Monday to Saturday",
                                            "10:00-16:00, Tuesday to Saturday"],
                                           ["10:00-16:00, Tuesday to Saturday"]],
                                 json_schema_extra={"ui": {"table": "hours"}})

    plain_utterances = [
        "when are you open",
        "what are Riverside's opening hours",
        "what time do you close on Saturdays",
        "hours for Central",
        "is the library open on Tuesday",
        "what time do you open tomorrow",
        "opening times at the Riverside branch",
        "when does Central shut",
    ]


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        wanted = input.branch.casefold()
        rows = [(name, hours) for name, hours in HOURS.items()
                if not wanted or name.casefold() == wanted]
        if not rows:
            raise fastworkflow.Refused(
                f"no branch is named {input.branch}; the branches are "
                f"{', '.join(HOURS)}")
        text = listed(f"the {name} branch is open {hours}" for name, hours in rows)
        return answer(f"{text[0].upper()}{text[1:]}.",
                      Signature.Output(branches=[n for n, _ in rows], hours=[h for _, h in rows]))

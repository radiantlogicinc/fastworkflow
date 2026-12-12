"""find_member: the members whose name holds a query, or every member when there is none."""
import fastworkflow
from pydantic import BaseModel, Field, field_validator, model_validator

from ...application.library import Library
from .._shared.names import book_names, library_of, member_names, refuse_misspelt
from .._shared import answer, listed, more_rows, plural_verb


class Signature:
    """Find library members by name, or list them all."""

    class Input(BaseModel):
        query: str = Field(default="", description="words of the member's name; empty for every member",
                           examples=["Jane Doe"], json_schema_extra={"copied_from_command_text": True})

        @field_validator("query")
        @classmethod
        def every_member(cls, value: str) -> str:
            # Words for every member are no name to match (bd fix-wsnf): they list them all.
            return "" if value.strip().casefold() in EVERY_MEMBER else value

        @model_validator(mode="after")
        def a_known_member(self, info):
            # A misspelt name is offered back as the closest names to confirm (bd fix-wsnf, _shared/names.py).
            if (library := library_of(info)) is not None:
                refuse_misspelt(self.query, member_names(library), field="query", kind="member")
            return self

    class Output(BaseModel):
        member_uids: list[str] = Field(description="each member's uid (m1, m2); open_member takes one",
                                       examples=[["m2"], ["m1", "m3"]],
                                       json_schema_extra={"ui": {"table": "members"}})
        names: list[str] = Field(description="each member's name",
                                 examples=[["Raj Patel"], ["Ann Lee", "Mia Chen"]],
                                 json_schema_extra={"ui": {"table": "members"}})
        total: int = Field(description="how many members match")

    plain_utterances = [
        # Phrases 2-4 list every item (bd fix-wsnf); the remote matcher reads the first 9.
        "find the member Ann Lee",
        "list all the library's members",
        "how many members does the library have",
        "is it true we have exactly three members",
        "search the members for Raj",
        "look up patrons whose name has Chen in it",
        "which members have Lee in their name",
        "any member named Patel",
        "find members matching Ann",
        "search the member list, page two",
        "pull up the members called Mia",
        "show me every patron on file",
    ]


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        library: Library = workflow.record
        found = library.find_members(input.query)
        output = Signature.Output(member_uids=found,
                                  names=[library.members[u].name for u in found], total=len(found))
        matching = f' matching "{input.query}"' if input.query else ""
        if not found:
            return answer(f"No member{matching} was found.", output)
        shown = listed(f"{library.members[u].name} ({u})" for u in found)
        return answer(f"{fastworkflow.count(len(found), 'member')}{matching}: {shown}.", output)


#: Words that name every member, not one: the whole membership.
EVERY_MEMBER = {"all", "everyone", "everybody", "every member", "all members", "members", "member", "patrons",
                "every patron", "all patrons", "the members", "whole membership"}

"""member_loans: the books one named member has on loan.

A request about every member is refused before the command runs. find_member lists the members by name;
list_member_loans reads the loans of the one whose name is the request's (or the only one found); the answer names
the books.
"""
import fastworkflow
from fastworkflow import call_response_generator, count_and_names_read
from pydantic import BaseModel, Field, model_validator

from .find_member import ResponseGenerator as FindMember
from .list_member_loans import ResponseGenerator as ListMemberLoans


class Signature:
    """List the books one named member has on loan. One job per member."""

    plain_utterances = ["what has Ann Lee borrowed", "which books does Raj Patel have out"]

    class Input(BaseModel):
        member: str = Field(description="the member's name", json_schema_extra={"copied_from_command_text": True})

        @model_validator(mode="after")
        def refuse_everyone(self, info):
            if self.member.casefold() in EVERYONE:
                raise fastworkflow.Refused(
                    f"member is {self.member!r}, which names no one member; this command "
                    "reads one member's loans: give that member's name", field="member")
            return self

    class Output(BaseModel):
        found: bool = Field(description="a member has the name")
        titles: list[str] = Field(default_factory=list, description="each borrowed book's title, in row order")
        total: int = Field(default=0, description="how many books the member has on loan")


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        members = call_response_generator(FindMember(), workflow, command,
                                          {"query": input.member}).command_response.output
        named = [uid for uid, name in zip(members.member_uids, members.names)
                 if name.casefold() == input.member.strip().casefold()]
        uids = named or (members.member_uids if len(members.member_uids) == 1 else [])
        if not uids:
            return fastworkflow.CommandResponse(response=f"No member is named {input.member}.",
                                                output=Signature.Output(found=False))
        loans = call_response_generator(ListMemberLoans(), workflow, command,
                                        {"member_uid": uids[0]}).command_response.output
        return fastworkflow.CommandResponse(
            response=f"{input.member} has {count_and_names_read(loans.titles, loans.total, 'book')} on loan.",
            output=Signature.Output(found=True, titles=loans.titles, total=loans.total))


#: Words that name every member, not one.
EVERYONE = {"everyone", "everybody", "all", "all members", "every member"}

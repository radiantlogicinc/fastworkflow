"""open_member: make one member, by their uid, the current record."""
import fastworkflow
from pydantic import BaseModel, Field

from ...application.library import Library
from .._shared import answer, listed, more_rows, plural_verb


class Signature:
    """Open one member by their uid, so that the member's own commands act on them."""

    class Input(BaseModel):
        member_uid: str = Field(
            description="the uid of the member to open",
            examples=["m1", "m2", "m3"],
            json_schema_extra={"from_command_output": "find_member.member_uids"},
            pattern=r"^m[0-9]+$",
        )

    class Output(BaseModel):
        member_uid: str = Field(description="the uid of the member now open, such as m1",
                                examples=["m1", "m2"])
        name: str = Field(description="the member's name", examples=["Raj Patel", "Ann Lee"])
        on_loan: int = Field(description="how many books the member has on loan")

    plain_utterances = [
        "open member m1",
        "go to Ann Lee's record",
        "make patron m3 the open record",
        "set patron m2 as the current record",
        "select m3 so I can act on the patron",
        "I want to work on Raj Patel's account now",
        "pull up Mia Chen's record",
        "load uid m2 as the open member",
    ]


@fastworkflow.descends_to("Member")
class ResponseGenerator:

    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        library: Library = workflow.record
        member = library.members.get(input.member_uid)
        if member is None:
            raise fastworkflow.Refused(
                f"no member has the uid {input.member_uid}; find_member lists the uids")
        workflow.record = member
        on_loan = len(library.loans_of_member(member.uid))
        return answer(f"Opened {member.name} ({member.uid}), who has {fastworkflow.count(on_loan, 'book')} "
                      "on loan.", Signature.Output(member_uid=member.uid, name=member.name, on_loan=on_loan))

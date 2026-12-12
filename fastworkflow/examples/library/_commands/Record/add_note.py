"""add_note: add a note to the open record, a book's or a member's."""
import fastworkflow
from pydantic import BaseModel, Field
from .._shared import answer, listed, more_rows, plural_verb


class Signature:
    """Add a note to the open record."""

    class Input(BaseModel):
        text: str = Field(description="the note to add", examples=["the cover is torn"])

    class Output(BaseModel):
        total: int = Field(description="how many notes the record holds now")

    plain_utterances = [
        "add a note: card renewed",
        "note that the cover is torn",
        "record a note that the spine is cracked",
        "append this to the notes: returned late twice",
        "put a note on this record saying the binding is loose",
        "jot down that the member asked for large print",
        "add a remark: the copy needs cleaning",
        "log a note here: reserved for the reading group",
    ]


@fastworkflow.writes
class ResponseGenerator:
    #: It changes the record: a command that calls it must be @writes too (call_response_generator's guard).

    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        record = workflow.record
        record.notes.append(input.text)
        label = getattr(record, "title", None) or getattr(record, "name", None) or "the record"
        return answer(f'Added the note "{input.text}" to {label}, which now has '
                      f"{fastworkflow.count(len(record.notes), 'note')}.", Signature.Output(total=len(record.notes)))

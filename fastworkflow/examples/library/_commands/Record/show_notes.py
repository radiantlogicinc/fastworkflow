"""show_notes: the notes on the open record, a book's or a member's."""
import fastworkflow
from pydantic import BaseModel, Field
from .._shared import answer, listed, more_rows, plural_verb


class Signature:
    """Show the notes on the open record."""

    class Output(BaseModel):
        notes: list[str] = Field(description="each note, oldest first",
                                 examples=[["one copy is a large-print edition"],
                                           ["prefers email reminders", "card renewed"]])
        total: int = Field(description="how many notes the record holds")

    plain_utterances = [
        "show the notes on this record",
        "any notes here",
        "what notes are on this one",
        "read me the notes",
        "list the remarks on this record, oldest first",
        "how many notes does this record hold",
        "is there anything written about this record",
        "let me see the note history",
    ]


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: None) -> fastworkflow.CommandResponse:
        record = workflow.record
        output = Signature.Output(notes=list(record.notes), total=len(record.notes))
        label = getattr(record, "title", None) or getattr(record, "name", None) or "The record"
        if not record.notes:
            return answer(f"{label} has no notes.", output)
        lines = [f"- {note}" for note in record.notes]
        return answer("\n".join([f"{label} has {fastworkflow.count(len(record.notes), 'note')}:", *lines]), output)

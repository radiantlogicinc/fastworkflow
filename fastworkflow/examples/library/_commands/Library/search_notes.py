"""search_notes: the notes on book and member records that hold some words.

Three field options, on a read-only command. An agent calls it as `search_notes large print`: the text after the
command name is the words (command_text_after_command_name), with no model call. Where to search is a choice a
classifier checks again (classifier_confirms), and the words users write for each choice are declared for training
(`words`); so are example search words for each choice (examples_by). The two training declarations are read by
no check, extractor or planner.
"""
from typing import Literal

import fastworkflow
from pydantic import BaseModel, Field

from ...application.library import Library
from .._shared import answer, listed, more_rows, plural_verb


class Signature:
    """Search the notes on book and member records for some words."""

    class Input(BaseModel):
        words: str = Field(description="the words to look for in the notes", examples=["large print", "reminders"],
                           json_schema_extra={
                               "command_text_after_command_name": True,
                               "examples_by": {"where": {"books": ["large-print", "torn cover"],
                                                         "members": ["email reminders", "card renewed"]}}})
        where: Literal["books", "members", "both"] = Field(
            default="both", description="whose notes to search",
            json_schema_extra={"classifier_confirms": {
                "meanings": {"books": "only the notes on book records",
                             "members": "only the notes on member records",
                             "both": "the notes on every record"},
                "words": {"books": ["title", "copy", "edition"],
                          "members": ["patron", "borrower", "reader"]}}})

    class Output(BaseModel):
        uids: list[str] = Field(description="the uid of each record whose note matches (b1, m2), in row order",
                                examples=[["b1"], ["m2"]],
                                json_schema_extra={"ui": {"table": "notes", "format": "code"}})
        names: list[str] = Field(description="the title or the member's name of each record, in row order",
                                 examples=[["Dune"], ["Raj Patel"]], json_schema_extra={"ui": {"table": "notes"}})
        notes: list[str] = Field(description="each matching note, in row order",
                                 examples=[["one copy is a large-print edition"]],
                                 json_schema_extra={"ui": {"table": "notes"}})
        total: int = Field(description="how many notes match")

    plain_utterances = [
        "search the notes for large print",
        "which records mention email reminders",
        "find any note that says torn",
        "do any member notes mention a call back",
        "look through the book notes for water damage",
        "is large print written on any record",
        "search every note for the word renewed",
        "which patrons have a note about reminders",
    ]


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        library: Library = workflow.record
        records = ([*library.books.values()] if input.where in ("books", "both") else []) + \
                  ([*library.members.values()] if input.where in ("members", "both") else [])
        wanted = _plain(input.words)
        rows = [(record.uid, getattr(record, "title", None) or record.name, note)
                for record in records for note in record.notes if wanted in _plain(note)]
        output = Signature.Output(uids=[r[0] for r in rows], names=[r[1] for r in rows],
                                  notes=[r[2] for r in rows], total=len(rows))
        if not rows:
            return answer(f'No note mentions "{input.words}".', output)
        lines = [f'- {name} ({uid}): "{note}"' for uid, name, note in rows]
        return answer("\n".join([f'{fastworkflow.count(len(rows), "note")} {plural_verb(len(rows), "mentions", "mention")} "{input.words}":', *lines]),
                      output)


def _plain(text: str) -> str:
    """Text to compare: case ignored, and a hyphen read as a space ("large print" finds "large-print")."""
    return " ".join(text.casefold().replace("-", " ").split())

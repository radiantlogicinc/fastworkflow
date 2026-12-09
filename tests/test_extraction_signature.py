"""Two public reads the framework uses itself.

- ``signatures.extraction_signature``: the parameter extractor's signature, the one ``extract_parameters`` builds.
- ``observability.store.REDACTED``: the text the store writes for a scrubbed credential.

Real example workflows and a real redactor; no model is called.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field

import fastworkflow  # noqa: F401  (before dspy: litellm must be imported first)
from fastworkflow import ModuleType
from fastworkflow.parameters import command_arguments as pc
from fastworkflow.core.command_routing import RoutingRegistry
from fastworkflow.observability import store as obs
from fastworkflow.parameters import signatures as S

ROOT = Path(__file__).resolve().parent.parent
RETAIL = str(ROOT / "fastworkflow" / "examples" / "retail_workflow")


def _input(folder: str, command: str):
    return RoutingRegistry.get_definition(folder).get_command_class(
        command, ModuleType.INPUT_FOR_PARAM_EXTRACTION_CLASS).Input


class LoanInput(BaseModel):
    """Unusual shapes: an int, an optional float, a bool, a Literal of text, a non-ASCII default, an alone flag."""
    member: str = Field(description="the member's full name")
    copies: int = Field(default=1, description="how many copies")
    fine: Optional[float] = Field(default=None, description="the fine to charge")
    renew: bool = Field(default=False, description="the request asks to renew the loan")
    branch: Literal["Nord", "Süd", "O'Hare / East, Annex"] = Field(default="Nord", description="the branch")
    note: str = Field(default="ä, \"quoted\"", description="a note")
    quiet: bool = Field(default=False, description="the request asks not to notify",
                        json_schema_extra={"classifier_decides": True})


def test_the_signature_is_the_one_the_runtime_builds():
    for model in (_input(RETAIL, "modify_pending_order_address"), LoanInput):
        built = S.extraction_signature(model)
        expected = S.InputForParamExtraction.create_signature_from_pydantic_model(
            model, pc.option_sentences(model), pc.classifier_alone_fields(model))
        assert list(built.output_fields) == list(expected.output_fields)
        assert [f.json_schema_extra for f in built.output_fields.values()] == \
            [f.json_schema_extra for f in expected.output_fields.values()]
        assert built.instructions == expected.instructions
    assert "quiet" not in S.extraction_signature(LoanInput).output_fields


def test_the_redaction_text_is_public_and_is_what_the_store_writes():
    assert obs.REDACTED == obs._REDACTED and obs.REDACTED
    assert obs.Redactor().redact("key sk-" + "a" * 24 + " end") == f"key {obs.REDACTED} end"

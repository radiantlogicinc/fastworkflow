"""The remote "was this value given" check reads the request, never the retry's note after it (bd fix-jwzj).

The one second fill (``pipeline.extract``) reads the request with the refusal after it (``REFUSED_EXTRACTION_NOTE``:
"A first extraction from this command was refused: ..."). That note is for the extractor only. The check that resets a
filled value the statement does not give (``signatures.fields_not_given``, run inside ``extract_parameters``) reads the
request as the user wrote it on the first pass AND on the second: ``fill.fill`` hands the extractor the request
separately (``InputForParamExtraction.request_text``), and the check is given that text.

Every caller of the fill is covered: the execution path of the CME (``ParameterExtraction._extract_impl`` and
``_llm_extract``), the shared extractor (``extract_arguments``), and ``fill.fill`` with no extractor (what
``command_arguments.extracted_arguments`` calls with its note). The check is the pipeline table's stand-in
(``tests/parameter_pipeline_corpus.py``: it records each statement it is asked about and answers from the case); the
extractor is the real DSPy extractor with a scripted ``DummyLM``. No model is called.
"""
from __future__ import annotations

import pytest

from fastworkflow.parameters import fill
from tests import parameter_pipeline_corpus as corpus

NOTE_HEAD = "(A first extraction from this command was refused:"


@pytest.fixture(scope="module")
def environment(tmp_path_factory):
    with corpus.Environment(tmp_path_factory.mktemp("given_check_text")) as env:
        yield env


FM, FMT = "find_member", "find the member Ann Lee"

#: (site, mode, text, answers, resets): each makes the one second fill run (the guard refuses an invented value, or the
#: check resets a required value and the guard refuses the invented one), so the check is asked twice.
RETRIED = [
    ("impl", "assist", FMT, [corpus.A(query="Bob Jones"), corpus.A(query="Ann Lee")], [{}, {}]),
    ("impl", "agent", "please find Ann Lee", [corpus.A(query="Ann Lee"), corpus.A(query="Ann Lee")],
     [{"query": 0.99}, {}]),
    ("llm", "assist", FMT, [corpus.A(query="Bob"), corpus.A(query="Ann Lee")], [{}, {"query": 0.9}]),
    ("args", "assist", "list the books by Frank Herbert",
     [corpus.A(author="Frank Herbert"), corpus.A(author="Frank Herbert")], [{"author": 0.97}, {}]),
]


@pytest.mark.parametrize("site,mode,text,answers,resets", RETRIED, ids=[f"{s}-{m}" for s, m, *_ in RETRIED])
def test_the_given_check_reads_the_request_on_both_passes_and_the_extractor_reads_the_note(
        environment, site, mode, text, answers, resets):
    command = "author_books" if site == "args" else FM
    case = {"id": "jwzj", "site": site, "command": command, "text": text, "mode": mode, "answers": answers,
            "resets": resets}
    out = corpus.run_case(environment, case)
    assert out["model_calls"] == 2, out
    assert out["reset_statements"] == [text, text]
    # the note is still the extractor's: its second prompt reads the request with the refusal after it
    assert NOTE_HEAD not in out["prompts"][0] and NOTE_HEAD in out["prompts"][1]


def test_fill_hands_the_check_the_text_and_the_extractor_the_text_with_the_note(environment):
    from fastworkflow.parameters.signatures import InputForParamExtraction

    case = {"answers": [corpus.A(query="Ann Lee"), corpus.A(query="Ann Lee")], "resets": [{}, {}]}
    environment.begin(case)
    workflow = environment.workflow(case)
    extractor = InputForParamExtraction.create(workflow, FM, FMT)
    fill.fill(extractor, corpus.FORM_CLASSES["OneStr"], FM, workflow.folderpath)
    fill.fill(extractor, corpus.FORM_CLASSES["OneStr"], FM, workflow.folderpath, note="(a note)")
    assert environment.reset_statements == [FMT, FMT]
    assert f"{FMT}\n\n(a note)" in environment.prompts[1]
    assert extractor.command == FMT


def test_fill_with_no_extractor_hands_the_check_the_text_alone(environment):
    """``command_arguments.extracted_arguments``' call: no extractor, the text and a note."""
    case = {"answers": [corpus.A(query="Ann")], "resets": [{}]}
    environment.begin(case)
    fill.fill(None, corpus.FORM_CLASSES["OneStr"], FM, environment.folder, text="find Ann", note="(n)")
    assert environment.reset_statements == ["find Ann"]
    assert "find Ann\n\n(n)" in environment.prompts[0]

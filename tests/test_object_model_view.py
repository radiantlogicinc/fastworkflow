"""The generated object-model view (bd fix-qjne.37.2): drawn from each context's ``inherits`` / ``parents`` and each
command's ``@descends_to``, written by ``fastworkflow object_model``."""
import os
import re

from fastworkflow.core import workflow_checks
from fastworkflow.core import object_model_view
from fastworkflow.core.command_context_model import CommandContextModel, context_folders

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIBRARY = os.path.join(ROOT, "fastworkflow", "examples", "library")
TODO = os.path.join(ROOT, "tests", "todo_list_workflow")
TUTORIAL = os.path.join(ROOT, "tests", "books_workflow")


def _rows(text: str) -> dict[str, list[str]]:
    """``{context: [inherits, parents, entered by]}`` from the rendered table."""
    rows = {}
    for line in text.splitlines():
        if match := re.match(r"^\| `(\w+)` \| (.*) \| (.*) \| (.*) \|$", line):
            assert match.group(1) not in rows, f"{match.group(1)} is listed twice"
            rows[match.group(1)] = [match.group(2), match.group(3), match.group(4)]
    return rows


def _names(cell: str) -> list[str]:
    return re.findall(r"`([^`]+)`", cell)


def _check_against_declarations(folder: str) -> str:
    text = object_model_view.render_object_model(folder)
    rows = _rows(text)
    assert sorted(rows) == sorted(context_folders(folder))           # every context once
    bases, parents = CommandContextModel.declared_bases(folder), CommandContextModel.declared_parents(folder)
    for name, (inherits, contained_by, _) in rows.items():
        assert _names(inherits) == bases.get(name, []), name
        assert _names(contained_by) == parents.get(name, []), name
    assert text.count("No file declares the root") == 1
    assert object_model_view.render_object_model(folder) == text        # deterministic
    return text


def test_the_library_model_matches_its_declarations():
    text = _check_against_declarations(LIBRARY)
    rows = _rows(text)
    # book_by_title ends on the book it found (an execution command that declares @descends_to)
    assert rows["Book"] == ["`Record`", "`Library`", "`Library/book_by_title`, `Library/open_book`"]
    # members nest: a junior card sits on a guardian's card (bd fix-hx18.14)
    assert rows["Member"] == ["`Record`", "`Library`, `Member`", "`Library/open_member`"]
    assert rows["Library"] == ["-", "top level", "-"] and rows["Record"] == ["-", "never entered", "-"]
    model = object_model_view.object_model(LIBRARY)
    assert model.top_level == ("Library",) and model.never_entered == ("Record",)
    assert ("- global commands\n  - Library\n    - Book (entered by `Library/book_by_title`, `Library/open_book`)\n"
            in text)


def test_a_record_nested_in_its_own_kind_is_drawn_once():
    text = _check_against_declarations(TODO)
    assert text.count("- TodoList (entered by") == 1 and "      - TodoList (see above)" in text
    assert object_model_view.object_model(TODO).top_level == ("TodoListManager",)


def test_the_committed_object_models_are_current():
    assert object_model_view.check_object_model(LIBRARY, workflow_checks.default_object_model_dir(LIBRARY)) == []
    # the tutorial workflow keeps no page; its model is still rendered here
    assert "No contexts: every command is a global command." in object_model_view.render_object_model(TUTORIAL)


def test_check_reports_missing_and_stale_and_ignores_other_workflows_models(tmp_path):
    out = str(tmp_path)
    assert object_model_view.check_object_model(LIBRARY, out) == ["missing: library.md"]
    assert object_model_view.write_object_model(LIBRARY, out) is True
    assert object_model_view.write_object_model(LIBRARY, out) is False
    assert object_model_view.check_object_model(LIBRARY, out) == []
    path = tmp_path / "library.md"
    path.write_text(path.read_text().replace("Library/open_book", "Library/open_tome"))
    assert object_model_view.check_object_model(LIBRARY, out) == ["stale: library.md"]
    object_model_view.write_object_model(LIBRARY, out)
    (tmp_path / "other_workflow.md").write_text("another workflow's model\n")
    assert object_model_view.check_object_model(LIBRARY, out) == []


def test_object_model_writes_the_page_and_check_names_a_missing_one(tmp_path, monkeypatch, capsys):
    """``fastworkflow object_model`` writes the page, and ``fastworkflow check --out`` names a missing one."""
    from tests.test_check_command import _run_cli

    out = str(tmp_path / "pages")
    assert _run_cli(monkeypatch, "object_model", LIBRARY, "--out", out) == 0
    assert (tmp_path / "pages" / "library.md").is_file()
    (tmp_path / "pages" / "library.md").unlink()
    capsys.readouterr()
    assert _run_cli(monkeypatch, "check", LIBRARY, "--out", out) == 1
    assert "missing: library.md" in capsys.readouterr().out

"""Build generator: the generated-file header, overwriting a generated file, and the name-collision skip (a
hand-written command file is left alone unless overwrite is asked for). Real files in tmp_path; no mocks, no LLM or
network calls."""
from pathlib import Path

from fastworkflow.build.class_analysis_structures import ClassInfo, FunctionInfo, MethodInfo
from fastworkflow.build.command_file_template import (
    GENERATED_FILE_HEADER,
    create_command_file,
    create_function_command_file,
)

EXECUTION_SOURCE_WITHOUT_HEADER = '''class Signature:
    class Input(BaseModel):
        pass

    class Output(BaseModel):
        success: bool

    plain_utterances = ["run widget"]


class ResponseGenerator:
    def __call__(self, workflow, command, input):
        return None  # old generated body
'''


def _class_and_method(class_name: str, method_name: str) -> tuple[ClassInfo, MethodInfo]:
    class_info = ClassInfo(class_name, "application/module.py")
    method_info = MethodInfo(method_name, [{"name": "widget_id", "annotation": "int"}], docstring="Run it.")
    class_info.methods.append(method_info)
    return class_info, method_info


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_new_generated_files_start_with_the_header(tmp_path):
    commands = tmp_path / "_commands"
    (commands / "Widget").mkdir(parents=True)
    class_info, method_info = _class_and_method("Widget", "Fetch")
    class_path = create_command_file(class_info, method_info, str(commands / "Widget"), file_name="fetch.py", source_dir=str(tmp_path))
    function_info = FunctionInfo("global_fn", "application/module.py", [{"name": "x", "annotation": "int"}])
    fn_path = create_function_command_file(function_info, str(commands), file_name="global_fn.py", source_dir=str(tmp_path))

    for path in (class_path, fn_path):
        assert Path(path).read_text(encoding="utf-8").splitlines()[0] == GENERATED_FILE_HEADER


def test_header_less_execution_file_is_still_overwritten(tmp_path):
    commands = tmp_path / "_commands"
    old = _write(commands / "Widget" / "fetch.py", EXECUTION_SOURCE_WITHOUT_HEADER)
    class_info, method_info = _class_and_method("Widget", "Fetch")

    create_command_file(class_info, method_info, str(commands / "Widget"), file_name="fetch.py", source_dir=str(tmp_path), overwrite=True)

    text = old.read_text(encoding="utf-8")
    assert text.splitlines()[0] == GENERATED_FILE_HEADER
    assert "# old generated body" not in text


def test_name_collision_with_a_hand_written_command_is_skipped_without_overwrite(tmp_path):
    commands = tmp_path / "_commands"
    # Qualified name Widget/fetch is a hand-written command; the generator would write the same path
    hand_written = _write(commands / "Widget" / "fetch.py", EXECUTION_SOURCE_WITHOUT_HEADER)
    before = hand_written.read_bytes()
    class_info, method_info = _class_and_method("Widget", "Fetch")

    create_command_file(class_info, method_info, str(commands / "Widget"), file_name="fetch.py",
                        source_dir=str(tmp_path), overwrite=False)

    assert hand_written.read_bytes() == before

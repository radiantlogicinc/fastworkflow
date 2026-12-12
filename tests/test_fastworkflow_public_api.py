"""Public names of the fastworkflow package stay importable.

Captured from an unmodified ``import fastworkflow`` (dir of non-underscore
names) before heavy re-exports became lazy. Every name must still resolve,
with the same type and defining module, including names that now load through
PEP 562 ``__getattr__``.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
import types
from pathlib import Path

import fastworkflow

# (name, type(obj).__name__, module qualifier). Qualifier is the module
# __name__ for modules, __module__ for everything else, and "" for None and
# for plain str constants (they have no __module__).
PUBLIC = (
    ("Action", "ModelMetaclass", "fastworkflow"),
    ("Any", "_AnyMeta", "typing"),
    ("BaseModel", "ModelMetaclass", "pydantic.main"),
    ("ChatSession", "type", "fastworkflow.engine.chat_session"),
    ("ChatSessionDescriptor", "type", "fastworkflow"),
    ("CommandCancelledError", "type", "fastworkflow.engine.workflow_execution_context"),
    ("CommandContextModel", "NoneType", ""),
    ("CommandOutput", "ModelMetaclass", "fastworkflow"),
    ("CommandResponse", "ModelMetaclass", "fastworkflow"),
    ("CommandTraceEvent", "type", "fastworkflow"),
    ("CommandTraceEventDirection", "EnumType", "fastworkflow"),
    ("EPHEMERAL", "_Ephemeral", "fastworkflow"),
    ("Enum", "EnumType", "enum"),
    ("FW_ARTIFACT_REF_KEY", "str", ""),
    ("LoggingMetricsSink", "type", "fastworkflow.observability.metrics"),
    ("MCPContent", "ModelMetaclass", "fastworkflow"),
    ("MCPToolCall", "ModelMetaclass", "fastworkflow"),
    ("MCPToolResult", "ModelMetaclass", "fastworkflow"),
    ("MetricsSink", "_ProtocolMeta", "fastworkflow.observability.metrics"),
    ("ModelPipelineRegistry", "NoneType", ""),
    ("ModuleType", "EnumType", "fastworkflow"),
    ("NoOpMetricsSink", "type", "fastworkflow.observability.metrics"),
    ("NoOpTraceSink", "type", "fastworkflow.observability.tracing"),
    ("Optional", "_SpecialForm", "typing"),
    ("Recommendation", "ModelMetaclass", "fastworkflow"),
    ("Refused", "type", "fastworkflow"),
    ("RoutingDefinition", "NoneType", ""),
    ("RoutingRegistry", "NoneType", ""),
    ("SOURCE_ENV_FILE", "str", ""),
    ("SOURCE_PROCESS", "str", ""),
    ("Span", "type", "fastworkflow.observability.tracing"),
    ("TraceSink", "_ProtocolMeta", "fastworkflow.observability.tracing"),
    ("TurnOutput", "ModelMetaclass", "fastworkflow.core.turn"),
    ("TurnResult", "ModelMetaclass", "fastworkflow.core.turn"),
    ("TurnStatus", "EnumType", "fastworkflow.core.turn"),
    ("Union", "_SpecialForm", "typing"),
    ("UserApproval", "EnumType", "fastworkflow.core.command_declarations"),
    ("UnsupportedStateVersion", "type", "fastworkflow"),
    ("Workflow", "type", "fastworkflow.core.workflow"),
    ("WorkflowExecutionContext", "type", "fastworkflow.engine.workflow_execution_context"),
    ("clear_workflow_stack", "function", "fastworkflow.engine.active_workflow"),
    ("contextlib", "module", "contextlib"),
    ("dataclass", "function", "dataclasses"),
    ("datetime", "type", "datetime"),
    ("ConfirmsOptions", "_TypedDictMeta", "fastworkflow.parameters.field_options"),
    ("CopiedOptions", "_TypedDictMeta", "fastworkflow.parameters.field_options"),
    ("FieldOptions", "_TypedDictMeta", "fastworkflow.parameters.field_options"),
    ("RecordNamedOptions", "_TypedDictMeta", "fastworkflow.parameters.field_options"),
    ("UiOptions", "_TypedDictMeta", "fastworkflow.parameters.field_options"),
    ("chat_session", "NoneType", ""),
    ("descends_to", "function", "fastworkflow.core.command_declarations"),
    ("get_active_workflow", "function", "fastworkflow.engine.active_workflow"),
    ("env_source", "function", "fastworkflow"),
    ("get_env_var", "function", "fastworkflow"),
    ("get_fastworkflow_package_path", "function", "fastworkflow"),
    ("get_internal_workflow_path", "function", "fastworkflow"),
    ("get_workflow_id", "function", "fastworkflow"),
    ("init", "function", "fastworkflow"),
    ("load_startup_action", "function", "fastworkflow"),
    ("mint_turn_key", "function", "fastworkflow.core.turn"),
    ("mmh3", "module", "mmh3"),
    ("model_validator", "function", "pydantic.functional_validators"),
    ("observability", "module", "fastworkflow.observability"),
    ("os", "module", "os"),
    ("pop_active_workflow", "function", "fastworkflow.engine.active_workflow"),
    ("raw_env_var", "function", "fastworkflow"),
    ("push_active_workflow", "function", "fastworkflow.engine.active_workflow"),
    ("resolve_startup_action", "function", "fastworkflow"),
    ("time", "module", "time"),
    ("user_approval_for_execution", "function", "fastworkflow.core.command_declarations"),
    ("utils", "module", "fastworkflow.utils"),
    ("workflow_startup_action", "function", "fastworkflow"),
    ("writes", "function", "fastworkflow.core.command_declarations"),
    # composite commands and the answer helpers
    ("call_response_generator", "function", "fastworkflow.engine.command_executor"),
    ("preserve_record", "function", "fastworkflow.engine.command_executor"),
    ("count", "function", "fastworkflow.utils.answer_text"),
    ("count_and_names_read", "function", "fastworkflow.utils.answer_text"),
    ("bulleted_answer", "function", "fastworkflow.utils.answer_text"),
)


# Bound to None at import and rebound to these classes by `fastworkflow.init()`,
# so in a process where any earlier test called init() they are no longer None.
# The None captured above is asserted in a fresh interpreter instead.
INIT_ASSIGNED = {
    "CommandContextModel": "fastworkflow.core.command_context_model",
    "RoutingDefinition": "fastworkflow.core.command_routing",
    "RoutingRegistry": "fastworkflow.core.command_routing",
    "ModelPipelineRegistry": "fastworkflow.intent.router",
}


def _qualifier(obj: object) -> str:
    if obj is None or isinstance(obj, str):
        return ""
    if isinstance(obj, types.ModuleType):
        return obj.__name__
    return getattr(obj, "__module__", "") or ""


def test_public_names_still_resolve():
    # Other imports in this process attach extra submodules onto the package.
    # The fresh-interpreter surface is checked in a subprocess; here every
    # captured name must still resolve to the same object it did before.
    for name, type_name, qualifier in PUBLIC:
        obj = getattr(fastworkflow, name)
        if name in INIT_ASSIGNED and obj is not None:
            assert isinstance(obj, type), name
            assert obj.__module__ == INIT_ASSIGNED[name], name
        else:
            assert type(obj).__name__ == type_name, name
            assert _qualifier(obj) == qualifier, name
        assert getattr(fastworkflow, name) is obj

    script = textwrap.dedent(
        f"""
        import types
        import fastworkflow
        # Submodules imported as a side effect bind as package attributes (import machinery,
        # not API). Phase 9 made command_directory and workflow_execution_context load on a
        # bare import; a module is excluded unless the PUBLIC list declares it.
        declared = set({sorted(name for name, _, _ in PUBLIC)!r})
        names = [
            name for name in dir(fastworkflow)
            if not name.startswith("_")
            and (name in declared or not isinstance(getattr(fastworkflow, name), types.ModuleType))
        ]
        print("\\n".join(names))
        print("--")
        for name in {sorted(INIT_ASSIGNED)!r}:
            print(name, type(getattr(fastworkflow, name)).__name__)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    names_part, _, init_part = result.stdout.partition("--\n")
    found = [line for line in names_part.splitlines() if line]
    assert found == sorted(name for name, _, _ in PUBLIC)
    fresh_types = dict(line.split() for line in init_part.splitlines() if line)
    assert fresh_types == {name: "NoneType" for name in INIT_ASSIGNED}


def test_get_env_var_reads_the_process_then_the_env_files_then_the_default(monkeypatch):
    """The process environment is read with or without a default (fix-hia1.40)."""
    name = "FW_TEST_GET_ENV_VAR"
    monkeypatch.delitem(fastworkflow._env_vars, name, raising=False)
    monkeypatch.delenv(name, raising=False)
    assert fastworkflow.get_env_var(name, default="d") == "d"
    assert fastworkflow.get_env_var(name, int, default=5) == 5
    assert fastworkflow.get_env_var(name) is None
    monkeypatch.setenv(name, "0")
    assert fastworkflow.get_env_var(name, default="1") == "0"
    assert fastworkflow.get_env_var(name, int, default=5) == 0
    assert fastworkflow.get_env_var(name, bool, default=True) is False
    # The process environment outranks the env files fastworkflow.init loaded (bd fix-ygxo), which outrank the default.
    monkeypatch.setitem(fastworkflow._env_vars, name, "7")
    assert fastworkflow.get_env_var(name, int, default=5) == 0
    monkeypatch.delenv(name)
    assert fastworkflow.get_env_var(name, int, default=5) == 7

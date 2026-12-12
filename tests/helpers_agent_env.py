"""Shared test helpers: a recording trace sink (``RecordingSink``) and the executor's scripted agent model
(``Model``). ``Model`` closes the run after a step code ran (the bound command's step,
``engine/bound_command_step.py``, "Step 1 of the plan, run by code.")."""
from __future__ import annotations

from fastworkflow.observability import tracing
import dspy
from fastworkflow.agent.react import _step_indexes


class RecordingSink:
    def __init__(self):
        self.spans: list[tracing.Span] = []

    def emit_span(self, span):
        self.spans.append(span)

    def emit_turn_record(self, record):
        return True

    def record_conversation_label(self, *args):
        pass

    def named(self, name):
        return [span for span in self.spans if span.name == name]


class Model:
    """The executor's model: scripted agent steps, and the answer call. Asked for a step
    nobody scripted, it fails the test, except right after a step code ran with every
    step done (fix-hia1.34): it then finishes, recorded in *closings*, not *asked*."""

    def __init__(self, agent):
        self.agent = agent
        self.steps: list = []
        self.asked: list[dict] = []
        self.closings: list[dict] = []
        self.answers: list[str] = []

    def __call__(self, module, trajectory, **inputs):
        if module is self.agent.react:
            last = max(_step_indexes(trajectory), default=None)
            if (not self.steps and last is not None
                    and "run by code" in str(trajectory.get(f"thought_{last}"))):
                self.closings.append({"query": inputs.get("user_query"),
                                      "trajectory": dict(trajectory)})
                return dspy.Prediction(next_thought="weighed", next_tool_name="finish",
                                       next_tool_args={})
            self.asked.append({"query": inputs.get("user_query"), "trajectory": dict(trajectory)})
            if not self.steps:
                raise AssertionError(f"the model was asked for a step after {trajectory}")
            thought, tool, args = self.steps.pop(0)
            return dspy.Prediction(next_thought=thought, next_tool_name=tool, next_tool_args=args)
        self.answers.append(inputs.get("user_query"))
        return dspy.Prediction(reasoning="", final_answer="the answer")

    def run(self, command):
        self.steps.append(("next", "execute_workflow_query", {"command": command}))

    def finish(self):
        self.steps.append(("done", "finish", {}))

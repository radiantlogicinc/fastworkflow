"""``FW_DISABLE_PLANNING_COMMANDS``: a workflow's planning commands are withheld at run time (bd fix-o4w2, phase 1).

While the switch is on, nothing offers, picks or runs one of the workflow's planning commands: the routing definition
leaves them out of every scope's planning names (``RoutingDefinition.withheld_planning``), the planning command listing
of the agent, the splitter and the text planner leaves them out (``workflow_agent.load_planning_commands``), and a
trained head's answer naming one is "not here" (``intent_detector.ClassifierEngine``). Splitting a request into parts,
the review and every execution command work as before, and so do the framework's own review commands. Training and
the authoring tools (``command preview``, ``run-code``) ignore the switch, so turning it on or off never retrains.
"""

from __future__ import annotations

import fastworkflow
from fastworkflow.utils.logging import logger

SETTING = "FW_DISABLE_PLANNING_COMMANDS"

_TRUE = frozenset({"true", "1", "yes"})
_FALSE = frozenset({"false", "0", "no", ""})

#: The raw values already warned about (one warning per distinct value per process).
_warned: set[str] = set()


def planning_commands_disabled() -> bool:
    """Whether the workflow's planning commands are withheld: the setting is ``true``, ``1`` or ``yes`` (case and
    surrounding spaces ignored), read with the one precedence rule (``fastworkflow.raw_env_var``). Unset means false;
    any other value warns once and means false."""
    raw = fastworkflow.raw_env_var(SETTING)
    if raw is None:
        return False
    value = raw.strip().lower()
    if value in _TRUE:
        return True
    if value not in _FALSE and raw not in _warned:
        _warned.add(raw)
        logger.warning(f"{SETTING}={raw!r} is not true or false; planning commands stay available")
    return False

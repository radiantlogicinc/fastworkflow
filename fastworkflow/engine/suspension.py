"""The signals that suspend a turn's agent and the error of a resume with nothing to resume.

They belong to the turn engine, which catches and raises them; the ReAct loop raises ``AskUserSuspend`` and imports it
from here. Standard library only.

Also the two texts of a stop the user asked for (bd fix-sd2t), which the engine and the ReAct loop both write.
"""

# The answer of an agent run that a stop ended.
STOPPED_ANSWER = "Stopped at your request."
# The observation of a step whose picked action was not run because of a stop, and the answer of a part of the turn
# that was not started because of one.
STOPPED_NOT_RUN = "Not run: the turn was stopped at your request."
# The same fact in a stopped turn's stored conversation summary, which a later turn's model reads: third person.
STOPPED_SUMMARY = "The user stopped this turn before it finished."


class AskUserSuspend(BaseException):
    """
    Raised by ask_user when no user_message_queue is configured (Topology B).

    Subclasses BaseException so fastWorkflowReAct's ``except Exception`` does not
    swallow it; the loop catches this explicitly and returns a suspended sentinel.
    """

    def __init__(self, clarification_request: str):
        self.clarification_request = clarification_request
        super().__init__(clarification_request)


class NoSuspendedAgentStateError(RuntimeError):
    """Resume requested but no suspended ReAct trajectory exists.

    Happens when ``_awaiting_user`` is set after the trajectory was already
    consumed (e.g. a deferred resume still in flight that later failed, or a
    restored blob that lost ``react``) so a second message cannot honestly
    continue the turn. Embedders map this to HTTP 409 Conflict — not 500.
    """

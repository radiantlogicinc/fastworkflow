"""The terminal's wait for one turn: read the trace queue to the sentinel, with Ctrl-C and a deadline.

The FIRST Ctrl-C asks the turn to stop (``ChatSession.request_stop``, bd fix-sd2t) and the wait goes on: a turn that
can be stopped ends at its next step and is read to its sentinel like any turn. A SECOND Ctrl-C, or the deadline,
stops the wait itself (``ChatSession.abandon_turn``): the turn finishes in the background and its output is dropped.

Kept apart from ``run_cli/__main__.py`` (which needs prompt_toolkit and rich) so a test can drive the wait with a real
``ChatSession`` and no terminal. The wait is the loop ``fastworkflow run_cli`` always had: one blocking read of the
trace queue per 0.1 s tick. The deadline is one clock comparison per tick, and there is no watcher thread, so a
turn that is not interrupted and has no deadline costs what it did before.
"""
from __future__ import annotations

import queue
import time
from enum import Enum
from typing import Callable, Optional


class WaitOutcome(str, Enum):
    DONE = "done"            # the turn ended (its sentinel was read); its output is on the output queue
    INTERRUPTED = "interrupted"  # a second Ctrl-C (or one with nothing to stop): the turn was abandoned
    TIMED_OUT = "timed_out"  # the deadline passed: the turn was abandoned


#: What both abandon messages say, because it is the guarantee (see ChatSession.abandon_turn): the wait stopped, the work did not.
ABANDONED_NOTE = ("stopped waiting, but the turn is still finishing in the background and its commands may still "
                  "take effect; its output will be discarded. Your next message runs after it.")


#: Said once at the first Ctrl-C. A stop acts only on a free-form agent run (``WorkflowExecutionContext.request_stop``):
#: a "/" command, a planning command and a session with no agent model run to their end, so the text promises no
#: early end, only that it was asked for and what a second Ctrl-C does.
STOP_REQUESTED_NOTE = ("Stop requested. The step in flight finishes first; a free-form agent run then ends at its next "
                       "step, and anything else runs to its end. Press Ctrl-C again to stop waiting (the turn then "
                       "finishes in the background and its output is discarded).")


def stop_requested_message() -> str:
    return STOP_REQUESTED_NOTE


#: Said when the Ctrl-C meant as the second one of a stop arrived after the turn had ended (``StoppedTurnGrace``).
ALREADY_ENDED_NOTE = "The turn has already ended, so that Ctrl-C was ignored. Press Ctrl-C again to exit."


def already_ended_message() -> str:
    return ALREADY_ENDED_NOTE


def interrupted_message() -> str:
    return f"Interrupted: {ABANDONED_NOTE}"


def timed_out_message(seconds: float) -> str:
    return f"Turn passed the {seconds:g}s limit (--timeout_seconds): {ABANDONED_NOTE}"


class StoppedTurnGrace:
    """One Ctrl-C forgiven after a turn the user asked to stop.

    The stop message invites a second Ctrl-C. When the turn ends first, that second press lands after the wait has
    returned: while the turn's output is printed or at the next prompt, where a Ctrl-C ends the session. So after a
    wait in which a stop was requested and which returned DONE, ONE KeyboardInterrupt is swallowed, with a note
    (``already_ended_message``), until the user submits a line at the prompt. Every other Ctrl-C is raised as before.
    The terminal's loop calls ``stop_requested`` (from ``wait_for_turn``'s callback), ``wait_returned``, ``shielded``
    around what it does after the wait and ``read`` around each prompt read.
    """

    def __init__(self) -> None:
        self._requested = False
        self.armed = False

    def stop_requested(self) -> None:
        self._requested = True

    def wait_returned(self, outcome: Optional[WaitOutcome]) -> None:
        """The wait is over: armed when a stop was requested in it and the turn ended (after an abandon or a
        deadline the second Ctrl-C was taken, or none is expected)."""
        self.armed = self._requested and outcome is WaitOutcome.DONE
        self._requested = False

    def take(self) -> bool:
        """True once while armed: the caller swallows the KeyboardInterrupt it caught."""
        armed, self.armed = self.armed, False
        return armed

    def clear(self) -> None:
        self._requested = self.armed = False

    def shielded(self, steps, on_swallowed: Callable[[], None]) -> None:
        """Run each of *steps* once. A KeyboardInterrupt that is forgiven ends the step it landed in (which is not
        repeated: its output may be half printed) and the later steps still run."""
        for step in steps:
            try:
                step()
            except KeyboardInterrupt:
                if not self.take():
                    raise
                on_swallowed()

    def read(self, read_line: Callable[[], str], on_swallowed: Callable[[], None]) -> str:
        """One prompt read. A forgiven Ctrl-C reads again; a submitted line ends the grace."""
        try:
            line = read_line()
        except KeyboardInterrupt:
            if not self.take():
                raise
            on_swallowed()
            line = read_line()
        self.clear()
        return line


def wait_for_turn(
    chat_session,
    on_event: Callable[[object], None],
    timeout_seconds: Optional[float] = None,
    on_tick: Optional[Callable[[int], None]] = None,
    tick: float = 0.1,
    on_stop_requested: Optional[Callable[[], None]] = None,
) -> WaitOutcome:
    """Read the trace queue until the turn's sentinel, handing each event to ``on_event``.

    ``on_tick(n)`` is called after each empty tick (the spinner's elapsed seconds). Returns DONE at the sentinel.

    The first Ctrl-C asks the turn to stop (``ChatSession.request_stop``); when that was recorded,
    ``on_stop_requested()`` is called once (the terminal prints ``stop_requested_message``) and the wait goes on to
    the sentinel: a stopped turn ends like any turn and returns DONE with its answer on the output queue. When
    there was nothing to stop (no turn of this wait is running), that Ctrl-C is the one below.

    A second Ctrl-C, or ``timeout_seconds`` (None: no limit) passing, abandons the turn (``ChatSession.abandon_turn``)
    and returns INTERRUPTED / TIMED_OUT; when the turn had in fact just ended, the wait continues to its sentinel
    and returns DONE. The deadline asks for no stop first, and it still applies after a first Ctrl-C. The clock
    starts at the call, so it includes the time an earlier abandoned turn still takes to finish.
    """
    trace_queue = chat_session.command_trace_queue
    deadline = None if timeout_seconds is None else time.monotonic() + timeout_seconds
    ticks = 0
    stop_requested = False  # a first Ctrl-C was taken as a stop request: the next one abandons
    announce = False        # ... and the caller has not been told yet
    while True:
        try:
            if announce:
                # Inside the try: a Ctrl-C that lands while the caller prints is the second one, not a crash.
                announce = False
                if on_stop_requested is not None:
                    on_stop_requested()
            if deadline is not None and time.monotonic() >= deadline:
                deadline = None  # asked once: if the turn had just ended, read it out
                if chat_session.abandon_turn():
                    return WaitOutcome.TIMED_OUT
            try:
                event = trace_queue.get(timeout=tick)
            except queue.Empty:
                ticks += 1
                if on_tick is not None:
                    on_tick(ticks)
                continue
            if event is None:
                return WaitOutcome.DONE
            on_event(event)
        except KeyboardInterrupt:
            if not stop_requested and chat_session.request_stop():
                stop_requested = announce = True
                continue
            if chat_session.abandon_turn():
                return WaitOutcome.INTERRUPTED

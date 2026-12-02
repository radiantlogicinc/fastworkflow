"""
Turns-based async execution engine for the run_fastapi_mcp server.

A long operation must never live or die with an HTTP request/response cycle.
Every unit of work runs as a *turn execution* owned by an in-process
``TurnRegistry``. Each endpoint *submits* a turn and waits a short, bounded
window: if the turn finishes in time it is returned inline (feels synchronous);
otherwise the request returns while the execution keeps running, recoverable by
polling (Step 2).

See ``docs/fastworkflow_turns_async_execution_design.md`` for the full design.

Key invariants (do not break these):
  * **wait-or-defer, never wait-or-abort** — the request's wait window timing
    out must NEVER cancel the execution. The execution runs as its own
    ``asyncio.Task`` that the request merely *waits on* (via ``done_event``),
    so a request timeout cannot affect it.
  * **per-channel active-execution pointer** is the single source of truth for
    liveness + idempotency, and the basis for the 409 "busy" guard (NOT
    ``runtime.lock.locked()`` — the lock is released while a request defers and
    across ``AWAITING_USER``).
  * **persist before DONE** — conversation/suspended state is persisted inside
    the turn-completion path, under ``runtime.lock``, before ``exec_state=DONE``.
  * **construction-order contract** — ``TurnRegistry.start_or_get_active`` is the
    sole owner of ``TurnExecution`` creation and task launch: it builds the
    execution (mint ``turn_key`` + ``done_event``) and inserts the pointer
    BEFORE launching the task, so no waiter can ever observe a half-built
    execution.
"""


from __future__ import annotations

import asyncio
import contextlib
import enum
import hashlib
import json
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Optional

import fastworkflow
from fastworkflow.review import approval_binding
from fastworkflow.session.state_serialization import StateEncodingError
from fastworkflow.core.turn import TurnStatus
from fastworkflow.utils.logging import logger
from fastworkflow.engine.suspension import NoSuspendedAgentStateError

from .checkpoint import (
    STARTUP_FAILED,
    STARTUP_SUCCEEDED,
    STARTUP_SUSPENDED,
)
from fastworkflow.session.conversation_labeling import generate_topic_and_summary
from .utils import (
    collect_trace_events,
    trim_conversation_window,
    try_ensure_topic_and_summary,
)

if TYPE_CHECKING:  # pragma: no cover - typing only, avoids any import cycle
    from .utils import ChannelRuntime, ChannelSessionManager


# Work functions are synchronous, blocking callables run in an executor thread.
# They return the public TurnOutput for the logical turn.
WorkFn = Callable[[], "fastworkflow.TurnOutput"]


class ExecState(str, enum.Enum):
    """Where the async work is (execution lifecycle).

    Orthogonal to ``TurnStatus`` (the turn outcome). ``DONE`` means a
    ``TurnOutput`` (or an error) is available; read the outcome from
    ``TurnExecution.result.status``. ``LOST`` is the in-process-only
    "process restarted, record gone" state (Step 1/2; Step 3 removes it).
    """

    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    LOST = "lost"


_TERMINAL_STATES = (ExecState.DONE, ExecState.LOST)


# Kinds worth keeping after they finish. ``/initialize`` re-polls its startup
# turn by key while the runtime is live, so startup records are retained.
# Every other kind is dropped the moment it finishes: ``GET /turns/{turn_key}``
# serves those completed turns from the observability store instead (by the
# LOGICAL turn key — the 202 body carries it once known [R9]), so retaining the
# request-sized payload in memory would duplicate the durable record for no
# reader. The memory bound below is unchanged by the GET surface.
COLLECTABLE_TERMINAL_KINDS = frozenset({"initialize_startup"})

# Retained terminal executions are request-sized: 20 records is ~17 MB at a
# 450 KB payload. The only consumer needs ~6 to cover the age window at the
# observed request rate, so this is roughly 3x margin. In a burst of 21 startup
# completions the count binds before the age window and the oldest is dropped
# seconds after finishing; that is accepted rather than sizing for peak bursts.
MAX_RETAINED_STARTUP_TURNS = 20
TURN_RETENTION_SECONDS = 300.0

# When a non-retained execution is dropped, its execution key → logical key
# mapping is kept for the same window. Two strings per finished turn, not a
# retained payload: the point is only that a caller holding the EXECUTION key
# can still reach the durable record, which the store keys by the LOGICAL one.
#
# Streaming needs this. A client learns the execution key from the response
# header BEFORE the first frame — that is what the header is for — so a body
# that dies before the first frame leaves it holding a key that used to stop
# resolving the moment the turn retired, which is to say a completed answer it
# could not read and an invitation to submit the query again. Same bound as the
# retention above, plus a count cap; the payload stays in the store.
MAX_RETIRED_KEY_ALIASES = 512

# Where workflows read the caller's credential from. Documented in the server
# README, so the read contract is preserved — what changed is that it is only
# present while an accepted turn is running, and is never checkpointed.
CREDENTIAL_CONTEXT_KEY = "http_bearer_token"

# Turn kinds whose completion is a chat exchange worth naming a conversation
# after. ``perform_action`` is a programmatic dispatch and
# ``initialize_startup`` is the workflow greeting itself; a title generated from
# either describes the client's wiring rather than anything the user said, and
# a channel that only ever initializes must cost no LLM call at all.
LABELABLE_TURN_KINDS = frozenset(
    {"invoke_agent", "invoke_agent_stream", "invoke_assistant"}
)

# Turn kinds POST /stop_turn records a stop for (bd fix-sd2t.3): the ones that run a conversational turn through
# ``process_turn``. A stop acts only on a free-form agent run, so ``invoke_assistant`` is listed although the engine
# ignores a stop on a "/" turn: the server does not decide what the engine honours, and a "/" message that answers an
# agent's question resumes an agent run. ``perform_action`` (one command by name, no agent) and
# ``initialize_startup`` (the workflow's own first command) run no agent: a stop is not recorded for them, and the
# answer says so (``STOP_NOT_CONVERSATIONAL``) instead of claiming a stop that cannot act.
STOPPABLE_TURN_KINDS = frozenset(
    {"invoke_agent", "invoke_agent_stream", "invoke_assistant"}
)

# Why POST /stop_turn recorded no stop (``reason``; None when it recorded one).
STOP_NO_TURN = "no_turn_running"
STOP_KEY_MISMATCH = "key_mismatch"
STOP_TURN_STARTING = "turn_starting"
STOP_NOT_IN_FLIGHT = "turn_not_in_flight"
STOP_NOT_CONVERSATIONAL = "not_a_conversational_turn"

# Turn outcomes a label may be generated from. An allow-list, so a status added
# later spends no LLM call until somebody decides that it should.
#
# AWAITING_USER is absent, and that is the point of gating on status at all:
# persistence below runs unconditionally once ``work_fn`` returns, including on
# suspension, so a turn that stopped at ``ask_user`` has already recorded half an
# exchange. Labeling there titles a conversation from a clarifying question.
#
# FAILED is present because it is terminal. Nothing will complete that turn
# later, the exchange it did produce is durably recorded like any other, and
# skipping it would leave a conversation whose first turn failed with no title
# and no further trigger until its next refresh milestone.
LABELABLE_TURN_STATUSES = frozenset({TurnStatus.COMPLETED, TurnStatus.FAILED})


def _now() -> datetime:
    return datetime.now(timezone.utc)


def compute_idempotency_key(channel_id: str, kind: str, *args: Any) -> str:
    """Stable key deduping retried submissions of the same logical turn.

    Keyed on ``hash(channel_id + kind + normalized args)``. A client/proxy
    retry with the same args rejoins the SAME execution rather than spawning a
    duplicate (and duplicate LLM spend).
    """
    payload = json.dumps(
        {"channel_id": channel_id, "kind": kind, "args": args},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class TurnExecution:
    """One unit of async work owned by the registry."""

    turn_key: str
    channel_id: str
    kind: str
    idempotency_key: str
    exec_state: ExecState = ExecState.QUEUED
    result: Optional["fastworkflow.TurnOutput"] = None
    error: Optional[str] = None
    # When set, ``_turn_json_response`` uses this instead of 500. Used for
    # client-conflict failures that happen inside work_fn (e.g. resume desync)
    # where ChannelBusyError cannot fire at admission time.
    http_status_on_error: Optional[int] = None
    traces: list[dict[str, Any]] = field(default_factory=list)
    # Live-only fields the host attaches to the response of the request that produced the result
    # (the approval token, ADR-EXP-025 section 6.4). Never persisted and never in TurnResult: it is
    # rendered once, on the first terminal response, and then cleared.
    live_extras: Optional[dict[str, Any]] = None
    # Set when this turn is the first work on a session that replaced one the server dropped (expired, or
    # ended without a saved state): rendered in the turn body as ``session_notice``. Unlike live_extras it is
    # not secret, so it is not cleared on first render.
    session_notice: Optional[dict[str, Any]] = None
    user_id: Optional[str] = None
    # Carried on the execution, never written to shared workflow state by the
    # dependency that authenticated the request. Two requests on one channel
    # would otherwise interleave: B writes its token, B is rejected with 409,
    # and A — still running — reads B's credential.
    http_bearer_token: Optional[str] = None
    # [R9] execution↔logical key identity. ``turn_key`` above is the EXECUTION
    # key (the registry's polling handle). ``logical_turn_key`` is the
    # workflow's own logical-turn key (``TurnOutput.turn_key`` — the
    # observability store's ``turns``/``spans`` key), recorded here once known
    # so deferred 202 bodies can carry it and GET /turns can resolve either.
    logical_turn_key: Optional[str] = None
    # ``ctx.current_turn_key`` snapshotted under ``runtime.lock`` before the
    # work began. ONCE THE SNAPSHOT EXISTS (exec_state RUNNING), a *different*
    # value observed later can only be the key ``_begin_turn`` minted for THIS
    # execution (single-flight guarantees no other turn runs on the channel).
    # While still QUEUED there is no snapshot and ``current_turn_key`` may hold
    # the previous turn's key — resolve_logical_turn_key guards on that.
    pre_turn_key: Optional[str] = None
    # What a running streaming turn has shown so far, for the ``progress`` object of its 202 body (see
    # ``note_stream_frame``). In memory only, set by the stream's own emit, never persisted.
    frames_emitted: int = 0
    last_frame: Optional[dict[str, Any]] = None
    last_frame_monotonic: Optional[float] = None
    started_monotonic: float = field(default_factory=time.monotonic)
    task: Optional[asyncio.Task] = None
    done_event: asyncio.Event = field(default_factory=asyncio.Event)
    created_at: datetime = field(default_factory=_now)
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    ttl_expires_at: Optional[datetime] = None

    @property
    def is_terminal(self) -> bool:
        return self.exec_state in _TERMINAL_STATES


def _frame_label(frame: dict[str, Any]) -> Optional[str]:
    """A short human-readable line for a stream frame, from fields the frame already carries (never the answer text)."""
    data = frame.get("data")
    if not isinstance(data, dict):
        return None
    kind = frame.get("type")
    if kind == "progress":
        return data.get("label")
    if kind == "trace":
        name = data.get("command_name")
        direction = data.get("direction")
        if name:
            return f"{direction}: {name}" if direction else str(name)
        return str(direction) if direction else None
    if kind == "timeout":
        return "still working"
    return None


def note_stream_frame(execn: "TurnExecution", frame: dict[str, Any]) -> None:
    """Remember the latest frame of a running streaming turn so a poller (get_turn) can say where it is.

    Constant work, no model, store or session access. A terminal frame is not remembered: the turn is done and
    its body carries the result.
    """
    if frame.get("type") in STREAM_TERMINAL_FRAMES:
        return
    execn.frames_emitted += 1
    execn.last_frame = {"type": frame.get("type"), "seq": frame.get("seq"), "label": _frame_label(frame)}
    execn.last_frame_monotonic = time.monotonic()


def running_progress(execn: "TurnExecution") -> dict[str, Any]:
    """The ``progress`` object of a running turn: elapsed time and the latest frame, from memory only."""
    now = time.monotonic()
    progress: dict[str, Any] = {
        "elapsed_seconds": round(now - execn.started_monotonic, 1),
        "frames": execn.frames_emitted,
    }
    if execn.last_frame is not None and execn.last_frame_monotonic is not None:
        progress["last_frame"] = {
            **{k: v for k, v in execn.last_frame.items() if v is not None},
            "seconds_ago": round(now - execn.last_frame_monotonic, 1),
        }
    return progress


class ChannelBusyError(Exception):
    """Raised when a channel already has a *different* active execution.

    Carries the in-flight execution so the caller can decide how to respond
    (turn endpoints map this to HTTP 409).
    """

    def __init__(self, execution: TurnExecution):
        self.execution = execution
        super().__init__(
            f"channel {execution.channel_id} already has an active execution "
            f"({execution.turn_key})"
        )


class AdmissionClosedError(Exception):
    """Raised when the registry has stopped admitting turns (shutdown).

    Closing admission has to be atomic with respect to submission, or a turn
    registered just after an empty drain scan would be shut down underneath.
    """


class TurnRegistry:
    """In-process registry of turn executions, single-flight per channel.

    Live executions are kept until they finish. Finished ones are kept only if
    something can still look them up, and then only within a bounded count and
    age — otherwise every completed request would retain its payload for the
    lifetime of the process.
    """

    def __init__(
        self,
        *,
        collectable_kinds: frozenset[str] = COLLECTABLE_TERMINAL_KINDS,
        max_retained_terminal: int = MAX_RETAINED_STARTUP_TURNS,
        retention_seconds: float = TURN_RETENTION_SECONDS,
    ) -> None:
        self._by_key: dict[str, TurnExecution] = {}
        # channel_id -> turn_key of the live (non-terminal) execution.
        self._active_by_channel: dict[str, str] = {}
        # execution turn_key -> (channel_id, logical turn_key, expires_at) for
        # executions already dropped from _by_key. Insertion-ordered, so the
        # oldest alias is the first one evicted.
        self._retired_aliases: dict[str, tuple[str, str, datetime]] = {}
        self._lock = asyncio.Lock()
        self._collectable_kinds = collectable_kinds
        self._max_retained_terminal = max_retained_terminal
        self._retention_seconds = retention_seconds
        self._admission_closed = False

    async def close_admission(self) -> None:
        """Stop admitting new turns, atomically with respect to submission.

        Taken under the same lock as ``start_or_get_active``, so shutdown cannot
        scan an empty registry and then have a turn registered behind it.
        """
        async with self._lock:
            self._admission_closed = True

    @property
    def admission_closed(self) -> bool:
        return self._admission_closed

    def _active_execution(self, channel_id: str) -> Optional[TurnExecution]:
        active_key = self._active_by_channel.get(channel_id)
        if not active_key:
            return None
        execn = self._by_key.get(active_key)
        return None if execn is None or execn.is_terminal else execn

    def active_execution(self, channel_id: str) -> Optional[TurnExecution]:
        """The channel's live (QUEUED/RUNNING) execution, or None. No await: atomic in a single event loop."""
        return self._active_execution(channel_id)

    def has_active(self, channel_id: str) -> bool:
        """Is there a live (QUEUED/RUNNING) execution for this channel?

        This — NOT ``runtime.lock.locked()`` — is the basis for the 409 busy
        guard. Reading the pointer is atomic in a single event loop (no await),
        so callers can check-then-act without a separate primitive.
        """
        return self._active_execution(channel_id) is not None

    def release_channel(self, channel_id: str) -> None:
        """Forget the channel's active-execution pointer (the channel's session ended).

        Retained terminal executions stay in ``_by_key`` for their normal retention; only the pointer from
        the channel to its latest execution goes. A live execution is never released (the caller has
        already refused while one runs).
        """
        if self._active_execution(channel_id) is None:
            self._active_by_channel.pop(channel_id, None)

    def active_turn_key(self, channel_id: str) -> Optional[str]:
        execn = self._active_execution(channel_id)
        return execn.turn_key if execn else None

    def get(self, turn_key: str) -> Optional[TurnExecution]:
        return self._by_key.get(turn_key)

    def get_by_key_or_logical(self, key: str) -> Optional[TurnExecution]:
        """Resolve *key* as an execution key OR a logical turn key [R9].

        ``GET /turns/{turn_key}`` accepts both: the execution key a deferred
        202 handed out, and the workflow's logical key (``TurnOutput.turn_key``)
        that the observability store is keyed by. The registry is bounded (one
        live execution per busy channel plus the retained startup records), so
        the logical-key fallback is a plain scan — no second index to keep
        consistent with eviction. No await, so reading is atomic in a single
        event loop, like ``has_active``.
        """
        execn = self._by_key.get(key)
        if execn is not None:
            return execn
        return next(
            (
                execn
                for execn in self._by_key.values()
                if execn.logical_turn_key == key
            ),
            None,
        )

    async def start_or_get_active(
        self,
        channel_id: str,
        *,
        kind: str,
        idempotency_key: str,
        run_turn: Callable[[TurnExecution], asyncio.Task],
        user_id: Optional[str] = None,
        http_bearer_token: Optional[str] = None,
    ) -> TurnExecution:
        """Sole owner of TurnExecution creation + task launch.

        Construction-order contract (under the registry lock):
          1. If an active execution with a matching idempotency_key exists,
             return it (the retry rejoins the SAME execution). A mismatch is a
             ChannelBusyError.
          2. Otherwise build a fresh TurnExecution (mint turn_key, allocate
             done_event, QUEUED) and insert it into ``_by_key`` +
             ``_active_by_channel`` BEFORE launching any task.
          3. Only then call ``run_turn(execn)`` to create the asyncio.Task with
             the fully-built execution, and store it on ``execn.task``.

        This guarantees a concurrent waiter that observes the pointer always
        sees an execution with a valid ``done_event``.
        """
        async with self._lock:
            if self._admission_closed:
                raise AdmissionClosedError(
                    f"server is shutting down; no new turns for channel {channel_id}"
                )

            existing = self._active_execution(channel_id)
            if existing is not None:
                if existing.idempotency_key == idempotency_key:
                    return existing
                raise ChannelBusyError(existing)

            execn = TurnExecution(
                turn_key=fastworkflow.mint_turn_key(),
                channel_id=channel_id,
                kind=kind,
                idempotency_key=idempotency_key,
                user_id=user_id,
                http_bearer_token=http_bearer_token,
            )
            self._by_key[execn.turn_key] = execn
            self._active_by_channel[channel_id] = execn.turn_key
            # Launch the task only after the execution is fully built and the
            # pointer is in place (construction-order contract).
            try:
                execn.task = run_turn(execn)
            except BaseException:
                # An execution that never launched will never reach a terminal
                # state, and retention must never evict a non-terminal record —
                # so it would be immortal. Undo the insertion instead.
                self._by_key.pop(execn.turn_key, None)
                if self._active_by_channel.get(channel_id) == execn.turn_key:
                    self._active_by_channel.pop(channel_id, None)
                raise
            return execn

    async def clear_active(self, channel_id: str, turn_key: str) -> None:
        """Retire a finished execution: clear its active pointer and bound retention.

        This is one step, not two: ``asyncio.Lock`` is not reentrant, so a
        separate "now prune" call that re-entered ``_lock`` would deadlock inside
        a turn's ``finally``. Under the single lock, drop the record unless its
        kind is still collectable, give a retained record its TTL once, then
        remove expired and overflow records.

        Contains no ``await`` and does no store I/O: this lock gates turn
        submission for every channel, not just this one.
        """
        async with self._lock:
            if self._active_by_channel.get(channel_id) == turn_key:
                self._active_by_channel.pop(channel_id, None)

            execn = self._by_key.get(turn_key)
            if execn is None or not execn.is_terminal:
                return

            if execn.kind not in self._collectable_kinds:
                # Nothing else to sweep for: this record is gone, and the count
                # cap is enforced on every completion of a kind that is retained.
                self._by_key.pop(turn_key, None)
                self._remember_retired_key(execn)
                logger.debug(
                    f"Retired turn {turn_key} (kind={execn.kind}): nothing looks "
                    f"up a finished {execn.kind}"
                )
                return

            if execn.ttl_expires_at is None:
                execn.ttl_expires_at = (execn.finished_at or _now()) + timedelta(
                    seconds=self._retention_seconds
                )

            if evicted := self._evict_expired() + self._evict_overflow():
                logger.debug(
                    f"Evicted {evicted} retained terminal turn(s) after {turn_key}"
                )

    def _remember_retired_key(self, execn: TurnExecution) -> None:
        """Keep a dropped execution's key pointing at its durable record.

        Called under ``_lock`` as part of retirement. The execution's payload
        is gone; what stays is the mapping a holder of the EXECUTION key needs
        to read the stored turn, which is keyed by the LOGICAL one. Without it
        a streaming client that lost its body before the first frame — holding
        only the key from the response header — could not reach the answer its
        turn had already produced.
        """
        if execn.logical_turn_key is None:
            return
        now = _now()
        self._retired_aliases[execn.turn_key] = (
            execn.channel_id,
            execn.logical_turn_key,
            now + timedelta(seconds=self._retention_seconds),
        )
        for key in [
            key
            for key, (_channel, _logical, expires_at) in self._retired_aliases.items()
            if expires_at <= now
        ]:
            self._retired_aliases.pop(key, None)
        while len(self._retired_aliases) > MAX_RETIRED_KEY_ALIASES:
            self._retired_aliases.pop(next(iter(self._retired_aliases)))

    def resolve_retired_logical_key(
        self, key: str, channel_id: str
    ) -> Optional[str]:
        """The logical key of a retired execution, for its own channel only.

        Same authorization shape as a live lookup ([A39]): a key belonging to
        another channel is indistinguishable from an unknown one. Returns None
        once the alias has expired, at which point the caller is left with an
        unknown key — bounded, and by then the client has long since either
        recovered or given up.
        """
        entry = self._retired_aliases.get(key)
        if entry is None:
            return None
        alias_channel, logical_key, expires_at = entry
        if alias_channel != channel_id:
            return None
        if expires_at <= _now():
            self._retired_aliases.pop(key, None)
            return None
        return logical_key

    def _evict_expired(self, now: Optional[datetime] = None) -> int:
        """Drop retained terminal executions whose age window has passed."""
        now = now or _now()
        evict_keys = [
            key
            for key, execn in self._by_key.items()
            if execn.is_terminal
            and execn.ttl_expires_at is not None
            and execn.ttl_expires_at <= now
        ]
        for key in evict_keys:
            self._by_key.pop(key, None)
        return len(evict_keys)

    def _evict_overflow(self) -> int:
        """Drop the oldest retained terminal executions above the count cap.

        Age cleanup is opportunistic — an expired record can sit in an idle
        process — so the count is the hard bound on finished records.
        """
        retained = sorted(
            (execn for execn in self._by_key.values() if execn.is_terminal),
            key=lambda execn: (execn.finished_at or execn.created_at, execn.turn_key),
        )
        overflow = len(retained) - self._max_retained_terminal
        if overflow <= 0:
            return 0
        for execn in retained[:overflow]:
            self._by_key.pop(execn.turn_key, None)
        return overflow

    def evict_terminal(self, now: Optional[datetime] = None) -> int:
        """TTL eviction of terminal (DONE/LOST) executions; returns how many went.

        Retirement sweeps on every completion, so nothing in the server calls
        this. It stays because the count cap — not the age window — is the hard
        bound, and an operator or test may want to age records out on demand.
        """
        return self._evict_expired(now)


def _persist_after_turn(
    session_manager: "ChannelSessionManager",
    runtime: "ChannelRuntime",
    result: Optional["fastworkflow.TurnOutput"],
) -> None:
    """Save or clear durable suspended state after a turn (keyed off ctx).

    ``ctx.awaiting_user`` is authoritative; ``TurnOutput.status`` is checked as a
    consistent secondary signal.
    """
    ctx = runtime.execution_context
    awaiting = ctx.awaiting_user or (
        result is not None
        and result.status == fastworkflow.TurnStatus.AWAITING_USER
    )
    # A session mid-parameter-extraction is not awaiting_user -- its turn
    # completed with an error asking for the missing values -- but it holds the
    # partially extracted parameters, and clearing here would drop them the
    # moment it is evicted between turns.
    # A pending approval (ADR-EXP-025) is durable suspended state: it survives eviction and restart.
    pending_approval = approval_binding.active_record(ctx.app_workflow) is not None
    # fix-ayez: parked state of a conversation the store no longer has is dropped before the save decides what to
    # keep (the same call as utils.persist_pending_after_turn, its twin).
    from fastworkflow.run_fastapi_mcp.utils import prune_parked_pending
    prune_parked_pending(runtime)
    # Parked state (fix-newconv-pending) is saved too: it is kept for its conversation until that one is active again.
    if awaiting or ctx.has_open_command() or pending_approval or ctx.has_parked_pending():
        try:
            state = ctx.serialize_state(channel_id=runtime.channel_id)
        except StateEncodingError as exc:
            # Not writable losslessly, so do not write. The runtime stays live
            # and keeps the state in memory; a lossy snapshot would be worse
            # than no snapshot because restore would trust it.
            logger.warning(
                f"Suspended state for channel_id {runtime.channel_id} is not "
                f"losslessly encodable, so it was not persisted: {exc}"
            )
            return
        session_manager.session_state_store.save(runtime.channel_id, state)
    else:
        session_manager.session_state_store.clear(runtime.channel_id)


async def _label_conversation_after_turn(
    runtime: "ChannelRuntime",
    execn: TurnExecution,
    turns_appended: int,
) -> None:
    """Fill this conversation's topic/summary, off the finished turn's critical path.

    WHERE THIS RUNS, AND WHY IT IS NOT NEXT TO THE INCREMENTAL SAVE (fix-dzs.6,
    R7). Callers invoke this as the very last act of the turn's own task: after
    ``exec_state=DONE``, after the registry pointer has been cleared, and after
    ``done_event`` is set. All three matter:

      * the shutdown drain does not wait on it. ``busy_channel_ids`` is the union
        of leases, the registry pointer and ``runtime.lock``; by this point the
        channel holds none of them, so an LLM round trip started here is outside
        the 30 s termination grace period that this epic exists to protect.
      * the request that submitted the turn is already free to answer. The first
        thing that can block below is an executor await, which hands the loop
        back, so the response is produced while the generation runs.
      * a concurrent request on this channel is not answered 409 for the length
        of a round trip, because ``_reject_if_busy`` reads the same cleared
        pointer.

    The placement the upstream issue asked for - beside the incremental save,
    inside ``runtime.lock``, before DONE - has none of those three properties.

    WHAT THAT COSTS, AND WHY IT IS SAFE ANYWAY. Once the pointer is cleared,
    nothing pins this runtime: ``trim_live_sessions`` may retire it and call
    ``execution_context.close()`` while the generation is still running. Pinning
    it instead - a session lease, or delaying the pointer clear - would put the
    channel straight back into the drain and undo the paragraph above. So the
    labeling path is built not to care: ``ensure_topic_and_summary`` reaches only
    the durable conversation record, through ``runtime.observability_store``,
    which is a handle to a SQLite file that retirement neither owns nor closes,
    and the conversation id it writes under is captured before it generates. A
    label landing after its session was retired is correct - the conversation is
    durable, the session was only a cache of it.

    That handle IS resolved off ``runtime.execution_context`` (the sink lives on
    the WEC), so it must be taken while the runtime is still live rather than
    re-read later. ``ensure_topic_and_summary`` reads it once, up front, for
    exactly this reason; do not move that read after an await.
    """
    if execn.kind not in LABELABLE_TURN_KINDS:
        return
    result = execn.result
    if execn.error is not None or result is None:
        # The work raised (or, defensively, reported no outcome at all), so
        # whatever reached the conversation is a fragment of an exchange that
        # never finished, and there is no status to gate on.
        return
    if result.status not in LABELABLE_TURN_STATUSES:
        return

    await try_ensure_topic_and_summary(
        runtime, generate_topic_and_summary, turns_appended=turns_appended
    )


def _turns_appended(runtime: "ChannelRuntime") -> int:
    """How many usable turns this attempt made durable — 0 or 1 (ruling I10).

    Replaces the count the incremental legacy save used to return. It reads the
    emit ack rather than the history length, so a turn whose record degraded to
    the queue does not advance the label schedule past a milestone that nothing
    can yet summarize.
    """
    ctx = runtime.execution_context
    if not ctx.last_turn_added_memory:
        return 0
    return 1 if ctx.last_turn_record_stored else 0


@contextlib.contextmanager
def installed_credential(runtime: "ChannelRuntime", token: Optional[str]):
    """Put the request's credential in shared workflow state for this turn only.

    Workflows are documented to read ``workflow_context['http_bearer_token']``,
    so it has to be there while their commands run — but only then, and only for
    the turn that was actually admitted. Installing it at lookup time instead is
    what let a rejected request's token leak into a running one.
    """
    # The bound app workflow, not get_active_workflow(): that reads a stack which
    # is only populated while a command is executing, so installing through it
    # from the event loop — which is where the old updater ran — silently no-ops.
    workflow = runtime.execution_context.app_workflow
    context = workflow.context if workflow is not None else None
    if token is None or context is None:
        yield
        return

    had_previous = CREDENTIAL_CONTEXT_KEY in context
    previous = context.get(CREDENTIAL_CONTEXT_KEY)
    context[CREDENTIAL_CONTEXT_KEY] = token
    try:
        yield
    finally:
        if had_previous:
            context[CREDENTIAL_CONTEXT_KEY] = previous
        else:
            context.pop(CREDENTIAL_CONTEXT_KEY, None)


async def _run_turn(
    runtime: "ChannelRuntime",
    registry: TurnRegistry,
    execn: TurnExecution,
    work_fn: WorkFn,
    session_manager: "ChannelSessionManager",
) -> None:
    """The only place that touches ``ctx`` for a turn.

    Acquire ``runtime.lock`` per attempt, run the blocking ``work_fn`` in the
    executor, collect traces, run persistence BEFORE marking DONE, then set
    ``exec_state=DONE`` and fire ``done_event``. The lock is released (by exiting
    the ``async with``) on a terminal TurnStatus OR on AWAITING_USER — never held
    across suspension (the registry pointer, not the lock, carries the execution).
    """
    loop = asyncio.get_running_loop()
    # How many turns this attempt made durable, read by the labeling hook in the
    # finally to decide whether the conversation crossed a refresh milestone. A
    # turn whose work raised never reaches the save and leaves this at 0.
    turns_appended = 0
    try:
        async with runtime.lock:
            execn.exec_state = ExecState.RUNNING
            execn.started_at = _now()
            # First use of a session that replaced a dropped one: say so in this turn's result, once.
            execn.session_notice = session_manager.take_session_notice(runtime.channel_id)

            # [R9] record the execution↔logical mapping as early as knowable,
            # under the lock, before the worker thread exists (no race). A
            # resume continues the SAME logical turn (A30.2), so its key is
            # already current; a fresh turn's key is minted inside work_fn and
            # is picked up by resolve_logical_turn_key / the result below.
            ctx = runtime.execution_context
            execn.pre_turn_key = ctx.current_turn_key
            if ctx.awaiting_user:
                execn.logical_turn_key = ctx.current_turn_key

            with installed_credential(runtime, execn.http_bearer_token):
                result = await loop.run_in_executor(None, work_fn)
            execn.result = result
            if result is not None:
                execn.logical_turn_key = result.turn_key

            # Destructive trace drain (Step 1). Step 2 replaces this with a
            # non-destructive per-execution replay buffer.
            try:
                execn.traces = collect_trace_events(runtime, user_id=execn.user_id)
            except Exception as trace_exc:  # best-effort; never fail the turn
                logger.warning(
                    f"Failed to collect traces for turn {execn.turn_key}: {trace_exc}"
                )

            # The turn record was written synchronously inside work_fn's
            # finalize (Phase 7 §2.4), so by here it is already durable and a
            # poller can never see "done" with unsaved state. What is left is
            # windowing the in-memory history, which defers itself if that
            # write degraded to the queue (ruling I2).
            turns_appended = _turns_appended(runtime)
            trim_conversation_window(runtime, logger)
            _persist_after_turn(session_manager, runtime, result)
    except NoSuspendedAgentStateError as exc:
        execn.error = str(exc)
        execn.http_status_on_error = 409
        logger.warning(
            f"Turn {execn.turn_key} (kind={execn.kind}, "
            f"channel={execn.channel_id}) resume conflict: {exc}"
        )
    except Exception as exc:
        execn.error = str(exc)
        logger.error(
            f"Turn {execn.turn_key} (kind={execn.kind}, "
            f"channel={execn.channel_id}) failed: {exc}"
        )
        traceback.print_exc()
        # A turn that failed before its drain leaves its trace events in the session's queue, where they would
        # sit until the next turn. Nobody reads a failed turn's traces; discard them now.
        with contextlib.suppress(Exception):
            collect_trace_events(runtime, user_id=execn.user_id)
    finally:
        execn.finished_at = _now()
        session_manager.note_activity(runtime.channel_id)
        # Before the outcome becomes observable: this is the path /initialize's
        # startup turn takes, so it is the one that has to make the fact durable.
        _commit_startup_outcome(session_manager, runtime, execn)
        execn.exec_state = ExecState.DONE
        await registry.clear_active(execn.channel_id, execn.turn_key)
        execn.done_event.set()
        # Last, and outside everything above: see _label_conversation_after_turn.
        await _label_conversation_after_turn(runtime, execn, turns_appended)


async def run_owned_turn(
    runtime: "ChannelRuntime",
    registry: TurnRegistry,
    execn: TurnExecution,
    work: Callable[[], Any],
    session_manager: "ChannelSessionManager",
    on_done: Optional[Callable[[], Awaitable[None]]] = None,
) -> None:
    """Own an *async* unit of work as a registered turn.

    ``_run_turn`` runs a blocking callable in an executor and reports only at the
    end, which streaming cannot use: it has to emit while the work runs. This is
    the same lifecycle contract for work that awaits — the runtime lock is held
    for the attempt, conversation persistence completes before ``DONE``, and the
    execution is retired under the registry lock.

    The point of registering streaming here is ownership, not delivery. A client
    that times out or disconnects stops *reading*; this task keeps the registry
    pointer and the runtime lock until the work actually finishes, so nothing can
    snapshot or close the context underneath it.

    A streaming turn is a chat turn, so it labels its conversation like any other
    (see _label_conversation_after_turn).

    ``on_done`` is awaited once the turn is observably finished and before that
    labeling, and exists so a caller can close out its own delivery first. The
    streaming endpoint passes the callback that flushes the end of its response
    body: without it, EOF waited on the label, so an MCP client reading the whole
    stream paid the generation in its tool call and a client with a short
    idle-read timeout could fail a turn whose answer it had already received. It
    is deliberately AFTER the error paths below, so a caller can still see
    ``execn.error`` when deciding what to deliver.
    """
    turns_appended = 0
    try:
        async with runtime.lock:
            execn.exec_state = ExecState.RUNNING
            execn.started_at = _now()

            # [R9] same execution↔logical capture as _run_turn (see there).
            ctx = runtime.execution_context
            execn.pre_turn_key = ctx.current_turn_key
            if ctx.awaiting_user:
                execn.logical_turn_key = ctx.current_turn_key

            with installed_credential(runtime, execn.http_bearer_token):
                execn.result = await work()
            if execn.result is not None:
                execn.logical_turn_key = execn.result.turn_key

            turns_appended = _turns_appended(runtime)
            trim_conversation_window(runtime, logger)
    except NoSuspendedAgentStateError as exc:
        execn.error = str(exc)
        execn.http_status_on_error = 409
        logger.warning(
            f"Turn {execn.turn_key} (kind={execn.kind}, "
            f"channel={execn.channel_id}) resume conflict: {exc}"
        )
    except Exception as exc:
        execn.error = str(exc)
        logger.error(
            f"Turn {execn.turn_key} (kind={execn.kind}, "
            f"channel={execn.channel_id}) failed: {exc}"
        )
        traceback.print_exc()
    finally:
        execn.finished_at = _now()
        session_manager.note_activity(runtime.channel_id)
        execn.exec_state = ExecState.DONE
        await registry.clear_active(execn.channel_id, execn.turn_key)
        execn.done_event.set()
        if on_done is not None:
            # Before the trim and the label, both of which do I/O the caller's
            # client should not be waiting on. Its own try: a caller's delivery
            # failing must not skip this function's housekeeping, and an exception
            # escaping a finally would surface as a lost task exception rather
            # than anything actionable.
            try:
                await on_done()
            except Exception as exc:
                logger.warning(
                    f"on_done for turn {execn.turn_key} (kind={execn.kind}, "
                    f"channel={execn.channel_id}) failed "
                    f"({type(exc).__name__}: {exc})"
                )
        # After the registry lock is released, never inside it: trimming does
        # store I/O, and holding that lock across a write would block turn
        # submission on every channel, not just this one.
        await session_manager.trim_live_sessions()
        # And after the trim, not before: labeling can take an LLM round trip,
        # and delaying the trim by that would hold the session cache over its
        # target for the duration. Retirement cannot disturb the label anyway.
        await _label_conversation_after_turn(runtime, execn, turns_appended)


# ---------------------------------------------------------------------------
# Streaming frame transport (fix-9eg.20.1)
# ---------------------------------------------------------------------------

# The execution key of a streaming turn, on the response head. A streaming
# client learns its recovery handle BEFORE the first frame, so a body that dies
# mid-turn is recovered by polling that key rather than by resubmitting the
# query. Cross-origin readers (the chatbot page is served from its own loopback
# origin) only see it because the CORS middleware exposes it.
STREAM_TURN_KEY_HEADER = "X-FW-Turn-Key"
STREAM_FORMAT_HEADER = "X-FW-Stream-Format"

# The two frames that can end a stream, and nothing else. `timeout` is
# deliberately NOT one of them: the delivery deadline in
# run_process_message_with_trace_stream reports and keeps going — it owns the
# executor until the work exits — so a turn that passes its deadline still
# emits its remaining traces and its output afterwards. Delivering that as an
# `error` (which it was) contradicted "nothing follows the terminal frame" and
# told a client the turn had failed when it had not.
STREAM_TERMINAL_FRAMES = frozenset({"output", "error"})


class TurnStreamChannel:
    """One streaming turn's ordered frame queue.

    Events are queued by the owning turn and drained by the response body.
    Separating them is the point: a client that disconnects stops draining while
    the turn runs to completion and retires itself normally.

    FRAME TYPES:

      ``trace``    one public agent↔workflow interaction, as it happens.
      ``progress`` non-terminal: the turn started a model-backed stage (split,
                   referents, match, draft, review). A small payload (stage key,
                   generic label, optional index/total); a client that does not
                   know it ignores it. Not part of the durable record.
      ``timeout``  non-terminal: this turn passed the delivery deadline the
                   request asked for. It is still running and still owns its
                   executor, so more ``trace`` frames and the ``output`` frame
                   still follow. A client shows it as "still working", not as a
                   failure, and does not resubmit.
      ``output``   TERMINAL. The turn's ``TurnOutput`` projection, whatever its
                   status — a failed or ``awaiting_user`` turn arrives here.
      ``error``    TERMINAL. The turn did not produce an output at all.

    ORDER AND DEDUPLICATION CONTRACT — the rule a client codes to:

      * every frame carries ``seq``, starting at 0 and incrementing by one in
        emission order, plus the ``turn_key`` of the execution that produced it
        and ``logical_turn_key`` once the workflow has minted it;
      * ``seq`` is unique within a stream. A client that has already rendered a
        ``seq`` drops the repeat rather than rendering it twice;
      * exactly one terminal frame ends the body, and nothing follows it. The
        channel enforces this rather than trusting its callers: a second
        terminal emit is refused, so a failure recorded AFTER the output was
        delivered (post-turn housekeeping in ``run_owned_turn`` — the trim, the
        window) cannot arrive as a second ending that contradicts the answer
        the client already has. Such a failure is logged and lives in the
        execution's record, which is the authoritative account anyway;
      * a consumer that stops reading is never re-sent anything, and no second
        consumer is attached to a live stream. What a dropped connection missed
        is recovered from the durable record — ``GET /turns/{key}`` and
        ``GET /turns/{key}/trace`` — never by resubmitting the query, and the
        stored record is authoritative wherever it and a partially read stream
        disagree;
      * WHICH key to recover with: the execution key (the response header, and
        every NDJSON frame) resolves only while the registry holds the
        execution, and a chat turn is not a retained kind — it stops resolving
        the moment the turn retires. The LOGICAL key is the durable handle,
        because the store is keyed by it. It is on every NDJSON frame once the
        workflow mints it, and in every ``GET /turns/{key}`` answer as
        ``logical_turn_key``, so a client that starts from the execution key
        adopts the logical one from its first answer and keeps it.

    Frames are enqueued without awaiting (the queue is unbounded), so emission
    order is the order the turn produced them even when the producer never
    yields to the loop between two emits.
    """

    def __init__(self) -> None:
        self._queue: asyncio.Queue = asyncio.Queue()
        self._seq = 0
        self._turn_key: Optional[str] = None
        self._logical_turn_key: Callable[[], Optional[str]] = lambda: None
        self._closed = False
        self._terminated = False
        # Called with every queued frame (the owning execution's progress memory); a failure never reaches the turn.
        self.on_frame: Optional[Callable[[dict[str, Any]], None]] = None

    def bind(
        self,
        turn_key: str,
        logical_turn_key: Optional[Callable[[], Optional[str]]] = None,
    ) -> None:
        """Stamp this stream's frames with the execution that owns them.

        Called by the owning turn task before its first emit; the logical key is
        a callable because the workflow mints it inside the work, after the
        first frames may already have gone out.
        """
        self._turn_key = turn_key
        if logical_turn_key is not None:
            self._logical_turn_key = logical_turn_key

    def _resolve_logical_turn_key(self) -> Optional[str]:
        try:
            return self._logical_turn_key()
        except Exception as exc:  # never fail a frame on an identity lookup
            logger.debug(f"stream frame could not resolve its logical key: {exc!r}")
            return None

    @property
    def terminated(self) -> bool:
        """Whether the one terminal frame has already been queued."""
        return self._terminated

    def emit_nowait(self, kind: str, data: Any) -> Optional[dict[str, Any]]:
        """Queue one frame. A no-op once the stream has ended.

        Returns the frame (tests and callers read its ``seq``), or None when the
        emit was refused: either the stream is already closed — the drain loop
        stopped at the sentinel, so anything emitted afterwards would never be
        read — or a terminal frame has already gone out and this would be a
        second ending.
        """
        if self._closed:
            return None
        if self._terminated:
            logger.debug(
                f"stream frame '{kind}' dropped: turn {self._turn_key} already "
                "delivered its terminal frame"
            )
            return None
        if kind in STREAM_TERMINAL_FRAMES:
            self._terminated = True
        frame = {
            "type": kind,
            "seq": self._seq,
            "turn_key": self._turn_key,
            "logical_turn_key": self._resolve_logical_turn_key(),
            "data": data,
        }
        self._seq += 1
        self._queue.put_nowait(frame)
        if self.on_frame is not None:
            try:
                self.on_frame(frame)
            except Exception as exc:  # advisory bookkeeping must never fail the turn
                logger.debug(f"stream frame observer failed: {exc!r}")
        return frame

    async def emit(self, kind: str, data: Any) -> None:
        """Async spelling of ``emit_nowait`` for callbacks that await."""
        self.emit_nowait(kind, data)

    def close(self) -> None:
        """End the body. Idempotent, so the guarantee path can call it blind."""
        if self._closed:
            return
        self._closed = True
        self._queue.put_nowait(None)

    async def frames(self):
        """Yield frames until the terminal sentinel."""
        while True:
            frame = await self._queue.get()
            if frame is None:
                break
            yield frame


def encode_stream_frame(frame: dict[str, Any], stream_format: str) -> str:
    """One frame on the wire.

    NDJSON carries the whole envelope, so identity and ``seq`` travel with the
    payload. SSE keeps its documented ``event``/``data`` shape — ``data`` is the
    payload alone — and carries ``seq`` as the event id, which is what an SSE
    client already reads for ordering; its turn identity comes from the
    ``X-FW-Turn-Key`` response header.
    """
    if stream_format == "sse":
        return (
            f"id: {frame['seq']}\n"
            f"event: {frame['type']}\n"
            f"data: {json.dumps(frame['data'])}\n\n"
        )
    return json.dumps(frame) + "\n"


def _commit_startup_outcome(
    session_manager: "ChannelSessionManager",
    runtime: "ChannelRuntime",
    execn: TurnExecution,
) -> None:
    """Make the startup outcome durable before it becomes observable.

    A startup that completes without mutating workflow.context would otherwise
    leave nothing behind: the digest is unchanged, no checkpoint is written, and
    a restart replays a startup that already ran. So this fact is committed on
    its own schedule rather than riding on whether the context happened to
    change, and it distinguishes succeeded from failed and suspended — a boolean
    cannot say "attempted and raised".
    """
    if execn.kind != "initialize_startup":
        return

    if execn.error is not None:
        runtime.startup_state = STARTUP_FAILED
    elif runtime.execution_context.awaiting_user:
        runtime.startup_state = STARTUP_SUSPENDED
    else:
        runtime.startup_state = STARTUP_SUCCEEDED
    runtime.startup_idempotency_key = execn.idempotency_key

    try:
        session_manager.commit_startup_state(runtime)
    except Exception as exc:  # never fail the turn on a metadata commit
        logger.warning(
            f"Could not commit startup state for channel_id {runtime.channel_id} "
            f"({type(exc).__name__}: {exc}); a restart may replay startup"
        )


def resolve_logical_turn_key(
    execn: TurnExecution,
    runtime: Optional["ChannelRuntime"],
    registry: TurnRegistry,
) -> Optional[str]:
    """Best-effort capture of the execution's logical turn key [R9].

    Order of authority:
      1. already recorded on the execution (resume capture, or a finished run);
      2. the result's ``TurnOutput.turn_key`` (a completed/suspended turn);
      3. for an execution that is still THE active one for its channel, the
         runtime's ``current_turn_key`` — but only when it differs from the
         snapshot taken before the work began, i.e. only once ``_begin_turn``
         has minted this turn's key. Reading the attribute cross-thread is a
         GIL-atomic str read; the pre-work snapshot was taken under
         ``runtime.lock``, so a differing value cannot be a stale key.

    Never guesses: returns None while the logical key is genuinely unknowable
    (queued work that has not begun, or an errored run with no result).
    """
    if execn.logical_turn_key:
        return execn.logical_turn_key
    result = execn.result
    if result is not None:
        execn.logical_turn_key = result.turn_key
        return execn.logical_turn_key
    if execn.is_terminal or runtime is None:
        return None
    if registry.active_turn_key(execn.channel_id) != execn.turn_key:
        return None
    if execn.exec_state is not ExecState.RUNNING:
        # Queued: the pre-work snapshot has not been taken yet (it happens in
        # the same no-await block that sets RUNNING), so pre_turn_key is still
        # its unset default while current_turn_key may still hold the PREVIOUS
        # turn's key — the WEC never clears it between turns. Comparing now
        # would stamp that stale key onto this execution. Wait for the run.
        return None
    current = runtime.execution_context.current_turn_key
    if current and current != execn.pre_turn_key:
        execn.logical_turn_key = current
    return execn.logical_turn_key


def running_logical_turn_key(
    execn: TurnExecution, runtime: "ChannelRuntime"
) -> Optional[str]:
    """The logical key of the turn *execn* is running NOW, or None while the workflow has not begun it.

    This is the key ``WorkflowExecutionContext.request_stop`` must be given. It differs from
    ``resolve_logical_turn_key`` in one way that matters for a stop: it never answers from the key recorded on the
    execution alone. A resumed execution records the suspended turn's key when it starts, but the message can turn
    out to begin a NEW turn (the pending question belonged to another conversation), and then the recorded key is
    the previous turn's until the result corrects it. So:

    * not RUNNING (queued behind ``runtime.lock``): None. No snapshot exists and ``current_turn_key`` is still
      the previous turn's.
    * ``current_turn_key`` differs from the pre-work snapshot: it is the key ``_begin_turn`` minted for this
      execution (single-flight: nothing else runs on the channel).
    * it equals the snapshot: this execution's turn only when the execution resumed that turn (it recorded the
      snapshot as its logical key under ``runtime.lock``); otherwise the fresh turn's key is not minted yet.

    Reads only: a GIL-atomic attribute read of the context, no lock, no write to the execution.
    """
    if execn.exec_state is not ExecState.RUNNING or runtime is None:
        return None
    current = runtime.execution_context.current_turn_key
    if not current:
        return None
    if current != execn.pre_turn_key:
        return current
    return current if execn.logical_turn_key == current else None


def request_turn_stop(
    registry: TurnRegistry,
    runtime: "ChannelRuntime",
    turn_key: Optional[str] = None,
) -> dict[str, Any]:
    """Ask the turn running on the runtime's channel to stop (POST /stop_turn, bd fix-sd2t.3).

    Sets the engine's stop flag and nothing else: no ``runtime.lock`` (the running turn holds it), no registry
    lock, no ``start_or_get_active`` (a stop is not a turn and must not be refused as a concurrent one), no state
    kept here. Synchronous with no await, so on the event loop the read of the active pointer and the call are one
    step: the execution cannot retire, and no other can be admitted, in between. The turn's own thread runs
    meanwhile, which is why the stop is always asked for by its LOGICAL key: the engine ignores a key that is not
    the running turn's, so a stop can never reach a later turn.

    *turn_key* may be the execution key (the X-FW-Turn-Key header, a 202 or 409 body) or the logical key (the
    frames' ``logical_turn_key``, ``TurnOutput.turn_key``); None means "the turn running now".

    Returns ``{turn_running, key_matched, stop_requested, reason, turn_key, logical_turn_key, kind}``.
    ``stop_requested`` true means the engine recorded the stop for the running turn, NOT that the turn will end
    stopped: the engine acts on it only at a step boundary of a free-form agent run (see ``request_stop``), and
    the turn's own answer says whether it was stopped. ``reason`` says why nothing was recorded:

    * ``no_turn_running``: the channel has no live execution.
    * ``key_mismatch``: a key was given and it is neither key of the running turn (a stale or unknown key).
    * ``not_a_conversational_turn``: the live execution is a kind that runs no agent (``STOPPABLE_TURN_KINDS``).
    * ``turn_starting``: the execution exists but the workflow has not begun its turn, so its logical key does
      not exist yet (``logical_turn_key`` is None). Nothing is recorded, because there is no key to record it
      for: the context still holds the PREVIOUS turn's key, so a stop without a key would name that turn, and the
      engine takes a stop only by the key of the turn it is for. The window is the wait for ``runtime.lock`` plus
      the first statements of a fresh turn; the caller asks again (the same call, it is idempotent).
    * ``turn_not_in_flight``: the execution is registered and its logical key is known (it is in the answer), but
      the engine refused the stop because no per-message call is in flight on the context: the turn's run has
      either not entered yet (a reply's execution holds the lock and its thread has not reached the call) or has
      already ended (the tail between the end of the run and the retiring of the active pointer, longest for a
      stream). Nothing was recorded, so nothing can reach the reply to a question the run ended on. Asking again
      is harmless and the next answer says which it was: ``stop_requested`` true, or ``no_turn_running``. The
      engine also refuses, with the same answer, when the turn's thread moved the context to another turn between
      the read of the key and the call.

    What ``stop_requested`` true still does not promise (the engine's rule, ``request_stop``): a stop recorded
    inside a call before the turn begins there is dropped when it begins, having stopped nothing (a reply that
    turns out to begin a new turn, whose execution carried the suspended turn's key until then); and a stop
    recorded after the agent's last step boundary, on a deterministic turn or with no agent model has no effect.
    A stop is never written after the run's end: the engine serialises its in-flight check, the write and the
    end-of-call drop.
    """
    execn = registry.active_execution(runtime.channel_id)
    answer: dict[str, Any] = {
        "turn_running": execn is not None,
        "key_matched": None,
        "stop_requested": False,
        "reason": None,
        "turn_key": None,
        "logical_turn_key": None,
        "kind": None,
    }
    if execn is None:
        # A key given for a turn that has ended matched nothing that runs.
        answer["key_matched"] = False if turn_key is not None else None
        answer["reason"] = STOP_NO_TURN
        return answer

    logical = running_logical_turn_key(execn, runtime)
    answer.update(turn_key=execn.turn_key, logical_turn_key=logical, kind=execn.kind)
    if turn_key is not None:
        # The execution key always identifies the execution. A logical key identifies it only as the key of the
        # turn running now: the key a resumed execution recorded can be the previous turn's (see
        # running_logical_turn_key), and that one must not match.
        answer["key_matched"] = turn_key == execn.turn_key or (
            logical is not None and turn_key == logical
        )
        if not answer["key_matched"]:
            answer["reason"] = STOP_KEY_MISMATCH
            return answer
    if execn.kind not in STOPPABLE_TURN_KINDS:
        answer["reason"] = STOP_NOT_CONVERSATIONAL
        return answer
    if logical is None:
        answer["reason"] = STOP_TURN_STARTING
        return answer
    if runtime.execution_context.request_stop(logical):
        answer["stop_requested"] = True
    else:
        # The engine refused: no call is in flight on the context (the run has not entered yet, or has ended and
        # the pointer is not retired yet), or the turn's thread moved to another turn since the key was read.
        # Nothing was recorded. The key read above stays in the answer: it is the key the execution had.
        answer["reason"] = STOP_NOT_IN_FLIGHT
    return answer


async def submit_turn(
    runtime: "ChannelRuntime",
    registry: TurnRegistry,
    work_fn: WorkFn,
    session_manager: "ChannelSessionManager",
    *,
    wait_seconds: float,
    kind: str,
    idempotency_key: str,
    user_id: Optional[str] = None,
    http_bearer_token: Optional[str] = None,
) -> TurnExecution:
    """Submit a turn and wait a bounded window (wait-or-defer).

    Single-flight: a retry with the same ``idempotency_key`` rejoins the SAME
    execution. On wait-window timeout the request returns the (still-running)
    execution; the execution is owned by the registry and keeps running.

    Raises ``ChannelBusyError`` if the channel already has a *different* active
    execution.
    """
    # The REGISTRY owns TurnExecution creation and task launch. The factory
    # receives the fully-built execution, so there is no caller-side forward
    # reference and no half-built-execution race (see construction-order
    # contract above).
    execn = await registry.start_or_get_active(
        runtime.channel_id,
        kind=kind,
        idempotency_key=idempotency_key,
        user_id=user_id,
        http_bearer_token=http_bearer_token,
        run_turn=lambda execn: asyncio.create_task(
            _run_turn(runtime, registry, execn, work_fn, session_manager)
        ),
    )
    with contextlib.suppress(asyncio.TimeoutError):
        # shield: the request's wait window timing out must NEVER cancel the
        # execution. (The execution is a separate task anyway; this is defensive.)
        await asyncio.wait_for(
            asyncio.shield(execn.done_event.wait()), wait_seconds
        )
    # [R9] a deferred 202 should hand the caller the logical key alongside the
    # execution key whenever it is already knowable (best-effort; see helper).
    resolve_logical_turn_key(execn, runtime, registry)
    return execn


# ---------------------------------------------------------------------------
# Response rendering helpers (keep response shapes in one place)
# ---------------------------------------------------------------------------

def render_turn_response(execn: TurnExecution) -> tuple[int, dict[str, Any]]:
    """Render a (status_code, body) for a turn endpoint.

    * Deferred (QUEUED/RUNNING) -> 202 {turn_key, exec_state:"running"}.
    * Done with error          -> 200 {..., error} (caller may raise 500).
    * Done with result         -> 200 {turn_key, exec_state, status,
                                        failure_reason, success, answer,
                                        command_outputs, traces?}.

    Everything but ``turn_key``, ``exec_state``, ``logical_turn_key``, and
    ``traces`` is the public ``TurnOutput`` projection. ``exec_state`` is
    transport (where the *work* is), ``status``/``failure_reason``/``success``
    are the turn outcome; a failed turn is still a 200. ``turn_key`` here is
    the EXECUTION's key — the handle a deferred 202 is polled with — not
    ``TurnOutput.turn_key``, which is the workflow's own logical-turn key.
    [R9]: ``logical_turn_key`` carries that logical key alongside the
    execution key once it is known (always, once a result exists; on a 202
    only after the work has begun), so a deferred caller can later fetch the
    completed turn — and its trace — from the observability store, which is
    keyed by the logical key only.

    As of v3.0 the legacy top-level ``command_responses`` list is no longer
    emitted; clients should read ``answer`` and
    ``command_outputs[*].command_response``.
    """
    if not execn.is_terminal:
        body = {
            "turn_key": execn.turn_key,
            "exec_state": ExecState.RUNNING.value,
            "progress": running_progress(execn),
        }
        if execn.logical_turn_key:
            body["logical_turn_key"] = execn.logical_turn_key
        return 202, body

    if execn.error is not None:
        body = {
            "turn_key": execn.turn_key,
            "exec_state": execn.exec_state.value,
            "error": execn.error,
        }
        if execn.logical_turn_key:
            body["logical_turn_key"] = execn.logical_turn_key
        if execn.session_notice:
            body["session_notice"] = execn.session_notice
        return 200, body

    result = execn.result
    body: dict[str, Any] = {
        "turn_key": execn.turn_key,
        "exec_state": execn.exec_state.value,
        "logical_turn_key": (
            result.turn_key if result else execn.logical_turn_key
        ),
        "status": result.status.value if result else None,
        "failure_reason": result.failure_reason if result else None,
        "success": result.success if result else False,
        "answer": result.answer if result else "",
        "command_outputs": (
            [co.model_dump(mode="json") for co in result.command_outputs]
            if result
            else []
        ),
    }
    if execn.traces:
        body["traces"] = execn.traces
    if execn.live_extras:
        body.update(execn.live_extras)
        execn.live_extras = None
    if execn.session_notice:
        body["session_notice"] = execn.session_notice
    return 200, body

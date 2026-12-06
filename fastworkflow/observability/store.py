"""SQLite observability store + background-writer TraceSink (Phase 2).

Implements the "black box" of the observability design
(docs/fastworkflow_observability_studio_design.md §3.2): one
``observability.sqlite3`` per workflow under the state root, holding
conversations, turn records, OTel-shaped spans, offloaded artifacts, train
runs, and a writer-health diagnostics row.

Structure:

- ``ObservabilityStore`` — schema + synchronous operations (id minting,
  upserts, reads, prune, forget-channel). Writes use short-lived
  ``BEGIN IMMEDIATE`` transactions on per-call connections (house precedent:
  ``kvstore.py``; the chatbot's read layer uses per-request connections so
  checkpointing never starves).
- ``SQLiteTraceSink`` — the TraceSink implementation: two queues (a
  small turn-record/label queue with a bounded-timeout put — the only case a
  turn record may drop in v1 — and a droppable span queue bounded by
  ``FW_OBS_QUEUE_MAX``), drained by one daemon writer thread with batched
  transactions; ``close()`` (sentinel + bounded join) is wired to atexit and
  entry-point exit paths. Writer errors/drops land in the
  ``diagnostics`` table and are surfaced by the chatbot UI.
- ``get_observability_sink()`` — process-wide factory, one sink (= one writer
  thread) per DB path. Recording is always on, for fastWorkflow's own entry
  points and library embedders alike: the DB is created owner-only (0600 in a
  0700 directory) and pruned by the retention settings below.

Durability class: everything is best-effort; a write failure
never fails a turn. Multi-process writers are supported on local filesystems
only (WAL constraint — the state root must not be NFS).
"""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import hmac
import json
import os
import queue
import re
import socket
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional

from pydantic import BaseModel, ConfigDict

import fastworkflow
from fastworkflow.observability import control
from fastworkflow.observability.archive_files import (
    archive_file_for,
    archived_conversation_file_for,
    max_archived_conversation_id,
)
from fastworkflow.observability import prompt_slots
from fastworkflow.observability.feedback import human_feedback_row
from fastworkflow.session import state_paths
from fastworkflow.observability import tracing
from fastworkflow.utils.logging import logger

# v2 (fix-42b): experiments.benchmark_id / benchmark_version /
# benchmark_digest_sha256 live in the CREATE TABLE literal
# only. Stores created before them are never migrated.
#
# Fresh schema (fix-49m.3): the `_SCHEMA_STATEMENTS` literal is the ONLY
# creator of every table and column. There is no ALTER/migration path. A
# populated store whose user_version is older than this constant is refused by
# the writer (`OlderObservabilityStore`) and by the read-only store, and is
# never deleted: it holds somebody's recorded evidence (fix-10vj.9).
#
# v3 (fix-qe2): experiment_attempts.runtime_snapshot_json -- the binding
# server's credential-free runtime snapshot, stamped at claim time. Create-time
# column only; a v2 store is refused on open like every older one.
# v4 (fix-aw5): human feedback and its evidence anchors live in this DB.
# v5 (fix-46l.2): feedback provenance distinguishes human, coding-agent, and
# distillation-agent annotations.
# v6 (fix-w6w): experiment archival is a durable annotation.
# v7 (fix-9eg.16/.19.1): the agent-memory `feedback` table is gone, and review
# notes carry their category, subcategory, stable identity and frozen evidence
# anchors as columns.
# v8 (fix-0gh0): the capture policy is gone: experiments and offload_evidence
# lose capture_profile / capture_policy_version. The workspace viewer is gone
# too, and with it the `sealed_turn_comments` control table.
# v9 (fix-cws4.8): offload rows lose scope_id and offload_order; offload_subjects is gone and the context an observation ran in is a column of offload_evidence.
# v10 (fix-va9v): experiments.user_simulator -- the experiment's runs were
# driven by a user simulator, so their first message is not the task prompt.
# Fresh schema only, with no migration of previously recorded evidence.
SCHEMA_VERSION = 10

TERMINAL_TURN_STATUSES = frozenset({"completed", "failed", "cancelled", "abandoned"})

# Defaults per design §5.
_DEFAULT_DB_MAX_BYTES = 1_073_741_824
_DEFAULT_RETENTION_DAYS = 30
_DEFAULT_INLINE_ARTIFACT_BYTES = 262_144
_DEFAULT_QUEUE_MAX = 10_000

# Turn-record queue: small and separate [R13]. The bounded-timeout put is the
# only case a turn record may drop in v1.
_RECORD_QUEUE_MAX = 256
_RECORD_PUT_TIMEOUT_S = 2.0
_RECORD_BUSY_MAX_RETRIES = 5

# Sync-first turn-record writes (Phase 7 §2.4, rulings I1/I6/C8/C9).
_DEFAULT_SYNC_WRITE_TIMEOUT_S = 5
_DEFAULT_SYNC_BREAKER_COOLDOWN_S = 60
# Terminal records that fell back to the queue and have not been confirmed
# durable ride this ring until a retry lands them. Bounded: it is a memory
# holder on a path that only runs when the DB is already unhealthy, and the
# window the history trim defers by is bounded with it (ruling I1/I2).
_PENDING_RETRY_MAX = 64

_PRUNE_BATCH_ROWS = 5_000
# A bound, not a loop until under the cap: the size counts the -wal file, which
# a long reader can pin, and an unbounded pass would then evict everything
# unbound. 200 batches keep up with about 2,500 turns an hour (fix-ajir.27).
_PRUNE_MAX_BATCHES = 200
# Prune chooses its victims with a plain read, which in WAL blocks no writer,
# and deletes them by key in write transactions this small, each re-checking
# the victim's predicate. It pauses between them because SQLite's busy handler
# polls and is not fair: without the pause a waiting turn write starves. The
# vacuum frees pages the same way, a step at a time (fix-ajir.25).
_PRUNE_TXN_ROWS = 200
_PRUNE_TXN_TURNS = 2
_PRUNE_PAUSE_S = 0.02
_PRUNE_VACUUM_PAGES = 256
# Prune's checkpoints wait this long, not the connection's busy timeout: a
# TRUNCATE checkpoint holds the write lock while it waits for a reader on an
# old snapshot, so every writer waits with it (fix-ajir.39).
_PRUNE_CHECKPOINT_TIMEOUT_MS = 100
# The writer re-runs the startup prune this often, so a long-lived server stays
# inside the horizon and the cap, and a backlog larger than one bounded pass
# drains over successive passes (fix-nczr.1). Not a knob: the horizon and the
# cap are what an operator chooses; this only decides how promptly they hold.
_PRUNE_INTERVAL_S = 3_600.0
# Experiments whose evidence prune keeps, past the horizon and over the cap,
# until a seal or `release_experiment_evidence` lets it go (design §7). The
# release clause is appended only when the control tables exist; a DB without
# them has released nothing.
_BOUND_EXPERIMENTS_SQL = (
    "SELECT experiment_id FROM experiments WHERE evidence_sealed_at IS NULL"
)
_RELEASED_CLAUSE_SQL = (
    " AND experiment_id NOT IN (SELECT experiment_id FROM evidence_releases)"
)
# Set while bound evidence alone holds the DB over its cap; cleared otherwise.
PRUNE_OVER_CAP_BOUND_DIAGNOSTIC = "prune_over_cap_bound_bytes"

# Poll interval for the quiesce handshake (fix-7de). Short, because it is only
# ever spun on for the moment it takes the writer to finish the batch it is in
# and reach the top of its loop, and an archive should not pay a tick for it.
_QUIESCE_POLL_S = 0.005

# Which drop counters carry an affected-turn-key list, and where it lives in the
# health dict. Only drops get one: a write error is about the DB, not about a turn.
_DROP_TURN_KEY_FIELDS: dict[str, str] = {
    "spans_dropped": "spans_dropped_turn_keys",
    "records_dropped": "records_dropped_turn_keys",
}

# Enough to name the affected turns of a run that lost a little evidence, small
# enough that a run losing everything cannot grow the list without bound. Past the
# cap the run is invalid anyway and the exact list has stopped being actionable.
_DROP_TURN_KEY_MAX = 256

# Counters an evidence run compares before and after (§12.4). Turn-record drops
# invalidate a run outright; the rest are reported.
_HEALTH_DELTA_COUNTERS: tuple[str, ...] = (
    "records_dropped",
    "spans_dropped",
    "write_errors",
    "refused_terminal_writes",
    "busy_retries",
    "sync_fallbacks",
)

# The banner's note: these counts, plus `last_error`. Dismiss records them in
# `acknowledged_warning` and clears `last_error`. The raw counts stay, because
# an evidence run's delta is a floor that must not fall. A later persist of the
# same counts and the same error text does not write the note again.
_WARNING_COUNTERS: tuple[str, ...] = (
    "records_dropped",
    "spans_dropped",
    "write_errors",
)
_ACKNOWLEDGED_WARNING = "acknowledged_warning"

# ----------------------------------------------------------------------
# The writer-health row is shared property, not one writer's scratchpad (fix-dnb)
# ----------------------------------------------------------------------
#
# `writer_health` is ONE diagnostics row per store, and more than one writer can
# own that store over its lifetime — a restarted server, a second harness, a
# sink recycled because the DB file was replaced. Until fix-dnb every persist
# REPLACED the row with the persisting sink's own counters, which start at zero,
# so a restart silently erased the predecessor's drops. `evidence_run`'s delta is
# `max(0, after - before)`, so a smaller `after` did not read as "impossible", it
# read as "no drops" — the one answer an evidence gate must never invent.
#
# Two changes, and both are needed. The merge below keeps the counters honest
# ACROSS writers; the incarnation stamp keeps them honest ABOUT writers, because
# a merged counter still cannot say whether the interval it spans contained a
# handover during which records were lost before anyone counted them.
_HEALTH_MONOTONE_COUNTERS: tuple[str, ...] = (
    "records_dropped",
    "spans_dropped",
    "write_errors",
    "busy_retries",
    "refused_terminal_writes",
    "sync_writes",
    "sync_fallbacks",
    # A high-water mark rather than a tally, but monotone under `max` all the
    # same: a later writer's smaller peak does not unmake an earlier one.
    "sync_write_ms_max",
    "dropped_turn_keys_elided",
)

# Everything NOT on that list — `pending_retry_depth`, `sync_breaker_open`, the
# incarnation stamp — is a gauge: it describes the writer that is running, not
# the store's history, so the newcomer's value simply wins and the merge below
# needs no rule for it. A predecessor's queue depth is not a floor under
# anything.
#
# Who wrote the counters. `id` is what `health_delta` compares — pid plus start
# time would collide across a fast restart inside one clock second, and a run
# whose writer was replaced must never look like a run whose writer persisted.
WRITER_INCARNATION_FIELD = "writer_incarnation"
# One diagnostics row per writer incarnation, `writer_health/<id>` (single live
# DB design §5). Concurrent writers on one live DB would otherwise overwrite
# each other's stamp, and every evidence run captured while the interactive
# server was up would read as a writer restart.
WRITER_HEALTH_KEY_PREFIX = "writer_health/"


def writer_incarnation_id(health: Optional[Mapping[str, Any]]) -> Optional[str]:
    """The id of the writer that last wrote this health snapshot, if it says."""
    if not health:
        return None
    stamp = health.get(WRITER_INCARNATION_FIELD)
    if not isinstance(stamp, Mapping):
        return None
    value = stamp.get("id")
    return str(value) if value else None


def _writer_holds(stamp: Any) -> bool:
    """Whether a health stamp names an open writer whose process is alive here.

    A row left open by a writer whose process is gone is a crash marker, not a
    live writer; a writer on another host cannot be checked and is not counted.
    """
    if not isinstance(stamp, Mapping) or not stamp.get("open"):
        return False
    if str(stamp.get("host") or "") != socket.gethostname():
        return False
    try:
        pid = int(stamp.get("pid") or 0)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if pid != os.getpid():
        try:
            os.kill(pid, 0)
        except OSError:
            return False  # the writer's process is gone; the marker is stale
    return True


def _writer_health_is_clean(value: Mapping[str, Any]) -> bool:
    """Whether a closed writer left no warning worth retaining."""
    return not value.get("last_error") and not any(
        int(value.get(counter) or 0) for counter in _WARNING_COUNTERS
    )


def merge_writer_health(
    stored: Optional[Mapping[str, Any]], incoming: Mapping[str, Any]
) -> dict[str, Any]:
    """Fold one writer's counters into the store's row without lowering it.

    Every persist goes through here (baseline, heartbeat, `persist_health`,
    close), so the row is a floor under everything any writer has ever counted
    for this store rather than a snapshot of whoever wrote last. The affected-turn
    lists are unioned for the same reason and under the same cap: a predecessor's
    named turns are the only record that those turns are incomplete.

    A FLOOR, NOT A SUM, and it could not be a sum: every persist carries the
    writer's cumulative total, so adding would count the same drop again on
    every heartbeat. The consequence is real and is covered elsewhere — a
    successor's own drops are invisible to a predecessor's larger count, so the
    row alone cannot be read as "everything this store ever lost". What it can be
    read as is what `evidence_run` needs: a number that never falls, so a
    subtraction across an interval cannot come out lower than the truth. The
    interval that actually SPANS a handover is caught by the incarnation stamp
    instead (`WriterHealthDelta.writer_restarted`), because no arithmetic over
    these counters could catch it.
    """
    incoming = dict(incoming)
    incoming.pop("updated_at", None)
    if not stored:
        return incoming
    merged = dict(stored)
    merged.pop("updated_at", None)
    # The newcomer's word on everything it is authoritative about — the
    # incarnation stamp, the gauges — then the floor re-imposed.
    merged.update(incoming)
    for name in _HEALTH_MONOTONE_COUNTERS:
        merged[name] = max(
            int(stored.get(name) or 0), int(incoming.get(name) or 0)
        )
    # A writer that has hit no error yet must not erase the error that made the
    # previous writer's run unreportable.
    if incoming.get("last_error") is None and stored.get("last_error") is not None:
        merged["last_error"] = stored.get("last_error")
    elided = 0
    for field in _DROP_TURN_KEY_FIELDS.values():
        union: list[str] = []
        for key in list(stored.get(field) or ()) + list(incoming.get(field) or ()):
            if key in union:
                continue
            if len(union) < _DROP_TURN_KEY_MAX:
                union.append(key)
            else:
                elided += 1
        merged[field] = union
    merged["dropped_turn_keys_elided"] = (
        int(merged.get("dropped_turn_keys_elided") or 0) + elided
    )
    # Dismiss cleared this note. The incoming snapshot is the writer's
    # cumulative total, so a heartbeat would otherwise save the same
    # `last_error` again. The acknowledgement is the max across both sides:
    # a row that has not been dismissed must not wipe the one that has.
    # A count that has grown past that acknowledgement is a new warning and
    # keeps its text.
    acknowledged = _merged_acknowledgement(stored, incoming)
    if acknowledged:
        merged[_ACKNOWLEDGED_WARNING] = acknowledged
        if not any(
            int(merged.get(name) or 0) > int(acknowledged.get(name) or 0)
            for name in _WARNING_COUNTERS
        ):
            merged["last_error"] = None
    return merged


def _merged_acknowledgement(
    stored: Mapping[str, Any], incoming: Mapping[str, Any]
) -> Optional[dict[str, Any]]:
    """One dismiss record from two health snapshots. Absent when neither has one."""
    left = stored.get(_ACKNOWLEDGED_WARNING)
    right = incoming.get(_ACKNOWLEDGED_WARNING)
    if not isinstance(left, dict):
        left = None
    if not isinstance(right, dict):
        right = None
    if left is None and right is None:
        return None
    left = left or {}
    right = right or {}
    return {
        **{
            name: max(int(left.get(name) or 0), int(right.get(name) or 0))
            for name in _WARNING_COUNTERS
        },
        "last_error": left.get("last_error") or right.get("last_error"),
    }


def warning_notice(health: Optional[Mapping[str, Any]]) -> Optional[dict[str, Any]]:
    """The writer warning the banner shows, after a dismiss.

    The stored counters are the evidence floor. The acknowledgement subtracts
    the counts the operator already cleared, and a cleared note has no
    `last_error`.
    """
    if not health:
        return None
    view = dict(health)
    acknowledged = dict(view.pop(_ACKNOWLEDGED_WARNING, None) or {})
    for name in _WARNING_COUNTERS:
        view[name] = max(0, int(view.get(name) or 0) - int(acknowledged.get(name) or 0))
    if not any(int(view.get(name) or 0) for name in _WARNING_COUNTERS):
        view["last_error"] = None
    return view


# Retention pruning must not run while an evaluation is recording (§12.4: "pruning
# shall not run mid-evaluation") — the prune horizon is 30 days by default, but a
# size-capped prune evicts oldest-first regardless of age, so a long or
# high-volume run can delete its own early spans.
#
# Two mechanisms, because a run is not always one process: the chatbot spawns a
# server, so an in-process flag cannot reach the writer that actually prunes. The
# env var propagates to children; the counter serves a same-process harness.
SUPPRESS_PRUNE_VAR = "FW_OBS_SUPPRESS_PRUNE"
_prune_suppression_lock = threading.Lock()
_prune_suppression_depth = 0

# Additive feature markers deliberately do not bump SCHEMA_VERSION. Readers use
# these markers to avoid querying tables/columns that older snapshots lack.
FEATURE_DISTILLATION_V1 = "distillation_v1"
FEATURE_EXPERIMENTS_V1 = "experiments_v1"
FEATURE_EXPERIMENT_LIFECYCLE_V1 = "experiment_lifecycle_v1"
FEATURE_EXPERIMENT_DECLARATIONS_V1 = "experiment_declarations_v1"
FEATURE_EXPERIMENT_CLAIMS_V1 = "experiment_claims_v1"
FEATURE_EXPERIMENT_SEALING_V1 = "experiment_sealing_v1"
# The offload evidence table (`offload_evidence`): every archived execute
# response lives in this DB, keyed by its turn, and is erased and aged with that
# turn by the same transactions that erase the turn record.
FEATURE_OFFLOAD_EVIDENCE_V1 = "offload_evidence_v1"
# The offload runtime's diagnostic events (`offload_events`): what was
# archived, offloaded, searched and rehydrated, keyed by turn like the evidence
# and erased and aged with it.
FEATURE_OFFLOAD_EVENTS_V1 = "offload_events_v1"
# The commands each archived execute step ran (`offload_command_runs`): name,
# success, the context it ran in, its parameters and its `Signature.Output`
# as JSON. Keyed by turn and alias like the evidence and erased and aged with
# it. Additive: a store created before it gains it on its next open.
FEATURE_OFFLOAD_COMMAND_RUNS_V1 = "offload_command_runs_v1"
# The prompt-slot table (`prompt_slots`): the pieces an over-cap fw.llm.call
# prompt was split into (`observability.prompt_slots`), keyed by turn and
# digest, and aged and erased with the turn like `artifacts`.
FEATURE_PROMPT_SLOTS_V1 = "prompt_slots_v1"
FEEDBACK_PROVENANCES = frozenset({"human", "coding_agent", "distillation_agent"})
FEEDBACK_COMMENT_MAX_CHARS = 100_000

# The composer's three headings ("What went wrong:" / "What worked:" / "What
# should change:") and the reader that split a stored comment on them lived
# here until fix-9eg.19.1. They are gone rather than remapped: the owner-
# confirmed taxonomy in `observability/feedback.py` carries category and
# subcategory as explicit enum columns, and re-deriving one of its six
# subcategories from a legacy heading would record a guess as the author's
# choice. Comments written before the columns existed read back with
# `category`/`subcategory` of None and are shown as unclassified, text
# untouched.

STORE_IDENTITY_DIAGNOSTIC = "observability_store_identity"


def pruning_suppressed() -> bool:
    """Whether retention pruning is currently suppressed."""
    if _env(SUPPRESS_PRUNE_VAR, "0") not in ("0", "false", "False", "no", "off"):
        return True
    with _prune_suppression_lock:
        return _prune_suppression_depth > 0


# Every FW_OBS_* knob that changes what is captured or retained, paired with its
# default. Enumerated rather than discovered by scanning os.environ for the prefix,
# because provenance must record the value **in effect** — including the defaults
# nobody set, which a scan cannot see. A run whose provenance omits
# FW_OBS_RETENTION_DAYS because it was unset is a run nobody can reproduce.
#
# The per-attribute cap is the constant tracing.MAX_ATTR_BYTES, not a setting,
# so it has no entry here.
_OBS_CONFIG_VARS: tuple[tuple[str, str], ...] = (
    ("FW_OBS_RETENTION_DAYS", str(_DEFAULT_RETENTION_DAYS)),
    ("FW_OBS_DB_MAX_BYTES", str(_DEFAULT_DB_MAX_BYTES)),
    ("FW_OBS_INLINE_ARTIFACT_BYTES", str(_DEFAULT_INLINE_ARTIFACT_BYTES)),
    ("FW_OBS_CAPTURE_TRACEBACKS", "0"),
    ("FW_OBS_QUEUE_MAX", str(_DEFAULT_QUEUE_MAX)),
    ("FW_OBS_SYNC_WRITE_TIMEOUT_S", str(_DEFAULT_SYNC_WRITE_TIMEOUT_S)),
    ("FW_OBS_SYNC_BREAKER_COOLDOWN_S", str(_DEFAULT_SYNC_BREAKER_COOLDOWN_S)),
    (SUPPRESS_PRUNE_VAR, "0"),
)


def observability_config() -> dict[str, str]:
    """The FW_OBS_* values in effect, defaults included (§12.4)."""
    return {name: _env(name, default) for name, default in _OBS_CONFIG_VARS}


@contextlib.contextmanager
def suppress_pruning():
    """Withhold retention pruning for the duration of the block.

    Re-entrant by counting rather than by a boolean, so two nested evidence runs
    cannot have the inner one's exit re-enable pruning under the outer one.
    """
    global _prune_suppression_depth
    with _prune_suppression_lock:
        _prune_suppression_depth += 1
    try:
        yield
    finally:
        with _prune_suppression_lock:
            _prune_suppression_depth -= 1


class WriterHealthDelta(BaseModel):
    """What the store lost between two health snapshots (§12.4).

    The asymmetry is the point. A dropped **turn record** invalidates an evidence
    run: turn records are the evidence, and one missing turn means the run's
    numerator and denominator disagree in a way no analysis can repair. A dropped
    **span** does not invalidate the run — spans are best-effort by design — but it
    must be reported with the turns it affected, so a reader knows which turns have
    incomplete detail rather than assuming all of them are whole.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    records_dropped: int = 0
    spans_dropped: int = 0
    write_errors: int = 0
    refused_terminal_writes: int = 0
    busy_retries: int = 0
    sync_fallbacks: int = 0
    records_dropped_turn_keys: tuple[str, ...] = ()
    spans_dropped_turn_keys: tuple[str, ...] = ()
    # Non-zero means the affected-turn lists were capped and are incomplete.
    dropped_turn_keys_elided: int = 0
    # True when either snapshot was unavailable. Distinct from "no drops": nothing
    # was compared, so nothing may be claimed.
    incomparable: bool = False
    # True when a DIFFERENT writer wrote the two snapshots (fix-dnb). The
    # counters are merged rather than replaced now, so they no longer go
    # backwards across a handover — but a record the dying writer had accepted
    # and not yet written is lost without ever being counted, so the interval
    # cannot claim zero drops however healthy its arithmetic looks.
    writer_restarted: bool = False
    writer_incarnation_before: Optional[str] = None
    writer_incarnation_after: Optional[str] = None

    @property
    def lost_turn_records(self) -> bool:
        return self.records_dropped > 0

    @property
    def evidence_valid(self) -> bool:
        """Whether a run over this interval may be reported as evidence.

        False when a turn record was dropped, and False when the interval could
        not be compared at all — an unknown is not a pass. Dropped spans leave
        this True; they are reported through `problems()`.

        A writer restart inside the interval is fatal for the same reason the
        unknown is: the counters that would have named the loss died with the
        writer that was holding them.
        """
        return (
            not self.incomparable
            and not self.lost_turn_records
            and not self.writer_restarted
        )

    def problems(self) -> tuple[str, ...]:
        """Every reason this interval is imperfect, worst first.

        Returns all of them rather than the first, so an operator sees the whole
        picture in one pass.
        """
        found: list[str] = []
        if self.incomparable:
            found.append(
                "writer health could not be compared (a snapshot was missing); "
                "evidence validity is unknown, which is not the same as valid"
            )
        if self.writer_restarted:
            found.append(
                f"the observability writer was replaced during this run "
                f"(incarnation {self.writer_incarnation_before} -> "
                f"{self.writer_incarnation_after}); records the previous writer "
                f"had accepted may have been lost without ever being counted, so "
                f"this interval is not valid evidence (§12.4)."
            )
        if self.records_dropped:
            affected = ", ".join(self.records_dropped_turn_keys) or "unknown turns"
            found.append(
                f"{self.records_dropped} turn record(s) DROPPED, affecting: "
                f"{affected}. The run is not valid evidence (§12.4)."
            )
        if self.spans_dropped:
            affected = ", ".join(self.spans_dropped_turn_keys) or "unknown turns"
            found.append(
                f"{self.spans_dropped} span(s) dropped, affecting: {affected}. "
                "These turns have incomplete detail; the run remains valid."
            )
        if self.dropped_turn_keys_elided:
            found.append(
                f"{self.dropped_turn_keys_elided} further affected turn key(s) were "
                "not recorded (list capped); the lists above are incomplete"
            )
        if self.refused_terminal_writes:
            found.append(
                f"{self.refused_terminal_writes} write(s) to an already-terminal "
                "turn row were refused"
            )
        if self.write_errors:
            found.append(f"{self.write_errors} write error(s)")
        return tuple(found)


def health_delta(
    before: Optional[dict[str, Any]], after: Optional[dict[str, Any]]
) -> WriterHealthDelta:
    """Compare two `health_snapshot()` results.

    Counters are cumulative and monotonic, so the delta is a subtraction; the
    affected-turn-key lists are set differences, which is what makes the result
    specific to this run rather than to the DB's whole history.

    A missing snapshot yields `incomparable=True` rather than a zero delta,
    because "we could not tell" and "nothing was dropped" are the two answers an
    evidence gate must never confuse.

    A snapshot pair written by two DIFFERENT writers yields `writer_restarted`.
    The subtraction is still performed and still meaningful — the row
    is merged monotonically now, so the counters do not go backwards — but the
    handover itself is unmeasured: whatever the dying writer had taken in and not
    yet committed left no counter behind. Only a stamp on BOTH sides can say
    this; a snapshot with no stamp (the in-process `{}` baseline for a sink that
    appeared mid-run) is not evidence of a restart and is not reported as one.
    """
    if before is None or after is None:
        return WriterHealthDelta(incomparable=True)

    before_writer = writer_incarnation_id(before)
    after_writer = writer_incarnation_id(after)
    restarted = (
        before_writer is not None
        and after_writer is not None
        and before_writer != after_writer
    )
    counters = {
        name: max(0, int(after.get(name) or 0) - int(before.get(name) or 0))
        for name in _HEALTH_DELTA_COUNTERS
    }
    new_keys: dict[str, tuple[str, ...]] = {}
    for counter, field in _DROP_TURN_KEY_FIELDS.items():
        seen_before = set(before.get(field) or ())
        new_keys[field] = tuple(
            key for key in (after.get(field) or ()) if key not in seen_before
        )
    return WriterHealthDelta(
        **counters,
        records_dropped_turn_keys=new_keys["records_dropped_turn_keys"],
        spans_dropped_turn_keys=new_keys["spans_dropped_turn_keys"],
        dropped_turn_keys_elided=max(
            0,
            int(after.get("dropped_turn_keys_elided") or 0)
            - int(before.get("dropped_turn_keys_elided") or 0),
        ),
        writer_restarted=restarted,
        writer_incarnation_before=before_writer,
        writer_incarnation_after=after_writer,
    )


# ----------------------------------------------------------------------
# The write paths that do NOT ride the TurnResult pipeline (fix-ajv.9)
# ----------------------------------------------------------------------
#
# `upsert_turn_row` is where the credential scrub meets a turn. Five persisted
# surfaces reach SQLite without passing through it: conversation labels,
# review notes, train-run metrics, writer diagnostics, and the SCALAR columns
# beside a span's (already scrubbed) `attributes` JSON. Each is scrubbed at its
# own write site.


def protect_offload_observation(text: str) -> str:
    """Credential-scrub one raw command response bound for `offload_evidence`.

    The evidence row is written by `observation_offloading.archive`, not by the
    TurnResult pipeline, so it cannot ride that pipeline's scrub (without this
    a credential in a command response was stored verbatim where the same text
    inside a span attribute was scrubbed). What it can do -- and
    what this function exists for -- is call the SAME scrub as every other
    persisted surface, instead of growing a second redactor that drifts from
    this one. `observation_offloading.archive.persist` passes the response text
    through here at write time and stores whatever comes back.
    """
    return Redactor().redact(text)


class IncompatibleObservabilityDB(RuntimeError):
    """The DB cannot be opened by this build.

    Raised for a DB written by a newer fastWorkflow, which every reader and
    writer refuses, and for an older one, which nothing alters.
    """


class OlderObservabilityStore(IncompatibleObservabilityDB):
    """The writer found a populated DB from an older build.

    It is refused, never deleted or migrated: the file is somebody's recorded
    evidence. A subclass, so every caller that handles a newer-schema DB
    handles this one the same way.
    """

    def __init__(self, db_path: str, version: int) -> None:
        super().__init__(
            f"{db_path} has schema v{version}; this build requires "
            f"v{SCHEMA_VERSION} and carries no migration. fastWorkflow never "
            "deletes evidence; move it aside (see fix-10vj.7), with its "
            "-wal/-shm files, to start a new store."
        )
        self.version = version


class ExperimentNotFound(KeyError):
    """An experiment write matched no row.

    Raised rather than passed over: `clear_conversations` is an HTTP-triggered
    whole-DB erase that can land while a harness is running, and a silent no-op
    there leaves turns labelled against a container that no longer exists
    (`[XR15]`).
    """

    def __init__(self, experiment_id: str) -> None:
        self.experiment_id = experiment_id
        super().__init__(f"no experiment {experiment_id!r} in this database")


class ExperimentIsClosed(ValueError):
    """An attempt was written to an experiment that is no longer running.

    `complete` and `invalid` are terminal: their attempt rows are the evidence a
    reported score rests on, and a second run under the same id would overwrite
    them in place.
    """

    def __init__(self, experiment_id: str, status: str) -> None:
        self.experiment_id = experiment_id
        self.status = status
        super().__init__(
            f"experiment {experiment_id!r} is {status!r}, not running; its "
            "attempts are closed. Start a new experiment rather than rewriting "
            "the record a score was reported from."
        )


class AttemptValueConflict(ValueError):
    """A terminal attempt value was rewritten to a different value."""


class ExperimentDeclarationConflict(ValueError):
    """An immutable exact-attempt declaration was changed."""


class UndeclaredExperimentAttempt(ValueError):
    """An attempt identity was not part of the immutable declaration."""


class AttemptClaimError(ValueError):
    """An attempt bootstrap or fencing claim was refused."""


class StaleExperimentClaim(AttemptClaimError):
    """A runtime or queued record carries an obsolete attempt epoch."""


class StoreIdentityMismatch(ValueError):
    """A controller opened a different durable observability store."""


class SourceChangedDuringArchive(RuntimeError):
    """The live source changed while its evidence snapshot was being made."""


class WriterStillOpen(RuntimeError):
    """A seal was attempted while this process still owned a live writer."""


class ExperimentNotSealed(LookupError):
    """The experiment has no readable sealed archive, so its live rows are its only copy."""


class ConversationNotFound(KeyError):
    """No conversation row for this channel and id."""


class ConversationNotArchived(LookupError):
    """No archived conversation with this channel and id."""


class ConversationArchiveRefused(ValueError):
    """This conversation cannot be archived as its own record."""


class SealedExperimentSelected(RuntimeError):
    """An experiment is still a contest's winner or a task's best run."""


class PartialBenchmarkPin(ValueError):
    """A benchmark pin requires id, version, and digest together."""

    def __init__(self, experiment_id: str) -> None:
        self.experiment_id = experiment_id
        super().__init__(
            f"experiment {experiment_id!r} benchmark pin requires "
            "benchmark_id, benchmark_version, and benchmark_digest_sha256 "
            "together; partial pins are refused"
        )


class MissingBenchmarkPin(ValueError):
    """Every experiment is a run of one benchmark version (`fix-ujat`).

    Ad-hoc work is plain conversations, which need no experiment. An
    experiment without a benchmark would show beside the benchmarks with task
    ids nobody wrote down, which is the back door this closes.
    """

    def __init__(self, experiment_id: str) -> None:
        self.experiment_id = experiment_id
        super().__init__(
            f"experiment {experiment_id!r} names no benchmark version: every "
            "experiment pins benchmark_id, benchmark_version and "
            "benchmark_digest_sha256. Ad-hoc chat needs no experiment."
        )


class BenchmarkPinIsWriteOnce(ValueError):
    """A stored benchmark pin was rewritten to a different value."""

    def __init__(self, experiment_id: str) -> None:
        self.experiment_id = experiment_id
        super().__init__(
            f"experiment {experiment_id!r} already has a benchmark pin; it is "
            "write-once by design"
        )


def _env(name: str, default: str) -> str:
    """FW_* knob under the one precedence rule (``fastworkflow.raw_env_var``: the process, then the workflow env
    file); unset or blank is *default*."""
    value = fastworkflow.raw_env_var(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


_warned_env_values: set[tuple[str, str]] = set()


def _env_int(name: str, default: int) -> int:
    value = _env(name, str(default))
    try:
        return int(value)
    except ValueError:
        # Warn once per bad value: `FW_OBS_DB_MAX_BYTES=2GB` silently meaning
        # 1 GiB is a retention setting nobody chose (fix-nczr.4).
        if (name, value) not in _warned_env_values:
            _warned_env_values.add((name, value))
            logger.warning(
                f"{name}={value!r} is not an integer; using the default {default}"
            )
        return default


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _chunked(values: list[Any], size: int = 400) -> Iterable[list[Any]]:
    for start in range(0, len(values), size):
        yield values[start:start + size]


def _marks(values: list[Any]) -> str:
    """One ``?`` placeholder per value, for an ``IN (...)`` list."""
    return ",".join("?" for _ in values)


def _iso_to_ms(value: Optional[str]) -> int:
    """ISO timestamp → ms epoch (legacy conversation-record convention)."""
    if not value:
        return 0
    try:
        return int(datetime.fromisoformat(value).timestamp() * 1000)
    except (ValueError, TypeError):
        return 0


# ----------------------------------------------------------------------
# Redaction [R20]
# ----------------------------------------------------------------------

_SECRET_ENV_SUFFIXES = ("_API_KEY", "_TOKEN", "_SECRET", "_PASSWORD")

# Known credential shapes, scrubbed independently of the environment.
_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/=-]{16,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{4,}"),
]

#: The text the store writes in place of a credential it scrubbed (``Redactor``).
REDACTED = "[REDACTED]"
_REDACTED = REDACTED


class Redactor:
    """Sink-boundary scrub of credential shapes and loaded secret env values.

    Collects the VALUES of every ``*_API_KEY``/``*_TOKEN``-style variable from
    the process environment and the loaded fastworkflow env files, and removes
    them (plus well-known credential shapes) from any text persisted.
    """

    def __init__(self) -> None:
        values: set[str] = set()
        sources: list[dict] = [dict(os.environ)]
        env_vars = getattr(fastworkflow, "_env_vars", None)
        if isinstance(env_vars, dict):
            sources.append(env_vars)
        for source in sources:
            for key, value in source.items():
                if not isinstance(value, str) or len(value) < 8:
                    continue
                upper = str(key).upper()
                # Infix match: the house convention is LITELLM_API_KEY_<ROLE>,
                # so the secret marker is not necessarily the suffix.
                if any(marker in upper for marker in _SECRET_ENV_SUFFIXES):
                    values.add(value)
        # Longest first so partial overlaps cannot resurrect a suffix.
        self._values = sorted(values, key=len, reverse=True)

    def redact(self, text: str) -> str:
        if not text:
            return text
        for value in self._values:
            if value in text:
                text = text.replace(value, _REDACTED)
        for pattern in _SECRET_PATTERNS:
            text = pattern.sub(_REDACTED, text)
        return text


# ----------------------------------------------------------------------
# Turn-record serialization (size policy [R10], envelopes, traceback gate)
# ----------------------------------------------------------------------


def _decode_attempt_row(row: Any) -> dict[str, Any]:
    """An `experiment_attempts` row as readers see it.

    `runtime_snapshot_json` is exposed decoded under
    `runtime_snapshot` -- a dict, or None when the binding server recorded no
    snapshot -- so the chatbot UI renders it without parsing.
    The raw column is dropped from the projection rather than duplicated: one
    key, one shape. An unreadable value is reported as None with the raw text
    kept under `runtime_snapshot_json`, so a corrupt stamp is visible rather
    than silently the same as an absent one.
    """
    record = dict(row)
    raw = record.pop("runtime_snapshot_json", None)
    if raw is None:
        record["runtime_snapshot"] = None
        return record
    try:
        decoded = json.loads(raw)
    except (TypeError, ValueError):
        record["runtime_snapshot"] = None
        record["runtime_snapshot_json"] = raw
        return record
    record["runtime_snapshot"] = decoded if isinstance(decoded, dict) else None
    if record["runtime_snapshot"] is None:
        record["runtime_snapshot_json"] = raw
    return record


def _sanitize_json_value(value: Any) -> Any:
    """Coerce a dumped value into JSON-safe form; non-serializable values
    become placeholder envelopes rather than failing the record."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v) for v in value]
    return {
        "__fw_unserializable__": type(value).__name__,
        "repr": repr(value)[:1024],
    }


def serialize_turn_result(
    turn_result: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Project a TurnResult into (turn_row, artifact_rows) at emission time.

    - ``record_json`` holds the full internal TurnResult (post-envelope,
      pre-credential-redaction — the sink redacts the
      serialized text).
    - Any artifact value over ``FW_OBS_INLINE_ARTIFACT_BYTES`` is replaced in
      place by a ref envelope; the artifacts table is the only value holder.
    - ``traceback`` artifacts persist only under FW_OBS_CAPTURE_TRACEBACKS=1.

    Runs in the caller thread so the row snapshots the turn as emitted (the
    accumulator's CommandOutput objects mutate on resume).
    """
    turn_output = turn_result.turn_output
    inline_limit = _env_int("FW_OBS_INLINE_ARTIFACT_BYTES", _DEFAULT_INLINE_ARTIFACT_BYTES)
    capture_tracebacks = _env("FW_OBS_CAPTURE_TRACEBACKS", "0") == "1"

    try:
        record = turn_result.model_dump(mode="python")
    except Exception:
        record = {"turn_output": {"turn_key": turn_output.turn_key}}
    record = _sanitize_json_value(record)
    # computed_field `success` is included by model_dump; make sure it is
    # present even on the fallback path.
    record.setdefault("turn_output", {}).setdefault("success", turn_output.success)

    turn_key = turn_output.turn_key
    channel_id = turn_result.channel_id or ""
    artifact_rows: list[dict[str, Any]] = []

    for command_output in record.get("turn_output", {}).get("command_outputs", []):
        response = command_output.get("command_response") or {}
        artifacts = response.get("artifacts")
        if not isinstance(artifacts, dict):
            continue
        for key in list(artifacts.keys()):
            if key == "traceback" and not capture_tracebacks:
                artifacts[key] = "[suppressed; set FW_OBS_CAPTURE_TRACEBACKS=1]"
                continue
            value_json = json.dumps(artifacts[key], ensure_ascii=False)
            size = len(value_json.encode("utf-8"))
            if size <= inline_limit:
                continue
            artifact_id = uuid.uuid4().hex
            sha256 = hashlib.sha256(value_json.encode("utf-8")).hexdigest()
            content_type = (
                "text/plain" if isinstance(artifacts[key], str) else "application/json"
            )
            artifact_rows.append(
                {
                    "artifact_id": artifact_id,
                    "turn_key": turn_key,
                    "channel_id": channel_id,
                    "span_id": None,
                    "key": key,
                    "content_type": content_type,
                    "size_bytes": size,
                    "sha256": sha256,
                    "inline_value": value_json.encode("utf-8"),
                    "error": None,
                    "experiment_id": turn_result.experiment_id,
                    "task_id": turn_result.task_id,
                    "attempt": turn_result.attempt,
                    "claim_epoch": turn_result.claim_epoch,
                    "server_incarnation": turn_result.server_incarnation,
                }
            )
            # Envelope shape per final spec [A10] / this design [R10].
            artifacts[key] = {
                "__fw_artifact_ref__": artifact_id,
                "size": size,
                "content_type": content_type,
                "content_encoding": None,
                "error": None,
            }

    turn_row = {
        "turn_key": turn_key,
        "channel_id": channel_id,
        "conversation_id": turn_result.conversation_id,
        "ordinal": turn_result.ordinal,
        "user_message": turn_result.user_message or "",
        "refined_user_message": turn_result.refined_user_message,
        "entry_workflow_name": turn_result.entry_workflow_name or "",
        "entry_context": turn_result.entry_context or "",
        "status": turn_output.status.value,
        "success": 1 if turn_output.success else 0,
        "failure_reason": turn_output.failure_reason,
        "answer": turn_output.answer or "",
        # Stamped by WEC._build_turn_result only when the turn appended a
        # conversation-history entry, so these are exactly the rows the
        # _USABLE_TURN_FILTER admits as conversation memory.
        "conversation_summary": getattr(turn_result, "conversation_summary", None),
        "conversation_traces": getattr(turn_result, "conversation_traces", None),
        "started_at": (
            turn_result.started_at.isoformat() if turn_result.started_at else None
        ),
        "completed_at": (
            turn_result.completed_at.isoformat() if turn_result.completed_at else None
        ),
        "suspended_ms": int(turn_result.suspended_ms or 0),
        "continuation_of": turn_result.continuation_of,
        # The experiment container's labels (`fix-bn1` `[XR17]`). Bound on the
        # WEC before the turn and copied off the TurnResult here, so they take
        # the same path as channel_id rather than being stitched on by a later
        # query. NULL on every ordinary turn. `upsert_turn_row` derives its
        # column list from this dict, so these three keys are also what writes
        # them -- and a key here with no matching column raises on `_sync_write`
        # and trips the sync breaker, which is why the DDL and this projection
        # must ship together.
        "experiment_id": turn_result.experiment_id,
        "task_id": turn_result.task_id,
        "attempt": (
            None if turn_result.attempt is None else int(turn_result.attempt)
        ),
        "claim_epoch": turn_result.claim_epoch,
        "server_incarnation": turn_result.server_incarnation,
        "record_version": 1,
        "record_json": json.dumps(record, ensure_ascii=False),
    }
    return turn_row, artifact_rows


# ----------------------------------------------------------------------
# The store
# ----------------------------------------------------------------------

_SCHEMA_STATEMENTS = [
    # This literal is the ONLY creator of every table and column (fresh
    # schema, fix-49m.3): there is no ALTER/migration block anywhere, and a
    # store from an older build is refused by _ensure_schema rather than
    # upgraded. experiment_id/task_id/attempt are the experiment container's
    # labels (`[XR4]`); NULL means "not part of an experiment".
    """CREATE TABLE IF NOT EXISTS conversations (
        channel_id TEXT NOT NULL, conversation_id INTEGER NOT NULL,
        topic TEXT, summary TEXT, status TEXT, next_ordinal INTEGER,
        started_at TEXT, last_turn_at TEXT, updated_at TEXT,
        experiment_id TEXT, task_id TEXT, attempt INTEGER,
        PRIMARY KEY (channel_id, conversation_id))""",
    """CREATE TABLE IF NOT EXISTS conversation_counters (
        channel_id TEXT PRIMARY KEY, next_id INTEGER NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS turns (
        turn_key TEXT PRIMARY KEY,
        channel_id TEXT NOT NULL, conversation_id INTEGER, ordinal INTEGER,
        user_message TEXT NOT NULL, refined_user_message TEXT,
        entry_workflow_name TEXT, entry_context TEXT,
        status TEXT NOT NULL, success INTEGER NOT NULL,
        failure_reason TEXT, answer TEXT,
        conversation_summary TEXT, conversation_traces TEXT,
        started_at TEXT, completed_at TEXT, suspended_ms INTEGER,
        continuation_of TEXT, record_version INTEGER NOT NULL,
        experiment_id TEXT, task_id TEXT, attempt INTEGER,
        claim_epoch INTEGER, server_incarnation TEXT,
        record_json TEXT NOT NULL)""",
    # The agent-memory `feedback` table (one mutable row per turn, joined into
    # dspy.History) was removed in fix-9eg.16. It is not recreated and it is
    # not read.
    """CREATE TABLE IF NOT EXISTS human_feedback (
        feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
        feedback_uid TEXT NOT NULL UNIQUE,
        turn_key TEXT NOT NULL REFERENCES turns(turn_key),
        target_kind TEXT NOT NULL, span_ids_json TEXT NOT NULL,
        target_label TEXT NOT NULL, comment TEXT NOT NULL,
        provenance TEXT NOT NULL,
        category TEXT, subcategory TEXT,
        anchors_json TEXT NOT NULL,
        pair_experiment_id TEXT, pair_task_id TEXT,
        created_at TEXT NOT NULL)""",
    """CREATE INDEX IF NOT EXISTS idx_human_feedback_turn
        ON human_feedback(turn_key, feedback_id)""",
    # A comparison comment is about two executions and is reachable from the
    # task on EITHER side. The primary side is found through `turns`; this is
    # how the other side is found without scanning every anchor blob.
    """CREATE INDEX IF NOT EXISTS idx_human_feedback_pair
        ON human_feedback(pair_experiment_id, pair_task_id)""",
    """CREATE TRIGGER IF NOT EXISTS delete_turn_human_feedback
        AFTER DELETE ON turns BEGIN
        DELETE FROM human_feedback WHERE turn_key=OLD.turn_key;
        END""",
    """CREATE TABLE IF NOT EXISTS spans (
        span_id TEXT PRIMARY KEY, trace_id TEXT NOT NULL,
        parent_span_id TEXT, name TEXT NOT NULL,
        kind TEXT NOT NULL,
        channel_id TEXT,
        command_name TEXT, context TEXT,
        start_ns INTEGER NOT NULL, end_ns INTEGER,
        status TEXT NOT NULL, attributes TEXT NOT NULL,
        experiment_id TEXT, task_id TEXT, attempt INTEGER,
        claim_epoch INTEGER, server_incarnation TEXT)""",
    """CREATE TABLE IF NOT EXISTS artifacts (
        artifact_id TEXT PRIMARY KEY, turn_key TEXT NOT NULL,
        channel_id TEXT,
        span_id TEXT, key TEXT NOT NULL, content_type TEXT,
        size_bytes INTEGER, sha256 TEXT,
        inline_value BLOB, error TEXT,
        experiment_id TEXT, task_id TEXT, attempt INTEGER,
        claim_epoch INTEGER, server_incarnation TEXT)""",
    """CREATE TABLE IF NOT EXISTS train_runs (
        run_id TEXT PRIMARY KEY, workflow_fingerprint TEXT, started_at TEXT,
        completed_at TEXT, metrics_json TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS diagnostics (
        key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS experiments (
        experiment_id TEXT PRIMARY KEY,
        description TEXT NOT NULL,
        notes TEXT,
        arm TEXT,
        baseline_experiment_id TEXT,
        status TEXT NOT NULL,
        invalid_reason TEXT,
        invalid_detail TEXT,
        archived INTEGER NOT NULL DEFAULT 0,
        declared_tasks INTEGER NOT NULL,
        declared_attempts INTEGER NOT NULL,
        required_evidence_segments INTEGER NOT NULL DEFAULT 0,
        workspace_archive_sha256 TEXT,
        workspace_store_identity TEXT,
        evidence_sealed_at TEXT,
        benchmark_id TEXT,
        benchmark_version TEXT,
        benchmark_digest_sha256 TEXT,
        workflow_name TEXT,
        user_simulator INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL,
        completed_at TEXT)""",
    """CREATE TABLE IF NOT EXISTS experiment_attempts (
        experiment_id TEXT NOT NULL,
        task_id TEXT NOT NULL,
        attempt INTEGER NOT NULL,
        channel_id TEXT NOT NULL,
        conversation_id INTEGER,
        outcome TEXT,
        outcome_source TEXT,
        reward REAL,
        restarts INTEGER NOT NULL DEFAULT 0,
        started_at TEXT NOT NULL,
        execution_status TEXT,
        execution_finished_at TEXT,
        finished_at TEXT,
        detail_json TEXT,
        source_attempt_json TEXT,
        source_key TEXT,
        runtime_snapshot_json TEXT,
        PRIMARY KEY (experiment_id, task_id, attempt))""",
    """CREATE TABLE IF NOT EXISTS experiment_attempt_declarations (
        experiment_id TEXT NOT NULL,
        task_id TEXT NOT NULL,
        native_attempt INTEGER NOT NULL,
        source_key TEXT NOT NULL,
        created_at TEXT NOT NULL,
        PRIMARY KEY (experiment_id, task_id, native_attempt))""",
    """CREATE TABLE IF NOT EXISTS experiment_attempt_claims (
        registration_id TEXT PRIMARY KEY,
        experiment_id TEXT NOT NULL,
        task_id TEXT NOT NULL,
        native_attempt INTEGER NOT NULL,
        source_key TEXT NOT NULL,
        channel_id TEXT NOT NULL,
        secret_hash TEXT,
        expires_at REAL NOT NULL,
        state TEXT NOT NULL,
        epoch INTEGER NOT NULL DEFAULT 0,
        server_incarnation TEXT,
        lease_expires_at REAL,
        conversation_id INTEGER,
        recovery_json TEXT,
        created_at TEXT NOT NULL,
        claimed_at TEXT,
        UNIQUE (experiment_id, task_id, native_attempt))""",
    """CREATE TABLE IF NOT EXISTS experiment_evidence_runs (
        experiment_id TEXT NOT NULL,
        seq INTEGER NOT NULL,
        evidence_run_id TEXT NOT NULL,
        valid INTEGER NOT NULL,
        started_at TEXT,
        completed_at TEXT,
        record_json TEXT NOT NULL,
        PRIMARY KEY (experiment_id, seq))""",
    "CREATE INDEX IF NOT EXISTS idx_spans_trace ON spans(trace_id)",
    "CREATE INDEX IF NOT EXISTS idx_spans_command ON spans(command_name) WHERE command_name IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS idx_turns_conv ON turns(channel_id, conversation_id, ordinal)",
    "CREATE INDEX IF NOT EXISTS idx_turns_status ON turns(status)",
    "CREATE INDEX IF NOT EXISTS idx_artifacts_turn ON artifacts(turn_key)",
    "CREATE INDEX IF NOT EXISTS idx_turns_experiment ON turns(experiment_id, task_id, attempt) WHERE experiment_id IS NOT NULL",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_conv_experiment_attempt ON conversations(experiment_id, task_id, attempt) WHERE experiment_id IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS idx_experiments_baseline ON experiments(baseline_experiment_id) WHERE baseline_experiment_id IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS idx_experiments_status ON experiments(status, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_experiment_attempts_channel ON experiment_attempts(channel_id)",
    "CREATE INDEX IF NOT EXISTS idx_experiment_declarations_experiment ON experiment_attempt_declarations(experiment_id)",
    "CREATE INDEX IF NOT EXISTS idx_experiment_claims_channel ON experiment_attempt_claims(channel_id, state)",
    # Offload evidence (FEATURE_OFFLOAD_EVIDENCE_V1). Additive: a store created
    # before these existed gains them on its next open, and an older build
    # ignores tables it does not know. One row per archived observation of one
    # turn, holding the bytes as stored (redacted at write time unless
    # `redaction` says `off`) and the capture record that produced them.
    # `channel_id` is carried beside `turn_key`, as on `spans`/`artifacts`,
    # because a turn with no bound turn key is keyed by its channel id and
    # never appears in `turns`: erasure by channel reaches it through this
    # column. `context_clause` is the context the observation ran in: NULL when
    # none was recorded, "" at the workflow root. `context_changed` says the
    # command moved the context.
    """CREATE TABLE IF NOT EXISTS offload_evidence (
        turn_key TEXT NOT NULL,
        channel_id TEXT NOT NULL,
        alias TEXT NOT NULL,
        command_name TEXT NOT NULL,
        step_index INTEGER NOT NULL,
        text_utf8 BLOB NOT NULL,
        text_sha256 TEXT NOT NULL,
        redaction TEXT NOT NULL,
        redacted INTEGER NOT NULL,
        raw_utf8_bytes INTEGER NOT NULL,
        persisted_at TEXT NOT NULL,
        context_clause TEXT,
        context_changed INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (turn_key, alias))""",
    "CREATE INDEX IF NOT EXISTS idx_offload_evidence_channel ON offload_evidence(channel_id)",
    "CREATE INDEX IF NOT EXISTS idx_offload_evidence_age ON offload_evidence(persisted_at)",
    # Offload events (FEATURE_OFFLOAD_EVENTS_V1), additive like the evidence
    # tables above. One row per diagnostic event the offload runtime records:
    # search questions, model reasoning and answers among them, so
    # `event_json` is written through the same protection as evidence text
    # (`redaction` says which mode produced it). `kind` is the event's own
    # framework-chosen label, kept as a column so a reader can filter on it.
    """CREATE TABLE IF NOT EXISTS offload_events (
        event_id INTEGER PRIMARY KEY AUTOINCREMENT,
        turn_key TEXT NOT NULL,
        channel_id TEXT NOT NULL,
        kind TEXT NOT NULL,
        event_json TEXT NOT NULL,
        redaction TEXT NOT NULL,
        redacted INTEGER NOT NULL,
        recorded_at TEXT NOT NULL)""",
    "CREATE INDEX IF NOT EXISTS idx_offload_events_turn ON offload_events(turn_key, event_id)",
    "CREATE INDEX IF NOT EXISTS idx_offload_events_channel ON offload_events(channel_id)",
    # Command runs (FEATURE_OFFLOAD_COMMAND_RUNS_V1), additive like the tables
    # above: a store created before it gains it on its next open, and an older
    # build ignores it. One row per command an archived execute step ran, in
    # the order it ran (`ordinal`), beside that step's `offload_evidence` row
    # (same `turn_key`, `alias`). `input_json` is the command's parameters and
    # `output_json` its `Signature.Output`, each NULL when there was none; both
    # are written through the same protection as evidence text (`redaction`
    # says which mode produced them). `context_clause` is the record the
    # command ran on ("" at the root) and `context_name` that context's name.
    """CREATE TABLE IF NOT EXISTS offload_command_runs (
        turn_key TEXT NOT NULL,
        channel_id TEXT NOT NULL,
        alias TEXT NOT NULL,
        ordinal INTEGER NOT NULL,
        step_index INTEGER NOT NULL,
        command_name TEXT NOT NULL,
        success INTEGER NOT NULL,
        context_clause TEXT,
        context_name TEXT,
        input_json TEXT,
        output_json TEXT,
        redaction TEXT NOT NULL,
        redacted INTEGER NOT NULL,
        persisted_at TEXT NOT NULL,
        PRIMARY KEY (turn_key, alias, ordinal))""",
    "CREATE INDEX IF NOT EXISTS idx_offload_command_runs_channel ON offload_command_runs(channel_id)",
    # Prompt slots (FEATURE_PROMPT_SLOTS_V1), additive like the offload tables:
    # a store created before it gains it on its next open, and an older build
    # ignores it. One row per distinct piece of the prompts one turn's LLM
    # calls were sent; `fw.llm.call` spans name their pieces by `sha256` in
    # `prompt_slots_ref`. `text_utf8` is the piece as stored (credential-
    # scrubbed), so it hashes to `sha256` only when the scrub altered nothing;
    # `altered` records whether it did.
    # `experiment_id` is carried so retention exempts bound experiments with
    # the same predicate it applies to `artifacts`.
    """CREATE TABLE IF NOT EXISTS prompt_slots (
        turn_key TEXT NOT NULL,
        sha256 TEXT NOT NULL,
        channel_id TEXT,
        text_utf8 BLOB NOT NULL,
        raw_utf8_bytes INTEGER NOT NULL,
        altered INTEGER NOT NULL,
        recorded_at TEXT NOT NULL,
        experiment_id TEXT,
        PRIMARY KEY (turn_key, sha256))""",
    "CREATE INDEX IF NOT EXISTS idx_prompt_slots_channel ON prompt_slots(channel_id)",
]

# The offload tables above, named once for the erasure and retention paths,
# each with the column that dates its rows.
_OFFLOAD_EVIDENCE_TABLES = ("offload_evidence", "offload_events", "offload_command_runs")
_OFFLOAD_TABLE_TIMESTAMPS = {
    "offload_evidence": "persisted_at",
    "offload_events": "recorded_at",
    "offload_command_runs": "persisted_at",
}
# How many turns one retention batch drops from the offload evidence tables.
_OFFLOAD_PRUNE_BATCH_TURNS = 25


def _present_offload_tables(conn: sqlite3.Connection) -> tuple[str, ...]:
    """The offload evidence tables this DB actually has.

    Every store this build opens with its schema ensured has both; a DB opened
    without that step (``open_for_annotation``) may predate them, and erasure
    must not fail on a table that was never there to hold anything.
    """
    marks = ",".join("?" for _ in _OFFLOAD_EVIDENCE_TABLES)
    found = {
        str(row[0])
        for row in conn.execute(
            f"SELECT name FROM sqlite_master WHERE type='table' AND name IN ({marks})",
            _OFFLOAD_EVIDENCE_TABLES,
        ).fetchall()
    }
    return tuple(table for table in _OFFLOAD_EVIDENCE_TABLES if table in found)


def _has_prompt_slots(conn: sqlite3.Connection) -> bool:
    """Whether this DB has the `prompt_slots` table (see `_present_offload_tables`)."""
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='prompt_slots'"
    ).fetchone() is not None


# What an experiment seal copies (single live DB design §3), in order: each
# table with the predicate that picks its rows. Rows kept by turn select
# against the copy's own `turns`, so they follow it, and go through the
# turn-key indexes rather than scanning the live DB's spans.
_SEAL_KEPT_TURNS = "SELECT turn_key FROM main.turns"
_EXPERIMENT_SEAL_ROWS: tuple[tuple[str, str], ...] = (
    *(
        (table, "experiment_id=:experiment_id")
        for table in (
            "experiments", "experiment_attempts", "experiment_attempt_declarations",
            "experiment_attempt_claims", "experiment_evidence_runs",
            "conversations", "turns",
        )
    ),
    ("spans", f"trace_id IN ({_SEAL_KEPT_TURNS})"),
    *(
        (table, f"turn_key IN ({_SEAL_KEPT_TURNS})")
        for table in (
            "artifacts", "human_feedback", *_OFFLOAD_EVIDENCE_TABLES, "prompt_slots",
        )
    ),
    # Writer health describes the live DB's writers, not this experiment.
    ("diagnostics", "key NOT GLOB 'writer_health*'"),
)

# A conversation archive is the same kind of copy as an experiment seal, keyed
# by channel and conversation instead of experiment. Child rows follow the
# turns that were copied into this file. Diagnostics keep the store identity
# the verifier requires, and leave writer health behind with the live DB.
_CONVERSATION_ARCHIVE_ROWS: tuple[tuple[str, str], ...] = (
    (
        "conversations",
        "channel_id=:channel_id AND conversation_id=:conversation_id",
    ),
    (
        "turns",
        "channel_id=:channel_id AND conversation_id=:conversation_id",
    ),
    ("spans", f"trace_id IN ({_SEAL_KEPT_TURNS})"),
    *(
        (table, f"turn_key IN ({_SEAL_KEPT_TURNS})")
        for table in (
            "artifacts", "human_feedback", *_OFFLOAD_EVIDENCE_TABLES, "prompt_slots",
        )
    ),
    ("diagnostics", "key NOT GLOB 'writer_health*'"),
)


def _remove_scratch(*paths: Path) -> None:
    """Delete an archive's scratch files and any sidecars they grew."""
    for scratch in paths:
        for suffix in ("", "-wal", "-shm"):
            with contextlib.suppress(FileNotFoundError):
                Path(f"{scratch}{suffix}").unlink()


class _ClosingConnection:
    """sqlite3.Connection wrapper that closes on ``with`` exit.

    ``with sqlite3.Connection`` commits/rollbacks but does not close. This
    wrapper restores ``with self._connect() as conn`` as a leak-free pattern
    while still proxying attributes so ``conn = self._connect(); ...;
    conn.close()`` keeps working for the few long-held-handle call sites.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        object.__setattr__(self, "_conn", conn)

    def __enter__(self) -> sqlite3.Connection:
        self._conn.__enter__()
        return self._conn

    def __exit__(self, exc_type, exc, tb) -> bool:  # type: ignore[no-untyped-def]
        try:
            return bool(self._conn.__exit__(exc_type, exc, tb))
        finally:
            self._conn.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)


class ObservabilityStore:
    """Schema owner + synchronous operations on one observability DB.

    Thread/process-safe by construction: every method opens its own
    short-lived WAL connection (timeout=30, ``BEGIN IMMEDIATE`` for writes).
    """

    def __init__(self, db_path: str, *, migrate: bool = True) -> None:
        self.db_path = db_path
        if migrate:
            self._ensure_schema()
        # The version the FILE is at, which `_ensure_schema` has just pinned
        # to `SCHEMA_VERSION` on the writable path. It is recorded rather than
        # assumed because `open_for_annotation` and the read-only subclass
        # both reach files this build did not create.
        self.schema_version = self._read_schema_version()
        self._features = self._load_features()

    @staticmethod
    def open_for_annotation(db_path: str) -> "ObservabilityStore":
        """Open an existing DB read-write without creating or migrating it.

        Refuses anything but the current schema. Annotating an older store
        would mean writing a row shape its file has no columns for, and the
        alternative — quietly adding them — is the migration this build does
        not do to a database somebody else owns.
        """
        store = ObservabilityStore(db_path, migrate=False)
        if store.schema_version != SCHEMA_VERSION:
            raise IncompatibleObservabilityDB(
                f"{db_path} has schema v{store.schema_version}; annotating "
                f"requires v{SCHEMA_VERSION} and this build carries no "
                "migration."
            )
        return store

    def _read_schema_version(self) -> int:
        # Closed explicitly, not merely committed: `with` on a sqlite3
        # connection ends the transaction and leaves the handle open, and an
        # open handle in WAL mode keeps the -wal sidecar alive. That sidecar
        # is writable even when the database file is not, so a leak here
        # would let a read-only store accept writes for as long as it took
        # the garbage collector to get round to it.
        conn = self._open_connection(timeout=5.0)
        try:
            return int(conn.execute("PRAGMA user_version").fetchone()[0])
        except Exception:
            return 0
        finally:
            conn.close()

    def _store_redactor(self) -> Redactor:
        redactor = getattr(self, "_redactor", None)
        if redactor is None:
            redactor = Redactor()
            self._redactor = redactor
        return redactor

    # -- connections ----------------------------------------------------

    def _open_connection(self, timeout: float = 30.0) -> sqlite3.Connection:
        """Open a raw SQLite connection. Callers that hold it beyond a ``with``
        block (snapshot pins, sink writer transactions) must close it themselves.
        """
        conn = sqlite3.connect(self.db_path, timeout=timeout, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.row_factory = sqlite3.Row
        return conn

    def _connect(self, timeout: float = 30.0) -> "_ClosingConnection":
        """A connection that closes when used as ``with self._connect()``.

        ``with sqlite3.Connection`` commits/rollbacks but does NOT close, so the
        plain form used to leak a handle per call until cyclic GC reclaimed it.
        Attribute access still proxies to the underlying connection so the few
        call sites that do ``conn = self._connect()`` keep working.
        """
        return _ClosingConnection(self._open_connection(timeout=timeout))

    def _ensure_schema(self) -> None:
        """Create or open the schema.

        A missing or empty file is initialised. A populated DB from an older
        build raises `OlderObservabilityStore` and one from a newer build
        raises `IncompatibleObservabilityDB`; neither is touched.
        """
        parent = os.path.dirname(self.db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
            try:
                os.chmod(parent, 0o700)  # [R4]
            except OSError:
                pass
        # "Fresh" is robust to a file that was only touched: an empty file
        # has no header and no tables, and initialises exactly like a missing one.
        fresh = (
            not os.path.exists(self.db_path)
            or os.path.getsize(self.db_path) == 0
        )
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        try:
            if fresh:
                # auto_vacuum must be set at creation, before any table [R12].
                conn.execute("PRAGMA auto_vacuum=INCREMENTAL")

            # The version is read before the journal mode is touched, so a DB
            # this build will refuse is not switched to WAL first.
            found = conn.execute("PRAGMA user_version").fetchone()[0]
            if found > SCHEMA_VERSION:
                raise IncompatibleObservabilityDB(
                    f"{self.db_path} has schema v{found}; this build reads up to "
                    f"v{SCHEMA_VERSION}. Refusing to open a newer DB [R11]."
                )
            # A populated store from an older build is not migrated: every
            # column exists only in the CREATE TABLE literal (fresh schema,
            # fix-49m.3). A fresh file (no tables yet) proceeds.
            if found < SCHEMA_VERSION and conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' LIMIT 1"
            ).fetchone() is not None:
                raise OlderObservabilityStore(self.db_path, found)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            for statement in _SCHEMA_STATEMENTS:
                conn.execute(statement)
            control.ensure(conn)
            if found < SCHEMA_VERSION:
                # Reached only on a fresh (table-less) file: stamp it.
                conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            # Write probe: every statement above is a no-op on an existing
            # schema, so an unwritable DB would otherwise open "successfully"
            # and fail on every later write. Fail here instead, so the factory
            # degrades to no-sink at open time.
            conn.execute(
                """INSERT INTO diagnostics (key, value, updated_at) VALUES (?, ?, ?)
                   ON CONFLICT(key) DO UPDATE SET
                     value=excluded.value, updated_at=excluded.updated_at""",
                ("schema_opened", json.dumps({"schema_version": SCHEMA_VERSION}), _utcnow_iso()),
            )
            self._merge_schema_features(
                conn,
                [
                    FEATURE_EXPERIMENTS_V1,
                    FEATURE_EXPERIMENT_LIFECYCLE_V1,
                    FEATURE_EXPERIMENT_DECLARATIONS_V1,
                    FEATURE_EXPERIMENT_CLAIMS_V1,
                    FEATURE_EXPERIMENT_SEALING_V1,
                    FEATURE_OFFLOAD_EVIDENCE_V1,
                    FEATURE_OFFLOAD_EVENTS_V1,
                    FEATURE_OFFLOAD_COMMAND_RUNS_V1,
                    FEATURE_PROMPT_SLOTS_V1,
                ],
            )
            conn.execute(
                """INSERT INTO diagnostics (key, value, updated_at)
                   VALUES (?, ?, ?)
                   ON CONFLICT(key) DO NOTHING""",
                (
                    STORE_IDENTITY_DIAGNOSTIC,
                    str(uuid.uuid4()),
                    _utcnow_iso(),
                ),
            )
            conn.commit()
        finally:
            conn.close()
        try:
            os.chmod(self.db_path, 0o600)  # [R4]
            for companion in (f"{self.db_path}-wal", f"{self.db_path}-shm"):
                if os.path.exists(companion):
                    os.chmod(companion, 0o600)
        except OSError:
            pass

    @staticmethod
    def _merge_schema_features(
        conn: sqlite3.Connection, features: list[str]
    ) -> None:
        """Merge feature markers without dropping markers from other builds."""
        row = conn.execute(
            "SELECT value FROM diagnostics WHERE key='schema_features'"
        ).fetchone()
        known: list[str] = []
        if row is not None:
            try:
                loaded = json.loads(row[0])
                if isinstance(loaded, list):
                    known = [str(name) for name in loaded]
            except (ValueError, TypeError):
                known = []
        merged = sorted(set(known) | set(features))
        conn.execute(
            """INSERT INTO diagnostics (key, value, updated_at) VALUES (?, ?, ?)
               ON CONFLICT(key) DO UPDATE SET
                 value=excluded.value, updated_at=excluded.updated_at""",
            ("schema_features", json.dumps(merged), _utcnow_iso()),
        )

    def _load_features(self) -> frozenset[str]:
        """Read the feature markers this store's DB declares.

        The `schema_features` row is the only source. There is no
        column-sniffing fallback any more, and re-adding one would be a bug:
        under the fresh-schema rule every DB that reaches this
        method is at `SCHEMA_VERSION` — `ObservabilityStore` and
        `ReadOnlyObservabilityStore` both refuse an older or a newer DB —
        and such
        a DB was created from the literal `_SCHEMA_STATEMENTS` with
        `_merge_schema_features` writing its markers in the same transaction. So the sniff could only ever re-derive what the row
        already says, and a store whose row is genuinely missing is one whose
        schema this build did not write: guessing its capabilities from column
        names is exactly the dual-shape reader the fresh-schema rule exists to
        forbid. Absent/unreadable therefore means "no features", not "go and
        look".
        """
        conn = None
        try:
            conn = self._open_connection(timeout=5.0)
            row = conn.execute(
                "SELECT value FROM diagnostics WHERE key='schema_features'"
            ).fetchone()
            if row is not None:
                loaded = json.loads(row[0])
                if isinstance(loaded, list):
                    return frozenset(str(name) for name in loaded)
            return frozenset()
        except Exception:
            return frozenset()
        finally:
            if conn is not None:
                with contextlib.suppress(Exception):
                    conn.close()

    def has_feature(self, name: str) -> bool:
        return name in self._features

    def experiment_declaration_schema_ready(self) -> bool:
        """Whether the advertised exact-plan schema is structurally complete."""
        if not self.has_feature(FEATURE_EXPERIMENT_DECLARATIONS_V1):
            return False
        try:
            with self._connect() as conn:
                declaration_cols = {
                    row[1]
                    for row in conn.execute(
                        "PRAGMA table_info(experiment_attempt_declarations)"
                    ).fetchall()
                }
                experiment_cols = {
                    row[1]
                    for row in conn.execute(
                        "PRAGMA table_info(experiments)"
                    ).fetchall()
                }
                attempt_cols = {
                    row[1]
                    for row in conn.execute(
                        "PRAGMA table_info(experiment_attempts)"
                    ).fetchall()
                }
            return {
                "experiment_id",
                "task_id",
                "native_attempt",
                "source_key",
            } <= declaration_cols and {
                "required_evidence_segments"
            } <= experiment_cols and {"source_key"} <= attempt_cols
        except sqlite3.Error:
            return False

    def experiment_claim_schema_ready(self) -> bool:
        """Whether one-use bootstrap and epoch fencing are installed."""
        if not self.has_feature(FEATURE_EXPERIMENT_CLAIMS_V1):
            return False
        try:
            with self._connect() as conn:
                columns = {
                    row[1]
                    for row in conn.execute(
                        "PRAGMA table_info(experiment_attempt_claims)"
                    ).fetchall()
                }
            return {
                "registration_id",
                "experiment_id",
                "task_id",
                "native_attempt",
                "source_key",
                "channel_id",
                "secret_hash",
                "expires_at",
                "state",
                "epoch",
                "server_incarnation",
                "conversation_id",
            } <= columns
        except sqlite3.Error:
            return False

    def experiment_sealing_schema_ready(self) -> bool:
        """Whether external captures can record their immutable archive handle."""
        if not self.has_feature(FEATURE_EXPERIMENT_SEALING_V1):
            return False
        try:
            with self._connect() as conn:
                columns = {
                    row[1]
                    for row in conn.execute(
                        "PRAGMA table_info(experiments)"
                    ).fetchall()
                }
            return {
                "workspace_archive_sha256",
                "workspace_store_identity",
                "evidence_sealed_at",
            } <= columns
        except sqlite3.Error:
            return False

    def store_identity(self) -> Optional[str]:
        """Return the durable identity minted when this store was installed."""
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT value FROM diagnostics WHERE key=?",
                    (STORE_IDENTITY_DIAGNOSTIC,),
                ).fetchone()
            if row is None or not str(row["value"]).strip():
                return None
            return str(row["value"])
        except sqlite3.Error:
            return None

    # -- identity [R1] ---------------------------------------------------

    def mint_conversation_id(
        self,
        channel_id: str,
        legacy_floor: int = 0,
        *,
        experiment_id: Optional[str] = None,
        task_id: Optional[str] = None,
        attempt: Optional[int] = None,
    ) -> int:
        """Atomically reserve the next conversation id for a channel.

        The observability DB is the sole id-minting authority; dual-write
        consumers (the legacy conversation store) consume the same id so the
        stores cannot diverge on identity.

        Minting is a per-channel monotonic counter (never MAX-derived), so
        forget-channel/prune can never cause id reuse; the counter is seeded
        at first mint from ``max(existing rows, legacy_floor)`` — callers
        crossing the Phase-7 cutover pass the legacy store's
        ``last_conversation_id`` as ``legacy_floor`` so ids never alias
        against pre-cutover conversations (review ruling C2).

        Uses a SHORT busy timeout (ruling C9's principle): minting runs
        synchronously in request paths — FastAPI's event loop included — so a
        contended DB must fail fast (callers degrade to the legacy reserve
        path) rather than stall every channel for the writer timeout.
        """
        with self._connect(
            timeout=float(_env_int("FW_OBS_SYNC_WRITE_TIMEOUT_S", 5))
        ) as conn:
            conn.execute("BEGIN IMMEDIATE")
            new_id = self._mint_conversation_id_in_txn(
                conn,
                channel_id,
                legacy_floor=legacy_floor,
                experiment_id=experiment_id,
                task_id=task_id,
                attempt=attempt,
            )
            conn.commit()
        return new_id

    def _mint_conversation_id_in_txn(
        self,
        conn: sqlite3.Connection,
        channel_id: str,
        legacy_floor: int = 0,
        *,
        experiment_id: Optional[str] = None,
        task_id: Optional[str] = None,
        attempt: Optional[int] = None,
    ) -> int:
        """Reserve a conversation using the caller's existing write transaction."""
        counter = conn.execute(
            "SELECT next_id FROM conversation_counters WHERE channel_id=?",
            (channel_id,),
        ).fetchone()
        max_row = conn.execute(
            "SELECT COALESCE(MAX(conversation_id), 0) FROM conversations WHERE channel_id=?",
            (channel_id,),
        ).fetchone()
        archived_floor = 0
        if counter is None:
            archived_floor = max_archived_conversation_id(
                str(Path(self.db_path).parent / "archives"), channel_id
            )
        floor = max(int(max_row[0]), int(legacy_floor or 0), archived_floor)
        next_id = int(counter["next_id"]) if counter is not None else 1
        new_id = max(next_id, floor + 1)
        conn.execute(
            """INSERT INTO conversation_counters (channel_id, next_id) VALUES (?, ?)
               ON CONFLICT(channel_id) DO UPDATE SET
                 next_id=MAX(conversation_counters.next_id, excluded.next_id)""",
            (channel_id, new_id + 1),
        )
        now = _utcnow_iso()
        conn.execute(
            """INSERT INTO conversations
               (channel_id, conversation_id, topic, summary, status,
                next_ordinal, started_at, last_turn_at, updated_at,
                experiment_id, task_id, attempt)
               VALUES (?, ?, NULL, NULL, 'open', 1, ?, NULL, ?, ?, ?, ?)""",
            (
                channel_id,
                new_id,
                now,
                now,
                experiment_id,
                self._store_redactor().redact(task_id),
                None if attempt is None else int(attempt),
            ),
        )
        return new_id

    def record_conversation_label(
        self,
        channel_id: str,
        conversation_id: int,
        topic: Optional[str],
        summary: Optional[str],
    ) -> str:
        """Upsert a conversation's topic/summary; labels are mutable.

        A None topic or summary preserves the stored value, so the blank-topic
        policy — a failed generation never clobbers a good title — carries
        over from the legacy store. Topic uniquification runs inside the same
        transaction as the write, so there is no TOCTOU across the async
        label path; casefold is done Python-side, never with SQLite's
        ASCII-only lower().

        Returns the topic actually STORED — collision-suffixed where one was
        written, or the preserved existing title on a blank generation. A
        caller that reports or logs the label must use this rather than its own
        candidate, which is the contract the legacy store's
        ``update_conversation_topic_summary`` established.
        """
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            stored = self.apply_label_txn(
                conn, channel_id, conversation_id, topic, summary
            )
            conn.commit()
        return stored

    def apply_label_txn(
        self,
        conn: sqlite3.Connection,
        channel_id: str,
        conversation_id: int,
        topic: Optional[str],
        summary: Optional[str],
    ) -> str:
        """The single label-write enforcement point (caller owns the txn).

        Returns the stored topic (see ``record_conversation_label``).
        """
        if topic is not None:
            topic = self._unique_topic_in_txn(
                conn, channel_id, topic, exclude_conversation_id=conversation_id
            )
            if not topic:
                # Blank stays the "no title yet" sentinel — never stored as a
                # title (legacy blank-topic policy).
                topic = None
        # fix-ajv.9 item 5, the one live gap: the credential scrub, applied here
        # because this is the single label-write enforcement point and the
        # production route to it — run_fastapi_mcp/utils.ensure_topic_and_summary
        # calling `record_conversation_label` — is the SYNC one, which never
        # touches `SQLiteTraceSink._apply_label` and so never met the scrub.
        # Protecting the enforcement point rather than the two callers is what
        # makes it impossible to add a third route that skips this.
        redactor = self._store_redactor()
        topic = redactor.redact(topic)
        summary = redactor.redact(summary)
        now = _utcnow_iso()
        conn.execute(
            """INSERT INTO conversations
               (channel_id, conversation_id, topic, summary, status,
                next_ordinal, started_at, last_turn_at, updated_at)
               VALUES (?, ?, ?, ?, 'open', 1, ?, NULL, ?)
               ON CONFLICT(channel_id, conversation_id) DO UPDATE SET
                 topic=COALESCE(excluded.topic, conversations.topic),
                 summary=COALESCE(excluded.summary, conversations.summary),
                 updated_at=excluded.updated_at""",
            (channel_id, conversation_id, topic, summary, now, now),
        )
        if topic is not None:
            return topic
        row = conn.execute(
            "SELECT topic FROM conversations WHERE channel_id=? AND conversation_id=?",
            (channel_id, conversation_id),
        ).fetchone()
        return (row["topic"] or "") if row is not None else ""

    @staticmethod
    def _topic_norm(value: str) -> str:
        # Python casefolding — SQLite lower() is ASCII-only (ruling I9).
        return value.casefold().strip()

    def _unique_topic_in_txn(
        self,
        conn: sqlite3.Connection,
        channel_id: str,
        candidate_topic: str,
        exclude_conversation_id: Optional[int] = None,
    ) -> str:
        """Legacy-faithful uniquification: case/whitespace-insensitive
        collision suffixing, blank exemption decided before the scan,
        self-exclusion, each suffixed candidate renormalized."""
        if not self._topic_norm(candidate_topic):
            return ""
        rows = conn.execute(
            "SELECT conversation_id, topic FROM conversations "
            "WHERE channel_id=? AND topic IS NOT NULL",
            (channel_id,),
        ).fetchall()
        existing = {
            self._topic_norm(row["topic"])
            for row in rows
            if row["conversation_id"] != exclude_conversation_id and row["topic"]
        }
        final_topic = candidate_topic
        collision_count = 0
        while self._topic_norm(final_topic) in existing:
            collision_count += 1
            final_topic = f"{candidate_topic} {collision_count}"
        return final_topic

    # -- writes (used by the writer thread; also callable directly) ------

    def upsert_span_rows(self, conn: sqlite3.Connection, spans: list[tracing.Span], redactor: Redactor) -> None:
        # fix-ajv.9 item 4: the scalar columns beside `attributes`. The
        # attributes JSON has been scrubbed since [R20]; the four scalars written
        # next to it never were, and one of them can carry entity content.
        #
        # `context` is `workflow._current_command_context_displayname`, which calls
        # a workflow-supplied `get_displayname(instance)` hook — the bundled
        # simple_workflow_template returns the work item's absolute path from it.
        # So it is not a type name, it is a label about a specific instance.
        for span in spans:
            claim = {
                "experiment_id": span.experiment_id,
                "task_id": span.task_id,
                "attempt": span.attempt,
                "epoch": span.claim_epoch,
                "server_incarnation": span.server_incarnation,
            }
            if span.experiment_id and self._reject_stale_claim_in_txn(
                conn, claim, "span"
            ):
                continue
            attributes = redactor.redact(
                json.dumps(
                    _sanitize_json_value(span.attributes),
                    ensure_ascii=False,
                )
            )
            span_name = redactor.redact(span.name)
            command_name = redactor.redact(span.command_name)
            context = redactor.redact(span.context)
            # `Redactor.redact` returns a falsy input unchanged, so a None
            # channel_id stays None rather than becoming "".
            channel_id = redactor.redact(span.channel_id)
            conn.execute(
                """INSERT INTO spans
                   (span_id, trace_id, parent_span_id, name, kind, channel_id,
                    command_name, context, start_ns, end_ns, status, attributes,
                    experiment_id, task_id, attempt, claim_epoch, server_incarnation)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(span_id) DO UPDATE SET
                     claim_epoch=CASE
                       WHEN excluded.claim_epoch > COALESCE(spans.claim_epoch, -1)
                       THEN excluded.claim_epoch ELSE spans.claim_epoch END,
                     server_incarnation=CASE
                       WHEN excluded.claim_epoch >= COALESCE(spans.claim_epoch, -1)
                       THEN excluded.server_incarnation ELSE spans.server_incarnation END,
                     end_ns=COALESCE(excluded.end_ns, spans.end_ns),
                     status=CASE WHEN excluded.end_ns IS NOT NULL OR spans.end_ns IS NULL
                                 THEN excluded.status ELSE spans.status END,
                     attributes=CASE WHEN excluded.end_ns IS NOT NULL OR spans.end_ns IS NULL
                                     THEN excluded.attributes ELSE spans.attributes END,
                     command_name=COALESCE(excluded.command_name, spans.command_name),
                     context=COALESCE(excluded.context, spans.context)""",
                (
                    span.span_id,
                    span.trace_id,
                    span.parent_span_id,
                    span_name,
                    span.kind,
                    channel_id,
                    command_name,
                    context,
                    span.start_ns,
                    span.end_ns,
                    span.status,
                    attributes,
                    span.experiment_id,
                    span.task_id,
                    span.attempt,
                    span.claim_epoch,
                    span.server_incarnation,
                ),
            )
            if span.prompt_slots:
                self._insert_prompt_slots(conn, span, channel_id, redactor)

    @staticmethod
    def _insert_prompt_slots(
        conn: sqlite3.Connection,
        span: tracing.Span,
        channel_id: Optional[str],
        redactor: Redactor,
    ) -> None:
        """Store the span's prompt pieces once per turn, credential-scrubbed.

        A piece already stored for the turn is skipped before it is scrubbed:
        the same system prompt and trajectory fields recur on every step.
        """
        recorded_at = _utcnow_iso()
        for digest, text in span.prompt_slots.items():
            if conn.execute(
                "SELECT 1 FROM prompt_slots WHERE turn_key=? AND sha256=?",
                (span.trace_id, digest),
            ).fetchone() is not None:
                continue
            stored = redactor.redact(text)
            conn.execute(
                """INSERT OR IGNORE INTO prompt_slots
                   (turn_key, sha256, channel_id, text_utf8, raw_utf8_bytes,
                    altered, recorded_at, experiment_id)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    span.trace_id,
                    digest,
                    channel_id,
                    stored.encode("utf-8"),
                    len(text.encode("utf-8")),
                    int(stored != text),
                    recorded_at,
                    span.experiment_id,
                ),
            )

    def upsert_turn_row(
        self,
        conn: sqlite3.Connection,
        turn_row: dict[str, Any],
        artifact_rows: list[dict[str, Any]],
        redactor: Redactor,
    ) -> bool:
        """Apply the turn-row lifecycle: INSERT at first emission; one guarded
        status transition to a terminal status; write-once for rows already
        terminal (identical-content retries claim idempotent success).

        Returns False when a conflicting write against a terminal row was
        refused (counted by the caller).
        """
        turn_row = dict(turn_row)
        claim = {
            "experiment_id": turn_row.get("experiment_id"),
            "task_id": turn_row.get("task_id"),
            "attempt": turn_row.get("attempt"),
            "epoch": turn_row.get("claim_epoch"),
            "server_incarnation": turn_row.get("server_incarnation"),
        }
        if turn_row.get("experiment_id") and self._reject_stale_claim_in_txn(
            conn, claim, "turn"
        ):
            return False
        # failure_reason is included because it can embed exception/provider
        # text (e.g. a LiteLLM AuthenticationError body) — the [R20] scenario.
        # task_id is scrubbed (`[XR6]`/`[XR7]`), and it must be scrubbed on BOTH label routes -- here and in mint_conversation_id --
        # and in the container tables, or the copies stop being joinable.
        #
        # `experiment_id` is deliberately NOT in this list. It is a machine-minted
        # opaque id (`exp-<32 hex>`, `[XR1]`) and the join key of every score, and
        # it is stored raw in `experiments`/`experiment_attempts`/
        # `experiment_evidence_runs`. Scrubbing it here and not there is what
        # makes a join silently return nothing -- the same class of defect the
        # scrub-on-both-routes rule above exists to prevent. Every other
        # machine-minted join key in this file (turn_key, trace_id, run_id,
        # artifact_id) is likewise stored as-is.
        for text_col in (
            "user_message",
            "refined_user_message",
            "answer",
            "failure_reason",
            "conversation_summary",
            "conversation_traces",
            "task_id",
            "record_json",
        ):
            if turn_row.get(text_col):
                turn_row[text_col] = redactor.redact(turn_row[text_col])

        existing = conn.execute(
            "SELECT status, record_json FROM turns WHERE turn_key=?",
            (turn_row["turn_key"],),
        ).fetchone()

        if existing is not None and existing["status"] in TERMINAL_TURN_STATUSES:
            if (
                existing["status"] == turn_row["status"]
                and existing["record_json"] == turn_row["record_json"]
            ):
                return True  # idempotent retry
            if turn_row["status"] not in TERMINAL_TURN_STATUSES:
                # A late-arriving pre-terminal emission (e.g. the queued
                # awaiting_user record draining after the terminal sync write)
                # is expected ordering noise, not a violation — ignore it
                # without counting (ruling C8).
                return True
            logger.warning(
                f"Refusing write to terminal turn row {turn_row['turn_key']} "
                f"(stored {existing['status']}, incoming {turn_row['status']}) [R2]"
            )
            return False

        # Ordinal assignment on first insert of a conversation-bound turn.
        if (
            existing is None
            and turn_row.get("conversation_id") is not None
            and turn_row.get("ordinal") is None
        ):
            turn_row["ordinal"] = self._assign_ordinal(
                conn,
                turn_row["channel_id"],
                turn_row["conversation_id"],
                experiment_id=turn_row.get("experiment_id"),
                task_id=turn_row.get("task_id"),
                attempt=turn_row.get("attempt"),
            )

        columns = list(turn_row.keys())
        placeholders = ", ".join("?" for _ in columns)
        update_cols = [c for c in columns if c != "turn_key"]
        if existing is not None:
            # Keep the ordinal assigned at first insert.
            update_cols = [c for c in update_cols if c != "ordinal"]
        assignments = ", ".join(f"{c}=excluded.{c}" for c in update_cols)
        conn.execute(
            f"INSERT INTO turns ({', '.join(columns)}) VALUES ({placeholders}) "
            f"ON CONFLICT(turn_key) DO UPDATE SET {assignments}",
            [turn_row[c] for c in columns],
        )

        if turn_row.get("conversation_id") is not None:
            now = _utcnow_iso()
            conn.execute(
                """UPDATE conversations SET last_turn_at=?, updated_at=?
                   WHERE channel_id=? AND conversation_id=?""",
                (now, now, turn_row["channel_id"], turn_row["conversation_id"]),
            )

        for artifact in artifact_rows:
            artifact_claim = {
                "experiment_id": artifact.get("experiment_id"),
                "task_id": artifact.get("task_id"),
                "attempt": artifact.get("attempt"),
                "epoch": artifact.get("claim_epoch"),
                "server_incarnation": artifact.get("server_incarnation"),
            }
            if artifact.get("experiment_id") and self._reject_stale_claim_in_txn(
                conn, artifact_claim, "artifact"
            ):
                continue
            inline_value = artifact.get("inline_value")
            if isinstance(inline_value, (bytes, bytearray)):
                redacted = redactor.redact(
                    bytes(inline_value).decode("utf-8", errors="replace")
                )
                inline_value = redacted.encode("utf-8")
            conn.execute(
                """INSERT INTO artifacts
                   (artifact_id, turn_key, channel_id, span_id, key, content_type,
                    size_bytes, sha256, inline_value, error, experiment_id,
                    task_id, attempt, claim_epoch, server_incarnation)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(artifact_id) DO NOTHING""",
                (
                    artifact["artifact_id"],
                    artifact["turn_key"],
                    artifact.get("channel_id"),
                    artifact.get("span_id"),
                    artifact["key"],
                    artifact.get("content_type"),
                    artifact.get("size_bytes"),
                    artifact.get("sha256"),
                    inline_value,
                    artifact.get("error"),
                    artifact.get("experiment_id"),
                    artifact.get("task_id"),
                    artifact.get("attempt"),
                    artifact.get("claim_epoch"),
                    artifact.get("server_incarnation"),
                ),
            )
        return True

    def _assign_ordinal(
        self,
        conn: sqlite3.Connection,
        channel_id: str,
        conversation_id: int,
        *,
        experiment_id: Optional[str] = None,
        task_id: Optional[str] = None,
        attempt: Optional[int] = None,
    ) -> int:
        row = conn.execute(
            "SELECT next_ordinal FROM conversations WHERE channel_id=? AND conversation_id=?",
            (channel_id, conversation_id),
        ).fetchone()
        if row is None:
            # Conversation row not minted here (e.g. restored session) —
            # create it so ordinals stay dense from 1.
            # The labels are copied off the turn row being inserted: this row
            # was not minted here (restored session, or a turn whose conversation
            # predates the experiment binding), so the turn is the only carrier.
            #
            # Scrubbed HERE rather than trusting the caller: three routes reach
            # this insert (`upsert_turn_row`'s text loop, which has scrubbed;
            # `reserve_turn_ordinal` from the sink's degraded queue path, which
            # has not; and a direct call), and a value scrubbed on one route and
            # not another is what makes the turns/conversations join silently
            # return nothing. The scrub is idempotent, so doing it again is free.
            conn.execute(
                """INSERT INTO conversations
                   (channel_id, conversation_id, topic, summary, status,
                    next_ordinal, started_at, last_turn_at,
                    experiment_id, task_id, attempt)
                   VALUES (?, ?, NULL, NULL, 'open', 2, ?, NULL, ?, ?, ?)""",
                (
                    channel_id,
                    conversation_id,
                    _utcnow_iso(),
                    experiment_id,
                    self._store_redactor().redact(task_id),
                    None if attempt is None else int(attempt),
                ),
            )
            return 1
        ordinal = int(row["next_ordinal"] or 1)
        conn.execute(
            "UPDATE conversations SET next_ordinal=? WHERE channel_id=? AND conversation_id=?",
            (ordinal + 1, channel_id, conversation_id),
        )
        return ordinal

    def reserve_turn_ordinal(
        self,
        channel_id: str,
        conversation_id: int,
        *,
        experiment_id: Optional[str] = None,
        task_id: Optional[str] = None,
        attempt: Optional[int] = None,
    ) -> Optional[int]:
        """Reserve a turn ordinal in a tiny standalone transaction.

        Used by the sync-first emit's degraded fallback so ordinals stay
        chronological even when the row itself is queued (ruling I6).
        Returns None when the reservation itself cannot be made.
        """
        try:
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                # The labels ride along because `_assign_ordinal` CREATES the
                # conversations row when it is missing: reserving without them
                # would mint an unlabelled attempt conversation on the degraded
                # path, and the UNIQUE index would then refuse the labelled one.
                ordinal = self._assign_ordinal(
                    conn,
                    channel_id,
                    conversation_id,
                    experiment_id=experiment_id,
                    task_id=task_id,
                    attempt=attempt,
                )
                conn.commit()
            return ordinal
        except Exception:
            return None

    # -- consolidation reads (Phase 7; "usable rows" filter per ruling I4) --
    #
    # A turns row exists for every logical turn — cancelled turns, abandoned
    # suspensions, and turns whose history never grew carry a NULL
    # conversation_summary. Conversation-memory consumers must therefore see
    # only rows that correspond to a real conversation-history entry:
    _USABLE_TURN_FILTER = (
        "status IN ('completed','failed') AND conversation_summary IS NOT NULL"
    )

    def count_usable_turns(self, channel_id: str, conversation_id: int) -> int:
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT COUNT(*) FROM turns WHERE channel_id=? AND conversation_id=? "
                f"AND {self._USABLE_TURN_FILTER}",
                (channel_id, conversation_id),
            ).fetchone()
            return int(row[0])

    def get_memory_window(
        self, channel_id: str, conversation_id: int, max_turns: int
    ) -> list[dict[str, Any]]:
        """The newest ``max_turns`` usable turns as canonical memory dicts
        (oldest-first) — the gate-1 [R3] read that replaces the legacy
        ``get_conversation_window``.

        Two keys, not three. The third used to be `feedback`, joined from the
        agent-memory `feedback` table so that whatever a caller had posted to
        `/post_feedback` was replayed into the agent's `dspy.History` on the
        next turn. fix-9eg.16 removed that table and that injection: it was an
        unreviewed free-text channel straight into the model's context, and
        the review notes the Observability loop actually uses are a different
        thing entirely (`human_feedback`, append-only, categorized, never fed
        back into a prompt by this build).
        """
        with self._connect() as conn:
            rows = conn.execute(
                f"""SELECT t.conversation_summary, t.conversation_traces
                    FROM turns t
                    WHERE t.channel_id=? AND t.conversation_id=?
                      AND {self._USABLE_TURN_FILTER}
                    ORDER BY t.ordinal DESC, t.turn_key DESC LIMIT ?""",
                (channel_id, conversation_id, max_turns),
            ).fetchall()
        return [
            {
                "conversation summary": row["conversation_summary"],
                "conversation_traces": row["conversation_traces"],
            }
            for row in reversed(rows)
        ]

    def conversation_summaries(
        self, channel_id: str, conversation_id: int
    ) -> list[dict[str, Any]]:
        """Each usable turn's summary, in order (labeling input)."""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT conversation_summary FROM turns "
                f"WHERE channel_id=? AND conversation_id=? AND {self._USABLE_TURN_FILTER} "
                f"ORDER BY ordinal, turn_key",
                (channel_id, conversation_id),
            ).fetchall()
            return [{"conversation summary": r["conversation_summary"]} for r in rows]

    def conversation_label_state(
        self, channel_id: str, conversation_id: int
    ) -> tuple[str, int]:
        """(stored topic or '', usable turn count) — the lazy-label trigger's
        one read (legacy ``get_conversation_label_state`` parity)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT topic FROM conversations WHERE channel_id=? AND conversation_id=?",
                (channel_id, conversation_id),
            ).fetchone()
        return (
            (row["topic"] or "") if row is not None else "",
            self.count_usable_turns(channel_id, conversation_id),
        )

    def newest_conversation_ids(self, channel_id: str, limit: int = 2) -> list[int]:
        """Newest conversation ids for a channel (restore + step-back)."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT conversation_id FROM conversations WHERE channel_id=? "
                "ORDER BY conversation_id DESC LIMIT ?",
                (channel_id, limit),
            ).fetchall()
            return [int(r[0]) for r in rows]

    def get_last_completed_turn_key(
        self, channel_id: str, conversation_id: int
    ) -> Optional[str]:
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT turn_key FROM turns WHERE channel_id=? AND conversation_id=? "
                f"AND {self._USABLE_TURN_FILTER} ORDER BY ordinal DESC, turn_key DESC LIMIT 1",
                (channel_id, conversation_id),
            ).fetchone()
            return row["turn_key"] if row is not None else None

    def list_conversation_summaries(
        self, channel_id: str, limit: int
    ) -> list[dict[str, Any]]:
        """/conversations projection (ruling C7): only conversations with at
        least one usable turn (no reserved-but-empty phantoms), NULLs
        projected to '', timestamps as ms epoch, ordered by updated_at desc."""
        with self._connect() as conn:
            rows = conn.execute(
                f"""SELECT c.conversation_id, c.topic, c.summary, c.started_at,
                           COALESCE(c.updated_at, c.last_turn_at, c.started_at) AS updated_at
                    FROM conversations c
                    WHERE c.channel_id=? AND EXISTS (
                        SELECT 1 FROM turns t
                        WHERE t.channel_id=c.channel_id
                          AND t.conversation_id=c.conversation_id
                          AND {self._USABLE_TURN_FILTER})
                    ORDER BY updated_at DESC LIMIT ?""",
                (channel_id, limit),
            ).fetchall()
        return [
            {
                "conversation_id": int(r["conversation_id"]),
                "topic": r["topic"] or "",
                "summary": r["summary"] or "",
                "created_at": _iso_to_ms(r["started_at"]),
                "updated_at": _iso_to_ms(r["updated_at"]),
            }
            for r in rows
        ]

    def dump_all_conversations(self, channel_id: str) -> list[dict[str, Any]]:
        """Admin-dump reconstruction of the hydrated legacy shape (ruling C7):
        one object per conversation with its memory turns inlined."""
        dumped = []
        for conv in self.list_conversation_summaries(channel_id, limit=1_000_000):
            conv_id = conv["conversation_id"]
            dumped.append(
                {
                    "channel_id": channel_id,
                    "conversation_id": conv_id,
                    "topic": conv["topic"],
                    "summary": conv["summary"],
                    "created_at": conv["created_at"],
                    "updated_at": conv["updated_at"],
                    "turns": self.get_memory_window(channel_id, conv_id, 1_000_000),
                }
            )
        return dumped

    # `upsert_feedback`, `get_feedback` and `list_feedback` were the whole of
    # the agent-memory feedback table (fix-9eg.16). They were an upsert of one
    # mutable row per turn, read straight back into `dspy.History`; the review
    # loop uses `add_human_feedback` / `list_human_feedback` instead, which
    # append, carry provenance and a category, and are never injected into a
    # prompt. There is no dual read and no compatibility shim.

    def record_train_run(
        self,
        run_id: str,
        workflow_fingerprint: Optional[str],
        started_at: Optional[str],
        completed_at: Optional[str],
        metrics: dict[str, Any],
    ) -> None:
        """Persist one training run's metrics at publication time (Phase 6).

        Credential-scrubbed. `collect_train_metrics` assembles this by reading
        whatever JSON is sitting in `___command_info`, and one of those files
        carries free text: `heldout_evaluation.EscalationScore.failures` records
        the verbatim `utterance` of every case that failed, and
        `metrics_persistence` copies the whole `escalation` block through.
        """
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """INSERT INTO train_runs
                   (run_id, workflow_fingerprint, started_at, completed_at, metrics_json)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(run_id) DO UPDATE SET
                     workflow_fingerprint=excluded.workflow_fingerprint,
                     started_at=excluded.started_at,
                     completed_at=excluded.completed_at,
                     metrics_json=excluded.metrics_json""",
                (
                    run_id,
                    workflow_fingerprint,
                    started_at,
                    completed_at,
                    self._store_redactor().redact(
                        json.dumps(_sanitize_json_value(metrics), ensure_ascii=False)
                    ),
                ),
            )
            conn.commit()

    def set_diagnostic(self, conn: sqlite3.Connection, key: str, value: dict[str, Any]) -> None:
        """Upsert one diagnostics row. Credential-scrubbed.

        The scrub earns its place here more than anywhere else:
        `writer_health.last_error` is `repr(exc)`, and the scenario that
        motivated the redactor in the first place is a LiteLLM
        `AuthenticationError` whose body echoes the key.
        """
        conn.execute(
            """INSERT INTO diagnostics (key, value, updated_at) VALUES (?, ?, ?)
               ON CONFLICT(key) DO UPDATE SET
                 value=excluded.value, updated_at=excluded.updated_at""",
            (
                key,
                self._store_redactor().redact(
                    json.dumps(value, ensure_ascii=False)
                ),
                _utcnow_iso(),
            ),
        )

    # `set_diagnostic_if_absent` used to live here. It was one way of keeping a
    # baseline from clobbering a predecessor's counters, and
    # `merge_writer_health_row` below now does that job properly — for the
    # heartbeat and `close()` too, which is where the clobbering actually
    # happened. Leaving an insert-if-absent beside a merge would be leaving a
    # second answer to a question that has one.

    def merge_writer_health_row(
        self, conn: sqlite3.Connection, incoming: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Persist one writer's counters through the monotone merge.

        The single write path for `writer_health`. `set_diagnostic` replaces,
        which is right for every other diagnostics key and wrong for this one:
        the row outlives the writer that wrote it, so a second writer's zeros
        would erase a first writer's drops and leave `health_delta` subtracting
        from a history that no longer exists.

        Read-modify-write, so it must run inside the caller's `BEGIN IMMEDIATE`:
        every caller here already holds one, and the write lock is what keeps two
        writers from interleaving a read and a write of the same row.

        The row is the incoming writer's own (`writer_health/<incarnation id>`),
        so the floor holds within one incarnation and no writer touches another's.
        """
        key = WRITER_HEALTH_KEY_PREFIX + str(writer_incarnation_id(incoming))
        row = conn.execute(
            "SELECT value FROM diagnostics WHERE key=?", (key,)
        ).fetchone()
        stored: Optional[dict[str, Any]] = None
        if row is not None:
            try:
                stored = json.loads(row[0])
            except Exception:
                stored = None
        merged = merge_writer_health(stored, incoming)
        self.set_diagnostic(conn, key, merged)
        return merged

    def dismiss_writer_warnings(self) -> dict[str, Any]:
        """Clear the banner's writer warning from every saved health row.

        One acknowledgement is written onto each existing row. No new row is
        inserted, and a second dismiss of the same warning does not add one.
        `last_error` is removed. The counters stay, at or above the values
        already stored, so an evidence run's floor does not fall. The banner
        reads `warning_notice`, which subtracts this acknowledgement.
        """
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                "SELECT key, value FROM diagnostics WHERE key GLOB ?",
                (WRITER_HEALTH_KEY_PREFIX + "*",),
            ).fetchall()
            parsed: list[tuple[str, dict[str, Any]]] = []
            for row in rows:
                try:
                    value = json.loads(row["value"])
                except (TypeError, ValueError):
                    continue
                if isinstance(value, dict):
                    parsed.append((str(row["key"]), value))
            baseline = {name: 0 for name in _WARNING_COUNTERS}
            note: Optional[str] = None
            for _key, value in parsed:
                for name in _WARNING_COUNTERS:
                    baseline[name] = max(baseline[name], int(value.get(name) or 0))
                previous = value.get(_ACKNOWLEDGED_WARNING) or {}
                if isinstance(previous, dict):
                    for name in _WARNING_COUNTERS:
                        baseline[name] = max(
                            baseline[name], int(previous.get(name) or 0)
                        )
                    if note is None and previous.get("last_error"):
                        note = str(previous.get("last_error"))
                if value.get("last_error"):
                    note = str(value.get("last_error"))
            folded: Optional[dict[str, Any]] = None
            for _key, value in parsed:
                folded = merge_writer_health(folded, value)
            visible = warning_notice(folded)
            # `baseline` is the fold's max, which is what the banner was showing.
            # Acknowledge that on every row, not each row's own smaller count, or
            # a quieter row's acknowledgement would leave the louder row visible.
            showing = bool(
                visible and any(int(visible.get(name) or 0) for name in _WARNING_COUNTERS)
            )
            acknowledgement = {**baseline, "last_error": note}
            for key, value in parsed:
                value[_ACKNOWLEDGED_WARNING] = acknowledgement
                value["last_error"] = None
                self.set_diagnostic(conn, key, value)
            conn.commit()
        return {"cleared": showing}

    # -- reads (GET /turns, run_chatbot) ---------------------------------

    def list_human_feedback(self, turn_key: str) -> list[dict[str, Any]]:
        """Every recorded review note on one turn, oldest first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM human_feedback WHERE turn_key=? "
                "ORDER BY feedback_id",
                (turn_key,),
            ).fetchall()
        return [human_feedback_row(row) for row in rows]

    def list_task_feedback(
        self, *, experiment_id: str, task_id: str
    ) -> list[dict[str, Any]]:
        """Every review note this store holds about one task.

        "About one task" is deliberately two things ORed together, because a
        comparison comment is about two executions and must be findable from
        either of them:

        - notes anchored to a turn the store records under this
          experiment/task, across every attempt, turn and component; and
        - notes whose FROZEN paired anchor names this experiment/task, which
          is how the winner-versus-candidate remark written on the winner's
          step shows up on the candidate's task page.

        A row satisfying both appears once — it is one row. No component,
        category or attempt filter is applied here: filtering is the caller's
        choice and a default would quietly answer a narrower question. The
        attempt/turn columns come from the turn row, so a reader can group by
        attempt without the anchor having to restate it.

        Ordered by `created_at` then `feedback_id` so that paging is stable.
        """
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT hf.*, t.experiment_id AS turn_experiment_id, "
                "t.task_id AS turn_task_id, t.attempt AS attempt, "
                "t.channel_id AS channel_id "
                "FROM human_feedback hf JOIN turns t ON t.turn_key=hf.turn_key "
                "WHERE (t.experiment_id=? AND t.task_id=?) "
                "   OR (hf.pair_experiment_id=? AND hf.pair_task_id=?) "
                "ORDER BY hf.created_at, hf.feedback_id",
                (experiment_id, task_id, experiment_id, task_id),
            ).fetchall()
        return [human_feedback_row(row) for row in rows]

    def add_human_feedback(self, turn_key: str, *, target_kind: str,
                           span_ids: list[str], target_label: str,
                           provenance: str, comment: str,
                           category: str, subcategory: str,
                           anchors: Any = None) -> dict[str, Any]:
        """Append one categorized review note against recorded evidence.

        The same call for a person typing in the UI and for a coding agent
        posting over HTTP: `provenance` says which, and nothing else differs.
        `category`/`subcategory` are the owner-confirmed enums and are
        required — this build records no new uncategorized comments, and it
        does not read the comment's text to fill them in.

        `anchors` is a validated `feedback.FeedbackAnchors`. It is validated
        by `feedback.record_feedback`, which can see the OTHER store a
        comparison's second side lives in; this method re-checks everything
        that is answerable from here (the turn, its spans, the vocabularies)
        so that a direct caller cannot skip those. When it is omitted, a
        primary-only anchor is built from this store's identity and the turn's
        own recorded scope.

        Returns the stored row, so a caller does not have to re-read to learn
        the identity and timestamp it was given.
        """
        from fastworkflow.observability import feedback as feedback_module

        if not isinstance(turn_key, str) or not turn_key:
            raise ValueError("turn_key is required")
        note = feedback_module.normalize_note(
            target_kind=target_kind,
            span_ids=span_ids,
            target_label=target_label,
            provenance=provenance,
            comment=comment,
            category=category,
            subcategory=subcategory,
        )
        ids = note["span_ids"]
        comment = note["comment"]
        category, subcategory = note["category"], note["subcategory"]
        if anchors is None:
            anchors = self._own_anchor(
                turn_key,
                target_kind=target_kind,
                span_ids=ids,
                target_label=target_label,
            )
        if anchors.primary.turn_key != turn_key:
            raise ValueError("the primary anchor must name the turn being annotated")
        paired = anchors.paired
        feedback_uid = f"fb-{uuid.uuid4().hex}"
        created_at = _utcnow_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute("SELECT 1 FROM turns WHERE turn_key=?", (turn_key,)).fetchone() is None:
                raise ValueError("turn not found")
            recorded = {r[0] for r in conn.execute(
                "SELECT span_id FROM spans WHERE trace_id=?", (turn_key,))}
            if not set(ids).issubset(recorded):
                raise ValueError("feedback spans must belong to the selected turn")
            conn.execute(
                "INSERT INTO human_feedback "
                "(feedback_uid,turn_key,target_kind,span_ids_json,target_label,"
                "comment,provenance,category,subcategory,anchors_json,"
                "pair_experiment_id,pair_task_id,created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (feedback_uid, turn_key, target_kind, json.dumps(ids),
                 self._scrub(target_label), self._scrub(comment), provenance,
                 category, subcategory,
                 # Scrubbed through the same redactor as the columns: the
                 # anchor repeats `target_label` and `ref.label`, and storing
                 # those verbatim put a credential back into the row the
                 # column scrub had just cleaned. Identity keys are untouched.
                 json.dumps(
                     feedback_module.scrubbed_anchor_dict(anchors, self._scrub),
                     ensure_ascii=False,
                 ),
                 paired.ref.experiment_id if paired else None,
                 paired.ref.task_id if paired else None,
                 created_at),
            )
            conn.commit()
        stored = [
            row for row in self.list_human_feedback(turn_key)
            if row.get("feedback_uid") == feedback_uid
        ]
        return stored[0] if stored else {}

    def _own_anchor(self, turn_key: str, *, target_kind: str,
                    span_ids: list[str], target_label: str) -> Any:
        """A primary-only anchor from this store's identity and the turn row.

        The scope is COPIED from the recorded turn rather than asked for, so
        the default path cannot record a claim the evidence does not support.
        """
        from fastworkflow.observability.comparison import ExecutionRef
        from fastworkflow.observability import feedback as feedback_module

        row = self.get_turn(turn_key) or {}
        ref = ExecutionRef(
            store_id=self.store_identity(),
            turn_keys=(turn_key,),
            experiment_id=row.get("experiment_id"),
            task_id=row.get("task_id"),
            attempt=row.get("attempt"),
        )
        return feedback_module.FeedbackAnchors(
            primary=feedback_module.FeedbackTarget(
                ref=ref,
                target_kind=target_kind,
                span_ids=tuple(span_ids),
                target_label=target_label,
            )
        )

    def get_turn(self, turn_key: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM turns WHERE turn_key=?", (turn_key,)
            ).fetchone()
            return dict(row) if row is not None else None

    def get_spans(self, trace_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM spans WHERE trace_id=? ORDER BY start_ns", (trace_id,)
            ).fetchall()
            return [dict(r) for r in rows]

    def spans_for_turns(
        self, turn_keys: Iterable[str]
    ) -> dict[str, list[dict[str, Any]]]:
        """`get_spans` for many turns at once: ``{turn_key: [span row, ...]}``.

        The debug UI stamps every listed turn with things derived from its
        spans (cut-at-limit tallies, cost roll-ups, decision signals). Doing
        that through `get_spans` cost one indexed query per listed turn, so a
        rail refresh of 500 turns paid 500 round trips. This answers
        the same rows for a whole page in a bounded number of queries.

        Rows have exactly `get_spans`'s shape and per-turn order (`start_ns`,
        over ``idx_spans_trace``). Every requested key is present in the
        answer, mapping to ``[]`` when the store holds no spans for it, so a
        caller never has to distinguish "absent" from "no spans"; duplicate
        keys are collapsed and blank ones dropped. Keys are bound in chunks
        well under SQLite's variable limit, so an arbitrarily long list is
        safe.
        """
        keys = list(dict.fromkeys(key for key in turn_keys if key))
        spans_by_turn: dict[str, list[dict[str, Any]]] = {key: [] for key in keys}
        if not keys:
            return spans_by_turn
        with self._connect() as conn:
            for chunk in _chunked(keys):
                placeholders = ",".join("?" * len(chunk))
                rows = conn.execute(
                    f"SELECT * FROM spans WHERE trace_id IN ({placeholders})"
                    " ORDER BY trace_id, start_ns",
                    chunk,
                ).fetchall()
                for row in rows:
                    spans_by_turn[row["trace_id"]].append(dict(row))
        return spans_by_turn

    def iter_spans_for_turn_batches(
        self,
        turn_keys: Iterable[str],
        *,
        batch_size: int = 15,
    ) -> Iterable[tuple[list[str], dict[str, list[dict[str, Any]]]]]:
        """Yield span rows in small turn-key batches on one shared connection.

        Same row shape as `spans_for_turns`, but never materialises more than
        ``batch_size`` turns' spans at once -- needed when a complete scan
        would otherwise hold hundreds of MB of attribute JSON.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        keys = list(dict.fromkeys(key for key in turn_keys if key))
        if not keys:
            return
        with self._connect() as conn:
            for batch in _chunked(keys, batch_size):
                spans_by_turn: dict[str, list[dict[str, Any]]] = {
                    key: [] for key in batch
                }
                placeholders = ",".join("?" * len(batch))
                rows = conn.execute(
                    f"SELECT * FROM spans WHERE trace_id IN ({placeholders}) "
                    "ORDER BY trace_id, start_ns",
                    batch,
                ).fetchall()
                for row in rows:
                    spans_by_turn[row["trace_id"]].append(dict(row))
                yield batch, spans_by_turn

    def span_stats_for_turns(
        self, turn_keys: Iterable[str]
    ) -> dict[str, tuple[int, int]]:
        """Cheap freshness fingerprint per turn: ``{turn_key: (count, max_rowid)}``.

        Used by the derived-turn cache to decide whether a cached markers/stamps
        entry is still valid without reading span attribute JSON. Every requested
        key is present; turns with no spans map to ``(0, 0)``.
        """
        keys = list(dict.fromkeys(key for key in turn_keys if key))
        stats: dict[str, tuple[int, int]] = {key: (0, 0) for key in keys}
        if not keys:
            return stats
        with self._connect() as conn:
            for chunk in _chunked(keys):
                placeholders = ",".join("?" * len(chunk))
                rows = conn.execute(
                    f"SELECT trace_id, COUNT(*), MAX(rowid) FROM spans "
                    f"WHERE trace_id IN ({placeholders}) GROUP BY trace_id",
                    chunk,
                ).fetchall()
                for trace_id, count, max_rowid in rows:
                    stats[str(trace_id)] = (int(count), int(max_rowid or 0))
        return stats

    def existing_conversation_ids(self, channel_id: str, conversation_ids: Iterable[int]) -> set[int]:
        """Which of *conversation_ids* still have a live conversation row for *channel_id* (one query, fix-ayez)."""
        ids = sorted({int(item) for item in conversation_ids})
        if not ids:
            return set()
        marks = ",".join("?" * len(ids))
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT conversation_id FROM conversations WHERE channel_id=? AND conversation_id IN ({marks})",
                [channel_id, *ids],
            ).fetchall()
        return {int(row[0]) for row in rows}

    def list_conversations(
        self, channel_id: Optional[str] = None, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM conversations"
        params: list[Any] = []
        if channel_id is not None:
            query += " WHERE channel_id=?"
            params.append(channel_id)
        query += " ORDER BY COALESCE(last_turn_at, started_at) DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(query, params).fetchall()]

    def list_turns(
        self,
        channel_id: Optional[str] = None,
        conversation_id: Optional[int] = None,
        status: Optional[str] = None,
        success: Optional[bool] = None,
        command_name: Optional[str] = None,
        context: Optional[str] = None,
        experiment_id: Optional[str] = None,
        task_id: Optional[str] = None,
        attempt: Optional[int] = None,
        limit: int = 100,
        offset: int = 0,
        before_turn_key: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Turn rows, newest first, without record_json (fetch one turn for that).

        The experiment filters extend this route rather than getting a parallel
        implementation (`[XR9]`); they ride `idx_turns_experiment`.

        `before_turn_key` is a KEYSET bound: rows strictly after it in this
        route's own `turn_key DESC` order. Paging by `offset` alone is only
        stable against a store nobody is writing to -- a turn recorded between
        two pages shifts every later offset by one, so a live scan can repeat a
        row or skip one entirely, and a count taken across such a scan is wrong
        in a way nothing downstream can detect. A caller that resumes from the
        last key it saw is immune to that, and is also able to walk a dataset
        larger than any one bounded scan (`observability/diagnosis.py`, which is
        why this exists). Combining it with `offset` is allowed and means what
        it says: skip that many rows of the remainder.
        """
        clauses: list[str] = []
        params: list[Any] = []
        if before_turn_key is not None:
            clauses.append("turn_key<?")
            params.append(before_turn_key)
        if channel_id is not None:
            clauses.append("channel_id=?")
            params.append(channel_id)
        if conversation_id is not None:
            clauses.append("conversation_id=?")
            params.append(conversation_id)
        if status is not None:
            clauses.append("status=?")
            params.append(status)
        if success is not None:
            clauses.append("success=?")
            params.append(1 if success else 0)
        if context is not None:
            # Substring match (the debug UI's semantics), parameterized and
            # LIKE-escaped; SQLite LIKE is ASCII-case-insensitive, matching
            # the previous client-side filter.
            escaped = (
                context.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            )
            clauses.append("entry_context LIKE ? ESCAPE '\\'")
            params.append(f"%{escaped}%")
        if command_name is not None:
            clauses.append(
                "turn_key IN (SELECT trace_id FROM spans WHERE command_name=?)"
            )
            params.append(command_name)
        # [DR29]: a DB written before the experiment columns existed must
        # degrade, not raise. The base turn list is the whole point of the debug
        # UI, and a viewer opened on a post-mortem snapshot never migrates it
        # ([R12]), so an unguarded projection would 500 the main view forever
        # with "internal error: OperationalError" and no actionable reason.
        labelled = self.has_feature(FEATURE_EXPERIMENTS_V1)
        if labelled:
            if experiment_id is not None:
                clauses.append("experiment_id=?")
                params.append(experiment_id)
            if task_id is not None:
                clauses.append("task_id=?")
                params.append(task_id)
            if attempt is not None:
                clauses.append("attempt=?")
                params.append(int(attempt))
        elif experiment_id is not None or task_id is not None or attempt is not None:
            # An experiment filter against a DB that records no experiments
            # matches nothing. Returning [] is the honest answer; silently
            # ignoring the filter and returning every turn would be worse than
            # raising.
            return []
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        query = (
            "SELECT turn_key, channel_id, conversation_id, ordinal, user_message, "
            "entry_workflow_name, entry_context, status, success, failure_reason, "
            "answer, started_at, completed_at, suspended_ms"
            + (", experiment_id, task_id, attempt " if labelled else " ")
            + f"FROM turns{where} ORDER BY turn_key DESC LIMIT ? OFFSET ?"
        )
        params.extend([limit, offset])
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(query, params).fetchall()]

    def list_channels(self) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT channel_id FROM turns ORDER BY channel_id"
            ).fetchall()
            return [r[0] for r in rows]

    def get_artifact(self, artifact_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM artifacts WHERE artifact_id=?", (artifact_id,)
            ).fetchone()
            return dict(row) if row is not None else None

    def prompt_as_sent(self, trace_id: str, span_id: str) -> Optional[dict[str, Any]]:
        """The prompt one ``fw.llm.call`` span was sent, rebuilt from its pieces.

        None when the turn has no such span. Otherwise ``available`` says
        whether the span recorded its prompt as pieces at all (a prompt under
        the attribute cap is in ``messages`` whole; a turn recorded before
        this table existed has neither), and the rest is
        ``prompt_slots.rebuild``'s answer.
        """
        with self._connect() as conn:
            row = conn.execute(
                "SELECT attributes FROM spans WHERE span_id=? AND trace_id=?",
                (span_id, trace_id),
            ).fetchone()
            if row is None:
                return None
            try:
                attributes = json.loads(row["attributes"])
            except (TypeError, ValueError):
                attributes = {}
            ref = attributes.get(prompt_slots.REF_ATTRIBUTE) if isinstance(attributes, dict) else None
            if not isinstance(ref, dict):
                return {"available": False, "reason": "this call recorded no prompt pieces"}
            digests = prompt_slots.slot_digests(ref)
            stored: dict[str, str] = {}
            if _has_prompt_slots(conn):
                for chunk in _chunked(digests):
                    marks = ",".join("?" for _ in chunk)
                    for slot in conn.execute(
                        f"SELECT sha256, text_utf8 FROM prompt_slots "
                        f"WHERE turn_key=? AND sha256 IN ({marks})",
                        (trace_id, *chunk),
                    ).fetchall():
                        value = slot["text_utf8"]
                        stored[str(slot["sha256"])] = (
                            bytes(value).decode("utf-8", errors="replace")
                            if isinstance(value, (bytes, memoryview)) else str(value)
                        )
        return {"available": True, **prompt_slots.rebuild(ref, stored)}

    def list_train_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM train_runs ORDER BY COALESCE(completed_at, started_at) DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_train_run(self, run_id: str) -> Optional[dict[str, Any]]:
        """One training run by its primary key, however old it is.

        Separate from `list_train_runs` rather than derived from it, because
        the list is a bounded newest-first window and a run older than that
        window is still a run that exists. Reading a detail out of the list
        would make "was this training run recorded?" depend on how many have
        been recorded since, which is a 404 about the reader's paging rather
        than about the evidence (`fix-9eg.2`).
        """
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM train_runs WHERE run_id=?", (run_id,)
            ).fetchone()
            return dict(row) if row is not None else None

    def writer_health_rows(self) -> list[dict[str, Any]]:
        """Every writer incarnation's health row, least recently updated first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT value, updated_at FROM diagnostics WHERE key GLOB ? "
                "ORDER BY updated_at",
                (WRITER_HEALTH_KEY_PREFIX + "*",),
            ).fetchall()
        return [
            {**json.loads(row["value"]), "updated_at": row["updated_at"]}
            for row in rows
        ]

    def writer_health(
        self, incarnation_id: Optional[str] = None
    ) -> Optional[dict[str, Any]]:
        """One incarnation's row, or with no id every row folded into one floor.

        The fold runs `merge_writer_health` in update order, so a store with one
        writer at a time reads exactly as the single row it used to keep.
        """
        health: Optional[dict[str, Any]] = None
        for row in self.writer_health_rows():
            if incarnation_id is None or writer_incarnation_id(row) == incarnation_id:
                health = {**merge_writer_health(health, row), "updated_at": row["updated_at"]}
        return health

    # -- the experiment container (`fix-bn1`, experiment_container_design.md) --
    #
    # Every text column of `experiments`, `experiment_attempts` and
    # `experiment_evidence_runs` is credential-scrubbed (`[XR6]`). These rows
    # are the record of whether the evidence may be used at all -- an
    # `EvidenceRun`'s valid/problems, an attempt's outcome, an experiment's
    # declaration. The residual risk -- an operator pasting a credential into
    # `notes`, an exception repr inside `record_json.problems` -- is exactly
    # what the scrub catches.

    _EXPERIMENT_STATUSES = frozenset(
        {
            "running",
            "capture_complete",
            "awaiting_evaluation",
            "complete",
            "invalid",
        }
    )
    _EXECUTION_STATUSES = frozenset(
        {"completed", "failed", "cancelled", "abandoned"}
    )
    _ATTEMPT_OUTCOMES = frozenset({"pass", "fail", "error", "incomplete"})
    _INVALID_REASONS = frozenset(
        {
            "attempt_shortfall",
            "evidence_run_invalid",
            "turns_erased",
            "never_completed",
            "operator",
            "stale_claim_records",
        }
    )

    def _scrub(self, value: Any) -> Any:
        """Credential-scrub one experiment-surface value. Falsy passes through."""
        return self._store_redactor().redact(value)

    @staticmethod
    def _normalize_benchmark_pin(
        benchmark_id: Optional[str],
        benchmark_version: Optional[str],
        benchmark_digest_sha256: Optional[str],
    ) -> tuple[Optional[str], Optional[str], Optional[str]]:
        """Return a scrubbed all-or-none benchmark pin triple."""

        def _clean(value: Optional[str]) -> Optional[str]:
            if value is None:
                return None
            text = str(value).strip()
            return text or None

        normalized = (
            _clean(benchmark_id),
            _clean(benchmark_version),
            _clean(benchmark_digest_sha256),
        )
        provided = [field is not None for field in normalized]
        if any(provided) and not all(provided):
            raise ValueError(
                "benchmark_id, benchmark_version, and benchmark_digest_sha256 "
                "must all be provided together"
            )
        return normalized

    @staticmethod
    def _experiment_benchmark_pin(
        experiment: dict[str, Any],
    ) -> Optional[tuple[str, str, str]]:
        """Return the stored benchmark pin, or None when the row is unpinned."""

        pin = (
            experiment.get("benchmark_id"),
            experiment.get("benchmark_version"),
            experiment.get("benchmark_digest_sha256"),
        )
        if all(field is None for field in pin):
            return None
        return pin  # type: ignore[return-value]

    def create_experiment(
        self,
        experiment_id: str,
        description: str,
        *,
        declared_tasks: int,
        declared_attempts: int,
        required_evidence_segments: int = 0,
        arm: Optional[str] = None,
        baseline_experiment_id: Optional[str] = None,
        workflow_name: Optional[str] = None,
        benchmark_id: Optional[str] = None,
        benchmark_version: Optional[str] = None,
        benchmark_digest_sha256: Optional[str] = None,
        join_comparison_group: bool = True,
        declarations: Optional[Iterable[tuple[str, int, str]]] = None,
        user_simulator: bool = False,
    ) -> None:
        """Pre-register an experiment. Written BEFORE any task runs.

        `user_simulator` records that a user simulator drives every run: it
        turns the task prompt into its own utterances, so a run's first message
        is not the prompt (`fix-va9v`). Set at creation and write-once: a
        resume that disagrees with the stored value is refused.

        `declarations`, when given, is the exact attempt plan
        (`declare_experiment_attempts`), written in the same transaction so a
        refused plan leaves the experiments row as it was (`fix-lr1z`).

        `declared_tasks` and `declared_attempts` are required and positive: they
        are the denominator every score is computed against (`[XR14]`), and a
        score computed over surviving rows instead is the exact failure
        `EvidenceRun` exists to prevent one layer down.

        Re-creating an existing experiment is how a resume re-attaches. The
        `DO UPDATE` set deliberately excludes `status`, `invalid_reason` and
        `invalid_detail`: a resume must not be able to launder an `invalid`
        verdict back to `running`.

        `join_comparison_group` records the experiment in its comparison group
        (one per benchmark version, `fix-873a`) in the same transaction. Joining
        sets no winner. That write lands in this DB's control tables
        (`control.py`), which sealed copies never carry: evidence is what
        happened, a winner is a judgement about it. Joining is idempotent, so
        the resume path above re-joins without disturbing anything.
        """
        if not experiment_id:
            raise ValueError("experiment_id is required")
        if not isinstance(description, str):
            # Optional free text, not a name: empty is a run whose author wrote
            # nothing, which is not an error.
            raise ValueError("description must be text")
        declared_tasks = int(declared_tasks)
        declared_attempts = int(declared_attempts)
        required_evidence_segments = int(required_evidence_segments)
        if declared_tasks <= 0 or declared_attempts <= 0:
            raise ValueError(
                "declared_tasks and declared_attempts must both be positive: "
                "they are the denominator, and a score over an undeclared "
                "denominator is computed over whatever survived"
            )
        if required_evidence_segments < 0:
            raise ValueError("required_evidence_segments cannot be negative")
        try:
            benchmark_id, benchmark_version, benchmark_digest_sha256 = (
                self._normalize_benchmark_pin(
                    benchmark_id, benchmark_version, benchmark_digest_sha256
                )
            )
        except ValueError as exc:
            raise PartialBenchmarkPin(experiment_id) from exc
        if benchmark_id is None:
            raise MissingBenchmarkPin(experiment_id)
        benchmark_id = self._scrub(benchmark_id)
        benchmark_version = self._scrub(benchmark_version)
        benchmark_digest_sha256 = self._scrub(benchmark_digest_sha256)
        user_simulator = bool(user_simulator)
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                """SELECT status, benchmark_id, benchmark_version,
                          benchmark_digest_sha256, user_simulator
                     FROM experiments WHERE experiment_id=?""",
                (experiment_id,),
            ).fetchone()
            if existing is not None and bool(existing["user_simulator"]) != user_simulator:
                conn.rollback()
                raise ValueError(
                    f"experiment {experiment_id!r} was created with "
                    f"user_simulator={bool(existing['user_simulator'])}; it is "
                    "set once, at creation"
                )
            if existing is not None and benchmark_id is not None:
                stored_pin = (
                    existing["benchmark_id"],
                    existing["benchmark_version"],
                    existing["benchmark_digest_sha256"],
                )
                incoming_pin = (
                    benchmark_id,
                    benchmark_version,
                    benchmark_digest_sha256,
                )
                if all(field is not None for field in stored_pin):
                    if stored_pin != incoming_pin:
                        conn.rollback()
                        raise BenchmarkPinIsWriteOnce(experiment_id)
            conn.execute(
                """INSERT INTO experiments
                   (experiment_id, description, notes, arm,
                    baseline_experiment_id, status, invalid_reason,
                    invalid_detail, declared_tasks, declared_attempts,
                    required_evidence_segments, benchmark_id, benchmark_version,
                    benchmark_digest_sha256, workflow_name, user_simulator,
                    created_at, completed_at)
                   VALUES (?, ?, NULL, ?, ?, 'running', NULL, NULL,
                           ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                   ON CONFLICT(experiment_id) DO UPDATE SET
                     description=excluded.description,
                     arm=excluded.arm,
                     baseline_experiment_id=excluded.baseline_experiment_id,
                     -- The denominator is rewritable only while the experiment
                     -- is still running. Once it is complete or invalid, its
                     -- score has been computed against the declaration, and
                     -- changing the declaration afterwards silently restates
                     -- every number already reported from it -- the same
                     -- after-the-fact rewrite the write-once benchmark pin
                     -- below exists to prevent, one field over.
                     declared_tasks=CASE WHEN experiments.status='running'
                       THEN excluded.declared_tasks ELSE experiments.declared_tasks END,
                     declared_attempts=CASE WHEN experiments.status='running'
                       THEN excluded.declared_attempts ELSE experiments.declared_attempts END,
                     required_evidence_segments=CASE
                       WHEN experiments.status='running'
                       THEN excluded.required_evidence_segments
                       ELSE experiments.required_evidence_segments END,
                     -- Write-once pin: a stored pin wins (the guard above has
                     -- already rejected a differing incoming one); an unpinned
                     -- row takes the incoming pin instead of dropping it.
                     benchmark_id=COALESCE(experiments.benchmark_id,
                                           excluded.benchmark_id),
                     benchmark_version=COALESCE(experiments.benchmark_version,
                                                excluded.benchmark_version),
                     benchmark_digest_sha256=COALESCE(
                       experiments.benchmark_digest_sha256,
                       excluded.benchmark_digest_sha256),
                     workflow_name=excluded.workflow_name""",
                (
                    experiment_id,
                    self._scrub(description),
                    self._scrub(arm),
                    baseline_experiment_id,
                    declared_tasks,
                    declared_attempts,
                    required_evidence_segments,
                    benchmark_id,
                    benchmark_version,
                    benchmark_digest_sha256,
                    self._scrub(workflow_name),
                    int(user_simulator),
                    _utcnow_iso(),
                ),
            )
            if declarations is not None:
                self._declare_attempts_in_txn(conn, experiment_id, declarations)
            if join_comparison_group:
                # Inline: `selection` imports this module.
                from fastworkflow.observability import selection as selection_module

                created = conn.execute(
                    "SELECT * FROM experiments WHERE experiment_id=?", (experiment_id,)
                ).fetchone()
                selection_module.SelectionControlStore(self).join_in_txn(
                    conn, experiment_id, dict(created)
                )
            conn.commit()

    def declare_experiment_attempts(
        self,
        experiment_id: str,
        declarations: Iterable[tuple[str, int, str]],
    ) -> None:
        """Persist one immutable, exact attempt plan before execution starts."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._declare_attempts_in_txn(conn, experiment_id, declarations)
            conn.commit()

    def _declare_attempts_in_txn(
        self,
        conn: sqlite3.Connection,
        experiment_id: str,
        declarations: Iterable[tuple[str, int, str]],
    ) -> None:
        """The plan write, inside the caller's `BEGIN IMMEDIATE`; a refusal
        raises and the caller's connection rolls the whole transaction back."""
        normalized = {
            (self._scrub(task_id), int(native_attempt), self._scrub(source_key))
            for task_id, native_attempt, source_key in declarations
        }
        if not normalized:
            raise ValueError("an experiment attempt declaration cannot be empty")
        if any(
            not task_id or native_attempt <= 0 or not source_key
            for task_id, native_attempt, source_key in normalized
        ):
            raise ValueError(
                "each declaration requires task_id, positive native_attempt, "
                "and source_key"
            )
        attempt_identities = {
            (task_id, native_attempt)
            for task_id, native_attempt, _ in normalized
        }
        if len(attempt_identities) != len(normalized):
            raise ValueError(
                "each task_id/native_attempt pair must have exactly one source_key"
            )
        experiment = conn.execute(
            """SELECT status, declared_tasks, declared_attempts
                 FROM experiments WHERE experiment_id=?""",
            (experiment_id,),
        ).fetchone()
        if experiment is None:
            raise ExperimentNotFound(experiment_id)
        if experiment["status"] != "running":
            raise ExperimentIsClosed(experiment_id, experiment["status"])
        if conn.execute(
            "SELECT 1 FROM experiment_attempts WHERE experiment_id=? LIMIT 1",
            (experiment_id,),
        ).fetchone():
            raise ExperimentDeclarationConflict(
                f"experiment {experiment_id!r} has already started"
            )
        expected_rows = (
            int(experiment["declared_tasks"])
            * int(experiment["declared_attempts"])
        )
        task_counts: dict[str, int] = {}
        for task_id, _, _ in normalized:
            task_counts[task_id] = task_counts.get(task_id, 0) + 1
        if (
            len(normalized) != expected_rows
            or len(task_counts) != int(experiment["declared_tasks"])
            or set(task_counts.values())
            != {int(experiment["declared_attempts"])}
        ):
            raise ValueError(
                "exact declarations do not match the declared task/attempt "
                "display summaries"
            )
        stored = {
            (row["task_id"], int(row["native_attempt"]), row["source_key"])
            for row in conn.execute(
                """SELECT task_id, native_attempt, source_key
                     FROM experiment_attempt_declarations
                    WHERE experiment_id=?""",
                (experiment_id,),
            ).fetchall()
        }
        if stored:
            if stored == normalized:
                return
            raise ExperimentDeclarationConflict(
                f"experiment {experiment_id!r} already has a different "
                "immutable attempt declaration"
            )
        now = _utcnow_iso()
        conn.executemany(
            """INSERT INTO experiment_attempt_declarations
               (experiment_id, task_id, native_attempt, source_key, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            [
                (experiment_id, task_id, native_attempt, source_key, now)
                for task_id, native_attempt, source_key in sorted(normalized)
            ],
        )

    def register_attempt(
        self,
        experiment_id: str,
        task_id: str,
        native_attempt: int,
        source_key: str,
        channel_id: str,
        *,
        ttl_seconds: float = 300.0,
        recovery: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Issue a one-use bootstrap. Only its SHA-256 digest is persisted.

        Replacing a claimed registration requires both an expired lease and
        affirmative recovery evidence. Expiry alone is only a candidate signal:
        it does not prove the previous process stopped producing side effects.
        """
        if not all((experiment_id, task_id, source_key, channel_id)):
            raise ValueError("attempt identity and channel_id are required")
        native_attempt = int(native_attempt)
        ttl_seconds = float(ttl_seconds)
        if native_attempt <= 0 or ttl_seconds <= 0:
            raise ValueError("native_attempt and ttl_seconds must be positive")
        secret = uuid.uuid4().hex + uuid.uuid4().hex
        registration_id = f"reg-{uuid.uuid4().hex}"
        secret_hash = hashlib.sha256(secret.encode("utf-8")).hexdigest()
        now = time.time()
        task_id = self._scrub(task_id)
        source_key = self._scrub(source_key)
        channel_id = self._scrub(channel_id)
        recovery_json = (
            None
            if recovery is None
            else self._scrub(
                json.dumps(_sanitize_json_value(recovery), sort_keys=True)
            )
        )
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            declared = conn.execute(
                """SELECT 1 FROM experiment_attempt_declarations
                    WHERE experiment_id=? AND task_id=?
                      AND native_attempt=? AND source_key=?""",
                (experiment_id, task_id, native_attempt, source_key),
            ).fetchone()
            if declared is None:
                conn.rollback()
                raise UndeclaredExperimentAttempt(
                    f"attempt {experiment_id}/{task_id}/{native_attempt} with "
                    f"source_key {source_key!r} was not declared"
                )
            existing = conn.execute(
                """SELECT state, expires_at, lease_expires_at
                     FROM experiment_attempt_claims
                    WHERE experiment_id=? AND task_id=? AND native_attempt=?""",
                (experiment_id, task_id, native_attempt),
            ).fetchone()
            if existing is not None and existing["state"] == "claimed":
                lease_expired = (
                    existing["lease_expires_at"] is not None
                    and float(existing["lease_expires_at"]) <= now
                )
                process_dead = bool((recovery or {}).get("owned_process_dead"))
                explicit_fence = bool((recovery or {}).get("explicit_fence"))
                reconciled = bool((recovery or {}).get("reconciled"))
                if not lease_expired or not (
                    process_dead or (explicit_fence and reconciled)
                ):
                    conn.rollback()
                    raise AttemptClaimError(
                        "replacement bootstrap requires an expired lease plus "
                        "proof the owned process is dead, or an explicit fence "
                        "with reconciliation"
                    )
            elif (
                existing is not None
                and existing["state"] == "pending"
                and float(existing["expires_at"]) > now
            ):
                conn.rollback()
                raise AttemptClaimError("an unexpired bootstrap is already pending")
            if existing is None:
                conn.execute(
                    """INSERT INTO experiment_attempt_claims
                       (registration_id, experiment_id, task_id, native_attempt,
                        source_key, channel_id, secret_hash, expires_at, state,
                        epoch, recovery_json, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', 0, ?, ?)""",
                    (
                        registration_id,
                        experiment_id,
                        task_id,
                        native_attempt,
                        source_key,
                        channel_id,
                        secret_hash,
                        now + ttl_seconds,
                        recovery_json,
                        _utcnow_iso(),
                    ),
                )
            else:
                conn.execute(
                    """UPDATE experiment_attempt_claims
                          SET registration_id=?, source_key=?, channel_id=?,
                              secret_hash=?, expires_at=?, state='pending',
                              server_incarnation=NULL, lease_expires_at=NULL,
                              conversation_id=NULL, recovery_json=?,
                              created_at=?, claimed_at=NULL
                        WHERE experiment_id=? AND task_id=? AND native_attempt=?""",
                    (
                        registration_id,
                        source_key,
                        channel_id,
                        secret_hash,
                        now + ttl_seconds,
                        recovery_json,
                        _utcnow_iso(),
                        experiment_id,
                        task_id,
                        native_attempt,
                    ),
                )
            conn.commit()
        return {
            "registration_id": registration_id,
            "secret": secret,
            "channel_id": channel_id,
            "expires_at": now + ttl_seconds,
        }

    def claim_attempt(
        self,
        bootstrap: dict[str, Any],
        *,
        channel_id: str,
        server_incarnation: str,
        lease_seconds: float = 300.0,
        runtime_snapshot: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        """Consume a bootstrap and reserve its labelled conversation atomically.

        ``runtime_snapshot`` is the claiming server's credential-free
        ``runtime_readiness_snapshot``, stored verbatim as JSON on the attempt
        row so the record says which configuration served it. None is stored
        as NULL: an attempt whose server could not be described is a real
        state and must not be dressed up as a described one. A re-claim (a new
        binding) replaces the stamp, because the stamp belongs to the binding,
        not to the attempt's first server.
        """
        registration_id = str(bootstrap.get("registration_id") or "")
        secret = str(bootstrap.get("secret") or "")
        if not registration_id or not secret or not channel_id or not server_incarnation:
            raise AttemptClaimError(
                "registration_id, secret, channel_id and server_incarnation are required"
            )
        runtime_snapshot_json = (
            None
            if runtime_snapshot is None
            else self._scrub(
                json.dumps(
                    _sanitize_json_value(dict(runtime_snapshot)),
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
        )
        now = time.time()
        incoming_hash = hashlib.sha256(secret.encode("utf-8")).hexdigest()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """SELECT * FROM experiment_attempt_claims
                    WHERE registration_id=?""",
                (registration_id,),
            ).fetchone()
            if row is None:
                conn.rollback()
                raise AttemptClaimError("unknown attempt registration")
            if row["state"] != "pending" or row["secret_hash"] is None:
                conn.rollback()
                raise AttemptClaimError("attempt bootstrap was already consumed")
            if float(row["expires_at"]) <= now:
                conn.rollback()
                raise AttemptClaimError("attempt bootstrap expired")
            if row["channel_id"] != self._scrub(channel_id):
                conn.rollback()
                raise AttemptClaimError("attempt bootstrap channel mismatch")
            if not hmac.compare_digest(row["secret_hash"], incoming_hash):
                conn.rollback()
                raise AttemptClaimError("attempt bootstrap secret mismatch")
            declared = conn.execute(
                """SELECT 1 FROM experiment_attempt_declarations
                    WHERE experiment_id=? AND task_id=?
                      AND native_attempt=? AND source_key=?""",
                (
                    row["experiment_id"],
                    row["task_id"],
                    row["native_attempt"],
                    row["source_key"],
                ),
            ).fetchone()
            if declared is None:
                conn.rollback()
                raise UndeclaredExperimentAttempt("attempt declaration no longer matches")
            epoch = int(row["epoch"]) + 1
            reserved = conn.execute(
                """SELECT conversation_id FROM conversations
                    WHERE experiment_id=? AND task_id=? AND attempt=?""",
                (
                    row["experiment_id"],
                    row["task_id"],
                    row["native_attempt"],
                ),
            ).fetchone()
            conversation_id = (
                int(reserved["conversation_id"])
                if reserved is not None
                else self._mint_conversation_id_in_txn(
                    conn,
                    row["channel_id"],
                    experiment_id=row["experiment_id"],
                    task_id=row["task_id"],
                    attempt=int(row["native_attempt"]),
                )
            )
            experiment = conn.execute(
                "SELECT status FROM experiments WHERE experiment_id=?",
                (row["experiment_id"],),
            ).fetchone()
            if experiment is None or experiment["status"] != "running":
                conn.rollback()
                if experiment is None:
                    raise ExperimentNotFound(row["experiment_id"])
                raise ExperimentIsClosed(
                    row["experiment_id"], experiment["status"]
                )
            conn.execute(
                """INSERT INTO experiment_attempts
                   (experiment_id, task_id, attempt, channel_id, conversation_id,
                    outcome, outcome_source, reward, restarts, started_at,
                    execution_status, execution_finished_at, finished_at,
                    detail_json, source_attempt_json, source_key,
                    runtime_snapshot_json)
                   VALUES (?, ?, ?, ?, ?, NULL, NULL, NULL, 0, ?,
                           NULL, NULL, NULL, NULL, NULL, ?, ?)
                   ON CONFLICT(experiment_id, task_id, attempt) DO UPDATE SET
                     channel_id=excluded.channel_id,
                     conversation_id=excluded.conversation_id,
                     source_key=excluded.source_key,
                     runtime_snapshot_json=excluded.runtime_snapshot_json""",
                (
                    row["experiment_id"],
                    row["task_id"],
                    row["native_attempt"],
                    row["channel_id"],
                    conversation_id,
                    _utcnow_iso(),
                    row["source_key"],
                    runtime_snapshot_json,
                ),
            )
            updated = conn.execute(
                """UPDATE experiment_attempt_claims
                      SET state='claimed', epoch=?, server_incarnation=?,
                          lease_expires_at=?, conversation_id=?,
                          secret_hash=NULL, claimed_at=?
                    WHERE registration_id=? AND state='pending'
                      AND secret_hash=?""",
                (
                    epoch,
                    server_incarnation,
                    now + float(lease_seconds),
                    conversation_id,
                    _utcnow_iso(),
                    registration_id,
                    row["secret_hash"],
                ),
            )
            if updated.rowcount != 1:
                conn.rollback()
                raise AttemptClaimError("attempt claim lost its compare-and-swap")
            conn.commit()
        return {
            "registration_id": registration_id,
            "experiment_id": row["experiment_id"],
            "task_id": row["task_id"],
            "attempt": int(row["native_attempt"]),
            "source_key": row["source_key"],
            "channel_id": row["channel_id"],
            "conversation_id": conversation_id,
            "epoch": epoch,
            "server_incarnation": server_incarnation,
        }

    def validate_attempt_claim(self, claim: dict[str, Any]) -> None:
        """Fail if a live caller no longer owns the registered attempt."""
        with self._connect() as conn:
            if not self._claim_is_current_in_txn(conn, claim):
                raise StaleExperimentClaim(
                    f"attempt claim epoch {claim.get('epoch')!r} is stale"
                )

    @staticmethod
    def _claim_is_current_in_txn(
        conn: sqlite3.Connection, claim: dict[str, Any]
    ) -> bool:
        if not claim or claim.get("experiment_id") is None:
            return True
        # Internal/in-process experiment producers remain compatible. A
        # registered external record always carries both fields.
        if claim.get("epoch") is None and claim.get("server_incarnation") is None:
            registered = conn.execute(
                """SELECT 1 FROM experiment_attempt_claims
                    WHERE experiment_id=? LIMIT 1""",
                (claim.get("experiment_id"),),
            ).fetchone()
            return registered is None
        if claim.get("epoch") is None or claim.get("server_incarnation") is None:
            return False
        row = conn.execute(
            """SELECT epoch, server_incarnation, state
                 FROM experiment_attempt_claims
                WHERE experiment_id=? AND task_id=? AND native_attempt=?""",
            (
                claim.get("experiment_id"),
                claim.get("task_id"),
                claim.get("attempt"),
            ),
        ).fetchone()
        return bool(
            row is not None
            and row["state"] == "claimed"
            and int(row["epoch"]) == int(claim.get("epoch") or -1)
            and row["server_incarnation"] == claim.get("server_incarnation")
        )

    def _reject_stale_claim_in_txn(
        self, conn: sqlite3.Connection, claim: dict[str, Any], record_kind: str
    ) -> bool:
        if self._claim_is_current_in_txn(conn, claim):
            return False
        row = conn.execute(
            "SELECT value FROM diagnostics WHERE key='stale_claim_records'"
        ).fetchone()
        try:
            previous = json.loads(row["value"]) if row is not None else {}
        except (TypeError, ValueError):
            previous = {}
        count = int(previous.get("count") or 0) + 1
        self.set_diagnostic(
            conn,
            "stale_claim_records",
            {
                "count": count,
                "invalidating": True,
                "last_record_kind": record_kind,
                "experiment_id": claim.get("experiment_id"),
                "epoch": claim.get("epoch"),
            },
        )
        experiment_id = claim.get("experiment_id")
        if experiment_id:
            self.invalidate_experiments_in_txn(
                conn,
                [experiment_id],
                "stale_claim_records",
                f"rejected stale {record_kind} from epoch {claim.get('epoch')}",
            )
        return True

    def update_experiment_notes(self, experiment_id: str, notes: Optional[str]) -> None:
        """Freely editable, like `description` and unlike the write-once pin."""
        self._update_experiment(
            "UPDATE experiments SET notes=? WHERE experiment_id=?",
            (self._scrub(notes), experiment_id),
            experiment_id,
        )

    def _update_experiment(
        self, sql: str, params: tuple, experiment_id: str
    ) -> None:
        """Run an experiment UPDATE, raising when it matches no row.

        A 0-row update means the container is gone -- `clear_conversations` is
        an HTTP-triggered whole-DB erase and can land mid-run. Failing the
        harness loudly beats accumulating turns labelled against a container
        that no longer exists (`[XR15]`).
        """
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.execute(sql, params)
            if cursor.rowcount == 0:
                conn.rollback()
                raise ExperimentNotFound(experiment_id)
            conn.commit()

    def record_evidence_segment(
        self,
        experiment_id: str,
        seq: int,
        evidence_run_id: str,
        record: dict[str, Any],
        *,
        claim: Optional[dict[str, Any]] = None,
    ) -> None:
        """Record one `evidence_run()` segment (`[XR1]`).

        One row per segment rather than an appended JSON array, because
        appending to a column is a read-modify-write and `[XR20]` forbids that.
        Here each segment is an independent INSERT and `valid` is a queryable
        column.

        `record` is the WHOLE `EvidenceRun.as_record()`, not its `observability`
        sub-dict: the sub-dict alone carries neither the run id, nor `valid`,
        nor `problems`, nor the archive digest.
        """
        payload = json.dumps(_sanitize_json_value(record), ensure_ascii=False)
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if claim and self._reject_stale_claim_in_txn(
                conn, claim, "derived_record"
            ):
                conn.commit()
                raise StaleExperimentClaim(
                    f"attempt claim epoch {claim.get('epoch')!r} is stale"
                )
            experiment = conn.execute(
                "SELECT status FROM experiments WHERE experiment_id=?",
                (experiment_id,),
            ).fetchone()
            if experiment is None:
                conn.rollback()
                raise ExperimentNotFound(experiment_id)
            if experiment["status"] in {"complete", "capture_complete", "invalid"}:
                conn.rollback()
                raise ExperimentIsClosed(experiment_id, experiment["status"])
            conn.execute(
                """INSERT INTO experiment_evidence_runs
                   (experiment_id, seq, evidence_run_id, valid, started_at,
                    completed_at, record_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(experiment_id, seq) DO UPDATE SET
                     evidence_run_id=excluded.evidence_run_id,
                     -- Monotone in invalidity, like `status <> 'invalid'` one
                     -- table over: once a segment has reported that evidence
                     -- was lost, re-writing that seq must not be able to erase
                     -- the report. Every other invalidity in this container is
                     -- terminal or write-once, and a rewritable one is a
                     -- verdict that can be revised after seeing the outcome.
                     valid=CASE WHEN experiment_evidence_runs.valid = 0
                                THEN 0 ELSE excluded.valid END,
                     started_at=excluded.started_at,
                     completed_at=excluded.completed_at,
                     record_json=excluded.record_json""",
                (
                    experiment_id,
                    int(seq),
                    evidence_run_id,
                    1 if record.get("valid") else 0,
                    record.get("started_at"),
                    record.get("completed_at"),
                    self._scrub(payload),
                ),
            )
            conn.commit()

    def begin_workspace_seal(self, experiment_id: str) -> str:
        """Stamp the terminal status a seal is about to freeze.

        Runs BEFORE `archive_to`, and it has to. The archive is a byte-immutable
        snapshot: whatever the source row says at the instant of the snapshot is
        what the archived copy says forever, and the archived copy is the one a
        reader opens. Stamping `complete` afterwards — as the seal used to —
        left every sealed archive reporting `capture_complete` about an
        experiment presented as sealed.

        `evidence_sealed_at` is stamped here too, which is what makes the two
        halves of a seal distinguishable afterwards without a new column: a row
        with a seal timestamp and no `workspace_archive_sha256` is a seal whose
        archive never landed, and `experiment_scores` refuses to report on it.

        Idempotent for a retry (`complete` with no digest re-enters), refused
        once a digest exists, and never reached from `invalid` — that verdict
        stays terminal here as everywhere.
        """
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """SELECT status, workspace_archive_sha256
                     FROM experiments WHERE experiment_id=?""",
                (experiment_id,),
            ).fetchone()
            if row is None:
                conn.rollback()
                raise ExperimentNotFound(experiment_id)
            if row["status"] == "invalid":
                conn.rollback()
                raise ExperimentIsClosed(experiment_id, "invalid")
            if row["workspace_archive_sha256"]:
                conn.rollback()
                raise AttemptValueConflict(
                    f"experiment {experiment_id!r} already names an archived "
                    "workspace"
                )
            if row["status"] not in {"capture_complete", "complete"}:
                conn.rollback()
                raise ValueError(
                    f"experiment {experiment_id!r} is {row['status']!r}; "
                    "only capture_complete evidence can be archived"
                )
            conn.execute(
                """UPDATE experiments
                      SET status='complete',
                          evidence_sealed_at=COALESCE(evidence_sealed_at, ?)
                    WHERE experiment_id=? AND status <> 'invalid'""",
                (_utcnow_iso(), experiment_id),
            )
            conn.commit()
        return "complete"

    def record_workspace_archive(
        self,
        experiment_id: str,
        *,
        sha256: str,
        store_identity: str,
        path: str,
        size_bytes: int,
    ) -> str:
        """Attach the sole sealed-evidence handle to an already-promoted run.

        The archive is created first. This write intentionally happens only
        afterwards, so the helper can prove that snapshotting did not modify
        the source DB or its committed WAL — and because a file cannot contain
        its own digest, which is why the digest lives on the source row while
        the STATUS lives in the archive too (`begin_workspace_seal`).

        The same transaction records the archive in `sealed_archives`, the
        only writer of that table, which is how `SelectionControlStore.store_for`
        finds a sealed member without trusting any caller-supplied path.
        """
        if not re.fullmatch(r"[0-9a-f]{64}", sha256 or ""):
            raise ValueError("sha256 must be a lowercase 64-character digest")
        if not store_identity:
            raise ValueError("store_identity is required")
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """SELECT status, workspace_archive_sha256,
                          workspace_store_identity
                     FROM experiments WHERE experiment_id=?""",
                (experiment_id,),
            ).fetchone()
            if row is None:
                conn.rollback()
                raise ExperimentNotFound(experiment_id)
            if row["status"] == "invalid":
                conn.rollback()
                raise ExperimentIsClosed(experiment_id, "invalid")
            if row["status"] not in {"capture_complete", "complete"}:
                conn.rollback()
                raise ValueError(
                    f"experiment {experiment_id!r} is {row['status']!r}; "
                    "only capture_complete evidence can be archived"
                )
            stored_handle = (
                row["workspace_archive_sha256"],
                row["workspace_store_identity"],
            )
            incoming_handle = (sha256, store_identity)
            if stored_handle != (None, None) and stored_handle != incoming_handle:
                conn.rollback()
                raise AttemptValueConflict(
                    f"experiment {experiment_id!r} already names a different "
                    "sealed workspace archive"
                )
            if store_identity != self.store_identity():
                conn.rollback()
                raise StoreIdentityMismatch(
                    f"archive store {store_identity!r} does not match source "
                    f"store {self.store_identity()!r}"
                )
            status = "complete" if row["status"] == "capture_complete" else row["status"]
            conn.execute(
                """UPDATE experiments
                      SET workspace_archive_sha256=?,
                          workspace_store_identity=?,
                          evidence_sealed_at=COALESCE(evidence_sealed_at, ?),
                          status=?
                    WHERE experiment_id=?""",
                (sha256, store_identity, _utcnow_iso(), status, experiment_id),
            )
            control.ensure(conn)
            conn.execute(
                """INSERT OR REPLACE INTO sealed_archives
                   (experiment_id, archive_sha256, path, size_bytes, sealed_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (experiment_id, sha256, os.path.abspath(path), int(size_bytes),
                 _utcnow_iso()),
            )
            conn.commit()
        return str(status)

    def release_experiment_evidence(
        self, experiment_id: str, actor: str, reason: Optional[str] = None
    ) -> None:
        """Let `prune` reach an unsealed experiment's evidence (design §7).

        Sealing releases on its own; this is the explicit release for evidence
        that will never be sealed. Nothing calls it automatically -- not for an
        invalid experiment, not for an old one. The first release is kept.
        """
        if not actor:
            raise ValueError("actor is required")
        with control.write(self) as conn:
            known = conn.execute(
                "SELECT 1 FROM experiments WHERE experiment_id=?", (experiment_id,)
            ).fetchone()
            if known is None:
                raise ExperimentNotFound(experiment_id)
            conn.execute(
                """INSERT OR IGNORE INTO evidence_releases
                   (experiment_id, released_at, actor, reason) VALUES (?, ?, ?, ?)""",
                (experiment_id, _utcnow_iso(), actor, reason),
            )

    def sealed_archive(self, experiment_id: str) -> Optional[dict[str, Any]]:
        """The `sealed_archives` row of one experiment, with `readable` added.

        `readable` is the test `selection.store_for` applies: the file is there
        at its recorded size. None when the experiment was never sealed.
        """
        found = control.rows(
            self, "SELECT * FROM sealed_archives WHERE experiment_id=?", (experiment_id,)
        )
        if not found:
            return None
        row = found[0]
        row["readable"] = os.path.isfile(row["path"]) and (
            os.path.getsize(row["path"]) == int(row["size_bytes"])
        )
        return row

    def _delete_experiment_evidence_in_txn(
        self, conn: sqlite3.Connection, experiment_id: str
    ) -> dict[str, int]:
        """Delete one experiment's turns and everything recorded under them.

        Its spans and artifacts (by label or by turn), then its turns whole as
        prune deletes them (prompt slots, offload evidence, and review notes by
        trigger), then any prompt slot labelled with it outside its turns, then
        its conversations. The experiment-level rows stay.
        """
        deleted: dict[str, int] = {"prompt_slots": 0}
        has_prompt_slots = _has_prompt_slots(conn)
        turns = "SELECT turn_key FROM turns WHERE experiment_id=?"
        params = (experiment_id, experiment_id)
        deleted["spans"] = conn.execute(
            f"DELETE FROM spans WHERE experiment_id=? OR trace_id IN ({turns})", params
        ).rowcount
        deleted["artifacts"] = conn.execute(
            f"DELETE FROM artifacts WHERE experiment_id=? OR turn_key IN ({turns})", params
        ).rowcount
        keys = [
            str(row[0]) for row in conn.execute(turns, (experiment_id,)).fetchall()
        ]
        self._delete_turn_records_in_txn(conn, keys, deleted, has_prompt_slots)
        deleted["turns"] = len(keys)
        deleted["conversations"] = conn.execute(
            "DELETE FROM conversations WHERE experiment_id=?", (experiment_id,)
        ).rowcount
        if has_prompt_slots:
            deleted["prompt_slots"] += conn.execute(
                "DELETE FROM prompt_slots WHERE experiment_id=?", (experiment_id,)
            ).rowcount
        return deleted

    def _reclaim_free_pages(self, conn: sqlite3.Connection) -> None:
        """Return deleted pages to the filesystem, as `prune` does."""
        conn.execute("PRAGMA incremental_vacuum").fetchall()
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def drop_sealed_live_evidence(self, experiment_id: str) -> dict[str, int]:
        """Free a sealed experiment's turn-level evidence from the live DB.

        Once sealed, the archive is the record: `selection.store_for` and the
        chatbot read a sealed experiment's turns and spans from it. So its
        turns, spans, artifacts, prompt slots, offload evidence, review notes
        and conversations leave the live DB here rather than waiting for prune
        to reach them. Its experiment-level rows leave with them. Benchmark
        listings and contests read an archived experiment by opening its
        archive file.

        Refused unless the archive is readable: until then the live rows are
        the only copy.

        The archive file is the only record afterwards. This deletes the
        experiment row, its attempts, its registration, any selection that
        names it, and the `sealed_archives` index. The append-only decision
        history is the one table that keeps the id.
        """
        archive = self.sealed_archive(experiment_id)
        if archive is None or not archive["readable"]:
            raise ExperimentNotSealed(
                f"experiment {experiment_id!r} has no readable archive; "
                "its live evidence is the only copy"
            )
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            deleted = self._delete_experiment_rows_in_txn(conn, experiment_id)
            present = {
                row[0] for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            for table in (
                "sealed_archives", "experiment_registrations", "selection_pointers",
            ):
                if table in present:
                    deleted[table] = conn.execute(
                        f"DELETE FROM {table} WHERE experiment_id=?",
                        (experiment_id,),
                    ).rowcount
            conn.commit()
            self._reclaim_free_pages(conn)
        return deleted

    def _refuse_if_selected(self, conn: sqlite3.Connection, experiment_id: str) -> None:
        """A winner or a best run is a judgement; withdraw it before deleting."""
        selected = conn.execute(
            "SELECT scope_kind FROM selection_pointers WHERE experiment_id=? LIMIT 1",
            (experiment_id,),
        ).fetchone()
        if selected is None:
            return
        raise SealedExperimentSelected(
            f"experiment {experiment_id!r} is the "
            + ("winner of its contest" if selected[0] == "experiment"
               else "best run of one of its tasks")
            + "; withdraw that choice before deleting it"
        )

    def _delete_experiment_rows_in_txn(
        self, conn: sqlite3.Connection, experiment_id: str
    ) -> dict[str, int]:
        """Delete every live row naming one experiment.

        The caller removes an archive file when there is one. An archived file
        is the experiment's only record, so neither a registration tombstone
        nor a conversation-id counter may retain its id in the live database.
        """
        deleted = self._delete_experiment_evidence_in_txn(conn, experiment_id)
        present = {
            row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        for table in (
            "experiment_evidence_runs", "experiment_attempt_claims",
            "experiment_attempt_declarations", "experiment_attempts", "experiments",
        ):
            if table in present:
                deleted[table] = conn.execute(
                    f"DELETE FROM {table} WHERE experiment_id=?", (experiment_id,)
                ).rowcount
        channel_prefix = f"exp:{experiment_id}:"
        if "conversation_counters" in present:
            deleted["conversation_counters"] = conn.execute(
                """DELETE FROM conversation_counters
                   WHERE substr(channel_id, 1, ?) = ?""",
                (len(channel_prefix), channel_prefix),
            ).rowcount
        for table in _present_offload_tables(conn):
            deleted[table] = deleted.get(table, 0) + conn.execute(
                f"""DELETE FROM {table}
                    WHERE substr(channel_id, 1, ?) = ?""",
                (len(channel_prefix), channel_prefix),
            ).rowcount
        # Inline: `selection` imports this module.
        from fastworkflow.observability import selection as selection_module

        selection_module.SelectionControlStore(self).leave_in_txn(conn, experiment_id)
        if "experiment_registrations" in present:
            deleted["experiment_registrations"] = conn.execute(
                "DELETE FROM experiment_registrations WHERE experiment_id=?",
                (experiment_id,),
            ).rowcount
        conn.execute(
            "DELETE FROM evidence_releases WHERE experiment_id=?", (experiment_id,)
        )
        deleted.update(self._delete_comparison_groups_in_txn(conn))
        return deleted

    def delete_sealed_experiment(self, experiment_id: str) -> dict[str, Any]:
        """Delete a sealed experiment: its archive file and every row naming it.

        Refused while a contest names it as winner or a task names one of its
        runs as best run (`SealedExperimentSelected`): those are judgements a
        person made, withdrawn first. Otherwise, in one transaction: its live
        evidence and experiment-level rows, its contest membership, its
        registration, its
        release and its `sealed_archives` row. The decision history is
        append-only and keeps naming it. The archive file is removed after the
        commit; `file_removed` says whether it was there to remove.
        """
        archive = self.sealed_archive(experiment_id)
        scanned = None
        if archive is None:
            scanned = archive_file_for(
                str(Path(self.db_path).parent / "archives"), experiment_id
            )
            if scanned is None:
                raise ExperimentNotSealed(f"experiment {experiment_id!r} is not archived")
            archive = {"path": scanned, "readable": True}
        with control.write(self) as conn:
            self._refuse_if_selected(conn, experiment_id)
            deleted = self._delete_experiment_rows_in_txn(conn, experiment_id)
            conn.execute(
                "DELETE FROM sealed_archives WHERE experiment_id=?", (experiment_id,)
            )
        with self._connect() as conn:
            self._reclaim_free_pages(conn)
        file_removed = False
        with contextlib.suppress(FileNotFoundError):
            os.unlink(archive["path"])
            file_removed = True
        return {
            "experiment_id": experiment_id,
            "path": archive["path"],
            "file_removed": file_removed,
            "deleted": deleted,
        }

    def delete_released_experiment(self, experiment_id: str) -> dict[str, Any]:
        """Delete a released experiment and every row naming it.

        A release only records that the experiment will not be sealed. This
        removes it from the live database. Refused while it is sealed, while
        it has not been released, or while it is a contest's winner or a
        task's best run.
        """
        archived = archive_file_for(
            str(Path(self.db_path).parent / "archives"), experiment_id
        )
        with control.write(self) as conn:
            indexed = conn.execute(
                "SELECT 1 FROM sealed_archives WHERE experiment_id=?",
                (experiment_id,),
            ).fetchone()
            if indexed is not None or archived is not None:
                raise ValueError(
                    f"experiment {experiment_id!r} is archived; "
                    "delete the archived experiment"
                )
            known = conn.execute(
                "SELECT 1 FROM experiments WHERE experiment_id=?", (experiment_id,)
            ).fetchone()
            if known is None:
                raise ExperimentNotFound(experiment_id)
            if conn.execute(
                "SELECT 1 FROM evidence_releases WHERE experiment_id=?",
                (experiment_id,),
            ).fetchone() is None:
                raise ValueError(
                    f"experiment {experiment_id!r} has not been released"
                )
            self._refuse_if_selected(conn, experiment_id)
            deleted = self._delete_experiment_rows_in_txn(conn, experiment_id)
        with self._connect() as conn:
            self._reclaim_free_pages(conn)
        return {"experiment_id": experiment_id, "deleted": deleted}

    @staticmethod
    def _delete_comparison_groups_in_txn(
        conn: sqlite3.Connection, group_ids: Optional[list[str]] = None
    ) -> dict[str, int]:
        """Remove empty contest groups and every judgement scoped to them."""
        if group_ids is None:
            group_ids = [
                str(row[0])
                for row in conn.execute(
                    """SELECT group_id FROM comparison_groups
                       WHERE group_id NOT IN (
                           SELECT DISTINCT group_id FROM comparison_group_members
                       )"""
                ).fetchall()
            ]
        if not group_ids:
            return {
                "comparison_groups": 0,
                "comparison_group_members": 0,
                "selection_pointers": 0,
                "selection_decisions": 0,
            }
        marks = ",".join("?" for _ in group_ids)
        deleted = {
            "comparison_group_members": conn.execute(
                f"DELETE FROM comparison_group_members WHERE group_id IN ({marks})",
                group_ids,
            ).rowcount,
            "selection_pointers": conn.execute(
                f"DELETE FROM selection_pointers WHERE group_id IN ({marks})",
                group_ids,
            ).rowcount,
        }
        # History is append-only while its contest exists. Deleting a contest
        # removes the scope itself, including its history.
        conn.execute("DROP TRIGGER selection_decisions_no_delete")
        try:
            deleted["selection_decisions"] = conn.execute(
                f"DELETE FROM selection_decisions WHERE group_id IN ({marks})",
                group_ids,
            ).rowcount
        finally:
            conn.execute(
                """CREATE TRIGGER selection_decisions_no_delete
                   BEFORE DELETE ON selection_decisions
                   BEGIN SELECT RAISE(ABORT, 'decision history is append-only'); END"""
            )
        deleted["comparison_groups"] = conn.execute(
            f"DELETE FROM comparison_groups WHERE group_id IN ({marks})",
            group_ids,
        ).rowcount
        return deleted

    def delete_benchmark_comparisons(self, benchmark_id: str) -> dict[str, int]:
        """Remove inactive contest state when its benchmark is archived.

        Benchmark manifests remain live so they can be listed or restored, but
        contests are judgements about experiments. Once every experiment for a
        benchmark has moved to its archive file, retaining an empty contest
        would leave experiment-era state in the live database.
        """
        with control.write(self) as conn:
            group_ids = [
                str(row[0])
                for row in conn.execute(
                    "SELECT group_id FROM comparison_groups WHERE benchmark_id=?",
                    (benchmark_id,),
                ).fetchall()
            ]
            return self._delete_comparison_groups_in_txn(conn, group_ids)

    def start_attempt(
        self,
        experiment_id: str,
        task_id: str,
        attempt: int,
        channel_id: str,
        conversation_id: Optional[int] = None,
        source_attempt_key: Optional[dict[str, Any]] = None,
        source_key: Optional[str] = None,
    ) -> None:
        """Open an attempt row before its first turn.

        The row's existence is not the execution completion marker --
        `execution_finished_at` is (`[XR13]`). An attempt that crashed halfway
        has rows and an open marker, which is what makes it visible to the
        resume selector and fatal to a `complete` verdict.
        """
        if not task_id:
            raise ValueError("task_id is required")
        attempt = int(attempt)
        if attempt <= 0:
            raise ValueError("attempt must be a positive integer")
        scrubbed_task_id = self._scrub(task_id)
        scrubbed_source_key = self._scrub(source_key)
        source_attempt_json = (
            None
            if source_attempt_key is None
            else self._scrub(
                json.dumps(
                    {
                        "version": 1,
                        "value": _sanitize_json_value(source_attempt_key),
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
        )
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT status FROM experiments WHERE experiment_id=?",
                (experiment_id,),
            ).fetchone()
            if row is None:
                conn.rollback()
                raise ExperimentNotFound(experiment_id)
            if row["status"] != "running":
                # A closed experiment's verdicts are not rewritable. Without
                # this, re-invoking a driver script that pins its experiment_id
                # would silently overwrite all 45 stored outcomes and the
                # evidence segment of a `complete` run whose numbers had already
                # been quoted -- and `run()` has no guard of its own, unlike
                # `resume()`. Enforced here, where the `[XR12]` invariants live.
                conn.rollback()
                raise ExperimentIsClosed(experiment_id, row["status"])
            has_declaration = conn.execute(
                """SELECT 1 FROM experiment_attempt_declarations
                    WHERE experiment_id=? LIMIT 1""",
                (experiment_id,),
            ).fetchone()
            if has_declaration is not None:
                declared = conn.execute(
                    """SELECT 1 FROM experiment_attempt_declarations
                        WHERE experiment_id=? AND task_id=?
                          AND native_attempt=? AND source_key=?""",
                    (
                        experiment_id,
                        scrubbed_task_id,
                        attempt,
                        scrubbed_source_key,
                    ),
                ).fetchone()
                if declared is None:
                    conn.rollback()
                    raise UndeclaredExperimentAttempt(
                        f"attempt {experiment_id}/{task_id}/{attempt} with "
                        f"source_key {source_key!r} was not declared"
                    )
            existing = conn.execute(
                """SELECT channel_id, source_attempt_json, source_key
                     FROM experiment_attempts
                    WHERE experiment_id=? AND task_id=? AND attempt=?""",
                (experiment_id, scrubbed_task_id, attempt),
            ).fetchone()
            if existing is not None and (
                existing["channel_id"] != self._scrub(channel_id)
                or existing["source_attempt_json"] != source_attempt_json
                or existing["source_key"] != scrubbed_source_key
            ):
                conn.rollback()
                raise AttemptValueConflict(
                    f"attempt {experiment_id}/{task_id}/{attempt} was already "
                    "started with different identity metadata"
                )
            conn.execute(
                """INSERT INTO experiment_attempts
                   (experiment_id, task_id, attempt, channel_id, conversation_id,
                    outcome, outcome_source, reward, restarts, started_at,
                    execution_status, execution_finished_at, finished_at,
                    detail_json, source_attempt_json, source_key)
                   VALUES (?, ?, ?, ?, ?, NULL, NULL, NULL, 0, ?,
                           NULL, NULL, NULL, NULL, ?, ?)
                   ON CONFLICT(experiment_id, task_id, attempt) DO UPDATE SET
                     channel_id=excluded.channel_id,
                     conversation_id=COALESCE(excluded.conversation_id,
                                              experiment_attempts.conversation_id)""",
                (
                    experiment_id,
                    scrubbed_task_id,
                    attempt,
                    self._scrub(channel_id),
                    conversation_id,
                    _utcnow_iso(),
                    source_attempt_json,
                    scrubbed_source_key,
                ),
            )
            conn.commit()

    def terminalize_attempt(
        self,
        experiment_id: str,
        task_id: str,
        attempt: int,
        *,
        execution_status: str,
        conversation_id: Optional[int] = None,
    ) -> None:
        """Record execution terminality independently from evaluation."""
        if execution_status not in self._EXECUTION_STATUSES:
            raise ValueError(
                f"execution_status {execution_status!r} is not one of "
                f"{sorted(self._EXECUTION_STATUSES)}"
            )
        task_id = self._scrub(task_id)
        attempt = int(attempt)
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """SELECT a.execution_status, a.conversation_id,
                          e.status AS experiment_status
                     FROM experiment_attempts a
                     JOIN experiments e ON e.experiment_id=a.experiment_id
                    WHERE a.experiment_id=? AND a.task_id=? AND a.attempt=?""",
                (experiment_id, task_id, attempt),
            ).fetchone()
            if row is None:
                conn.rollback()
                raise ExperimentNotFound(experiment_id)
            if row["execution_status"] is not None:
                same_conversation = (
                    conversation_id is None
                    or row["conversation_id"] is None
                    or int(row["conversation_id"]) == int(conversation_id)
                )
                if row["execution_status"] == execution_status and same_conversation:
                    conn.rollback()
                    return
                conn.rollback()
                raise AttemptValueConflict(
                    f"attempt {experiment_id}/{task_id}/{attempt} already has "
                    f"execution terminal value {row['execution_status']!r}"
                )
            if row["experiment_status"] != "running":
                conn.rollback()
                raise ExperimentIsClosed(
                    experiment_id, row["experiment_status"]
                )
            conn.execute(
                """UPDATE experiment_attempts
                      SET execution_status=?, execution_finished_at=?,
                          conversation_id=COALESCE(?, conversation_id)
                    WHERE experiment_id=? AND task_id=? AND attempt=?""",
                (
                    execution_status,
                    _utcnow_iso(),
                    conversation_id,
                    experiment_id,
                    task_id,
                    attempt,
                ),
            )
            conn.commit()

    def record_attempt_outcome(
        self,
        experiment_id: str,
        task_id: str,
        attempt: int,
        *,
        outcome: str,
        outcome_source: str,
        reward: Optional[float] = None,
        detail: Optional[dict[str, Any]] = None,
    ) -> None:
        """Record a grade after execution, idempotently and write-once."""
        if outcome not in self._ATTEMPT_OUTCOMES:
            raise ValueError(
                f"outcome {outcome!r} is not one of {sorted(self._ATTEMPT_OUTCOMES)}"
            )
        if not outcome_source:
            raise ValueError(
                "outcome_source is required: an unattributed verdict cannot be "
                "told apart from a fallback"
            )
        task_id = self._scrub(task_id)
        source = self._scrub(outcome_source)
        reward_value = None if reward is None else float(reward)
        detail_json = (
            None
            if detail is None
            else self._scrub(
                json.dumps(
                    _sanitize_json_value(detail),
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
        )
        attempt = int(attempt)
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """SELECT a.execution_finished_at, a.outcome, a.outcome_source,
                          a.reward, a.detail_json,
                          e.status AS experiment_status
                     FROM experiment_attempts a
                     JOIN experiments e ON e.experiment_id=a.experiment_id
                    WHERE a.experiment_id=? AND a.task_id=? AND a.attempt=?""",
                (experiment_id, task_id, attempt),
            ).fetchone()
            if row is None:
                conn.rollback()
                raise ExperimentNotFound(experiment_id)
            if row["execution_finished_at"] is None:
                conn.rollback()
                raise ValueError(
                    f"attempt {experiment_id}/{task_id}/{attempt} execution "
                    "is still open"
                )
            incoming = (outcome, source, reward_value, detail_json)
            stored = (
                row["outcome"],
                row["outcome_source"],
                row["reward"],
                row["detail_json"],
            )
            if row["outcome"] is not None:
                if stored == incoming:
                    conn.rollback()
                    return
                conn.rollback()
                raise AttemptValueConflict(
                    f"attempt {experiment_id}/{task_id}/{attempt} already has "
                    f"outcome {row['outcome']!r}; conflicting grades are refused"
                )
            if row["experiment_status"] not in {
                "running",
                "awaiting_evaluation",
            }:
                conn.rollback()
                raise ExperimentIsClosed(
                    experiment_id, row["experiment_status"]
                )
            conn.execute(
                """UPDATE experiment_attempts
                      SET outcome=?, outcome_source=?, reward=?, finished_at=?,
                          detail_json=?
                    WHERE experiment_id=? AND task_id=? AND attempt=?""",
                (
                    outcome,
                    source,
                    reward_value,
                    _utcnow_iso(),
                    detail_json,
                    experiment_id,
                    task_id,
                    attempt,
                ),
            )
            conn.commit()

    def finish_attempt(
        self,
        experiment_id: str,
        task_id: str,
        attempt: int,
        *,
        outcome: str,
        outcome_source: str,
        reward: Optional[float] = None,
        detail: Optional[dict[str, Any]] = None,
        conversation_id: Optional[int] = None,
    ) -> None:
        """Record an attempt's verdict (`[XR13]`).

        The verdict is WRITTEN, never derived from turn columns at read time.
        `outcome_source` names who decided -- a benchmark's reward function, a
        contract evaluator, an operator, or the literal `derived` for the
        turn-status fallback. Recording the source is what keeps a fallback from
        masquerading as a measurement.
        """
        self.terminalize_attempt(
            experiment_id,
            task_id,
            attempt,
            execution_status="completed",
            conversation_id=conversation_id,
        )
        self.record_attempt_outcome(
            experiment_id,
            task_id,
            attempt,
            outcome=outcome,
            outcome_source=outcome_source,
            reward=reward,
            detail=detail,
        )

    def restart_attempt(self, experiment_id: str, task_id: str, attempt: int) -> int:
        """Clear a crashed attempt so it can be re-run under the same labels.

        Deletes that attempt's conversations and turns (with their spans,
        artifacts, prompt slots and offload rows) in ONE transaction and
        bumps `restarts`. The deletion is deliberate (`[XR18]`): the abandoned
        partial trajectory is evidence of nothing, `idx_conv_experiment_attempt`
        is UNIQUE so a second conversation under the same three labels is
        refused outright, and leaving the rows would pin the attempt's derived
        diagnostic to 0 forever. `restarts` is what makes a task that keeps
        crashing visible rather than silently retried.

        Returns the number of turn rows deleted.
        """
        task_id = self._scrub(task_id)
        attempt = int(attempt)
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """SELECT execution_finished_at FROM experiment_attempts
                    WHERE experiment_id=? AND task_id=? AND attempt=?""",
                (experiment_id, task_id, attempt),
            ).fetchone()
            if row is None:
                conn.rollback()
                raise ExperimentNotFound(experiment_id)
            if row["execution_finished_at"] is not None:
                conn.rollback()
                raise AttemptValueConflict(
                    f"attempt {experiment_id}/{task_id}/{attempt} execution is "
                    "terminal and cannot be restarted"
                )
            turn_keys = [
                r[0]
                for r in conn.execute(
                    """SELECT turn_key FROM turns
                        WHERE experiment_id=? AND task_id=? AND attempt=?""",
                    (experiment_id, task_id, attempt),
                ).fetchall()
            ]
            if turn_keys:
                has_prompt_slots = _has_prompt_slots(conn)
                for chunk in _chunked(turn_keys):
                    marks = ", ".join("?" for _ in chunk)
                    conn.execute(
                        f"DELETE FROM artifacts WHERE turn_key IN ({marks})", chunk
                    )
                    if has_prompt_slots:
                        conn.execute(
                            f"DELETE FROM prompt_slots WHERE turn_key IN ({marks})",
                            chunk,
                        )
                    conn.execute(
                        f"DELETE FROM spans WHERE trace_id IN ({marks})", chunk
                    )
                # The turns' offload rows go with them, by the same turn key
                # retention and erasure delete them by.
                self._delete_offload_turns_in_txn(conn, turn_keys, {})
            deleted = conn.execute(
                """DELETE FROM turns
                    WHERE experiment_id=? AND task_id=? AND attempt=?""",
                (experiment_id, task_id, attempt),
            ).rowcount
            conn.execute(
                """DELETE FROM conversations
                    WHERE experiment_id=? AND task_id=? AND attempt=?""",
                (experiment_id, task_id, attempt),
            )
            conn.execute(
                """UPDATE experiment_attempts
                      SET restarts=restarts+1, outcome=NULL, outcome_source=NULL,
                          reward=NULL, execution_status=NULL,
                          execution_finished_at=NULL, finished_at=NULL,
                          detail_json=NULL,
                          conversation_id=NULL, started_at=?
                    WHERE experiment_id=? AND task_id=? AND attempt=?""",
                (_utcnow_iso(), experiment_id, task_id, attempt),
            )
            conn.commit()
        return deleted

    def complete_experiment(
        self,
        experiment_id: str,
        *,
        force_invalid: Optional[str] = None,
        detail: Optional[str] = None,
    ) -> str:
        """Close an in-process experiment or defer it pending evaluation."""
        return self._complete_experiment(
            experiment_id,
            force_invalid=force_invalid,
            detail=detail,
            external_capture=False,
        )

    def complete_external_capture(self, experiment_id: str) -> str:
        """Close external execution without making its live store reportable."""
        return self._complete_experiment(
            experiment_id,
            force_invalid=None,
            detail=None,
            external_capture=True,
        )

    def _complete_experiment(
        self,
        experiment_id: str,
        *,
        force_invalid: Optional[str],
        detail: Optional[str],
        external_capture: bool,
    ) -> str:
        """Close an experiment. The STORE decides `complete` (`[XR14]`).

        The caller may request completion or force `invalid`; it may not assert
        completeness. A headline score rests on this verdict, so the store owns
        it rather than trusting a caller's word for it.

        `complete` requires all three: every declared (task, attempt) pair
        finished with an outcome, no outcome of `incomplete`, and no evidence
        segment marked invalid. Anything else is `invalid` with a closed reason
        code naming which check failed.

        `invalid` is TERMINAL: the UPDATE carries `AND status <> 'invalid'`, so
        neither a resume nor a later completion can clear a verdict recorded by
        `forget_channel` or by a failed evidence run.

        Returns the status actually stored.
        """
        if force_invalid is not None and force_invalid not in self._INVALID_REASONS:
            raise ValueError(
                f"invalid_reason {force_invalid!r} is not one of "
                f"{sorted(self._INVALID_REASONS)}"
            )
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """SELECT status, declared_tasks, declared_attempts,
                          required_evidence_segments
                     FROM experiments WHERE experiment_id=?""",
                (experiment_id,),
            ).fetchone()
            if row is None:
                conn.rollback()
                raise ExperimentNotFound(experiment_id)
            if row["status"] == "invalid":
                conn.rollback()
                return "invalid"
            if (
                row["status"] in {"complete", "capture_complete"}
                and force_invalid is None
            ):
                conn.rollback()
                return str(row["status"])

            reason: Optional[str] = force_invalid
            status: Optional[str] = None
            if reason is None:
                expected = int(row["declared_tasks"]) * int(row["declared_attempts"])
                # The SHAPE must match the declaration, not merely the count.
                # Counting finished rows against `expected` alone lets a row
                # outside the declared set pay for a declared pair that never
                # ran: a resume whose task list gained two tasks and lost one
                # reaches `finished == expected` with a declared task missing,
                # and `experiment_scores` then divides more scored attempts than
                # the denominator and reports pass@1 = 1.33 as a headline number.
                # So: every row finished, exactly as many rows as declared, and
                # exactly as many distinct tasks as declared.
                counts = conn.execute(
                    """SELECT
                         COUNT(*) AS rows_total,
                         COUNT(DISTINCT task_id) AS tasks_total,
                         SUM(CASE WHEN execution_finished_at IS NOT NULL
                                  THEN 1 ELSE 0 END) AS executed,
                         SUM(CASE WHEN finished_at IS NOT NULL AND outcome IS NOT NULL
                                  THEN 1 ELSE 0 END) AS evaluated,
                         SUM(CASE WHEN outcome='incomplete' THEN 1 ELSE 0 END)
                              AS incomplete
                       FROM experiment_attempts WHERE experiment_id=?""",
                    (experiment_id,),
                ).fetchone()
                rows_total = int(counts["rows_total"] or 0)
                tasks_total = int(counts["tasks_total"] or 0)
                executed = int(counts["executed"] or 0)
                evaluated = int(counts["evaluated"] or 0)
                incomplete = int(counts["incomplete"] or 0)
                declared_tasks = int(row["declared_tasks"])
                declarations = conn.execute(
                    """SELECT task_id, native_attempt, source_key
                         FROM experiment_attempt_declarations
                        WHERE experiment_id=?""",
                    (experiment_id,),
                ).fetchall()
                declaration_set = {
                    (
                        declaration["task_id"],
                        int(declaration["native_attempt"]),
                        declaration["source_key"],
                    )
                    for declaration in declarations
                }
                attempt_set = {
                    (
                        attempt_row["task_id"],
                        int(attempt_row["attempt"]),
                        attempt_row["source_key"],
                    )
                    for attempt_row in conn.execute(
                        """SELECT task_id, attempt, source_key
                             FROM experiment_attempts
                            WHERE experiment_id=?""",
                        (experiment_id,),
                    ).fetchall()
                }
                bad_segments = conn.execute(
                    """SELECT COUNT(*) FROM experiment_evidence_runs
                        WHERE experiment_id=? AND valid=0""",
                    (experiment_id,),
                ).fetchone()[0]
                evidence_segments = conn.execute(
                    """SELECT COUNT(*) FROM experiment_evidence_runs
                        WHERE experiment_id=?""",
                    (experiment_id,),
                ).fetchone()[0]
                if declaration_set and attempt_set != declaration_set:
                    if external_capture and attempt_set < declaration_set:
                        status = "running"
                    else:
                        reason = "attempt_shortfall"
                        detail = (
                            "recorded attempt identities do not exactly match the "
                            f"{len(declaration_set)} immutable declarations"
                        )
                elif (
                    executed != expected
                    or rows_total != expected
                    or tasks_total != declared_tasks
                ):
                    if (
                        external_capture
                        and executed <= expected
                        and rows_total <= expected
                        and tasks_total <= declared_tasks
                    ):
                        status = "running"
                    else:
                        reason = "attempt_shortfall"
                        detail = (
                            f"{executed} finished and {rows_total} recorded of "
                            f"{expected} declared attempts across {tasks_total} of "
                            f"{declared_tasks} declared tasks; {incomplete} incomplete"
                        )
                elif incomplete:
                    reason = "attempt_shortfall"
                    detail = (
                        f"{evaluated} evaluated of {expected} declared attempts; "
                        f"{incomplete} incomplete"
                    )
                elif bad_segments:
                    reason = "evidence_run_invalid"
                    detail = f"{bad_segments} evidence segment(s) reported invalid"
                elif evidence_segments < int(row["required_evidence_segments"]):
                    if external_capture:
                        status = "running"
                    else:
                        reason = "evidence_run_invalid"
                        detail = (
                            f"{evidence_segments} evidence segment(s) recorded; "
                            f"{int(row['required_evidence_segments'])} required"
                        )
                elif evaluated != expected:
                    status = "awaiting_evaluation"
                elif external_capture:
                    status = "capture_complete"
                else:
                    status = "complete"

            if reason is not None:
                status = "invalid"
            elif status is None:
                status = "complete"
            detail_text = self._scrub(detail) if reason is not None else None
            cursor = conn.execute(
                """UPDATE experiments
                      SET status=?, completed_at=?, invalid_reason=?,
                          invalid_detail=CASE
                              WHEN ? IS NULL THEN invalid_detail
                              WHEN invalid_detail IS NULL THEN ?
                              ELSE invalid_detail || char(10) || ? END
                    WHERE experiment_id=? AND status <> 'invalid'""",
                (
                    status,
                    None if status == "awaiting_evaluation" else _utcnow_iso(),
                    reason,
                    # Bound to None on the `complete` branch: `invalid_detail`
                    # is the explanation of an invalid verdict, and a detail
                    # string sitting on a complete experiment reads as one.
                    detail_text,
                    detail_text,
                    detail_text,
                    experiment_id,
                ),
            )
            if cursor.rowcount == 0:
                conn.rollback()
                return "invalid"
            conn.commit()
        return status

    def invalidate_experiments_in_txn(
        self,
        conn: sqlite3.Connection,
        experiment_ids: Iterable[str],
        reason: str,
        detail: Optional[str] = None,
    ) -> int:
        """Mark experiments invalid inside the caller's transaction.

        Used by `forget_channel`, which must not DELETE an experiment (44 of its
        45 attempts may live in other channels) but must never leave one
        scoreable after its turns are gone. `invalid_detail` is append-only so a
        second cause does not erase the first (`[XR15]`).
        """
        ids = [e for e in dict.fromkeys(experiment_ids) if e]
        if not ids:
            return 0
        scrubbed = self._scrub(detail)
        touched = 0
        for chunk in _chunked(ids):
            marks = ", ".join("?" for _ in chunk)
            touched += conn.execute(
                f"""UPDATE experiments
                       SET status='invalid', invalid_reason=?,
                           completed_at=COALESCE(completed_at, ?),
                           invalid_detail=CASE
                               WHEN ? IS NULL THEN invalid_detail
                               WHEN invalid_detail IS NULL THEN ?
                               ELSE invalid_detail || char(10) || ? END
                     WHERE experiment_id IN ({marks})""",
                [reason, _utcnow_iso(), scrubbed, scrubbed, scrubbed, *chunk],
            ).rowcount
        return touched

    # -- experiment reads ------------------------------------------------

    def get_experiment(self, experiment_id: str) -> Optional[dict[str, Any]]:
        """One experiment plus its evidence segments, or None."""
        if not self.has_feature(FEATURE_EXPERIMENTS_V1):
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM experiments WHERE experiment_id=?", (experiment_id,)
            ).fetchone()
            if row is None:
                return None
            experiment = dict(row)
            # The `archived` column is unused. This flag is the evidence archive.
            experiment["archived"] = bool(experiment.get("workspace_archive_sha256"))
            experiment["user_simulator"] = bool(experiment["user_simulator"])
            segments = []
            for seg in conn.execute(
                """SELECT * FROM experiment_evidence_runs
                    WHERE experiment_id=? ORDER BY seq""",
                (experiment_id,),
            ).fetchall():
                segment = dict(seg)
                try:
                    segment["record"] = json.loads(segment.pop("record_json"))
                except (ValueError, KeyError):
                    segment["record"] = None
                segments.append(segment)
        experiment["evidence_runs"] = segments
        return experiment

    def list_experiments(
        self,
        status: Optional[str] = None,
        arm: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Experiments newest first, each with its observed attempt counts."""
        if not self.has_feature(FEATURE_EXPERIMENTS_V1):
            return []
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("e.status=?")
            params.append(status)
        if arm is not None:
            clauses.append("e.arm=?")
            params.append(arm)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        query = (
            "SELECT e.experiment_id, e.description, e.status, e.arm, "
            "e.baseline_experiment_id, e.declared_tasks, e.declared_attempts, "
            "e.invalid_reason, e.workflow_name, "
            "e.benchmark_id, e.benchmark_version, e.benchmark_digest_sha256, "
            "e.archived, e.user_simulator, e.created_at, e.completed_at, "
            "(SELECT COUNT(*) FROM experiment_attempts a "
            "  WHERE a.experiment_id=e.experiment_id) AS attempts_started, "
            "(SELECT COUNT(*) FROM experiment_attempts a "
            "  WHERE a.experiment_id=e.experiment_id AND a.finished_at IS NOT NULL "
            "    AND a.outcome IS NOT NULL) AS attempts_finished "
            f"FROM experiments e{where} ORDER BY e.created_at DESC LIMIT ? OFFSET ?"
        )
        params.extend([limit, offset])
        with self._connect() as conn:
            rows = [dict(r) for r in conn.execute(query, params).fetchall()]
        sealed = {
            row["experiment_id"]
            for row in control.rows(self, "SELECT experiment_id FROM sealed_archives")
        }
        for row in rows:
            # The `archived` column is unused. This flag is the evidence archive.
            row["archived"] = row["experiment_id"] in sealed
            row["user_simulator"] = bool(row["user_simulator"])
        return rows

    def experiment_attempt_rows(
        self, experiment_id: str, task_id: Optional[str] = None
    ) -> list[dict[str, Any]]:
        """Attempt rows, ordered by task then attempt."""
        if not self.has_feature(FEATURE_EXPERIMENTS_V1):
            return []
        clauses = ["experiment_id=?"]
        params: list[Any] = [experiment_id]
        if task_id is not None:
            clauses.append("task_id=?")
            params.append(task_id)
        with self._connect() as conn:
            rows = conn.execute(
                f"""SELECT * FROM experiment_attempts
                     WHERE {' AND '.join(clauses)}
                     ORDER BY task_id, attempt""",
                params,
            ).fetchall()
            return [_decode_attempt_row(r) for r in rows]

    def experiment_first_messages(self, experiment_id: str) -> dict[tuple[str, int], str]:
        """The first user message each (task, attempt) of an experiment sent.

        Read from the recorded turns, so it is what the run actually sent —
        whichever runner drove it — not what it was configured to send. An
        attempt whose turns were never recorded is absent.
        """
        if not self.has_feature(FEATURE_EXPERIMENTS_V1):
            return {}
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT task_id, attempt, user_message FROM turns
                    WHERE experiment_id=? AND task_id IS NOT NULL
                      AND attempt IS NOT NULL AND continuation_of IS NULL
                    ORDER BY task_id, attempt, started_at, ordinal""",
                (experiment_id,),
            ).fetchall()
        first: dict[tuple[str, int], str] = {}
        for row in rows:
            first.setdefault((str(row["task_id"]), int(row["attempt"])), row["user_message"])
        return first

    def experiment_attempt_declarations(
        self, experiment_id: str
    ) -> list[dict[str, Any]]:
        """Return the immutable exact plan in deterministic order."""
        if not self.experiment_declaration_schema_ready():
            return []
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT task_id, native_attempt, source_key, created_at
                     FROM experiment_attempt_declarations
                    WHERE experiment_id=?
                    ORDER BY task_id, native_attempt, source_key""",
                (experiment_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def experiment_tasks(self, experiment_id: str) -> list[dict[str, Any]]:
        """One row per task: its attempts' outcomes, and whether all passed."""
        attempts = self.experiment_attempt_rows(experiment_id)
        by_task: dict[str, dict[str, Any]] = {}
        for row in attempts:
            task = by_task.setdefault(
                row["task_id"],
                {"task_id": row["task_id"], "attempts": [], "outcomes": []},
            )
            task["attempts"].append(row)
            task["outcomes"].append(row["outcome"])
        for task in by_task.values():
            outcomes = task["outcomes"]
            task["passed_all"] = bool(outcomes) and all(o == "pass" for o in outcomes)
            task["passed_any"] = any(o == "pass" for o in outcomes)
        return [by_task[k] for k in sorted(by_task)]

    def experiment_scores(self, experiment_id: str) -> dict[str, Any]:
        """pass@1 / pass^k over an experiment (`[XR13]`, `[XR14]`).

        Both are computed against the DECLARED denominator, never against
        surviving rows: a run that lost 12 of 45 attempts must not score 33/33
        and look perfect.

        A headline number is returned ONLY for `status='complete'`. A running or
        invalid experiment gets its per-task detail and its status in place of a
        score -- a provisional number in a UI becomes a quoted number in a
        document.
        """
        experiment = self.get_experiment(experiment_id)
        if experiment is None:
            raise ExperimentNotFound(experiment_id)
        tasks = self.experiment_tasks(experiment_id)
        declared_tasks = int(experiment["declared_tasks"])
        declared_attempts = int(experiment["declared_attempts"])
        expected = declared_tasks * declared_attempts
        scored = [
            row
            for task in tasks
            for row in task["attempts"]
            if row["finished_at"] is not None and row["outcome"] is not None
        ]
        result: dict[str, Any] = {
            "experiment_id": experiment_id,
            "status": experiment["status"],
            "invalid_reason": experiment["invalid_reason"],
            "declared_tasks": declared_tasks,
            "declared_attempts": declared_attempts,
            "expected_attempts": expected,
            "scored_attempts": len(scored),
            "tasks": tasks,
            "outcome_sources": sorted(
                {row["outcome_source"] for row in scored if row["outcome_source"]}
            ),
            "pass_at_1": None,
            "pass_at_k": None,
            "reportable": False,
            "workspace_archive_sha256": experiment.get(
                "workspace_archive_sha256"
            ),
            "workspace_store_identity": experiment.get(
                "workspace_store_identity"
            ),
        }
        if experiment["status"] != "complete":
            result["reason_not_reportable"] = (
                f"experiment status is {experiment['status']!r}; a score is only "
                "reportable for a complete experiment"
            )
            return result
        if (
            experiment.get("evidence_sealed_at")
            and not experiment.get("workspace_archive_sha256")
            and not getattr(self, "opened_as_archive", False)
        ):
            # A seal in two halves (fix-tcg): `begin_workspace_seal` stamped
            # `complete` so the ARCHIVE would carry it, and the archive never
            # landed. `complete` alone would otherwise make this reportable, and
            # a headline number resting on sealed evidence that does not exist
            # is the exact failure sealing was added to prevent.
            result["reason_not_reportable"] = (
                "a workspace seal was started for this experiment and recorded "
                "no archive digest; the sealed evidence a score would rest on "
                "does not exist. Re-run the seal."
            )
            return result
        if len(scored) != expected or len(tasks) != declared_tasks:
            # Unreachable while `complete_experiment` is the only way to reach
            # `complete`, and kept anyway: this function divides by the DECLARED
            # denominator, so a set of rows that does not match the declaration
            # produces a ratio above 1.0 rather than an error. A score that can
            # exceed 1.0 is worse than no score.
            result["reportable"] = False
            result["reason_not_reportable"] = (
                f"{len(scored)} scored attempts across {len(tasks)} tasks do not "
                f"match the declared {expected} across {declared_tasks}; the "
                "experiment is marked complete but its rows do not support a score"
            )
            return result
        passed = sum(1 for row in scored if row["outcome"] == "pass")
        # pass^k is over DECLARED tasks: a task with no attempt row at all is a
        # task that did not pass every attempt, and dividing by the tasks that
        # happen to be present is the denominator error this guards against.
        all_passed = sum(1 for task in tasks if task["passed_all"])
        result["pass_at_1"] = passed / expected
        result["pass_at_k"] = all_passed / declared_tasks
        result["reportable"] = True
        return result

    def compare_experiments(
        self, experiment_id: str, baseline_experiment_id: str
    ) -> dict[str, Any]:
        """Treatment vs baseline, per task (`[XR19]`).

        Reports flip counts and sample size; it does NOT claim significance. A
        query layer that emits a p-value is a query layer that will be quoted as
        if it had run the protocol.

        Refuses unless both are complete, both declare the same shape, and their
        task-id SETS are equal. Cardinality is not comparability: two 15x3 runs
        over disjoint task sets would otherwise report "0 regressions" while
        sharing no task.
        """
        treatment = self.get_experiment(experiment_id)
        baseline = self.get_experiment(baseline_experiment_id)
        if treatment is None:
            raise ExperimentNotFound(experiment_id)
        if baseline is None:
            raise ExperimentNotFound(baseline_experiment_id)
        problems: list[str] = []
        for side, exp in (("treatment", treatment), ("baseline", baseline)):
            if exp["status"] != "complete":
                problems.append(
                    f"{side} {exp['experiment_id']} is {exp['status']!r}, not complete"
                )
        if (treatment["declared_tasks"], treatment["declared_attempts"]) != (
            baseline["declared_tasks"],
            baseline["declared_attempts"],
        ):
            problems.append(
                f"declared shapes differ: treatment "
                f"{treatment['declared_tasks']}x{treatment['declared_attempts']} "
                f"vs baseline {baseline['declared_tasks']}x"
                f"{baseline['declared_attempts']}"
            )
        treatment_pin = self._experiment_benchmark_pin(treatment)
        baseline_pin = self._experiment_benchmark_pin(baseline)
        if treatment_pin is not None or baseline_pin is not None:
            if treatment_pin != baseline_pin:
                if treatment_pin is None:
                    problems.append(
                        "benchmark pins differ: treatment is unpinned but "
                        f"baseline is pinned to "
                        f"{baseline_pin[0]}/{baseline_pin[1]}"
                    )
                elif baseline_pin is None:
                    problems.append(
                        "benchmark pins differ: baseline is unpinned but "
                        f"treatment is pinned to "
                        f"{treatment_pin[0]}/{treatment_pin[1]}"
                    )
                else:
                    problems.append(
                        "benchmark pins differ: treatment "
                        f"{treatment_pin[0]}/{treatment_pin[1]}/"
                        f"{treatment_pin[2]} vs baseline "
                        f"{baseline_pin[0]}/{baseline_pin[1]}/"
                        f"{baseline_pin[2]}"
                    )
        t_tasks = {t["task_id"]: t for t in self.experiment_tasks(experiment_id)}
        b_tasks = {
            t["task_id"]: t for t in self.experiment_tasks(baseline_experiment_id)
        }
        only_treatment = sorted(set(t_tasks) - set(b_tasks))
        only_baseline = sorted(set(b_tasks) - set(t_tasks))
        if only_treatment or only_baseline:
            problems.append(
                f"task sets differ: {len(only_treatment)} only in treatment, "
                f"{len(only_baseline)} only in baseline"
            )
        if problems:
            return {
                "comparable": False,
                "problems": problems,
                "only_in_treatment": only_treatment,
                "only_in_baseline": only_baseline,
            }
        improved, regressed, unchanged = [], [], []
        expected_flips = 0.0
        k = int(treatment["declared_attempts"])
        for task_id in sorted(t_tasks):
            t_pass = t_tasks[task_id]["passed_all"]
            b_pass = b_tasks[task_id]["passed_all"]
            if t_pass and not b_pass:
                improved.append(task_id)
            elif b_pass and not t_pass:
                regressed.append(task_id)
            else:
                unchanged.append(task_id)
            expected_flips += self._expected_flip_probability(
                t_tasks[task_id], b_tasks[task_id], k
            )
        return {
            "comparable": True,
            "problems": [],
            "treatment": self.experiment_scores(experiment_id),
            "baseline": self.experiment_scores(baseline_experiment_id),
            "improved": improved,
            "regressed": regressed,
            "unchanged": unchanged,
            "tasks_compared": len(t_tasks),
            "attempts_per_task": k,
            "expected_flips_if_nothing_changed": round(expected_flips, 3),
            "observed_flips": len(improved) + len(regressed),
        }

    @staticmethod
    def _expected_flip_probability(
        treatment_task: dict[str, Any], baseline_task: dict[str, Any], k: int
    ) -> float:
        """How often this task's pass^k verdict would flip if NOTHING changed.

        "How many flips are attributable to variance rather than the change"
        has an answer that does not require
        claiming significance, and this is it. Pool both arms' attempts for one
        task to estimate a single per-attempt pass rate p, then a flip in either
        direction has probability 2 * p^k * (1 - p^k) under the hypothesis that
        the arms are identical. Summed over tasks, that is the number of flips a
        pair of arms that differ in nothing would be expected to produce.

        **What this is not.** It is not a p-value and it is not a test. It is an
        expectation under one crude null, offered so that "3 tasks flipped"
        stops reading as "3 tasks improved" when the expected number is 2.6. The
        statistical protocol lives outside this file, deliberately: a query layer
        that emits a significance verdict is a query layer that will be quoted as
        if it had run one.

        A task with no attempts contributes 0: nothing that was never run can
        flip.
        """
        outcomes = [
            o
            for o in (treatment_task["outcomes"] + baseline_task["outcomes"])
            if o is not None
        ]
        if not outcomes or k <= 0:
            return 0.0
        p = sum(1 for o in outcomes if o == "pass") / len(outcomes)
        p_all = p ** k
        return 2.0 * p_all * (1.0 - p_all)

    def experiment_labels_for_turn(
        self, turn_key: str
    ) -> Optional[dict[str, Any]]:
        """Return experiment labels attached to a turn, if any."""
        if not self.has_feature(FEATURE_EXPERIMENTS_V1):
            return None
        with self._connect() as conn:
            row = conn.execute(
                """SELECT t.experiment_id, t.task_id, t.attempt, e.description, e.status
                     FROM turns t LEFT JOIN experiments e
                       ON e.experiment_id = t.experiment_id
                    WHERE t.turn_key=? AND t.experiment_id IS NOT NULL""",
                (turn_key,),
            ).fetchone()
            return dict(row) if row is not None else None

    def list_distillation_runs(
        self, *, experiment_id: Optional[str] = None, **_: Any
    ) -> list[dict[str, Any]]:
        """Compatibility read seam; distillation is not shipped by this port."""
        return []

    # -- maintenance [R12] and erasure [R21] -----------------------------

    def db_size_bytes(self) -> int:
        """DB file size including the -wal sidecar."""
        total = 0
        for path in (self.db_path, f"{self.db_path}-wal"):
            try:
                total += os.path.getsize(path)
            except OSError:
                pass
        return total

    @staticmethod
    def _file_digest(path: str) -> Optional[dict[str, Any]]:
        try:
            digest = hashlib.sha256()
            with open(path, "rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            stat = os.stat(path)
            return {
                "size_bytes": stat.st_size,
                "sha256": digest.hexdigest(),
            }
        except FileNotFoundError:
            return None

    def archive_to(
        self,
        destination: str,
        *,
        experiment_id: Optional[str] = None,
        quiesce_live_writer: bool = True,
    ) -> dict[str, Any]:
        """Seal a source-read-only snapshot, including committed WAL content.

        With `experiment_id`, only that experiment's rows are sealed, copied in
        one read transaction (`_seal_experiment_to`); other writers keep writing
        and nothing below about the live writer applies.

        The source is opened with ``mode=ro`` and never through ``_connect``,
        whose journal-mode pragma is intentionally write-capable. SQLite's
        backup API reads one consistent transaction including committed WAL.
        Only that copied database is vacuumed into the final destination.

        THE LIVE WRITER. Refusing outright was the wrong half of a
        true idea. The idea is that a snapshot must not be taken of a moving
        file — the digest recorded beside the archive is a claim about bytes
        that were still, and `SourceChangedDuringArchive` is what happens when
        they were not. The wrong half was concluding that the only writer a
        snapshot can survive is a dead one: an in-process run that wants an
        archive of its own evidence then has to kill the writer that is
        recording it, and `ExperimentRunner` — which takes the process sink
        BEFORE opening `evidence_run`, precisely so the verdict rests on live
        counters — could never produce an archive at all.

        So a writer THIS process owns is held still instead: flushed, parked off
        its heartbeat, its counters persisted and its WAL folded back in, for
        the duration of the snapshot (`SQLiteTraceSink.quiesced`). The one-writer
        contract is untouched — no second writer is created, and the one writer
        there is simply stops for a moment. A writer this process cannot reach
        cannot be held still, so that case still refuses: an archive is either
        provably of a stopped store or it is not taken.

        `quiesce_live_writer=False` restores the unconditional refusal for a
        caller whose contract is "the writer must already be gone".

        WHAT THIS IS NOT. Reaching this method still means constructing a store
        on the source, and construction is a writer: `_connect`'s journal-mode
        pragma is write-capable, so a database carrying a pending WAL is
        checkpointed — main rewritten, `-wal`/`-shm` removed — before the
        `before` snapshot below is taken. The unchanged-bytes claim is
        therefore about the source as it stood AFTER this store opened it.
        Archiving evidence this process does not own needs a baseline from
        before any open: `fastworkflow.observability.archive`.
        """
        target = self._prepare_archive_target(destination)
        source = os.path.abspath(self.db_path)
        if experiment_id is not None:
            return self._seal_experiment_to(target, source, experiment_id)
        live_sink = sink_for_db_path(source)
        if live_sink is not None and not live_sink._closed:
            if not quiesce_live_writer:
                raise WriterStillOpen(
                    f"refusing to seal {source!r} while its writer is open"
                )
            with live_sink.quiesced():
                return self._snapshot_to(target, source)
        self._refuse_if_an_unreachable_writer_holds(source)
        return self._snapshot_to(target, source)

    def _prepare_archive_target(self, destination: str) -> Path:
        """Refuse to overwrite an archive, and make room for a new one."""
        target = Path(destination)
        if target.exists():
            raise FileExistsError(
                f"refusing to overwrite an existing evidence archive: {target}"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def snapshot_settled_source_to(self, destination: str) -> dict[str, Any]:
        """Snapshot a source the CALLER has already established is settled.

        `archive_to` answers the "is anyone writing this?" question the only
        way it can from inside the store — by looking for a sink this process
        minted and, failing that, at the writer-health row. A caller archiving
        a private copy it has just taken and byte-verified knows something
        stronger than that row does: nothing can write this file, and the
        health row is the historical writer's, copied in along with the rest of
        the evidence. It would be a stale-pid coincidence away from refusing an
        archive that is provably safe. Such a caller skips the negotiation and
        asks for the snapshot itself; everybody else calls `archive_to`.
        """
        return self._snapshot_to(
            self._prepare_archive_target(destination),
            os.path.abspath(self.db_path),
        )

    def _refuse_if_an_unreachable_writer_holds(self, source: str) -> None:
        """Refuse a snapshot of a store some OTHER writer is still holding.

        `sink_for_db_path` only sees the sinks this process's factory minted.
        Without the incarnation stamp the writer-health row now carries, there
        would be nothing to consult about a writer living anywhere else — a
        server in another process, or a sink built directly and never
        registered. Such a run would not refuse; it would race, and the race
        surfaces as `SourceChangedDuringArchive` if it is caught at all.

        The stamp is only trusted where it can be checked. A row left open by a
        writer whose process is gone is a crash marker, not a live writer, and
        must not wedge every future archive of the store — so the refusal needs
        the pid to still exist on this host. A recycled pid can therefore hold a
        seal off for one extra run; refusing an archive that could have been
        taken is recoverable, and taking one of a store being written is not.
        """
        try:
            rows = self.writer_health_rows()
        except Exception:  # pragma: no cover - defensive; health is diagnostics
            return
        for row in rows:
            stamp = row.get(WRITER_INCARNATION_FIELD)
            if _writer_holds(stamp):
                raise WriterStillOpen(
                    f"refusing to seal {source!r}: writer incarnation "
                    f"{stamp.get('id')} (pid {stamp.get('pid')}) still holds it and "
                    f"is not reachable from this process, so it cannot be held "
                    f"still for the snapshot"
                )

    def _snapshot_to(self, target: Path, source: str) -> dict[str, Any]:
        """Take the snapshot. The caller has already settled the source."""
        source_paths = (source, f"{source}-wal")
        # One connection held open, doing nothing, for the whole snapshot.
        # SQLite checkpoints a WAL database when its LAST connection closes, so
        # an unrelated reader letting go mid-snapshot rewrites `-wal` and the
        # comparison below reports a change to a source nobody wrote to. This
        # pin makes that close never the last one; no statement is ever run on
        # it, and it is what makes "source bytes verified unchanged" a fact
        # about the source rather than about the timing of a garbage collection.
        pin = self._open_connection()
        before = {path: self._file_digest(path) for path in source_paths}
        confirmed_before = {
            path: self._file_digest(path) for path in source_paths
        }
        if before != confirmed_before:
            with contextlib.suppress(Exception):
                pin.close()
            raise SourceChangedDuringArchive(
                "source DB/WAL bytes changed before the snapshot could start"
            )
        before = confirmed_before
        temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.snapshot")
        compacted = target.with_name(f".{target.name}.{uuid.uuid4().hex}.compact")
        try:
            source_uri = Path(source).as_uri() + "?mode=ro"
            with contextlib.closing(sqlite3.connect(source_uri, uri=True)) as source_conn:
                with contextlib.closing(sqlite3.connect(str(temporary))) as snapshot_conn:
                    source_conn.backup(snapshot_conn)
            after_backup = {
                path: self._file_digest(path) for path in source_paths
            }
            if before != after_backup:
                raise SourceChangedDuringArchive(
                    "source DB/WAL bytes changed while taking the snapshot"
                )
            with contextlib.closing(sqlite3.connect(str(temporary))) as snapshot_conn:
                # Judgements stay in the live DB, so no later decision, mark or
                # comment can change the sealed file or its digest.
                control.strip(snapshot_conn)
                snapshot_conn.execute("VACUUM INTO ?", (str(compacted),))
            os.replace(compacted, target)
            after_compaction = {
                path: self._file_digest(path) for path in source_paths
            }
            if before != after_compaction:
                raise SourceChangedDuringArchive(
                    "source DB/WAL bytes changed while compacting the destination"
                )
            return {
                **self._verified_seal(target),
                "source_bytes_verified_unchanged": True,
            }
        except Exception:
            with contextlib.suppress(FileNotFoundError):
                target.unlink()
            raise
        finally:
            with contextlib.suppress(Exception):
                pin.close()
            _remove_scratch(temporary, compacted)

    def _seal_experiment_to(
        self, target: Path, source: str, experiment_id: str
    ) -> dict[str, Any]:
        """Seal one experiment's rows, read in ONE transaction of the live DB (§3).

        The copy is built from `_SCHEMA_STATEMENTS` alone, so no control table
        exists in it to strip. A WAL read transaction is one consistent snapshot
        and blocks no writer, which is what makes this safe on the live DB that
        the interactive server and other runs keep writing.
        """
        temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.snapshot")
        compacted = target.with_name(f".{target.name}.{uuid.uuid4().hex}.compact")
        try:
            with contextlib.closing(
                sqlite3.connect(str(temporary), uri=True, isolation_level=None)
            ) as conn:
                for statement in _SCHEMA_STATEMENTS:
                    conn.execute(statement)
                conn.execute(
                    "ATTACH DATABASE ? AS live", (Path(source).as_uri() + "?mode=ro",)
                )
                conn.execute("BEGIN")
                for table, where in _EXPERIMENT_SEAL_ROWS:
                    columns = ", ".join(
                        row[1] for row in conn.execute(f"PRAGMA main.table_info({table})")
                    )
                    copied = conn.execute(
                        f"INSERT INTO main.{table} ({columns}) "
                        f"SELECT {columns} FROM live.{table} WHERE {where}",
                        {"experiment_id": experiment_id},
                    ).rowcount
                    if table == "experiments" and not copied:
                        raise ExperimentNotFound(experiment_id)
                features = json.loads(conn.execute(
                    "SELECT value FROM main.diagnostics WHERE key='schema_features'"
                ).fetchone()[0])
                conn.execute(
                    "UPDATE main.diagnostics SET value=? WHERE key='schema_features'",
                    (json.dumps(sorted(set(features) - {control.FEATURE_CONTROL_V1})),),
                )
                conn.execute(f"PRAGMA main.user_version = {SCHEMA_VERSION}")
                conn.execute("COMMIT")
                conn.execute("DETACH DATABASE live")
                conn.execute("VACUUM INTO ?", (str(compacted),))
            os.replace(compacted, target)
            return {
                **self._verified_seal(target),
                "experiment_id": experiment_id,
                "consistent_snapshot": True,
            }
        except Exception:
            with contextlib.suppress(FileNotFoundError):
                target.unlink()
            raise
        finally:
            _remove_scratch(temporary, compacted)

    def _verified_seal(self, target: Path) -> dict[str, Any]:
        """Verify a just-written archive, make it read-only, and describe it."""
        for sidecar in (f"{target}-wal", f"{target}-shm"):
            if os.path.exists(sidecar):
                raise RuntimeError(
                    f"sealed archive unexpectedly has sidecar {sidecar!r}"
                )
        archive_digest = self._file_digest(str(target))
        if archive_digest is None:
            raise RuntimeError("archive disappeared before verification")
        archive_uri = target.resolve().as_uri() + "?mode=ro"
        with contextlib.closing(sqlite3.connect(archive_uri, uri=True)) as archive_conn:
            identity_row = archive_conn.execute(
                "SELECT value FROM diagnostics WHERE key=?",
                (STORE_IDENTITY_DIAGNOSTIC,),
            ).fetchone()
            integrity = archive_conn.execute(
                "PRAGMA integrity_check"
            ).fetchone()[0]
        if integrity != "ok":
            raise RuntimeError(f"archive integrity check failed: {integrity}")
        if identity_row is None or not identity_row[0]:
            raise RuntimeError("archive has no durable store identity")
        target.chmod(0o444)
        return {
            "path": str(target),
            "size_bytes": archive_digest["size_bytes"],
            "sha256": archive_digest["sha256"],
            "store_identity": str(identity_row[0]),
            "schema_version": SCHEMA_VERSION,
            "read_only": True,
            "archived": True,
            "sidecar_free": True,
        }

    def archive_conversation(
        self, channel_id: str, conversation_id: int, destination: str
    ) -> dict[str, Any]:
        """Copy one conversation into a read-only archive and remove its live rows.

        The same shape as an experiment archive: one consistent read of the
        live DB, a verified read-only file, then the live turns and the
        conversation row are deleted. A conversation that belongs to an
        experiment stays with that experiment. A conversation whose turns
        change during the copy is left untouched and the file is removed.
        """
        conversation_id = int(conversation_id)
        archive_directory = (Path(self.db_path).parent / "archives").resolve()
        if Path(destination).resolve().parent != archive_directory:
            raise ValueError(
                "conversation archives must be stored in the workflow archives folder"
            )
        self._refuse_conversation_archive(channel_id, conversation_id)
        target = self._prepare_archive_target(destination)
        copied = self._archive_conversation_to(
            target, os.path.abspath(self.db_path), channel_id, conversation_id
        )
        try:
            with control.write(self) as conn:
                self._commit_conversation_archive(conn, channel_id, conversation_id, copied)
        except Exception:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(copied["path"])
            raise
        with self._connect() as conn:
            self._reclaim_free_pages(conn)
        return {
            "channel_id": channel_id,
            "conversation_id": conversation_id,
            "topic": copied["topic"],
            "turn_count": copied["turn_count"],
            "path": copied["path"],
            "size_bytes": copied["size_bytes"],
            "archive_sha256": copied["sha256"],
            "archived_at": copied["archived_at"],
            "archived": True,
        }

    def _refuse_conversation_archive(self, channel_id: str, conversation_id: int) -> None:
        """Refuse before any file is written. The write transaction checks again."""
        with self._connect() as conn:
            row = conn.execute(
                """SELECT experiment_id FROM conversations
                    WHERE channel_id=? AND conversation_id=?""",
                (channel_id, conversation_id),
            ).fetchone()
            if row is None:
                raise ConversationNotFound(channel_id, conversation_id)
            if row["experiment_id"]:
                raise ConversationArchiveRefused(
                    "this conversation belongs to an experiment; archive that experiment"
                )
            owned = conn.execute(
                """SELECT 1 FROM turns
                    WHERE channel_id=? AND conversation_id=?
                      AND experiment_id IS NOT NULL""",
                (channel_id, conversation_id),
            ).fetchone()
            if owned is not None:
                raise ConversationArchiveRefused(
                    "this conversation belongs to an experiment; archive that experiment"
                )
            if archived_conversation_file_for(
                str(Path(self.db_path).parent / "archives"),
                channel_id,
                conversation_id,
            ) is not None:
                raise ConversationArchiveRefused("this conversation is already archived")

    def _archive_conversation_to(
        self,
        target: Path,
        source: str,
        channel_id: str,
        conversation_id: int,
    ) -> dict[str, Any]:
        """Copy one conversation's rows. The caller deletes them after this returns."""
        temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.snapshot")
        compacted = target.with_name(f".{target.name}.{uuid.uuid4().hex}.compact")
        params = {"channel_id": channel_id, "conversation_id": conversation_id}
        try:
            with contextlib.closing(
                sqlite3.connect(str(temporary), uri=True, isolation_level=None)
            ) as conn:
                for statement in _SCHEMA_STATEMENTS:
                    conn.execute(statement)
                conn.execute(
                    "ATTACH DATABASE ? AS live", (Path(source).as_uri() + "?mode=ro",)
                )
                conn.execute("BEGIN")
                for table, where in _CONVERSATION_ARCHIVE_ROWS:
                    columns = ", ".join(
                        row[1] for row in conn.execute(f"PRAGMA main.table_info({table})")
                    )
                    copied = conn.execute(
                        f"INSERT INTO main.{table} ({columns}) "
                        f"SELECT {columns} FROM live.{table} WHERE {where}",
                        params,
                    ).rowcount
                    if table == "conversations" and not copied:
                        raise ConversationNotFound(channel_id, conversation_id)
                topic_row = conn.execute(
                    """SELECT topic FROM main.conversations
                        WHERE channel_id=? AND conversation_id=?""",
                    (channel_id, conversation_id),
                ).fetchone()
                turn_keys = [
                    str(row[0])
                    for row in conn.execute(
                        """SELECT turn_key FROM main.turns
                            WHERE channel_id=? AND conversation_id=?
                            ORDER BY turn_key""",
                        (channel_id, conversation_id),
                    ).fetchall()
                ]
                features = json.loads(conn.execute(
                    "SELECT value FROM main.diagnostics WHERE key='schema_features'"
                ).fetchone()[0])
                conn.execute(
                    "UPDATE main.diagnostics SET value=? WHERE key='schema_features'",
                    (json.dumps(sorted(
                        set(features) - {
                            control.FEATURE_CONTROL_V1,
                            control.FEATURE_CONVERSATION_ARCHIVE_V1,
                        }
                    )),),
                )
                conn.execute(f"PRAGMA main.user_version = {SCHEMA_VERSION}")
                conn.execute("COMMIT")
                conn.execute("DETACH DATABASE live")
                conn.execute("VACUUM INTO ?", (str(compacted),))
            os.replace(compacted, target)
            verified = self._verified_seal(target)
            return {
                **verified,
                "topic": topic_row[0] if topic_row is not None else None,
                "turn_keys": turn_keys,
                "turn_count": len(turn_keys),
                "archived_at": _utcnow_iso(),
            }
        except Exception:
            with contextlib.suppress(FileNotFoundError):
                target.unlink()
            raise
        finally:
            _remove_scratch(temporary, compacted)

    def _commit_conversation_archive(
        self,
        conn: sqlite3.Connection,
        channel_id: str,
        conversation_id: int,
        copied: dict[str, Any],
    ) -> None:
        """Record the archive and delete the live rows, or refuse and leave them."""
        row = conn.execute(
            """SELECT experiment_id FROM conversations
                WHERE channel_id=? AND conversation_id=?""",
            (channel_id, conversation_id),
        ).fetchone()
        if row is None:
            raise ConversationNotFound(channel_id, conversation_id)
        if row["experiment_id"]:
            raise ConversationArchiveRefused(
                "this conversation belongs to an experiment; archive that experiment"
            )
        live_keys = [
            str(item[0])
            for item in conn.execute(
                """SELECT turn_key FROM turns
                    WHERE channel_id=? AND conversation_id=?
                    ORDER BY turn_key""",
                (channel_id, conversation_id),
            ).fetchall()
        ]
        if live_keys != list(copied["turn_keys"]):
            raise ConversationArchiveRefused(
                "this conversation changed while it was being archived; archive it again"
            )
        if conn.execute(
            """SELECT 1 FROM turns
                WHERE channel_id=? AND conversation_id=?
                  AND experiment_id IS NOT NULL""",
            (channel_id, conversation_id),
        ).fetchone() is not None:
            raise ConversationArchiveRefused(
                "this conversation belongs to an experiment; archive that experiment"
            )
        deleted: dict[str, int] = {"prompt_slots": 0}
        self._delete_turn_records_in_txn(
            conn, list(copied["turn_keys"]), deleted, _has_prompt_slots(conn)
        )
        conn.execute(
            "DELETE FROM conversations WHERE channel_id=? AND conversation_id=?",
            (channel_id, conversation_id),
        )
        # The archive file is the only record. Once no live conversation uses
        # this channel, discard its counter; a later mint scans the archives
        # to avoid reusing the archived id.
        if conn.execute(
            "SELECT 1 FROM conversations WHERE channel_id=? LIMIT 1",
            (channel_id,),
        ).fetchone() is None:
            conn.execute(
                "DELETE FROM conversation_counters WHERE channel_id=?",
                (channel_id,),
            )

    def delete_archived_conversation(
        self, channel_id: str, conversation_id: int
    ) -> dict[str, Any]:
        """Remove an archived conversation's file."""
        conversation_id = int(conversation_id)
        path = archived_conversation_file_for(
            str(Path(self.db_path).parent / "archives"),
            channel_id,
            conversation_id,
        )
        if path is None:
            raise ConversationNotArchived(channel_id, conversation_id)
        file_removed = False
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)
            file_removed = True
        return {
            "channel_id": channel_id,
            "conversation_id": conversation_id,
            "path": path,
            "file_removed": file_removed,
        }

    def prune(
        self,
        retention_days: Optional[int] = None,
        max_bytes: Optional[int] = None,
        include_conversationless_turns: bool = False,
    ) -> dict[str, int]:
        """Bounded prune of spans/artifacts beyond the retention horizon, plus
        oldest-first eviction while over the size cap. Runs at sink startup and
        then hourly from the writer thread. Offload evidence is pruned by the
        same horizon and cap, one whole turn at a time. Runs incremental_vacuum.

        Conversations and turn records are exempt from the horizon (config §5)
        but not from the cap: once nothing else unbound is left to evict, the
        oldest finished turn records outside any bound experiment go, whole, so
        ``FW_OBS_DB_MAX_BYTES`` bounds the file (fix-nczr.2).

        Evidence of a bound experiment (`_BOUND_EXPERIMENTS_SQL`) is exempt
        from both the horizon and the cap. When it alone keeps the DB over the
        cap, the bytes it holds are recorded under
        `PRUNE_OVER_CAP_BOUND_DIAGNOSTIC`; nothing bound is deleted.

        Offload evidence of a turn with no finished turn record -- one that
        may still be running -- is exempt from the cap but not the horizon,
        which is what removes a crashed turn's orphans. Its bytes are reported
        beside the bound ones as ``in_flight_bytes`` (fix-q2fy).

        ``include_conversationless_turns`` (operator opt-in) also
        deletes conversation-less turn records (e.g. per-invocation CLI
        channels) older than the horizon, with their spans, artifacts and review
        notes — otherwise no
        retention knob ever reaches them.
        """
        if pruning_suppressed():
            return {"suppressed": 1}
        if retention_days is None:
            retention_days = _env_int("FW_OBS_RETENTION_DAYS", _DEFAULT_RETENTION_DAYS)
        if max_bytes is None:
            max_bytes = _env_int("FW_OBS_DB_MAX_BYTES", _DEFAULT_DB_MAX_BYTES)

        horizon_ns = int(
            (time.time() - retention_days * 86_400) * 1_000_000_000
        )
        horizon_moment = datetime.fromtimestamp(
            max(0.0, time.time() - retention_days * 86_400), tz=timezone.utc
        )
        horizon_key = horizon_moment.strftime("%Y%m%dT%H%M%S")
        # Offload evidence is stamped in this format (see
        # `observation_offloading.archive`), so the horizon compares as text.
        horizon_evidence = horizon_moment.strftime("%Y-%m-%dT%H:%M:%SZ")
        deleted = {
            "spans": 0, "artifacts": 0, "prompt_slots": 0,
            **{table: 0 for table in _OFFLOAD_EVIDENCE_TABLES},
        }
        bound = _BOUND_EXPERIMENTS_SQL + (
            _RELEASED_CLAUSE_SQL if control.present(self) else ""
        )
        unbound = f"(experiment_id IS NULL OR experiment_id NOT IN ({bound}))"
        bound_turns = f"SELECT turn_key FROM turns WHERE experiment_id IN ({bound})"
        # A turn's record is written when it ends, and offload evidence carries
        # no experiment id, so evidence with no finished turn record may belong
        # to a turn still running: the cap never evicts it, only the horizon
        # does (which is also what clears a crashed turn's orphans) (fix-q2fy).
        terminal = ",".join(f"'{status}'" for status in sorted(TERMINAL_TURN_STATUSES))
        finished_turns = f"SELECT turn_key FROM turns WHERE status IN ({terminal})"
        # The same two conditions on one turn record, re-checked by key just
        # before its turn's evidence or record is deleted (fix-ajir.25).
        finished_unbound = f"status IN ({terminal}) AND {unbound}"

        with self._connect() as conn:
            # As in `forget_channel`: retention deletes evidence text, and a
            # deleted cell must not survive in a page that still holds others.
            conn.execute("PRAGMA secure_delete=ON")
            has_prompt_slots = _has_prompt_slots(conn)

            def offload_unbound(chunk: list[str]) -> int:
                exempt = set(self._turn_keys_where(conn, chunk, f"experiment_id IN ({bound})"))
                keys = [key for key in chunk if key not in exempt]
                self._delete_offload_turns_in_txn(conn, keys, deleted)
                return len(keys)

            def offload_finished(chunk: list[str]) -> int:
                keys = self._turn_keys_where(conn, chunk, finished_unbound)
                self._delete_offload_turns_in_txn(conn, keys, deleted)
                return len(keys)

            def turn_records(chunk: list[str]) -> int:
                keys = self._turn_keys_where(conn, chunk, finished_unbound)
                self._delete_turn_records_in_txn(conn, keys, deleted, has_prompt_slots)
                return len(keys)

            # Each batch's victims are read outside any write transaction and
            # deleted by key in short ones, each delete re-checking the
            # condition that chose them (fix-ajir.25).
            for _ in range(_PRUNE_MAX_BATCHES):
                span_ids = [
                    str(row[0])
                    for row in conn.execute(
                        f"SELECT span_id FROM spans WHERE start_ns < ? AND {unbound} "
                        "LIMIT ?",
                        (horizon_ns, _PRUNE_BATCH_ROWS),
                    ).fetchall()
                ]
                deleted["spans"] += self._in_short_txns(
                    conn, span_ids, _PRUNE_TXN_ROWS,
                    lambda chunk: conn.execute(
                        f"DELETE FROM spans WHERE span_id IN ({_marks(chunk)}) "
                        f"AND start_ns < ? AND {unbound}",
                        (*chunk, horizon_ns),
                    ).rowcount,
                )
                artifact_ids = [
                    str(row[0])
                    for row in conn.execute(
                        "SELECT artifact_id FROM artifacts WHERE turn_key < ? "
                        f"AND {unbound} LIMIT ?",
                        (horizon_key, _PRUNE_BATCH_ROWS),
                    ).fetchall()
                ]
                deleted["artifacts"] += self._in_short_txns(
                    conn, artifact_ids, _PRUNE_TXN_ROWS,
                    lambda chunk: conn.execute(
                        f"DELETE FROM artifacts WHERE artifact_id IN ({_marks(chunk)}) "
                        f"AND turn_key < ? AND {unbound}",
                        (*chunk, horizon_key),
                    ).rowcount,
                )
                slot_keys: list[tuple[str, str]] = []
                if has_prompt_slots:
                    slot_keys = [
                        (str(row[0]), str(row[1]))
                        for row in conn.execute(
                            "SELECT turn_key, sha256 FROM prompt_slots WHERE turn_key < ? "
                            f"AND {unbound} LIMIT ?",
                            (horizon_key, _PRUNE_BATCH_ROWS),
                        ).fetchall()
                    ]
                    deleted["prompt_slots"] += self._in_short_txns(
                        conn, slot_keys, _PRUNE_TXN_ROWS,
                        lambda chunk: sum(
                            conn.execute(
                                "DELETE FROM prompt_slots WHERE turn_key=? AND sha256=? "
                                f"AND turn_key < ? AND {unbound}",
                                (*key, horizon_key),
                            ).rowcount
                            for key in chunk
                        ),
                    )
                # Offload evidence is aged by its TURN, like artifacts, so a
                # turn's observations go whole. A turn's age is its earliest
                # evidence write rather than its key, because a turn with no
                # bound turn key is keyed by its channel id, which does not
                # sort by time.
                aged_turns = self._offload_turns_in_txn(
                    conn, before=horizon_evidence, limit=_OFFLOAD_PRUNE_BATCH_TURNS,
                    exempt=bound_turns,
                )
                self._in_short_txns(conn, aged_turns, _PRUNE_TXN_TURNS, offload_unbound)
                if (
                    len(span_ids) < _PRUNE_BATCH_ROWS
                    and len(artifact_ids) < _PRUNE_BATCH_ROWS
                    and len(slot_keys) < _PRUNE_BATCH_ROWS
                    and len(aged_turns) < _OFFLOAD_PRUNE_BATCH_TURNS
                ):
                    break

            if include_conversationless_turns:
                deleted["conversationless_turns"] = 0
                for _ in range(_PRUNE_MAX_BATCHES):
                    conn.execute("BEGIN IMMEDIATE")
                    keys = [
                        r[0]
                        for r in conn.execute(
                            "SELECT turn_key FROM turns WHERE conversation_id IS NULL "
                            f"AND turn_key < ? AND {unbound} LIMIT ?",
                            (horizon_key, _PRUNE_BATCH_ROWS),
                        ).fetchall()
                    ]
                    self._delete_turn_records_in_txn(
                        conn, keys, deleted, has_prompt_slots
                    )
                    conn.commit()
                    deleted["conversationless_turns"] += len(keys)
                    if len(keys) < _PRUNE_BATCH_ROWS:
                        break

            # Size-cap eviction, oldest spans first (turn keys sort by time),
            # and the oldest offload evidence turns beside them: the evidence
            # shares this file, so it shares this cap. Each batch vacuums, so
            # the next measurement sees the pages the deletes freed.
            only_bound_left = False
            for _ in range(_PRUNE_MAX_BATCHES):
                if self.db_size_bytes() <= max_bytes:
                    break
                span_ids = [
                    str(row[0])
                    for row in conn.execute(
                        f"SELECT span_id FROM spans WHERE {unbound} "
                        "ORDER BY start_ns LIMIT ?",
                        (_PRUNE_BATCH_ROWS,),
                    ).fetchall()
                ]
                deleted["spans"] += self._in_short_txns(
                    conn, span_ids, _PRUNE_TXN_ROWS,
                    lambda chunk: conn.execute(
                        f"DELETE FROM spans WHERE span_id IN ({_marks(chunk)}) "
                        f"AND {unbound}",
                        chunk,
                    ).rowcount,
                )
                oldest_turns = self._offload_turns_in_txn(
                    conn, before=None, limit=_OFFLOAD_PRUNE_BATCH_TURNS,
                    exempt=bound_turns, only=finished_turns,
                )
                self._in_short_txns(conn, oldest_turns, _PRUNE_TXN_TURNS, offload_finished)
                # A prompt's pieces are evicted a whole turn at a time, oldest
                # turn first, beside the spans that referenced them.
                slot_turns: list[str] = []
                if has_prompt_slots:
                    slot_turns = [
                        str(row[0])
                        for row in conn.execute(
                            "SELECT DISTINCT turn_key FROM prompt_slots "
                            f"WHERE {unbound} ORDER BY turn_key LIMIT ?",
                            (_OFFLOAD_PRUNE_BATCH_TURNS,),
                        ).fetchall()
                    ]
                    deleted["prompt_slots"] += self._in_short_txns(
                        conn, slot_turns, _PRUNE_TXN_TURNS,
                        lambda chunk: conn.execute(
                            f"DELETE FROM prompt_slots WHERE turn_key IN ({_marks(chunk)}) "
                            f"AND {unbound}",
                            chunk,
                        ).rowcount,
                    )
                if not span_ids and not oldest_turns and not slot_turns:
                    # Nothing but turn records is left to evict, so they go
                    # too, oldest first and whole, or the cap is no bound
                    # (fix-nczr.2). Only finished turns outside any bound
                    # experiment: a bound experiment's turns are its
                    # denominator and never go by eviction [DR44]; a sealed
                    # or released one's go like any other (fix-ajir.24).
                    marks = ",".join("?" for _ in TERMINAL_TURN_STATUSES)
                    keys = [
                        str(row[0])
                        for row in conn.execute(
                            f"SELECT turn_key FROM turns WHERE {unbound} "
                            f"AND status IN ({marks}) ORDER BY turn_key LIMIT ?",
                            (*sorted(TERMINAL_TURN_STATUSES),
                             _OFFLOAD_PRUNE_BATCH_TURNS),
                        ).fetchall()
                    ]
                    deleted["turns"] = deleted.get("turns", 0) + self._in_short_txns(
                        conn, keys, _PRUNE_TXN_TURNS, turn_records
                    )
                    if not keys:
                        only_bound_left = True
                        break
                self._vacuum_in_steps(conn)
                if self._checkpoint_briefly(conn):
                    # A reader pins the WAL, so the size cannot drop in this
                    # pass, and each further batch would evict for nothing and
                    # block writers for another busy timeout here. The next
                    # pass carries on (fix-ajir.27).
                    break

            bound_bytes = (
                self._bound_evidence_bytes_in_txn(conn, bound, bound_turns)
                if only_bound_left else 0
            )
            in_flight_bytes = (
                self._in_flight_offload_bytes_in_txn(
                    conn, bound_turns, finished_turns
                )
                if only_bound_left else 0
            )
            if bound_bytes or in_flight_bytes:
                logger.warning(
                    f"Observability DB {self.db_path} is over FW_OBS_DB_MAX_BYTES "
                    f"({max_bytes}) and {bound_bytes} bytes of it belong to "
                    "unsealed experiments, which prune never evicts; seal them "
                    "or call release_experiment_evidence (fix-nczr.3); "
                    f"{in_flight_bytes} bytes are offload evidence of turns "
                    "with no finished record, which only the horizon evicts "
                    "(fix-q2fy)"
                )
                self.set_diagnostic(conn, PRUNE_OVER_CAP_BOUND_DIAGNOSTIC, {
                    "bound_bytes": bound_bytes,
                    "in_flight_bytes": in_flight_bytes,
                    "db_size_bytes": self.db_size_bytes(),
                    "max_bytes": max_bytes,
                })
            else:
                conn.execute(
                    "DELETE FROM diagnostics WHERE key=?",
                    (PRUNE_OVER_CAP_BOUND_DIAGNOSTIC,),
                )
            # A clean writer has no diagnostic value once it has exited. Keep
            # a writer that recorded a warning through the normal horizon so
            # an operator can still see and acknowledge a recent failure.
            for key, value, updated_at in conn.execute(
                "SELECT key, value, updated_at FROM diagnostics WHERE key GLOB ?",
                (WRITER_HEALTH_KEY_PREFIX + "*",),
            ).fetchall():
                health = json.loads(value)
                inactive = not _writer_holds(
                    health.get(WRITER_INCARNATION_FIELD)
                )
                expired = updated_at < horizon_moment.isoformat()
                if inactive and (_writer_health_is_clean(health) or expired):
                    conn.execute("DELETE FROM diagnostics WHERE key=?", (key,))
            conn.execute("PRAGMA incremental_vacuum").fetchall()
            conn.commit()
            # Fold the deletes back into the main file now, so the evidence
            # they removed does not wait there for the next checkpoint.
            self._checkpoint_briefly(conn)

        return deleted

    @staticmethod
    def _in_short_txns(
        conn: sqlite3.Connection,
        keys: list[Any],
        size: int,
        delete: Callable[[list[Any]], int],
    ) -> int:
        """Call *delete* on *keys*, *size* at a time, each chunk in its own short
        write transaction followed by a pause, so a waiting writer gets in
        between (fix-ajir.25). *delete* re-checks by key the condition that
        chose the keys, since they were read outside the lock. Returns the sum
        of what *delete* returned."""
        total = 0
        for chunk in _chunked(list(keys), size):
            conn.execute("BEGIN IMMEDIATE")
            total += delete(chunk)
            conn.commit()
            time.sleep(_PRUNE_PAUSE_S)
        return total

    @staticmethod
    def _turn_keys_where(
        conn: sqlite3.Connection, keys: list[str], where: str
    ) -> list[str]:
        """Those of *keys* whose turn record *where* selects, looked up by key."""
        return [
            str(row[0])
            for row in conn.execute(
                f"SELECT turn_key FROM turns WHERE turn_key IN ({_marks(keys)}) "
                f"AND {where}",
                keys,
            ).fetchall()
        ]

    @staticmethod
    def _checkpoint_briefly(conn: sqlite3.Connection) -> bool:
        """Truncate the WAL, waiting at most `_PRUNE_CHECKPOINT_TIMEOUT_MS` for
        readers and writers (fix-ajir.39). True when it was busy, so the WAL
        could not be truncated in full."""
        timeout_ms = conn.execute("PRAGMA busy_timeout").fetchall()[0][0]
        conn.execute(f"PRAGMA busy_timeout={_PRUNE_CHECKPOINT_TIMEOUT_MS}")
        try:
            return bool(
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()[0][0]
            )
        finally:
            conn.execute(f"PRAGMA busy_timeout={int(timeout_ms)}")

    @staticmethod
    def _vacuum_in_steps(conn: sqlite3.Connection) -> None:
        """Return the free pages to the filesystem `_PRUNE_VACUUM_PAGES` at a
        time, each step its own transaction followed by a pause (fix-ajir.25).
        Bounded by the free pages counted first."""
        free = conn.execute("PRAGMA freelist_count").fetchall()[0][0]
        for _ in range(-(-free // _PRUNE_VACUUM_PAGES)):
            conn.execute(f"PRAGMA incremental_vacuum({_PRUNE_VACUUM_PAGES})").fetchall()
            conn.commit()
            time.sleep(_PRUNE_PAUSE_S)

    def _delete_turn_records_in_txn(
        self,
        conn: sqlite3.Connection,
        keys: list[str],
        deleted: dict[str, int],
        has_prompt_slots: bool,
    ) -> None:
        """Delete whole turns: the record, its spans, artifacts, prompt slots
        and offload evidence (review notes go by the `turns` delete trigger)."""
        for key in keys:
            conn.execute("DELETE FROM spans WHERE trace_id=?", (key,))
            conn.execute("DELETE FROM artifacts WHERE turn_key=?", (key,))
            if has_prompt_slots:
                deleted["prompt_slots"] += conn.execute(
                    "DELETE FROM prompt_slots WHERE turn_key=?", (key,)
                ).rowcount
            conn.execute("DELETE FROM turns WHERE turn_key=?", (key,))
        self._delete_offload_turns_in_txn(conn, keys, deleted)

    @staticmethod
    def _bound_evidence_bytes_in_txn(
        conn: sqlite3.Connection, bound: str, bound_turns: str
    ) -> int:
        """Payload bytes held by bound experiments: span attributes, artifact
        values and offload evidence text."""
        held = [
            f"SELECT SUM(length(attributes)) FROM spans WHERE experiment_id IN ({bound})",
            f"SELECT SUM(length(inline_value)) FROM artifacts WHERE experiment_id IN ({bound})",
        ]
        if "offload_evidence" in _present_offload_tables(conn):
            held.append(
                "SELECT SUM(length(text_utf8)) FROM offload_evidence "
                f"WHERE turn_key IN ({bound_turns})"
            )
        if _has_prompt_slots(conn):
            held.append(
                "SELECT SUM(length(text_utf8)) FROM prompt_slots "
                f"WHERE experiment_id IN ({bound})"
            )
        return int(conn.execute(
            "SELECT " + " + ".join(f"COALESCE(({sql}), 0)" for sql in held)
        ).fetchone()[0])

    @staticmethod
    def _in_flight_offload_bytes_in_txn(
        conn: sqlite3.Connection, bound_turns: str, finished_turns: str
    ) -> int:
        """Offload evidence text held by unbound turns with no finished record,
        which the cap leaves to the horizon (fix-q2fy)."""
        if "offload_evidence" not in _present_offload_tables(conn):
            return 0
        return int(conn.execute(
            "SELECT COALESCE(SUM(length(text_utf8)), 0) FROM offload_evidence "
            f"WHERE turn_key NOT IN ({finished_turns}) "
            f"AND turn_key NOT IN ({bound_turns})"
        ).fetchone()[0])

    @staticmethod
    def _offload_turns_in_txn(
        conn: sqlite3.Connection,
        *,
        before: Optional[str],
        limit: int,
        exempt: str,
        only: Optional[str] = None,
    ) -> list[str]:
        """The oldest offload-evidence turns, optionally only those begun before *before*.

        A turn's age is the earliest timestamp on any of its evidence,
        or event rows -- when the turn began -- so a turn is always dropped
        whole and never leaves an event whose evidence is gone. Turns *exempt* selects are never returned.
        When *only* is given, only turns it selects are returned.
        """
        tables = _present_offload_tables(conn)
        if not tables:
            return []
        having = "HAVING MIN(at) < ?" if before is not None else ""
        params: list[Any] = [before] if before is not None else []
        params.append(limit)
        dated = " UNION ALL ".join(
            f"SELECT turn_key, {_OFFLOAD_TABLE_TIMESTAMPS[table]} AS at FROM {table}"
            for table in tables
        )
        return [
            str(row[0])
            for row in conn.execute(
                f"SELECT turn_key FROM ({dated}) WHERE turn_key NOT IN ({exempt}) "
                + (f"AND turn_key IN ({only}) " if only is not None else "")
                + f"GROUP BY turn_key {having} "
                "ORDER BY MIN(at), turn_key LIMIT ?",
                params,
            ).fetchall()
        ]

    @staticmethod
    def _delete_offload_turns_in_txn(
        conn: sqlite3.Connection,
        turn_keys: list[str],
        deleted: dict[str, int],
    ) -> None:
        """Delete these turns' offload evidence, tallying rows by table."""
        tables = _present_offload_tables(conn)
        for chunk in _chunked(list(turn_keys)):
            marks = ",".join("?" for _ in chunk)
            for table in tables:
                deleted[table] = deleted.get(table, 0) + conn.execute(
                    f"DELETE FROM {table} WHERE turn_key IN ({marks})", chunk
                ).rowcount

    def offload_events(
        self,
        *,
        turn_key: Optional[str] = None,
        channel_id: Optional[str] = None,
        kind: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """The offload runtime's recorded events, oldest first.

        Every filter given must match. Each item carries the row's keys and
        capture record beside ``event_text``, the event as it was stored --
        the JSON the runtime recorded, with redaction applied when
        ``redaction`` is ``on`` -- and ``event``, that text parsed, or ``None``
        when it does not parse as a JSON object. A DB that predates the table
        reads as having no events.
        """
        clauses: list[str] = []
        params: list[Any] = []
        for column, value in (
            ("turn_key", turn_key), ("channel_id", channel_id), ("kind", kind),
        ):
            if value is not None:
                clauses.append(f"{column}=?")
                params.append(str(value))
        query = (
            "SELECT event_id, turn_key, channel_id, kind, event_json, "
            "redaction, redacted, recorded_at FROM offload_events"
        )
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY event_id"
        if limit is not None:
            query += " LIMIT ?"
            params.append(int(limit))
        with self._connect() as conn:
            if "offload_events" not in _present_offload_tables(conn):
                return []
            rows = conn.execute(query, params).fetchall()
        events: list[dict[str, Any]] = []
        for row in rows:
            text = str(row["event_json"])
            try:
                parsed = json.loads(text)
            except ValueError:
                parsed = None
            events.append({
                "event_id": int(row["event_id"]),
                "turn_key": str(row["turn_key"]),
                "channel_id": str(row["channel_id"]),
                "kind": str(row["kind"]),
                "event": parsed if isinstance(parsed, dict) else None,
                "event_text": text,
                "redaction": str(row["redaction"]),
                "redacted": bool(row["redacted"]),
                "recorded_at": str(row["recorded_at"]),
            })
        return events

    def forget_channel(self, channel_id: str) -> dict[str, int]:
        """First-class erasure: delete a channel across all tables, then
        checkpoint-truncate the WAL and reclaim pages.

        "All tables" includes the offload evidence tables, which hold the
        channel's archived execute responses. They are deleted in the same
        transaction as the turn records, by channel and by the channel's turn
        keys, whether or not a turn belonged to an experiment run.
        """
        deleted: dict[str, int] = {}
        with self._connect() as conn:
            # Deleted cells are zeroed rather than left in the free space of
            # pages that still hold other rows, so erased evidence text does
            # not survive in the file beside the rows that were kept.
            conn.execute("PRAGMA secure_delete=ON")
            conn.execute("BEGIN IMMEDIATE")
            touched_experiments = [
                row[0]
                for row in conn.execute(
                    "SELECT DISTINCT experiment_id FROM experiment_attempts "
                    "WHERE channel_id=?",
                    (channel_id,),
                ).fetchall()
            ]
            # `human_feedback` needs no delete of its own: the
            # `delete_turn_human_feedback` trigger removes a turn's review
            # notes with the turn, which is what erasure [R21] has to mean now
            # that the notes are the only feedback rows left.
            deleted["spans"] = conn.execute(
                "DELETE FROM spans WHERE channel_id=? OR trace_id IN "
                "(SELECT turn_key FROM turns WHERE channel_id=?)",
                (channel_id, channel_id),
            ).rowcount
            deleted["artifacts"] = conn.execute(
                "DELETE FROM artifacts WHERE channel_id=? OR turn_key IN "
                "(SELECT turn_key FROM turns WHERE channel_id=?)",
                (channel_id, channel_id),
            ).rowcount
            if _has_prompt_slots(conn):
                deleted["prompt_slots"] = conn.execute(
                    "DELETE FROM prompt_slots WHERE channel_id=? OR turn_key IN "
                    "(SELECT turn_key FROM turns WHERE channel_id=?)",
                    (channel_id, channel_id),
                ).rowcount
            for table in _present_offload_tables(conn):
                deleted[table] = conn.execute(
                    f"DELETE FROM {table} WHERE channel_id=? OR turn_key IN "
                    "(SELECT turn_key FROM turns WHERE channel_id=?)",
                    (channel_id, channel_id),
                ).rowcount
            deleted["turns"] = conn.execute(
                "DELETE FROM turns WHERE channel_id=?", (channel_id,)
            ).rowcount
            deleted["conversations"] = conn.execute(
                "DELETE FROM conversations WHERE channel_id=?", (channel_id,)
            ).rowcount
            # The experiment container `[XR15]`. An experiment is NOT the
            # channel's to delete -- 44 of its 45 attempts may live in other
            # channels -- but it must never stay scoreable once its turns are
            # gone, because after this its denominator is unreconstructable.
            # So: delete this channel's attempt rows, and mark every experiment
            # they belonged to terminally invalid. Ids collected BEFORE the
            # deletes, per [DR44].
            deleted["experiment_attempts"] = conn.execute(
                "DELETE FROM experiment_attempts WHERE channel_id=?", (channel_id,)
            ).rowcount
            invalidated = self.invalidate_experiments_in_txn(
                conn,
                touched_experiments,
                "turns_erased",
                f"turns erased by forget_channel for channel {channel_id!r}",
            )
            if invalidated:
                deleted["experiments_invalidated"] = invalidated
            conn.commit()
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            conn.execute("PRAGMA incremental_vacuum").fetchall()
            conn.commit()

        return deleted

    def clear_conversations(self) -> dict[str, int]:
        """Delete every recorded conversation and its turn-level observability.

        Training runs, writer diagnostics, and monotonic conversation counters
        survive. Keeping counters prevents a clear operation from reusing a
        conversation identity that may still be referenced outside this DB.

        This is the action the chatbot UI actually exposes, so it deletes
        every offload evidence row too, in the same transaction -- experiment
        runs' evidence included, as their experiment records are.
        """
        deleted: dict[str, int] = {}
        with self._connect() as conn:
            # Deleted cells are zeroed rather than left in the free space of
            # pages that still hold other rows, so erased evidence text does
            # not survive in the file beside the rows that were kept.
            conn.execute("PRAGMA secure_delete=ON")
            conn.execute("BEGIN IMMEDIATE")
            for table in (
                "experiment_evidence_runs",
                "experiment_attempts",
                "experiment_attempt_declarations",
                "experiments",
            ):
                deleted[table] = conn.execute(f"DELETE FROM {table}").rowcount
            offload_tables = _present_offload_tables(conn)
            slot_tables = ("prompt_slots",) if _has_prompt_slots(conn) else ()
            for table in (
                "spans", "artifacts", *offload_tables, *slot_tables,
                "turns", "conversations",
            ):
                deleted[table] = conn.execute(f"DELETE FROM {table}").rowcount
            conn.commit()
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            conn.execute("PRAGMA incremental_vacuum").fetchall()
            conn.commit()

        return deleted


class ReadOnlyObservabilityStore(ObservabilityStore):
    """Read-only view of an existing observability DB (the chatbot's debug
    layer). Never creates, migrates, or writes the file — the viewer must be
    able to open a post-mortem snapshot it does not own, and inspecting a DB
    must not mutate it. Construction raises when the file is absent/unopenable
    (``sqlite3.OperationalError``) or written by a different build, newer or
    older (``IncompatibleObservabilityDB``); callers degrade gracefully.
    """

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        conn = self._open_connection()
        try:
            found = conn.execute("PRAGMA user_version").fetchone()[0]
            if found > SCHEMA_VERSION:
                raise IncompatibleObservabilityDB(
                    f"{self.db_path} has schema v{found}; this build reads up to "
                    f"v{SCHEMA_VERSION}. Refusing to open a newer DB [R11]."
                )
            if found < SCHEMA_VERSION:
                # Same rule as the writable store (fresh schema, fix-49m.3):
                # an older store is refused up front with the reason, instead
                # of failing later on a column the reader assumes exists.
                raise IncompatibleObservabilityDB(
                    f"{self.db_path} has schema v{found}; this build reads "
                    f"v{SCHEMA_VERSION} only and carries no migration (fresh "
                    f"observability schema, fix-49m.3). Open it with a "
                    f"v{found} build."
                )
        finally:
            conn.close()
        self.schema_version = found
        self._features = self._load_features()

    def _open_connection(self, timeout: float = 30.0) -> sqlite3.Connection:
        conn = sqlite3.connect(
            Path(os.path.abspath(self.db_path)).as_uri() + "?mode=ro",
            uri=True,
            timeout=timeout,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        return conn

    def _connect(self, timeout: float = 30.0) -> "_ClosingConnection":
        return _ClosingConnection(self._open_connection(timeout=timeout))


def open_live_store(db_path: str, *, write: bool = False) -> Optional[ObservabilityStore]:
    """A workflow's live DB for a control read or write, never creating it.

    A read gets the read-only store, or None when the file is absent — every
    control read then answers empty. A write gets a `migrate=False` store, so a
    click never rewrites the schema diagnostics, and an absent file
    refuses with `control.ControlUnavailable` (design §2.1).
    """
    if not os.path.isfile(db_path):
        if write:
            raise control.ControlUnavailable(
                f"there is no live evidence database at {db_path}"
            )
        return None
    if write:
        return ObservabilityStore.open_for_annotation(db_path)
    return ReadOnlyObservabilityStore(db_path)


def open_live_store_for_write(db_path: str) -> ObservabilityStore:
    """The live DB for a control write that may create it.

    Creating an experiment or saving a benchmark version is a POST, and a
    workflow nobody has chatted with yet has no DB to record it in, so this is
    the one open that creates the file. Reads still use `open_live_store`.
    """
    if os.path.isfile(db_path):
        return open_live_store(db_path, write=True)
    return ObservabilityStore(db_path)


# ----------------------------------------------------------------------
# The sink: two queues + one daemon writer thread [R7][R8][R13]
# ----------------------------------------------------------------------


class SQLiteTraceSink:
    """TraceSink writing to an ObservabilityStore via a background thread.

    Never raises to callers. Turn records/labels ride a small dedicated queue
    (bounded-timeout put, then drop-with-log — the only case a turn record may
    drop in v1); spans ride a droppable queue bounded by FW_OBS_QUEUE_MAX
    (drop-and-count).
    """

    def __init__(self, db_path: str) -> None:
        self.store = ObservabilityStore(db_path)
        try:
            self._db_ino = os.stat(db_path).st_ino
        except OSError:
            self._db_ino = None
        self._redactor = Redactor()
        self._record_queue: queue.Queue = queue.Queue(maxsize=_RECORD_QUEUE_MAX)
        self._span_queue: queue.Queue = queue.Queue(
            maxsize=_env_int("FW_OBS_QUEUE_MAX", _DEFAULT_QUEUE_MAX)
        )
        self._closed = False
        self._stop = threading.Event()
        # Who this writer is, stamped into every health row it persists
        # (fix-dnb). The row outlives the writer, so without a name on it a
        # reader cannot tell one writer's whole run from two writers' halves —
        # and the handover between two halves is where records go missing
        # without being counted. `open` is also what tells a would-be archiver
        # in another process that this store is still being written to
        # (`_refuse_if_an_unreachable_writer_holds`).
        self._incarnation: dict[str, Any] = {
            "id": uuid.uuid4().hex,
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "started_at": _utcnow_iso(),
            "open": True,
        }
        # Quiesce handshake (fix-7de): a snapshot needs the writer to stop
        # touching the file, not to die. The lock serializes archivers, the
        # request/parked pair is the handshake with the writer thread. Both are
        # events rather than a Condition because the writer must be able to
        # notice a request while it is blocked on its own queue poll, and
        # because `close()` has to be able to release a parked writer by setting
        # `_stop` alone.
        self._quiesce_lock = threading.Lock()
        self._quiesce_request = threading.Event()
        self._quiesce_parked = threading.Event()
        self._health = {
            "spans_dropped": 0,
            "records_dropped": 0,
            "write_errors": 0,
            "busy_retries": 0,
            "refused_terminal_writes": 0,
            "sync_writes": 0,
            "sync_fallbacks": 0,
            "sync_write_ms_max": 0,
            "pending_retry_depth": 0,
            "sync_breaker_open": False,
            "last_error": None,
            # Which turns lost evidence, per §12.4. Bounded; see _count.
            "spans_dropped_turn_keys": [],
            "records_dropped_turn_keys": [],
            "dropped_turn_keys_elided": 0,
            WRITER_INCARNATION_FIELD: self._incarnation,
        }
        self._health_dirty = False
        self._health_lock = threading.Lock()
        # Sync-first write state (§2.4). The breaker deadline is a monotonic
        # timestamp; the ring holds terminal rows the sync path could not land.
        self._sync_lock = threading.Lock()
        self._sync_breaker_until = 0.0
        self._pending: "dict[str, tuple]" = {}
        # The zero baseline, published BEFORE the writer thread can count
        # anything (fix-485). Until this existed the first writer-health row
        # appeared only after the first counted event, so an external driver
        # that opened `evidence_run` on a fresh store — the ordinary shape when
        # a harness starts a server and then opens the gate — read
        # `health_before=None`, got `incomparable=True`, and lost the run to a
        # terminal `invalid` verdict it had no way to avoid.
        #
        # This is a measurement, not an assumption: these counters really are
        # zero at this instant, and the writer that publishes them is the writer
        # that will do the counting. It is also what keeps the honesty guard in
        # `evidence_run` armed — that guard fires only when there is a `before`
        # stamp to compare the `after` stamp against, so a run against a silent
        # writer is still reported as unmeasured rather than as clean.
        self._publish_baseline_health()
        self._last_prune = time.monotonic()
        self._writer = threading.Thread(
            target=self._writer_loop, name="fw-obs-writer", daemon=True
        )
        self._writer.start()
        # Opportunistic bounded prune at sink startup [R12]; the writer repeats
        # it every `_PRUNE_INTERVAL_S` (`_maybe_prune`).
        # Registered first, so the agent build's once-per-path prune
        # (`observation_offloading.state.prune_once`) does not repeat this one
        # inside the first turn. Imported here: that module imports this one.
        try:
            from fastworkflow.observation_offloading import state as offload_state

            offload_state.mark_pruned(self.store.db_path)
        except Exception as exc:  # the guard is an optimisation only
            logger.debug(f"Could not register startup prune: {exc!r}")
        try:
            self.store.prune()
        except Exception as exc:
            logger.warning(f"Observability startup prune failed: {exc!r}")

    # -- TraceSink protocol ---------------------------------------------

    def emit_span(self, span: tracing.Span) -> None:
        if self._closed:
            return
        try:
            snapshot = tracing.Span(
                span_id=span.span_id,
                trace_id=span.trace_id,
                name=span.name,
                kind=span.kind,
                parent_span_id=span.parent_span_id,
                channel_id=span.channel_id,
                command_name=span.command_name,
                context=span.context,
                start_ns=span.start_ns,
                end_ns=span.end_ns,
                status=span.status,
                attributes=dict(span.attributes),
                experiment_id=span.experiment_id,
                task_id=span.task_id,
                attempt=span.attempt,
                claim_epoch=span.claim_epoch,
                server_incarnation=span.server_incarnation,
                prompt_slots=span.prompt_slots,
            )
            self._span_queue.put_nowait(("span", snapshot))
        except queue.Full:
            # A span's trace_id IS the logical turn key (tracing.py), so the
            # affected turn is known here without extra plumbing.
            self._count("spans_dropped", turn_key=span.trace_id)
        except Exception as exc:
            self._count("write_errors", error=repr(exc))

    def emit_turn_record(self, record: Any) -> bool:
        """Write the turn record, synchronously by default. Returns "stored".

        Sync-first (§2.4 as amended by rulings I6/C8): EVERY turn-record
        emission — awaiting_user and terminal alike — takes the same path, so
        one logical turn can never be split across the sync and queued paths
        and arrive out of order. The queue is only the degraded fallback.

        The return value is the ack ruling I1 requires. The observability DB is
        the conversation record now, so a caller that drops turns out of its
        in-memory history has to know whether they were actually persisted:
        False means "queued, not yet durable" and the caller must defer its
        trim. Never raises; a caller that cannot use the ack can ignore it.
        """
        if self._closed:
            return False
        try:
            turn_row, artifact_rows = serialize_turn_result(record)
        except Exception as exc:
            self._count("write_errors", error=f"serialize: {exc!r}")
            return False

        if self._sync_available() and self._sync_write(turn_row, artifact_rows):
            self._forget_pending(turn_row["turn_key"])
            return True

        self._count("sync_fallbacks")
        self._queue_turn_row(turn_row, artifact_rows)
        return False

    def _sync_available(self) -> bool:
        with self._sync_lock:
            return time.monotonic() >= self._sync_breaker_until

    def _sync_write(
        self, turn_row: dict[str, Any], artifact_rows: list[dict[str, Any]]
    ) -> bool:
        """One short BEGIN IMMEDIATE on the caller thread. Never raises.

        Its own connection with a SHORT busy timeout (ruling C9): the default
        30 s would put a wedged DB in front of a user's turn for half a minute.
        On failure the breaker opens so a broken disk degrades to Phase-A
        queued behaviour instead of taxing every subsequent turn.
        """
        started = time.monotonic()
        conn = None
        try:
            conn = self.store._open_connection(
                timeout=float(
                    _env_int("FW_OBS_SYNC_WRITE_TIMEOUT_S", _DEFAULT_SYNC_WRITE_TIMEOUT_S)
                )
            )
            conn.execute("BEGIN IMMEDIATE")
            accepted = self.store.upsert_turn_row(
                conn, turn_row, artifact_rows, self._redactor
            )
            conn.commit()
        except Exception as exc:
            if conn is not None:
                self._rollback(conn)
            self._trip_sync_breaker(exc)
            return False
        finally:
            if conn is not None:
                with contextlib.suppress(Exception):
                    conn.close()
        if not accepted:
            self._count("refused_terminal_writes")
        elapsed_ms = int((time.monotonic() - started) * 1000)
        with self._health_lock:
            self._health["sync_writes"] = int(self._health["sync_writes"]) + 1
            if elapsed_ms > int(self._health["sync_write_ms_max"] or 0):
                self._health["sync_write_ms_max"] = elapsed_ms
            self._health_dirty = True
        # A refusal means a terminal row is already there: the turn IS durable,
        # which is what the ack promises. Only a failed write is not.
        return True

    def _trip_sync_breaker(self, exc: Exception) -> None:
        cooldown = _env_int(
            "FW_OBS_SYNC_BREAKER_COOLDOWN_S", _DEFAULT_SYNC_BREAKER_COOLDOWN_S
        )
        with self._sync_lock:
            self._sync_breaker_until = time.monotonic() + cooldown
        with self._health_lock:
            self._health["sync_breaker_open"] = True
            self._health_dirty = True
        self._count("write_errors", error=f"sync write: {exc!r}")

    def _queue_turn_row(
        self, turn_row: dict[str, Any], artifact_rows: list[dict[str, Any]]
    ) -> None:
        """Degraded path: reserve the ordinal, enqueue, and remember terminals.

        The ordinal is reserved synchronously in its own tiny transaction
        (ruling I6) so a record that rides the queue still sorts where it
        happened — otherwise a turn written while the DB was briefly wedged
        would land after turns that came later.
        """
        if (
            turn_row.get("conversation_id") is not None
            and turn_row.get("ordinal") is None
        ):
            turn_row["ordinal"] = self.store.reserve_turn_ordinal(
                turn_row["channel_id"],
                turn_row["conversation_id"],
                experiment_id=turn_row.get("experiment_id"),
                task_id=turn_row.get("task_id"),
                attempt=turn_row.get("attempt"),
            )
        if turn_row["status"] in TERMINAL_TURN_STATUSES:
            self._remember_pending(turn_row, artifact_rows)
        try:
            self._record_queue.put(
                ("turn", turn_row, artifact_rows, 0), timeout=_RECORD_PUT_TIMEOUT_S
            )
        except queue.Full:
            self._count("records_dropped", turn_key=turn_row.get("turn_key"))
            logger.warning(
                f"Observability turn-record queue full; DROPPED record for "
                f"{turn_row.get('turn_key')} [R13]"
            )
        except Exception as exc:
            self._count("write_errors", error=repr(exc))

    def _remember_pending(
        self, turn_row: dict[str, Any], artifact_rows: list[dict[str, Any]]
    ) -> None:
        """Hold a terminal row for retry until a write of it is confirmed."""
        with self._sync_lock:
            self._pending[turn_row["turn_key"]] = (turn_row, artifact_rows)
            while len(self._pending) > _PENDING_RETRY_MAX:
                # Oldest first: dict preserves insertion order, and the oldest
                # entry is the one whose turn has been unrecorded longest.
                oldest = next(iter(self._pending))
                del self._pending[oldest]
                self._count("records_dropped", turn_key=oldest)
                logger.warning(
                    f"Observability pending-retry ring full; giving up on "
                    f"turn record {oldest} [R13]"
                )
            depth = len(self._pending)
        with self._health_lock:
            self._health["pending_retry_depth"] = depth
            self._health_dirty = True

    def _forget_pending(self, turn_key: str) -> None:
        with self._sync_lock:
            if self._pending.pop(turn_key, None) is None:
                return
            depth = len(self._pending)
        with self._health_lock:
            self._health["pending_retry_depth"] = depth
            self._health_dirty = True

    def pending_retry_depth(self) -> int:
        """Terminal records still awaiting a confirmed write (tests, health)."""
        with self._sync_lock:
            return len(self._pending)

    def health_snapshot(self) -> dict[str, Any]:
        """A copy of the live counters, without waiting for the writer to persist.

        The `diagnostics` row lags by up to a heartbeat, so an evidence run that
        read only the row could snapshot a drop that had already happened as
        though it had not. Lists are copied so a caller holding two snapshots
        cannot find they are the same object.
        """
        with self._health_lock:
            snapshot = dict(self._health)
        for field in _DROP_TURN_KEY_FIELDS.values():
            snapshot[field] = list(snapshot.get(field) or ())
        return snapshot

    def _publish_baseline_health(self) -> None:
        """Publish this writer's opening counters.

        Never lowers what is already there: an existing row belongs to an
        earlier writer over the same DB and carries the drops it recorded, so
        writing zeros over it would erase evidence rather than establish a
        baseline. An insert-if-absent would achieve that much, but it leaves a
        reopened store's row untouched — including the incarnation stamp, so the
        row would go on naming a writer that had already died. The monotone merge
        does the same job without that side effect: the counters keep their
        floor, and the stamp names the writer that is actually running, which is
        what lets `health_delta` see a restart at all.

        Best-effort like every other write on this class: a store that
        cannot take the row degrades to reporting `incomparable` for an
        evidence run over it, which is the honest answer.
        """
        with self._health_lock:
            snapshot = dict(self._health)
        try:
            conn = self.store._open_connection()
            try:
                conn.execute("BEGIN IMMEDIATE")
                self.store.merge_writer_health_row(conn, snapshot)
                conn.commit()
            finally:
                conn.close()
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(f"Could not publish the writer-health baseline: {exc!r}")

    def persist_health(self) -> None:
        """Force the counters into the `diagnostics` row.

        Called at the end of an evidence run so the archived DB carries the same
        verdict the in-process delta reported; without it the archive can say
        "healthy" about a run that dropped records after the last heartbeat.
        """
        try:
            conn = self.store._open_connection()
            try:
                self._maybe_write_health(conn, force=True)
            finally:
                conn.close()
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(f"Could not persist writer health: {exc!r}")

    def record_conversation_label(
        self,
        channel_id: str,
        conversation_id: int,
        topic: Optional[str],
        summary: Optional[str],
    ) -> None:
        if self._closed:
            return
        try:
            self._record_queue.put(
                ("label", channel_id, conversation_id, topic, summary, 0),
                timeout=_RECORD_PUT_TIMEOUT_S,
            )
        except queue.Full:
            self._count("records_dropped")
        except Exception as exc:
            self._count("write_errors", error=repr(exc))

    # -- lifecycle -------------------------------------------------------

    def flush(self, timeout: float = 10.0) -> bool:
        """Block until everything enqueued so far is written (tests, close)."""
        done = threading.Event()
        try:
            self._record_queue.put(("flush", done), timeout=timeout)
        except queue.Full:
            return False
        return done.wait(timeout)

    def close(self, timeout: float = 10.0) -> None:
        """Stop signal + bounded join + final drain and commit. Idempotent.

        Emissions racing with close are dropped (the sink is closed); the
        writer drains everything already enqueued before exiting, so the last
        turn of a session is never lost.
        """
        if self._closed:
            return
        self._closed = True
        # Stamp the handover BEFORE the writer is told to stop, so the final
        # health write the writer thread makes on its way out already says this
        # writer is gone (fix-dnb). A NEW dict rather than a mutation: snapshots
        # taken earlier hold a reference to the old one and must keep reading
        # `open: True`, which is what they were true about.
        self._incarnation = {**self._incarnation, "open": False}
        with self._health_lock:
            self._health[WRITER_INCARNATION_FIELD] = self._incarnation
            self._health_dirty = True
        self._stop.set()
        # A parked writer releases on `_stop` alone, so an archive in flight
        # cannot wedge a close.
        self._writer.join(timeout)
        if self._writer.is_alive():
            logger.warning("Observability writer did not stop within timeout")
        # Belt and braces: the writer normally persists on its way out, but a
        # writer that died, hung, or timed out above leaves the row claiming an
        # open writer forever — and an open marker is what stops the next
        # archive of this store (`_refuse_if_an_unreachable_writer_holds`).
        #
        # Only into the file this writer actually opened. `get_observability_sink`
        # closes a sink whose DB was deleted or replaced underneath it, and
        # writing there would either resurrect a deleted file as an empty
        # schema-less database or stamp a successor's file with a dead writer's
        # row.
        if self._owns_its_db_file():
            self.persist_health()

    def _owns_its_db_file(self) -> bool:
        """Whether the file at this sink's path is still the file it opened."""
        try:
            return os.stat(self.store.db_path).st_ino == self._db_ino
        except OSError:
            return False

    @contextlib.contextmanager
    def quiesced(self, timeout: float = 10.0):
        """Hold this writer still, without closing it, for a snapshot.

        Everything a snapshot has to survive, in the order it has to happen:

        1. **Flush.** Whatever is already enqueued is written, so the archive
           carries the run it claims to and the queue has nothing left to land
           mid-snapshot.
        2. **Park.** The writer thread stops at the top of its loop and waits.
           This is what stops the heartbeat — the periodic health write that
           lands between two digests and produces the load-sensitive
           `SourceChangedDuringArchive` — along with the pending-retry ring and
           the breaker probe, which are on the same idle tick.
        3. **Settle.** The counters are persisted once, deliberately, and the
           WAL is checkpointed back into the main file, so what the digest
           covers is the whole store rather than a main file plus a sidecar that
           is still moving.

        Then the caller takes its snapshot and the writer is released. The sink
        is never closed and no second writer is created: the one-writer
        contract is about how many threads may write, not about whether the one
        that may is currently mid-stride.

        Raises `WriterStillOpen` if the writer cannot be brought to a stop —
        refusing is right when the alternative is a snapshot of a moving file.
        A sink whose thread is already gone quiesces trivially.
        """
        if not self._quiesce_lock.acquire(timeout=timeout):
            raise WriterStillOpen(
                f"another archive is already holding {self.store.db_path!r} "
                f"still; refusing to take a second snapshot of it"
            )
        try:
            if self._closed or not self._writer.is_alive():
                # Nothing to hold still. A closed sink's writer has already
                # drained, persisted and let go of its connection.
                yield
                return
            if not self.flush(timeout):
                raise WriterStillOpen(
                    f"the writer for {self.store.db_path!r} did not flush within "
                    f"{timeout}s, so a snapshot of it cannot claim to hold the "
                    f"records this run enqueued"
                )
            self._quiesce_request.set()
            try:
                deadline = time.monotonic() + timeout
                while not self._quiesce_parked.is_set():
                    if self._closed or not self._writer.is_alive():
                        break
                    if time.monotonic() >= deadline:
                        raise WriterStillOpen(
                            f"the writer for {self.store.db_path!r} did not park "
                            f"within {timeout}s; refusing to snapshot a store "
                            f"that is still being written"
                        )
                    time.sleep(_QUIESCE_POLL_S)
                self._settle_for_snapshot()
                yield
            finally:
                self._quiesce_request.clear()
        finally:
            self._quiesce_lock.release()

    def _park_if_quiescing(self) -> None:
        """Writer-thread side of `quiesced`. Called at the top of each loop."""
        if not self._quiesce_request.is_set():
            return
        self._quiesce_parked.set()
        try:
            while self._quiesce_request.is_set() and not self._stop.is_set():
                time.sleep(_QUIESCE_POLL_S)
        finally:
            self._quiesce_parked.clear()

    def _settle_for_snapshot(self) -> None:
        """Persist the counters and fold the WAL back in, with the writer parked.

        Both writes happen HERE rather than being left to the heartbeat, which is
        the point: they are the two writes that would otherwise have landed
        between the archive's `before` and `after` digests. Doing them under the
        quiesce makes them part of what is being archived instead of a change to
        it. Best-effort like every other write on this class: a checkpoint that
        cannot take the lock leaves a larger `-wal`, not a wrong archive, because
        the digest comparison is still the thing that decides.
        """
        try:
            conn = self.store._open_connection()
            try:
                self._maybe_write_health(conn, force=True)
                with contextlib.suppress(Exception):
                    conn.commit()
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            finally:
                conn.close()
        except Exception as exc:
            logger.warning(f"Could not settle the store for a snapshot: {exc!r}")

    # -- internals -------------------------------------------------------

    def _count(
        self, key: str, error: Optional[str] = None, turn_key: Optional[str] = None
    ) -> None:
        """Bump one health counter, and remember which turn a drop belonged to.

        `turn_key` exists because §12.4 requires dropped spans to be "reported
        with the affected turn keys": a count alone tells an evaluation that it
        lost evidence but not which turns are now incomplete, which is the only
        fact that lets a run be salvaged rather than discarded. Bounded, because a
        pathological run must not turn a drop counter into a memory leak — the
        elided count preserves the honesty of the set when the cap is hit.
        """
        with self._health_lock:
            self._health[key] = int(self._health.get(key) or 0) + 1
            if error is not None:
                self._health["last_error"] = error[:500]
            if turn_key and key in _DROP_TURN_KEY_FIELDS:
                affected = self._health[_DROP_TURN_KEY_FIELDS[key]]
                if turn_key not in affected:
                    if len(affected) < _DROP_TURN_KEY_MAX:
                        affected.append(turn_key)
                    else:
                        self._health["dropped_turn_keys_elided"] = (
                            int(self._health.get("dropped_turn_keys_elided") or 0) + 1
                        )
            self._health_dirty = True

    def _writer_loop(self) -> None:
        conn: Optional[sqlite3.Connection] = None
        try:
            conn = self.store._open_connection()
            while not self._stop.is_set():
                # The one place this thread stops touching the DB on request
                # (fix-7de). At the top of the loop, so a parked writer is
                # between batches and between heartbeats — holding no
                # transaction and owing no write.
                self._park_if_quiescing()
                self._maybe_prune()
                item = self._next_item()
                if item is None:
                    self._heartbeat(conn)
                    continue
                self._apply_batch(conn, [item] + self._drain_pending())
            # Final drain: everything enqueued before close() is written.
            while items := self._drain_pending():
                self._apply_batch(conn, items)
            # Then the retry ring, which holds terminal rows the queue may have
            # dropped — the last thing standing between a wedged-then-recovered
            # DB and a permanently missing turn.
            self._retry_pending(conn)
        except Exception as exc:  # writer must never crash the process
            self._count("write_errors", error=repr(exc))
            logger.warning(f"Observability writer loop error: {exc!r}")
        finally:
            if conn is not None:
                try:
                    self._maybe_write_health(conn, force=True)
                    conn.commit()
                except Exception:
                    pass
                conn.close()

    def _maybe_prune(self) -> None:
        """Re-run the startup prune once `_PRUNE_INTERVAL_S` has passed.

        On the writer thread, between batches, so it never races this sink's
        own writes, and after the quiesce check, so an archive never sees it.
        """
        if time.monotonic() - self._last_prune < _PRUNE_INTERVAL_S:
            return
        self._last_prune = time.monotonic()
        try:
            self.store.prune()
        except Exception as exc:  # a prune must never stop the writer
            logger.warning(f"Observability periodic prune failed: {exc!r}")

    def _heartbeat(self, conn: sqlite3.Connection) -> None:
        """Idle-tick work: flush health, retry the pending ring, re-arm the breaker.

        All three are deliberately off the turn path — this runs on the writer
        thread between drains, so a wedged DB costs a background retry rather
        than a user's latency.
        """
        self._retry_pending(conn)
        self._maybe_rearm_sync_breaker()
        self._maybe_write_health(conn)

    def _retry_pending(self, conn: sqlite3.Connection) -> None:
        """Re-write terminal rows the sync path could not land (ruling I1).

        The upsert is idempotent on turn_key, so a row the queue already
        delivered is claimed as an idempotent retry rather than refused.
        """
        with self._sync_lock:
            if not self._pending:
                return
            items = list(self._pending.items())
        landed = []
        for turn_key, (turn_row, artifact_rows) in items:
            try:
                conn.execute("BEGIN IMMEDIATE")
                self.store.upsert_turn_row(
                    conn, turn_row, artifact_rows, self._redactor
                )
                conn.commit()
            except Exception as exc:
                self._rollback(conn)
                self._count("write_errors", error=f"pending retry: {exc!r}")
                break  # still unhealthy; leave the rest for the next tick
            landed.append(turn_key)
        for turn_key in landed:
            self._forget_pending(turn_key)

    def _maybe_rearm_sync_breaker(self) -> None:
        """Close the breaker only after a write probe succeeds (ruling C9).

        The cooldown elapsing proves nothing about the DB, and re-arming blind
        would put the next user turn back in front of the same wedged file.
        The probe is a diagnostics upsert on the sync path's own connection —
        the same write shape, at the same busy timeout, off the turn path.
        """
        with self._sync_lock:
            if self._sync_breaker_until == 0.0:
                return
            if time.monotonic() < self._sync_breaker_until:
                return
        conn = None
        try:
            conn = self.store._open_connection(
                timeout=float(
                    _env_int("FW_OBS_SYNC_WRITE_TIMEOUT_S", _DEFAULT_SYNC_WRITE_TIMEOUT_S)
                )
            )
            conn.execute("BEGIN IMMEDIATE")
            self.store.set_diagnostic(
                conn, "sync_breaker_probe", {"at": _utcnow_iso()}
            )
            conn.commit()
        except Exception:
            # Still wedged: hold the breaker open for another cooldown rather
            # than probing on every idle tick.
            with self._sync_lock:
                self._sync_breaker_until = time.monotonic() + _env_int(
                    "FW_OBS_SYNC_BREAKER_COOLDOWN_S", _DEFAULT_SYNC_BREAKER_COOLDOWN_S
                )
            return
        finally:
            if conn is not None:
                with contextlib.suppress(Exception):
                    conn.close()
        with self._sync_lock:
            self._sync_breaker_until = 0.0
        with self._health_lock:
            self._health["sync_breaker_open"] = False
            self._health_dirty = True
        logger.info("Observability sync-write breaker re-armed after a successful probe")

    def _next_item(self) -> Any:
        """One item, records first; None on idle timeout (health heartbeat)."""
        try:
            return self._record_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            return self._span_queue.get(timeout=0.25)
        except queue.Empty:
            return None

    def _drain_pending(self, limit: int = 512) -> list:
        items = []
        for _ in range(limit):
            try:
                items.append(self._record_queue.get_nowait())
                continue
            except queue.Empty:
                pass
            try:
                items.append(self._span_queue.get_nowait())
            except queue.Empty:
                break
        return items

    def _apply_batch(self, conn: sqlite3.Connection, items: list) -> None:
        flush_events: list[threading.Event] = []
        spans: list[tracing.Span] = []
        try:
            conn.execute("BEGIN IMMEDIATE")
            for item in items:
                kind = item[0]
                if kind == "span":
                    spans.append(item[1])
                elif kind == "turn":
                    self._apply_turn(conn, item)
                elif kind == "label":
                    self._apply_label(conn, item)
                elif kind == "flush":
                    flush_events.append(item[1])
            if spans:
                self.store.upsert_span_rows(conn, spans, self._redactor)
            self._maybe_write_health(conn, in_txn=True)
            conn.commit()
        except sqlite3.OperationalError as exc:
            # SQLITE_BUSY under multi-process contention [R8].
            self._rollback(conn)
            self._count("busy_retries", error=repr(exc))
            self._requeue_records(items)
        except Exception as exc:
            self._rollback(conn)
            self._count("write_errors", error=repr(exc))
        finally:
            for event in flush_events:
                event.set()

    def _apply_turn(self, conn: sqlite3.Connection, item: tuple) -> None:
        _, turn_row, artifact_rows, _retries = item
        accepted = self.store.upsert_turn_row(
            conn, turn_row, artifact_rows, self._redactor
        )
        if not accepted:
            self._count("refused_terminal_writes")
        # The row landed, so the retry ring no longer owes anyone this turn.
        # Cleared inside the batch txn rather than after the commit: a commit
        # failure rolls the batch back and requeues it, and the ring entry is
        # re-added by that path if it is still needed.
        self._forget_pending(turn_row["turn_key"])

    def _apply_label(self, conn: sqlite3.Connection, item: tuple) -> None:
        _, channel_id, conversation_id, topic, summary, _retries = item
        # Labels are persisted text too — same [R20] sink-boundary scrub as
        # turn rows and span attributes.
        topic = self._redactor.redact(topic) if topic else topic
        summary = self._redactor.redact(summary) if summary else summary
        # Single enforcement point: uniquification inside the writer's own
        # transaction (ruling I9).
        self.store.apply_label_txn(conn, channel_id, conversation_id, topic, summary)

    def _requeue_records(self, items: list) -> None:
        """Bounded retry for turn records/labels on SQLITE_BUSY; spans drop."""
        for item in items:
            kind = item[0]
            if kind == "span":
                self._count("spans_dropped", turn_key=getattr(item[1], "trace_id", None))
                continue
            if kind == "flush":
                item[1].set()
                continue
            # A "turn" item carries its row at [1]; a "label" item has no turn.
            turn_key = item[1].get("turn_key") if kind == "turn" else None
            retries = item[-1]
            if retries >= _RECORD_BUSY_MAX_RETRIES:
                self._count("records_dropped", turn_key=turn_key)
                continue
            retried = item[:-1] + (retries + 1,)
            try:
                self._record_queue.put_nowait(retried)
            except queue.Full:
                self._count("records_dropped", turn_key=turn_key)

    @staticmethod
    def _rollback(conn: sqlite3.Connection) -> None:
        try:
            conn.rollback()
        except Exception:
            pass

    def _maybe_write_health(
        self, conn: sqlite3.Connection, force: bool = False, in_txn: bool = False
    ) -> None:
        with self._health_lock:
            if not (self._health_dirty or force):
                return
            snapshot = dict(self._health)
            self._health_dirty = False
        try:
            if not in_txn:
                conn.execute("BEGIN IMMEDIATE")
            # Merged, never replaced (fix-dnb): the heartbeat is the write that
            # used to reset a predecessor's counters to this writer's own.
            self.store.merge_writer_health_row(conn, snapshot)
            if not in_txn:
                conn.commit()
        except Exception:
            self._rollback(conn)
            with self._health_lock:
                self._health_dirty = True


# ----------------------------------------------------------------------
# Factory [R4]
# ----------------------------------------------------------------------

_sinks_lock = threading.Lock()
_sinks: dict[str, SQLiteTraceSink] = {}


def get_observability_sink(workflow_path: str) -> Optional[SQLiteTraceSink]:
    """The process-wide sink for a workflow's observability DB.

    One sink (one writer thread) per DB path; closed atexit. There is no switch:
    every caller gets a sink. Never raises — a store that cannot open degrades
    to ``None`` plus a warning, and that is the only way to get ``None``.
    """
    try:
        db_path = state_paths.observability_db(workflow_path)
        with _sinks_lock:
            sink = _sinks.get(db_path)
            if sink is not None and not sink._closed and _sink_is_stale(sink, db_path):
                # The DB file was deleted/replaced under the cached sink (its
                # writer would silently write into the old inode). Recycle.
                try:
                    sink.close(timeout=2.0)
                except Exception:
                    pass
                sink = None
            if sink is None or sink._closed:
                sink = SQLiteTraceSink(db_path)
                _sinks[db_path] = sink
            return sink
    except Exception as exc:
        logger.warning(f"Observability sink unavailable for {workflow_path}: {exc!r}")
        return None


def existing_observability_sink(
    workflow_path: str,
) -> Optional[SQLiteTraceSink]:
    """Return this process's live sink without constructing one.

    Never raises: `evidence_run` peeks through this and must not
    lose a run to a path-resolution error. None for "no live sink".
    """
    try:
        db_path = state_paths.observability_db(workflow_path)
        with _sinks_lock:
            sink = _sinks.get(db_path)
            if sink is None or sink._closed or _sink_is_stale(sink, db_path):
                return None
            return sink
    except Exception:
        return None


def sink_for_db_path(db_path: str) -> Optional[SQLiteTraceSink]:
    """Return this process's live writer for an exact DB path, if one exists."""
    resolved = os.path.realpath(db_path)
    with _sinks_lock:
        sink = next(
            (
                candidate
                for path, candidate in _sinks.items()
                if os.path.realpath(path) == resolved
            ),
            None,
        )
        if sink is None or sink._closed or _sink_is_stale(sink, db_path):
            return None
        return sink


def _sink_is_stale(sink: SQLiteTraceSink, db_path: str) -> bool:
    try:
        return os.stat(db_path).st_ino != sink._db_ino
    except OSError:
        return True  # file gone


def close_all_sinks() -> None:
    with _sinks_lock:
        sinks = list(_sinks.values())
        _sinks.clear()
    for sink in sinks:
        try:
            sink.close()
        except Exception:
            pass


def close_sinks_under(directory: str) -> int:
    """Close this process's sinks whose DB lives under *directory*; return how many.

    For a caller about to remove a state root it created -- a test's temporary
    root, say -- so no writer thread is left writing into deleted files while
    sinks for other roots stay open.
    """
    root = os.path.realpath(directory) + os.sep
    with _sinks_lock:
        doomed = [
            path for path in _sinks
            if os.path.realpath(path).startswith(root)
        ]
        sinks = [_sinks.pop(path) for path in doomed]
    for sink in sinks:
        try:
            sink.close()
        except Exception:
            pass
    return len(sinks)


atexit.register(close_all_sinks)

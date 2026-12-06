"""
FastAPI application for FastWorkflow
Exposes FastWorkflow workflows as HTTP endpoints with synchronous and streaming execution

Implementation Status:
- ✅ All endpoints implemented per spec
- ✅ Session management and concurrency control  
- ✅ SQLite-backed conversation persistence
- ✅ Agent trace collection and inclusion in responses
- ✅ SSE streaming for real-time trace events (/invoke_agent_stream)
- ✅ Error handling with proper HTTP status codes
- ✅ Conversation history extraction and restoration
- ✅ Session resume with conversation_id support
- ✅ Direct action execution (bypasses parameter extraction)
- ✅ Graceful shutdown (30s)
- ✅ Complete conversation dump (all users, active or not)

Response contract for the turn endpoints (/invoke_agent, /invoke_agent_stream,
/invoke_assistant, /perform_action, and /initialize's startup_output): every one
of them answers with the public TurnOutput projection
{turn_key, status, failure_reason, answer, command_outputs, success}. The
non-streaming endpoints add the transport's `exec_state` and `traces` when
collected; the stream's terminal 'output' event carries the bare TurnOutput in
its `data`, inside a frame envelope that adds `seq` and the turn identity
(turns.TurnStreamChannel documents the frame types and the
order/deduplication/recovery rule).
As of v3.0 each CommandOutput carries a singular `command_response` (not a
`command_responses` list), and the legacy top-level `command_responses` key is
no longer emitted — clients should read `answer` and
`command_outputs[*].command_response`. See docs/turn_result_design_final.md
sections 1a, 8, 14.

HTTP status and turn outcome are different questions. A turn that fails, or that
suspends to ask the user something, is still a successful call: 200, with the
outcome in status/failure_reason/success. HTTP codes describe the transport.

See docs/fastworkflow_fastapi_spec.md for complete specification.
"""

import asyncio
import contextlib
import json
import logging
import os
import queue
import threading
import time
import traceback
from typing import Any, Optional
from contextlib import asynccontextmanager
import argparse

import uvicorn
from jwt.exceptions import PyJWTError as JWTError
from dotenv import dotenv_values

import fastworkflow
from fastworkflow.review import approval_binding
from fastworkflow.session import state_paths
from fastworkflow.experiment.readiness import runtime_readiness_snapshot
from fastworkflow.utils.logging import logger
from fastworkflow.engine.workflow_execution_context import UsePlanError

from fastapi import FastAPI, HTTPException, status, Depends, Header, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from starlette.middleware.base import BaseHTTPMiddleware

from .mcp_specific import setup_mcp, start_mcp_transport, stop_mcp_transport
from .utils import (
    EndSessionRequest,
    EndSessionResponse,
    StopTurnRequest,
    StopTurnResponse,
    SessionEndRefused,
    CHECKPOINT_REAP_INTERVAL_SECONDS,
    SHUTDOWN_DRAIN_SECONDS,
    ChannelSessionManager,
    MAX_CONVERSATION_TURNS_IN_MEMORY,
    ensure_topic_and_summary,
    persist_pending_after_turn,
    reserve_conversation_id,
    record_turn_feedback,
    assert_channel_owns_turn,
    FeedbackTurnNotFound,
    try_ensure_topic_and_summary,
    ConversationSummary,
    InitializationRequest,
    TokenResponse,
    InitializeResponse,
    SessionData,
    AgentInvokeRequest,
    InvokeRequest,
    apply_dspy_cache_choice,
    with_cache_notice,
    DSPY_CACHE_HEADER,
    PerformActionRequest,
    PostFeedbackRequest,
    observability_feedback,
    ActivateConversationRequest,
    DumpConversationsRequest,
    GenerateMCPTokenRequest,
    run_process_message_with_trace_stream,
    get_session_from_jwt,
    ensure_user_runtime_exists,
    refuse_registered_token_reissue,
    approval_surface_for,
    turn_approval_kwargs,
    set_chat_approval_surface,
    set_allow_request_cache_toggle,
    CHAT_APPROVAL_SURFACES,
    DEFAULT_CHAT_APPROVAL_SURFACE,
)
from .turns import (
    TurnRegistry,
    ExecState,
    AdmissionClosedError,
    ChannelBusyError,
    MAX_RETAINED_STARTUP_TURNS,
    STREAM_FORMAT_HEADER,
    STREAM_TURN_KEY_HEADER,
    TURN_RETENTION_SECONDS,
    TurnStreamChannel,
    encode_stream_frame,
    run_owned_turn,
    submit_turn,
    note_stream_frame,
    render_turn_response,
    resolve_logical_turn_key,
    request_turn_stop,
    compute_idempotency_key,
)
from . import checkpoint
from . import server_memory
from . import jwt_manager
from .parent_watch import start_parent_liveness_watch
from .jwt_manager import (
    create_access_token,
    create_refresh_token,
    verify_token,
    set_jwt_verification_mode,
    JWT_ACCESS_TOKEN_EXPIRE_MINUTES
)

from fastworkflow.session.conversation_history_io import (
    extract_turns_from_history,
    restore_history_from_turns,
)
from fastworkflow.session.conversation_labeling import (
    generate_topic_and_summary,
    resolve_topic_generation_timeout,
    topic_generation_timeout_seconds,
    TOPIC_GENERATION_MAX_RETRIES,
    TOPIC_GENERATION_TIMEOUT_ENV_VAR,
)
from fastworkflow.run_chatbot import composer
from . import compose_trace
from fastworkflow.run_fastapi_mcp.mcp_server import command_schema_listing
from fastworkflow.observability.store import ObservabilityStore
from fastworkflow.observability.store import get_observability_sink, writer_incarnation_id
from fastworkflow.experiment.runner import experiment_store_readiness

 
# ============================================================================
# Probe Logging Filter Middleware
# ============================================================================

# Paths that should not be logged unless they return non-200 status
PROBE_PATHS = {"/probes/healthz", "/probes/readyz"}


class ProbeLoggingFilterMiddleware(BaseHTTPMiddleware):
    """
    Middleware to suppress logging for Kubernetes probe endpoints.
    
    Probe endpoints (/probes/healthz, /probes/readyz) are called frequently by
    Kubernetes and would generate excessive logs. This middleware only logs
    probe requests when they return a non-200 status code.
    """
    
    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        
        # Only log probe endpoints if they return non-200 status
        if request.url.path in PROBE_PATHS and response.status_code != 200:
            logger.warning(
                f"Probe {request.url.path} returned status {response.status_code}"
            )
        
        return response


class ProbeAccessLogFilter(logging.Filter):
    """
    Filter to suppress successful probe requests from uvicorn's access logger.
    
    This prevents Kubernetes health check spam in access logs while preserving
    access logs for all other endpoints. Failed probes (non-200) are still logged
    via ProbeLoggingFilterMiddleware at WARNING level.
    """
    
    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        return not any(
            path in message and '" 200' in message for path in PROBE_PATHS
        )


# ============================================================================
# Readiness State Tracking
# ============================================================================

class ReadinessState:
    """
    Tracks the readiness state of the application.
    
    The application is considered ready when set_ready(True) is called,
    typically after successful initialization in the lifespan startup.
    
    Additional debug attributes (is_initialized, workflow_path_valid) are
    retained for production debugging but do not control readiness.
    """
    
    def __init__(self):
        self._is_ready = False
        self._experiment_store_readiness: dict[str, str] | None = None
        # Debug attributes - do not control readiness, used for diagnostics
        self._is_initialized = False
        self._workflow_path_valid = False
    
    def set_ready(self, value: bool = True):
        """Set the main readiness state. Called after successful initialization."""
        self._is_ready = value
    
    def set_initialized(self, value: bool = True):
        """Mark FastWorkflow as initialized (for debugging/diagnostics)."""
        self._is_initialized = value
    
    def set_workflow_path_valid(self, value: bool = True):
        """Mark workflow path as validated (for debugging/diagnostics)."""
        self._workflow_path_valid = value

    def set_experiment_store_readiness(
        self, value: dict[str, str] | None
    ) -> None:
        """Publish the exact store identity external controllers must target."""
        self._experiment_store_readiness = value
    
    def is_ready(self) -> bool:
        """Check if the application is ready to serve traffic."""
        return self._is_ready
    
    def get_status(self) -> dict:
        """Get detailed readiness status for debugging."""
        return {
            "ready": self._is_ready,
            "fastworkflow_initialized": self._is_initialized,
            "workflow_path_valid": self._workflow_path_valid
        }

    def get_experiment_store_readiness(self) -> dict[str, str] | None:
        return self._experiment_store_readiness


# Global readiness state
readiness_state = ReadinessState()


# ============================================================================
# Session Management
# ============================================================================

# Global session manager
session_manager = ChannelSessionManager()

# Global turn registry — owns every async turn execution (wait-or-defer).
turn_registry = TurnRegistry()
# Wire eviction to skip channels with a live turn (§3.6): never close a live
# turn's ctx mid-mutation.
session_manager.is_channel_busy = turn_registry.has_active
# end_session forgets the channel's turn pointer (stored turns stay).
session_manager.release_channel_turns = turn_registry.release_channel


# ============================================================================
# Dependencies
# ============================================================================

async def get_session_and_ensure_runtime(
    session: SessionData = Depends(get_session_from_jwt)
) -> SessionData:
    """
    FastAPI dependency that validates JWT token AND ensures user runtime exists.
    
    This dependency combines JWT token validation with automatic session creation.
    If the user's runtime doesn't exist in the session manager, it will be created
    automatically using the same logic as the /initialize endpoint (but without
    generating new JWT tokens).
    
    This is particularly useful for MCP endpoints where the client already has
    a valid JWT token but the server may have restarted or the session expired.
    
    Args:
        session: SessionData extracted and validated from JWT Bearer token
        
    Returns:
        SessionData: The same session data after ensuring runtime exists
        
    Raises:
        HTTPException: If token is invalid or session creation fails
        
    Example:
        Use as a dependency in FastAPI endpoints:
        ```python
        @app.post("/endpoint")
        async def endpoint(session: SessionData = Depends(get_session_and_ensure_runtime)):
            # session.channel_id can now safely be used with session_manager.
            # leased_session holds an eviction lease for the block, so the
            # runtime cannot be closed underneath the request that is using it.
            async with session_manager.leased_session(session.channel_id) as runtime:
                return await do_work(runtime)
        ```
    """        
    # Ensure the user runtime exists (creates if missing). Startup is NOT run
    # here: it is owned solely by /initialize as the first turn (§3.2), which
    # also prevents the dependency path from double-running startup (§3.5).
    await ensure_user_runtime_exists(
        channel_id=session.channel_id,
        session_manager=session_manager,
        workflow_path=ARGS.workflow_path,
        context=json.loads(ARGS.context) if ARGS.context else None,
        startup_command=None,
        startup_action=None,
        run_startup=False,
        http_bearer_token=session.http_bearer_token
    )
    
    return session


def _log_memory_bounds() -> None:
    """One INFO record naming every retention bound this process is running under.

    Byte annotations because a count cap is unauditable without the payload size
    it was sized against, and "(asserted)" because a previous revision of this
    work would have logged "off" even on a DSPy release that ignored the setting.
    """
    dspy_policy = server_memory.policy_status()
    if dspy_policy is None:
        # The policy installs from the server entrypoint, before the event loop.
        # Reaching here without one means the app was imported some other way.
        dspy_bounds = "dspy_policy=not installed (no server entrypoint)"
    else:
        asserted = "asserted" if dspy_policy.asserted else "NOT ASSERTED"
        owner = "claimed" if dspy_policy.async_owner_claimed else "unclaimed"
        dspy_bounds = (
            f"dspy_history=off ({asserted}), dspy_trace=off ({asserted}), "
            f"dspy_memory_cache={dspy_policy.memory_cache_entries} entries ({asserted}), "
            f"dspy_disk_cache={'off' if dspy_policy.disk_cache_off else 'ON'}, "
            f"dspy_policy_owner={owner}"
        )

    # Prune suppression is a CROSS-PROCESS contract and this is the process it
    # has to hold in: an evidence harness runs elsewhere, its suppress_pruning()
    # counter is in-process, and SQLiteTraceSink.__init__ prunes on construction
    # — so the env var has to be set before this server starts or it is already
    # too late. Reporting the value in effect at startup makes a silent
    # mis-setting visible at the one moment it can still be corrected.
    # fix-ajv.14; assertable via GET /probes/readyz?observability=true.
    try:
        from fastworkflow.observability import store as _obs

        logger.info(
            "observability: "
            f"pruning_suppressed={_obs.pruning_suppressed()} "
            f"({_obs.SUPPRESS_PRUNE_VAR}="
            f"{_obs.observability_config()[_obs.SUPPRESS_PRUNE_VAR]!r})"
        )
    except Exception as exc:  # never let a log line stop the server
        logger.warning(f"could not report observability configuration: {exc!r}")

    logger.info(
        "memory bounds active: "
        f"{session_manager.limits_summary()}, "
        f"max_retained_startup_turns={MAX_RETAINED_STARTUP_TURNS} "
        "(~17 MB at 450 KB payload), "
        f"turn_retention_seconds={TURN_RETENTION_SECONDS:.0f}, "
        f"max_conversation_turns_in_memory={MAX_CONVERSATION_TURNS_IN_MEMORY} "
        "(~9 MB per channel at 450 KB payload), "
        f"{dspy_bounds}"
    )


def _conversation_turns_for_summary(runtime) -> list[dict[str, Any]]:
    """Turns to summarize a conversation from.

    In-memory history is a bounded window of the newest turns, so summarizing it
    would silently produce "topic of the last N turns". The durable record is the
    whole conversation, and only each turn's summary is read, so the store
    projects to that field rather than handing back every turn's payload.

    The fallback returns whole in-memory turns, which is what the caller that
    also persists them (the no-active-conversation branch of /new_conversation)
    needs; that branch is reachable only when nothing is recorded yet.
    """
    store = runtime.observability_store
    if store is not None and runtime.active_conversation_id > 0:
        if summaries := store.conversation_summaries(
            runtime.channel_id, runtime.active_conversation_id
        ):
            return summaries
    return extract_turns_from_history(runtime.execution_context.conversation_history)


# ============================================================================
# FastAPI App Setup
# ============================================================================

def warm_first_turn(workflow_path: str) -> None:
    """Load what the first turn would otherwise load inside the user's wait: the trained intent heads (two
    checkpoints and tokenizers per context, plus the torch/transformers imports) and the planning commands.
    The server runs it on a background thread after readiness, so readiness does not wait for it; a turn that
    arrives first waits on the same load (``CommandRouter`` serialises construction). The caches are keyed by the
    resolved folder path, which is the ``Workflow``'s ``folderpath`` the turn path passes. Never raises."""
    try:
        from pathlib import Path

        resolved = str(Path(workflow_path).resolve())
        started = time.time()
        from fastworkflow.intent.router import warm_intent_heads

        warmed = warm_intent_heads(resolved)
        from fastworkflow.agent.workflow_agent import warm_planning_commands

        warm_planning_commands(resolved)
        logger.info(f"first-turn warm-up done in {time.time() - started:.1f}s: intent heads {warmed}")
    except Exception as error:  # noqa: BLE001 - warm-up must not stop the server
        logger.warning(f"first-turn warm-up failed: {type(error).__name__}: {error}")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Startup and shutdown hooks"""

    def initialize_fastworkflow_on_startup() -> None:
        env_vars: dict[str, str] = {}
        if ARGS.env_file_path:
            env_vars |= dotenv_values(ARGS.env_file_path)
        if ARGS.passwords_file_path:
            env_vars.update(dotenv_values(ARGS.passwords_file_path))
        fastworkflow.init(env_vars=env_vars)

        # A command that does not load is skipped by the server: log each one at startup. A workflow-wide problem (a
        # shared file such as startup_action.json or _workflow.py, or neither the agent model nor Jev set:
        # fastworkflow.core.no_agent_mode) stops it, naming the file.
        from fastworkflow.planning.command_preview import load_problems

        from fastworkflow.core import no_agent_mode

        problems = load_problems(ARGS.workflow_path, runtime=True)
        for problem in problems:
            if not problem.workflow_wide:
                logger.error(f"command file does not load, so the server does not serve it: {problem}")
        if startup_problems := [problem for problem in problems if problem.workflow_wide]:
            for problem in startup_problems:
                logger.critical(f"startup problem: {problem}")
            raise RuntimeError(f"startup problem: {'; '.join(startup_problems)}")

        # The detection chain is named once in the log (intent_detector.startup_report), with the contexts
        # that have no trained local model and run on the model matcher. A workflow that may not start that
        # way is reported here and refused where it always was, when its session starts.
        from fastworkflow.intent import intent_detector

        engine_problems, engine_notices = intent_detector.startup_report(ARGS.workflow_path, build=True)
        for notice in engine_notices:
            # The chain line. A warning only when it names a context with no trained local model.
            (logger.warning if "no trained local model" in notice else logger.info)(notice)
        for problem in engine_problems:
            logger.error(f"startup problem: {problem}")

        # Advisory: contexts with no get_state hook pin the sessions that hold them (read from the context
        # model, nothing instantiated). Not an error and no behaviour change.
        if (pin_line := checkpoint.startup_pinning_warning(ARGS.workflow_path)) is not None:
            logger.warning(f"{pin_line}")

        # A startup file that is not valid stops the server here, not at the first session.
        startup_action = fastworkflow.resolve_startup_action(
            ARGS.workflow_path, ARGS.startup_command, ARGS.startup_action)
        if startup_action is None and not ARGS.startup_command:
            # A command with no Signature runs only as the startup action. Said here, not refused: a session may pass
            # its own startup action when it is created; one that does not stands on no record.
            from fastworkflow.planning.command_preview import missing_startup_action_problem

            if (problem := missing_startup_action_problem(ARGS.workflow_path)) is not None:
                logger.error(f"startup problem: {problem}; a session that passes no startup_action starts on "
                             "no record")

        # The mode is named once at startup (no agent model: fastworkflow.core.no_agent_mode).
        if (mode_line := no_agent_mode.startup_line()) is not None:
            logger.info(mode_line)

        # A FastAPI process serves exactly one workflow. Pin it on the manager
        # now, before any lazily-built store reads it, so conversation, session
        # and checkpoint trees are namespaced under this workflow's state dir.
        session_manager.workflow_path = ARGS.workflow_path

        # Configure JWT verification mode based on CLI parameter
        set_jwt_verification_mode(ARGS.expect_encrypted_jwt)
        set_chat_approval_surface(ARGS.chat_approval_surface)
        set_allow_request_cache_toggle(ARGS.allow_request_cache_toggle)
        
        # Resolved here, after init() has loaded the workflow env files, and
        # validated before readiness — a cap that is going to reject traffic
        # should reject startup instead.
        resolved, source = session_manager.configure_max_live_sessions()
        logger.info(f"max_live_sessions={resolved} (source={source})")
        logger.info(f"session limits: {session_manager.limits_summary()}")

        # Same reasoning for the topic/summary deadline: resolved once here so a
        # malformed value rejects startup instead of failing every rotate at
        # runtime, and logged with its source so an operator can see whether
        # their override was actually picked up.
        timeout, timeout_source = resolve_topic_generation_timeout()
        attempts = TOPIC_GENERATION_MAX_RETRIES + 1
        logger.info(
            f"{TOPIC_GENERATION_TIMEOUT_ENV_VAR}={timeout} "
            f"(source={timeout_source}), attempts={attempts}"
        )
        if timeout * attempts >= SHUTDOWN_DRAIN_SECONDS:
            logger.warning(
                f"{TOPIC_GENERATION_TIMEOUT_ENV_VAR}={timeout} over {attempts} "
                f"attempt(s) can exceed the {SHUTDOWN_DRAIN_SECONDS}s shutdown "
                "drain, so a conversation rotate in flight when this process is "
                "asked to stop may be killed part-way through"
            )

        # Mark FastWorkflow as initialized for readiness probe
        readiness_state.set_initialized(True)
        
        # Validate workflow path for readiness probe
        if ARGS.workflow_path and os.path.exists(ARGS.workflow_path):
            readiness_state.set_workflow_path_valid(True)
            logger.info(f"Workflow path validated: {ARGS.workflow_path}")
        else:
            logger.warning(f"Workflow path not valid or not found: {ARGS.workflow_path}")
            readiness_state.set_workflow_path_valid(False)

        trace_sink = get_observability_sink(ARGS.workflow_path)
        # `writer_incarnation` is the health row a driver's evidence run reads
        # on a live DB other processes also write (single live DB design §5).
        readiness_state.set_experiment_store_readiness(
            {
                **experiment_store_readiness(trace_sink.store.db_path),
                "writer_incarnation": writer_incarnation_id(
                    trace_sink.health_snapshot()
                ),
            }
            if trace_sink is not None
            else None
        )

    async def wait_for_active_turns_to_complete(max_wait_seconds: int) -> list[str]:
        """Close admission, then drain. Returns the channels still busy at the deadline.

        Admission is closed first, and atomically with respect to submission, so
        a turn cannot be registered behind an empty scan and then be shut down
        underneath.
        """
        await turn_registry.close_admission()
        # The manager too: a channel created concurrently with shutdown would
        # otherwise be in neither the registry nor the session map when we scan.
        session_manager.close_admission()
        logger.info(f"Waiting up to {max_wait_seconds}s for active turns to complete...")
        start_time = time.time()
        while time.time() - start_time < max_wait_seconds:
            active_turns = session_manager.busy_channel_ids()
            if not active_turns:
                logger.info("All turns completed, shutting down gracefully")
                return []
            logger.debug(f"Waiting for {len(active_turns)} active turns: {active_turns}")
            await asyncio.sleep(0.5)

        remaining = session_manager.busy_channel_ids()
        if remaining:
            # Never snapshot or close a runtime that is still being mutated: the
            # snapshot would predate the work and would then be authoritative on
            # the next creation. Leave those to the host and say so loudly.
            logger.error(
                f"Shutdown deadline expired with {len(remaining)} channel(s) still "
                f"working: {remaining}. They will NOT be finalized or closed; "
                "queued work is left to process termination."
            )
        return remaining

    async def reap_checkpoints_periodically() -> None:
        """Drive checkpoint and pending-state retention. Neither store has a timer.

        A unique-channel workload writes a checkpoint per request that is never
        read again, so without this the namespace grows forever — which is what
        gates lowering the live-session cap in the first place. Abandoned
        suspended sessions accumulate the same way: nothing else reclaims one,
        because /cancel_pending needs a client that has already left.
        """
        while True:
            await asyncio.sleep(CHECKPOINT_REAP_INTERVAL_SECONDS)
            loop = asyncio.get_running_loop()
            try:
                outcome = await loop.run_in_executor(
                    None, session_manager.reap_checkpoints
                )
                # Attribute access, not getattr-with-default: this read named a
                # field that has never existed (`channels_reclaimed` vs
                # `reclaimed_channels`), and the default silently turned that
                # into "nothing was reclaimed" for every pass since retention
                # shipped. A plain access would have raised on the first run.
                if outcome.reclaimed_channels:
                    logger.info(
                        f"Reclaimed {outcome.reclaimed_channels} abandoned "
                        f"checkpoint(s)"
                    )
                if outcome.failures:
                    logger.warning(
                        f"{outcome.failures} checkpoint namespace entr(ies) could "
                        f"not be reclaimed"
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    f"Checkpoint reap pass failed ({type(exc).__name__}: {exc})"
                )

            # Idle pinned sessions are released only under pressure (live above the soft target); below it
            # nothing is ever expired. Its own try, like the passes around it.
            try:
                expired = await session_manager.expire_idle_under_pressure()
                if expired:
                    logger.info(f"Expired {expired} idle pinned session(s) (live count was above the soft target)")
                await loop.run_in_executor(None, session_manager.notice_store.reap)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(f"Idle-session expiry pass failed ({type(exc).__name__}: {exc})")

            # Separate try: a failure reclaiming one namespace must not stop the
            # other, or one persistent fault silently disables all retention.
            try:
                pending = await loop.run_in_executor(
                    None, session_manager.reap_pending_state
                )
                if pending.reclaimed:
                    logger.info(
                        f"Reclaimed {pending.reclaimed} abandoned suspended "
                        f"session(s); {pending.protected} were still live"
                    )
                if pending.unreadable:
                    logger.warning(
                        f"{pending.unreadable} pending-state blob(s) have no "
                        f"readable save time and were left in place"
                    )
                if pending.failures:
                    # reap already warns per blob and names the path. The
                    # aggregate is what says "retention is not keeping up",
                    # which a per-blob line buried among others does not.
                    logger.warning(
                        f"{pending.failures} pending-state blob(s) were selected "
                        f"for reclamation but could not be removed"
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    f"Pending-state reap pass failed ({type(exc).__name__}: {exc})"
                )

    async def stop_all_chat_sessions(skip_channel_ids: list[str]) -> None:
        # Write before closing: a context closed without a checkpoint loses
        # whatever it accumulated since its last retirement.
        written = session_manager.checkpoint_for_shutdown(skip_channel_ids)
        if written:
            logger.info(f"Checkpointed {written} channel(s) at shutdown")

        skip = set(skip_channel_ids)
        for channel_id in list(session_manager._sessions.keys()):
            if channel_id in skip:
                continue
            runtime = await session_manager.get_session(channel_id)
            if runtime:
                runtime.execution_context.close()

    reaper: asyncio.Task | None = None
    mcp_started = False
    try:
        initialize_fastworkflow_on_startup()
        # Log startup info AFTER init() so log level from env file is respected
        logger.info("FastWorkflow FastAPI service starting...")
        logger.info(f"Startup with CLI params: workflow_path={ARGS.workflow_path}, env_file_path={ARGS.env_file_path}, passwords_file_path={ARGS.passwords_file_path}")
        # Reconciliation needs the launch configuration as this process was
        # started with, so a redeployed value can be told apart from one the
        # application wrote.
        session_manager.set_launch_context(
            json.loads(ARGS.context) if ARGS.context else {}
        )
        # Take DSPy's async config ownership before any request coroutine can,
        # then report the bounds this process is actually running under.
        server_memory.claim_async_owner()
        _log_memory_bounds()
        # The MCP session manager must be running before the first MCP request is accepted: the library
        # starts it lazily and concurrent first requests race with that start (HTTP 500).
        await start_mcp_transport(mcp_mount)
        mcp_started = True
        # Mark application as ready to accept traffic
        readiness_state.set_ready(True)
        logger.info("Application ready to accept traffic")
        threading.Thread(
            target=warm_first_turn, args=(ARGS.workflow_path,), name="first-turn-warm-up", daemon=True
        ).start()
        reaper = asyncio.create_task(reap_checkpoints_periodically())
        yield
    finally:
        logger.info("FastWorkflow FastAPI service shutting down...")
        if reaper is not None:
            reaper.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await reaper
        still_busy = await wait_for_active_turns_to_complete(
            max_wait_seconds=SHUTDOWN_DRAIN_SECONDS
        )
        # There is no conversation-finalize step any more. It existed to append
        # turns the legacy store had not recorded yet; under sync-first turn
        # records (Phase 7 §2.4) a turn is durable by the time process_turn
        # returns, so at shutdown there is nothing left to persist and nothing
        # for the termination grace period to lose. Labeling was already off
        # this path. What remains is closing the sessions.
        await stop_all_chat_sessions(still_busy)
        if mcp_started:
            await stop_mcp_transport(mcp_mount)
        logger.info("FastWorkflow FastAPI service shutdown complete")


def load_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workflow_path", required=True)
    parser.add_argument("--env_file_path", required=False)
    parser.add_argument("--passwords_file_path", required=False)
    parser.add_argument("--context", required=False)  # JSON string
    parser.add_argument("--startup_command", required=False)
    parser.add_argument("--startup_action", required=False)  # JSON file path, or an inline JSON object
    parser.add_argument("--project_folderpath", required=False)
    parser.add_argument("--port", type=int, default=8000, help="Port to run the server on (default: 8000)")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind the server to (default: 0.0.0.0)")
    parser.add_argument("--expect_encrypted_jwt", action="store_true", default=False,
                       help="Enable JWT signature verification (default: unsigned tokens accepted for trusted networks)")
    parser.add_argument("--cors_origin", default=None,
                       help="Pin CORS to exactly this origin (e.g. http://127.0.0.1:9000). "
                            "Default: allow all origins (development posture).")
    parser.add_argument("--cors_loopback_only", action="store_true", default=False,
                       help="Pin CORS to loopback origins only (127.0.0.1/localhost/[::1], any "
                            "port) — tighter than the wide-open default, and resilient to port "
                            "forwarders that re-expose a UI on a different local port. Used by "
                            "for a server started by a local launcher that serves its own page [R19]. "
                            "Takes precedence over --cors_origin.")
    parser.add_argument("--enable_admin_endpoints", action="store_true", default=False,
                       help="Serve /admin/dump_all_conversations and "
                            "/admin/generate_mcp_token. Off by default: the dump reads every "
                            "channel's conversations and the token mint issues year-long "
                            "credentials, and nothing in the product calls either one "
                            "(`run_chatbot` spawns a server without this flag). While off "
                            "both routes 404 and are absent from the OpenAPI schema; while "
                            "on both additionally require a Bearer token.")
    parser.add_argument("--allow_request_cache_toggle", action="store_true", default=False,
                       help="Let a request's use_dspy_cache switch the process-wide LLM response cache "
                            "on or off (the memory bound stays in force and readiness stays green). Off by "
                            "default: the argument is ignored and reported in the X-FW-DSPy-Cache "
                            "response header, because one client could otherwise change every other "
                            "channel's behaviour. For a single local user (the chatbot launcher passes it); "
                            "the cache is otherwise chosen at start with FW_LM_CACHE=0.")
    parser.add_argument("--chat_approval_surface", choices=CHAT_APPROVAL_SURFACES,
                       default=DEFAULT_CHAT_APPROVAL_SURFACE,
                       help="The approval surface of POST /invoke_agent_stream (the MCP invoke_agent "
                            "tool) and POST /invoke_assistant. 'host' (default, strict): the same rule "
                            "/invoke_agent applies: needs a signature-checked JWT with a user_id "
                            "(--expect_encrypted_jwt), otherwise an approval-gated command is refused, "
                            "and the approval token is delivered in the response and must come back as "
                            "approval_token on the reply. 'channel' (the behaviour before 4.0.x): an "
                            "approval-gated command is asked and a plain yes approves it, with no "
                            "token; for a local development tool only. /invoke_agent and "
                            "/perform_action are always 'host'; this option never loosens them. "
                            "A launcher that starts a loopback server for a local client may pin 'channel'.")
    # Hidden: set by a launcher that spawns this server as a child, so an orphaned child exits
    # when the launching process disappears without a clean shutdown.
    parser.add_argument(
        "--parent_pid",
        type=int,
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser.parse_args()

ARGS = load_args()

# The two routes gated by --enable_admin_endpoints. Neither is reachable as an
# MCP tool (mcp_specific excludes both) and neither is called by run_chatbot, so
# the default-off posture costs the product nothing.
ADMIN_ENDPOINT_PATHS = ("/admin/dump_all_conversations", "/admin/generate_mcp_token")


def require_admin_enabled() -> None:
    """Refuse an admin route unless the operator opted in on the command line.

    The opt-in is the real control. A Bearer token is a weak second factor
    here, because /initialize mints one for any channel_id without
    credentials — on a reachable port, "authenticated" means little. What the
    flag buys is that the dangerous surface is not there at all unless someone
    asked for it, which is the posture the loopback binding was silently
    relied upon to provide.

    Disabled reads as 404, not 403, because a 403 confirms the route exists.
    That is also why this is declared as a route-level dependency rather than
    wrapping the JWT one: FastAPI solves route-level dependencies before the
    signature's, so a disabled server answers 404 without the bearer scheme
    ever getting a chance to answer 403 first.
    """
    if not ARGS.enable_admin_endpoints:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Not Found"
        )


app = FastAPI(
    title="FastWorkflow API",
    description="HTTP interface for FastWorkflow workflows with JWT authentication",
    version="1.0.0",
    lifespan=lifespan,
    swagger_ui_parameters={
        "persistAuthorization": True  # Remember Bearer token in Swagger UI
    }
)

# Configure OpenAPI security scheme for JWT Bearer tokens
# This enables the "Authorize" button in Swagger UI
# Note: The security scheme is automatically generated by HTTPBearer in utils.py,
# but we customize it here to improve the description and ensure proper integration
from fastapi.openapi.utils import get_openapi

def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    openapi_schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
    )
    
    # Enhance the auto-generated Bearer token security scheme with better documentation
    # The HTTPBearer dependency in utils.py creates the base scheme, we just improve it
    if "components" in openapi_schema and "securitySchemes" in openapi_schema["components"] and "BearerAuth" in openapi_schema["components"]["securitySchemes"]:
        openapi_schema["components"]["securitySchemes"]["BearerAuth"]["description"] = (
            "JWT access token from /initialize or /refresh_token endpoint. "
            "Enter ONLY the token (Swagger UI automatically adds 'Bearer ' prefix)"
        )
    
    # Apply security globally to all endpoints except public ones
    for path, path_item in openapi_schema["paths"].items():
        # Skip endpoints that don't require authentication (including probe endpoints)
        if path in ["/initialize", "/refresh_token", "/", "/probes/healthz", "/probes/readyz"]:
            continue
        for method in path_item:
            if method in ["get", "post", "put", "delete", "patch"] and "security" not in path_item[method]:
                path_item[method]["security"] = [{"BearerAuth": []}]

    # A disabled admin surface is not documented either: the schema is the one
    # thing a scanner reads before it starts guessing paths.
    if not ARGS.enable_admin_endpoints:
        for path in ADMIN_ENDPOINT_PATHS:
            openapi_schema["paths"].pop(path, None)

    app.openapi_schema = openapi_schema
    return app.openapi_schema

app.openapi = custom_openapi

# CORS middleware. --cors_loopback_only pins the allowlist to loopback origins
# on any port (the posture of a locally launched server — port forwarders re-expose a
# local client on other ports, so exact-origin pinning breaks legitimate access
# while loopback-only still excludes every routable origin) [R19 as amended].
# --cors_origin pins to exactly one origin — never a wildcard. Without either,
# the historical wide-open development posture is kept unchanged.
_LOOPBACK_ORIGIN_RE = r"^https?://(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$"
# Response headers a cross-origin reader may actually read. The streaming
# endpoint puts the execution key on the response head so a browser client
# holds its recovery handle before the first frame; without this the browser
# hides that header, and a client whose body dies would have nothing to poll
# with except the query it already submitted (fix-9eg.20.1).
_EXPOSED_RESPONSE_HEADERS = [STREAM_TURN_KEY_HEADER, STREAM_FORMAT_HEADER]
if ARGS.cors_loopback_only:
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=_LOOPBACK_ORIGIN_RE,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=_EXPOSED_RESPONSE_HEADERS,
    )
else:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[ARGS.cors_origin] if ARGS.cors_origin else ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=_EXPOSED_RESPONSE_HEADERS,
    )

# Probe logging filter middleware - suppresses logs for successful probe requests
app.add_middleware(ProbeLoggingFilterMiddleware)

# ============================================================================
# Endpoints
# ============================================================================

@app.get("/", response_class=HTMLResponse, operation_id="root")
async def root():
    """Root endpoint with health check and docs link"""
    return """
    <html>
        <head>
            <title>FastWorkflow API</title>
        </head>
        <body>
            <h1>FastWorkflow API is running!</h1>
            <p>For API testing, go to <a href="/docs">Swagger UI</a></p>
            <p>For API documentation, go to <a href="/redoc">ReDoc</a></p>
        </body>
    </html>
    """


# ============================================================================
# Kubernetes Probe Endpoints
# ============================================================================

@app.get(
    "/probes/healthz",
    operation_id="liveness_probe",
    status_code=status.HTTP_200_OK,
    responses={
        200: {"description": "Application is alive and running"},
        503: {"description": "Application is unhealthy"}
    },
    tags=["probes"]
)
async def liveness_probe() -> dict:
    """
    Liveness probe endpoint for Kubernetes.
    
    Determines whether the container is still running. If this probe fails,
    Kubernetes will restart the container.
    
    This endpoint checks basic application health:
    - The FastAPI application is responsive
    - The event loop is processing requests
    
    This endpoint is not logged unless it returns a non-200 status code
    to avoid excessive logging from frequent Kubernetes health checks.
    
    Returns:
        200 OK: {"status": "alive"} - Application is running normally
        503 Service Unavailable: Application is unhealthy
    """
    # Basic liveness check - if we can respond, we're alive
    # The application is considered "live" if it can process HTTP requests
    return {"status": "alive"}


@app.get(
    "/probes/readyz",
    operation_id="readiness_probe",
    status_code=status.HTTP_200_OK,
    responses={
        200: {"description": "Application is ready to accept traffic"},
        503: {"description": "Application is not ready to accept traffic"}
    },
    tags=["probes"]
)
async def readiness_probe(
    memory: bool = False, observability: bool = False, runtime: bool = False, sessions: bool = False
) -> JSONResponse:
    """
    Readiness probe endpoint for Kubernetes.
    
    Checks whether the container is ready to accept traffic. Kubernetes only
    routes traffic to containers that pass the readiness check.
    
    This endpoint verifies:
    - FastWorkflow has been initialized
    - The configured workflow path is valid and accessible
    - The DSPy memory policy is still in force (drift makes the pod unready
      rather than leaving it to leak quietly)

    Pass ``?memory=true`` for retention metrics (DSPy response-cache entries and
    bytes, in-memory conversation turns and bytes). They are off by default
    because computing them walks live objects, and probes are frequent.

    The response always carries ``sessions``: ``live`` (sessions held in this process), ``max_live`` (the
    cap) and ``over_target`` (live above the cap, which happens when sessions are pinned: a session whose
    state cannot be checkpointed is never evicted). Pass ``?sessions=true`` to add ``pinned`` (how many of
    them are) and ``busy_unassessed``; that runs each session's ``get_state`` hook, so it is off by default.

    Pass ``?observability=true`` for the observability configuration in effect
    in THIS process, including whether retention pruning is suppressed. An evidence
    harness drives this server from another process, where
    ``suppress_pruning()`` — an in-process counter — cannot reach; the only
    switch that crosses the boundary is ``FW_OBS_SUPPRESS_PRUNE``, and it has
    to be in this process's environment before it starts, because
    ``SQLiteTraceSink.__init__`` prunes opportunistically. Exposing the value
    in effect lets a harness ASSERT that its requirement took hold here rather
    than hope, and cite the answer in its bundle. fix-ajv.14.

    Pass ``?runtime=true`` for the credential-free snapshot of the effective
    runtime in this process (fix-qe2): the feature vector and manifest
    fingerprint registered at startup, the trained model version, the served
    command count, whether pruning is suppressed and the pid. This is what an experiment
    driver asserts against before admitting a paid request, and what the
    server stamps on an attempt when it binds (`runtime_snapshot_json`). An
    invalid runtime configuration makes the pod not ready.
    
    This endpoint is not logged unless it returns a non-200 status code
    to avoid excessive logging from frequent Kubernetes health checks.
    
    Returns:
        200 OK: {"status": "ready", "checks": {...}} - Ready to accept traffic
        503 Service Unavailable: {"status": "not_ready", "checks": {...}} - Not ready
    """
    status_info = readiness_state.get_status()

    drift = server_memory.check_policy_in_force()
    server_memory.log_policy_drift(drift)
    if drift:
        status_info["dspy_memory_policy"] = f"drifted: {drift}"
    elif server_memory.request_cache_off():
        status_info["dspy_response_cache"] = "off (a request turned it off; --allow_request_cache_toggle)"

    content: dict[str, Any] = {
        "status": "ready",
        "checks": status_info,
        "experiment_store_readiness": (
            readiness_state.get_experiment_store_readiness()
        ),
        "sessions": session_manager.session_counts(assess_pinned=sessions),
    }
    if memory:
        content["memory"] = {
            "live_sessions": len(session_manager._sessions),
            "retained_turns": len(turn_registry._by_key),
            "dspy_cache": server_memory.dspy_cache_metrics(),
            "conversations": server_memory.conversation_memory_metrics(
                list(session_manager._sessions.values())
            ),
        }

    if observability:
        from fastworkflow.observability import store as _obs

        content["observability"] = {
            "config": _obs.observability_config(),
            "pruning_suppressed": _obs.pruning_suppressed(),
            # Recording has no switch; this says whether the server holds a
            # live writer, which is false only when its store could not open.
            "enabled": _obs.existing_observability_sink(ARGS.workflow_path) is not None,
        }

    if runtime:
        try:
            runtime_snapshot = runtime_readiness_snapshot(ARGS.workflow_path)
        except Exception as exc:
            # Never a traceback or message here: the probe is unauthenticated
            # and an exception text can carry a path.
            runtime_snapshot = {
                "configuration_valid": False,
                "error_type": type(exc).__name__,
            }
        content["runtime"] = runtime_snapshot
        if not runtime_snapshot["configuration_valid"]:
            status_info["runtime_configuration"] = "invalid"

    if (
        readiness_state.is_ready()
        and "dspy_memory_policy" not in status_info
        and "runtime_configuration" not in status_info
    ):
        return JSONResponse(status_code=status.HTTP_200_OK, content=content)

    content["status"] = "not_ready"
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content=content
    )


# Every turn endpoint answers with the same shape, so it is described once.
# The distinction that matters to an integrator: 200 reports the TURN's outcome
# in `status`/`failure_reason`/`success`, and a failed turn is still a 200 — the
# HTTP code says whether the call worked, not whether the turn did.
TURN_RESPONSE_200_DESCRIPTION = (
    "Turn finished. Body is the turn's TurnOutput projection: "
    "{turn_key, exec_state, status, failure_reason, success, answer, "
    "command_outputs}, and, when collected, traces. A failed or awaiting_user "
    "turn is still a 200: read the outcome from status/failure_reason/success."
)
TURN_RESPONSE_202_DESCRIPTION = (
    "Turn still running past the wait window (wait-or-defer). Body is "
    "{turn_key, exec_state:'running'}; the execution keeps running and is "
    "rejoined by retrying the same request."
)


def _build_startup_work_fn(ctx, startup_command_str, startup_action):
    """Return a blocking work_fn that runs startup as a turn -> TurnOutput."""
    if startup_action is not None:
        if startup_action.workflow_id is None and ctx.app_workflow:
            startup_action.workflow_id = ctx.app_workflow.id
        return lambda: ctx.process_action_turn(startup_action)
    assistant_command = f"/{startup_command_str.lstrip('/')}"
    return lambda: ctx.process_turn(assistant_command)


def _initialize_response_from_execution(
    channel_id: str, user_id, execn
) -> tuple[int, InitializeResponse]:
    """Build the three-state InitializeResponse from a startup turn execution.

    Returns (http_status, response): 202 while running, 200 when done (with
    startup_output) or failed (with startup_error). Never a silently-empty
    result for a still-running startup (§3.3).
    """
    resp = InitializeResponse(
        access_token=create_access_token(channel_id, user_id),
        refresh_token=create_refresh_token(channel_id, user_id),
        token_type="bearer",
        expires_in=JWT_ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        startup_turn_key=execn.turn_key,
        startup_exec_state=execn.exec_state.value,
        # [R9] the logical key rides alongside the execution key once known.
        startup_logical_turn_key=execn.logical_turn_key,
    )
    if not execn.is_terminal:
        return status.HTTP_202_ACCEPTED, resp
    if execn.error is not None:
        resp.startup_error = execn.error
        return status.HTTP_200_OK, resp
    result = execn.result
    if result is not None and result.command_outputs:
        # startup_output is the startup turn's TurnOutput — the same projection
        # every other turn endpoint returns. Each command's own
        # command_response + artifacts are under startup_output.command_outputs.
        resp.startup_output = result
    return status.HTTP_200_OK, resp


def _tokens_only_response(channel_id: str, user_id) -> InitializeResponse:
    return InitializeResponse(
        access_token=create_access_token(channel_id, user_id),
        refresh_token=create_refresh_token(channel_id, user_id),
        token_type="bearer",
        expires_in=JWT_ACCESS_TOKEN_EXPIRE_MINUTES * 60,
    )


async def _submit_turn_endpoint(
    runtime,
    *,
    kind: str,
    work_fn,
    idempotency_args: tuple,
    wait_seconds: float,
    user_id=None,
    http_bearer_token=None,
):
    """Submit a turn for a turn endpoint, mapping ChannelBusyError -> 409.

    Single-flight is keyed off the registry's active-execution pointer (NOT
    runtime.lock.locked()): a retry with the same args rejoins the SAME
    execution; a *different* concurrent turn yields 409.
    """
    idempotency_key = compute_idempotency_key(
        runtime.channel_id, kind, *idempotency_args
    )
    try:
        return await submit_turn(
            runtime,
            turn_registry,
            work_fn,
            session_manager,
            wait_seconds=wait_seconds,
            kind=kind,
            idempotency_key=idempotency_key,
            user_id=user_id,
            http_bearer_token=http_bearer_token,
        )
    except ChannelBusyError as busy:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"A turn is already in progress for user: {runtime.channel_id} "
                f"(active turn {busy.execution.turn_key})"
            ),
        ) from busy


def _reject_if_busy(channel_id: str) -> None:
    """Reject conversation-mutating endpoints while a turn is active (§3.4).

    Keyed off the registry active-execution pointer (NOT runtime.lock.locked()):
    the lock is released while a request defers and across AWAITING_USER, so it
    is not a reliable "busy" signal.
    """
    if turn_registry.has_active(channel_id):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"A turn is already in progress for user: {channel_id}",
        )


def _hand_live_extras_to_execution(channel_id: str, delivered: dict) -> None:
    """Called inside the turn's work function, after the host's live approval fields are taken: put them
    on the running execution. The executing request fills it, so a duplicate request that rejoins the same
    execution (the first having answered 202) reads the same extras and cannot replace them with its own
    empty dict. The first response to render the finished turn delivers them, once."""
    if not delivered:
        return
    active = turn_registry._active_execution(channel_id)
    if active is not None:
        active.live_extras = dict(delivered)


def _turn_json_response(execn, channel_id: str) -> JSONResponse:
    """Render a turn endpoint execution: 200 done / 202 deferred / 409 or 500 on error."""
    if execn.error is not None:
        # 409: client conflict (e.g. resume with no suspended trajectory). 500: unexpected.
        error_status = getattr(execn, "http_status_on_error", None) or (
            status.HTTP_500_INTERNAL_SERVER_ERROR
        )
        if error_status == status.HTTP_409_CONFLICT:
            detail = (
                f"A turn cannot be resumed for user: {channel_id} "
                f"({execn.error})"
            )
        else:
            detail = (
                f"Internal error executing turn for channel_id "
                f"{channel_id}: {execn.error}"
            )
        raise HTTPException(status_code=error_status, detail=detail)
    code, body = render_turn_response(execn)
    return JSONResponse(content=body, status_code=code)


# ============================================================================
# GET /turns — serve turn state from the registry, then the observability store
# (fix-85g.9/.10; observability design §3.4/§4, rulings [R9]/[A39])
# ============================================================================

def _observability_store():
    """This workflow's ObservabilityStore, or None when the store could not be opened.

    Reuses the process-wide sink (one writer per DB path) that the channel
    runtimes already attach (``_create_channel_runtime``), so reads go against
    exactly the DB the sink writes.
    """
    from fastworkflow.observability.store import get_observability_sink

    sink = get_observability_sink(ARGS.workflow_path)
    return sink.store if sink is not None else None


def _turn_not_found(turn_key: str) -> HTTPException:
    """404 for unknown keys AND for keys owned by another channel.

    Deliberately indistinguishable ([A39]: the caller's JWT channel must match
    the record's channel — no bare-handle reads, and a foreign key must not
    even be confirmed to exist).
    """
    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Turn not found: {turn_key}",
    )


def _stored_turn_body(row: dict[str, Any]) -> dict[str, Any]:
    """Project a stored ``turns`` row into the GET /turns response body.

    The stored ``record_json`` (the full internal TurnResult, post-envelope and
    post-redaction [R10][R20]) is parsed into ``record``; the projection fields
    mirror ``render_turn_response`` so a poller reads one shape whichever side
    of the registry/store boundary answers. The store is keyed by the LOGICAL
    turn key, so here ``turn_key`` and ``logical_turn_key`` coincide.
    """
    try:
        record = json.loads(row.get("record_json") or "{}")
    except (TypeError, ValueError):
        record = {}
    turn_output = record.get("turn_output") or {}
    return {
        "turn_key": row["turn_key"],
        "logical_turn_key": row["turn_key"],
        "exec_state": ExecState.DONE.value,
        "status": row.get("status"),
        "failure_reason": row.get("failure_reason"),
        "success": bool(row.get("success")),
        "answer": row.get("answer") or "",
        "command_outputs": turn_output.get("command_outputs") or [],
        "record": record,
    }


def _span_bodies(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Span rows for the wire: attributes parsed from their stored JSON text."""
    spans = []
    for row in rows:
        span = dict(row)
        try:
            span["attributes"] = json.loads(span.get("attributes") or "{}")
        except (TypeError, ValueError):
            pass  # serve the raw text rather than dropping the span
        spans.append(span)
    return spans


@app.get(
    "/turns/latest",
    operation_id="get_latest_turn",
    response_model=None,
    status_code=status.HTTP_200_OK,
    responses={
        200: {
            "description": (
                "The turn running now on the caller's channel ({turn_key, exec_state:'running', "
                "logical_turn_key?}), else the channel's last stored turn (as GET /turns/{turn_key} serves "
                "it). Same 200-means-state-read semantics as GET /turns/{turn_key}."
            )
        },
        401: {"description": "Invalid or expired JWT token"},
        404: {"description": "The channel has no running or stored turn"},
    },
)
async def get_latest_turn(
    session: SessionData = Depends(get_session_from_jwt),
) -> JSONResponse:
    """
    Read the caller's most recent turn: the one running now, else the last stored one.

    For a client that started a turn and lost its handle (an MCP client whose own time-out fired
    before any frame or body reached it). The channel is the JWT's, never a parameter, so no other
    channel's turn can be named. Declared before /turns/{turn_key} so "latest" is not read as a key.
    """
    channel_id = session.channel_id

    if (active_key := turn_registry.active_turn_key(channel_id)) is not None and (
        execn := turn_registry.get(active_key)
    ) is not None:
        runtime = await session_manager.get_session(channel_id)
        resolve_logical_turn_key(execn, runtime, turn_registry)
        _, body = render_turn_response(execn)
        return JSONResponse(content=body, status_code=status.HTTP_200_OK)

    store = _observability_store()
    rows = (
        await _store_read(lambda: store.list_turns(channel_id=channel_id, limit=1))
        if store is not None
        else []
    )
    if not rows:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No turn found for this conversation",
        )
    row = await _store_read(store.get_turn, rows[0]["turn_key"])
    if row is None or row.get("channel_id") != channel_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No turn found for this conversation",
        )
    return JSONResponse(content=_stored_turn_body(row))


@app.get(
    "/turns/{turn_key}",
    operation_id="get_turn",
    response_model=None,
    status_code=status.HTTP_200_OK,
    responses={
        200: {
            "description": (
                "Execution state read successfully. In-flight: {turn_key, "
                "exec_state:'running', logical_turn_key?}. Completed and still "
                "in the registry: the TurnOutput projection (as the POST turn "
                "endpoints render it). Completed and served from the "
                "observability store: the projection plus the stored `record` "
                "(the full turn record). The turn's outcome lives in "
                "status/failure_reason/success — a failed turn is still a 200."
            )
        },
        401: {"description": "Invalid or expired JWT token"},
        404: {
            "description": (
                "Unknown turn key — or a turn belonging to another channel "
                "(indistinguishable by design)"
            )
        },
    },
)
async def get_turn(
    turn_key: str,
    session: SessionData = Depends(get_session_from_jwt),
) -> JSONResponse:
    """
    Read a turn's execution state / result by key (fix-85g.9, ruling [R9]).

    Consults the in-memory TurnRegistry FIRST (a still-running or retained
    recently-completed execution), then falls back to the observability store.
    Accepts either the EXECUTION key from a deferred 202 or a streaming turn's
    X-FW-Turn-Key header, or the LOGICAL turn key.

    The store is keyed by the logical key alone, so an execution key that has
    already retired is translated through the registry's bounded alias of
    recently retired executions (TURN_RETENTION_SECONDS). Without that step a
    caller holding only the execution key — which is all a streaming client
    has until its first frame arrives — would be told an answered turn does
    not exist.

    Authorization: the JWT channel must own the turn ([A39]); anything else is
    a 404 identical to an unknown key.
    """
    channel_id = session.channel_id

    if (execn := turn_registry.get_by_key_or_logical(turn_key)) is not None:
        if execn.channel_id != channel_id:
            raise _turn_not_found(turn_key)
        runtime = await session_manager.get_session(channel_id)
        resolve_logical_turn_key(execn, runtime, turn_registry)
        _, body = render_turn_response(execn)
        # GET transport semantics (85g §5.2): 200 means "execution state read
        # successfully", even mid-run — deferral/completion is `exec_state`,
        # the turn's outcome is `status`, and neither maps to an HTTP error.
        return JSONResponse(content=body, status_code=status.HTTP_200_OK)

    store_key = (
        turn_registry.resolve_retired_logical_key(turn_key, channel_id) or turn_key
    )
    store = _observability_store()
    row = await _store_read(store.get_turn, store_key) if store is not None else None
    if row is None or row.get("channel_id") != channel_id:
        raise _turn_not_found(turn_key)
    return JSONResponse(content=_stored_turn_body(row))


async def _store_read(fn, *args):
    """One observability-store read, off the event loop.

    Store connections carry a 30s busy timeout; a pathologically locked DB
    must stall only this request's worker thread, never every channel's event
    loop. WAL readers normally return immediately, so the executor hop is the
    only cost.
    """
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, fn, *args)


@app.get(
    "/turns/{turn_key}/trace",
    operation_id="get_turn_trace",
    response_model=None,
    status_code=status.HTTP_200_OK,
    responses={
        200: {
            "description": (
                "The turn's spans from the observability store, oldest first: "
                "{turn_key, logical_turn_key, spans}. Non-destructive and "
                "repeatable — the spans table is the replay buffer "
                "(fix-85g.10); the live streaming drain is unrelated."
            )
        },
        401: {"description": "Invalid or expired JWT token"},
        404: {
            "description": (
                "Unknown turn key — or a turn belonging to another channel "
                "(indistinguishable by design)"
            )
        },
    },
)
async def get_turn_trace(
    turn_key: str,
    session: SessionData = Depends(get_session_from_jwt),
) -> JSONResponse:
    """
    Non-destructive trace replay for one turn (fix-85g.10).

    Returns the turn's spans from the observability store (`spans.trace_id` ==
    the logical turn key), resolving an execution key through the registry
    first. Reading is repeatable: the destructive live trace-queue drain used
    for streaming is untouched by this endpoint. Same channel authorization as
    GET /turns/{turn_key} ([A39]).
    """
    channel_id = session.channel_id
    store = _observability_store()

    if (execn := turn_registry.get_by_key_or_logical(turn_key)) is not None:
        if execn.channel_id != channel_id:
            raise _turn_not_found(turn_key)
        runtime = await session_manager.get_session(channel_id)
        trace_id = resolve_logical_turn_key(execn, runtime, turn_registry)
        # Authorized via the registry record. No logical key yet means the
        # work has not begun — nothing can be in the replay buffer for it.
        spans = (
            _span_bodies(await _store_read(store.get_spans, trace_id))
            if store is not None and trace_id is not None
            else []
        )
        return JSONResponse(
            content={
                "turn_key": turn_key,
                "logical_turn_key": trace_id,
                "spans": spans,
            }
        )

    if store is None:
        raise _turn_not_found(turn_key)
    # A retired execution key still reaches its spans: the replay buffer is
    # keyed by the logical key, and the registry keeps that mapping for a
    # bounded window after the execution itself is gone (see get_turn).
    turn_key = (
        turn_registry.resolve_retired_logical_key(turn_key, channel_id) or turn_key
    )
    row = await _store_read(store.get_turn, turn_key)
    if row is not None:
        if row.get("channel_id") != channel_id:
            raise _turn_not_found(turn_key)
    else:
        # No turn row (e.g. a turn suspended before its record landed, read
        # after a restart): authorize from the spans themselves — every span
        # must carry this caller's channel. NULL-channel spans are never
        # served through this endpoint (no bare-handle reads [A39]).
        spans_rows = await _store_read(store.get_spans, turn_key)
        if not spans_rows or any(
            span.get("channel_id") != channel_id for span in spans_rows
        ):
            raise _turn_not_found(turn_key)
        return JSONResponse(
            content={
                "turn_key": turn_key,
                "logical_turn_key": turn_key,
                "spans": _span_bodies(spans_rows),
            }
        )
    return JSONResponse(
        content={
            "turn_key": turn_key,
            "logical_turn_key": turn_key,
            "spans": _span_bodies(await _store_read(store.get_spans, turn_key)),
        }
    )


@app.get(
    "/command_schemas",
    operation_id="get_command_schemas",
    status_code=status.HTTP_200_OK,
    responses={
        200: {
            "description": (
                "Every listed command of the channel's workflow, by qualified name: "
                "{kind: 'execution' | 'planning', input: <JSON Schema or null>, "
                "output: <JSON Schema or null>}. Framework and internal CME commands are "
                "not listed."
            )
        },
        401: {"description": "Invalid or expired JWT token"},
        404: {"description": "Session not found, or no workflow bound to it"},
    },
)
async def get_command_schemas(
    session: SessionData = Depends(get_session_and_ensure_runtime),
) -> dict[str, dict[str, Any]]:
    """
    The schemas a client needs to call each command and read its result (design 3.14).

    `input` is the command's `Signature.Input` JSON Schema, and `output` its `Signature.Output`
    JSON Schema when it declares one: a command's `command_response.output` in a turn is the
    instance of that `output` schema. The listing is read from the channel's app workflow, so a
    client sees the same commands the MCP tool listing and the agent see.
    """
    channel_id = session.channel_id
    async with session_manager.leased_session(channel_id) as runtime:
        if not runtime:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"User session not found: {channel_id}",
            )
        workflow = runtime.execution_context.app_workflow
        if workflow is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No workflow is bound to channel_id: {channel_id}",
            )
        folderpath = workflow.folderpath
    # Reading signatures imports workflow modules: keep that off the event loop.
    return await asyncio.get_running_loop().run_in_executor(None, command_schema_listing, folderpath)


# Upper bound on one composer call, in seconds. Module level so tests can shrink it.
COMPOSE_TIMEOUT_SECONDS = composer.SERVER_COMPOSE_BUDGET_SECONDS


def _compose_outcome(compose, request) -> tuple[str, Any]:
    """Run one composer; ``(outcome, value)`` and never raises, so an abandoned thread ends quietly.

    ``not_needed`` is the composer's own choice to show nothing (a form not worth showing, a lead that
    restates the answer): not a failure, so nothing is logged at WARNING.
    """
    try:
        value = compose(request)
        return ("not_needed", None) if value is composer.NOT_NEEDED else ("ok", value)
    except composer.ComposerUnavailable:
        return "no_model", None
    except Exception as exc:  # noqa: BLE001 - the composers already swallow these; this is the last line
        logger.warning(f"composer raised {type(exc).__name__}")
        return "failed", None


def _record_compose_span(kind, channel_id, turn_key, started_ns, outcome, results, duration_ms, diagnostics) -> None:
    """File one ``fw.compose`` span for a finished compose call. Runs in a worker thread, after the response is built.

    The turn key is the page's claim, so it is honoured only when the observability store holds that turn for the
    caller's own channel; any other key (unknown, foreign, malformed) records the span unattached and confirms
    nothing about the key. Never raises.
    """
    try:
        sink = get_observability_sink(ARGS.workflow_path)
        if sink is None:
            return
        trace_id = None
        if turn_key:
            row = sink.store.get_turn(turn_key)
            if row is not None and row.get("channel_id") == channel_id:
                trace_id = turn_key
        compose_trace.emit_compose_span(
            sink, kind=kind, channel_id=channel_id, turn_key=trace_id, started_ns=started_ns, outcome=outcome,
            results=results, duration_ms=duration_ms, model=composer.model_id(), diag=diagnostics)
    except Exception as exc:  # noqa: BLE001 - tracing never fails a compose response
        logger.warning(f"compose span not recorded: {exc!r}")


async def _compose_response(kind: str, key: str, compose, request, channel_id: str | None = None) -> dict[str, Any]:
    """The 200 body of a compose endpoint: ``{key: <verified JSON>}`` or ``{key: None, "reason": ...}``.

    Reads no session state and takes no session lease, so it can run while a turn runs. It does not call
    ``apply_dspy_cache_choice``: that reports a disagreeing value and never changes the process-wide cache; ``use_dspy_cache=false`` is honoured per
    call by the composer on its own LM copy.

    The composer runs in a worker thread, bounded by ``asyncio.wait_for``. A timeout cannot stop that
    thread: the call keeps running to completion in the threadpool and its result is discarded.
    ``_compose_outcome`` catches everything, so a late failure there is not an unhandled exception.
    """
    started = time.monotonic()
    started_ns = time.time_ns()
    count = len(request.results)
    # The answer-card composer fills this in its worker thread (the context is copied, the object is shared).
    diagnostics = composer.ComposeDiagnostics() if kind == "answer_card" else None
    token = composer.DIAGNOSTICS.set(diagnostics)
    try:
        outcome, value = await asyncio.wait_for(
            asyncio.to_thread(_compose_outcome, compose, request), timeout=COMPOSE_TIMEOUT_SECONDS
        )
    except asyncio.TimeoutError:
        outcome, value = "timeout", None
    finally:
        composer.DIAGNOSTICS.reset(token)
    if outcome == "ok" and value is None:
        outcome = "failed"
    # No user text, answer text or result data in this line: counts and short reason codes only.
    details = f"{diagnostics.summary()} " if diagnostics is not None else ""
    logger.info(
        f"compose {kind}: results={count} {details}outcome={key if outcome == 'ok' else outcome} "
        f"duration_ms={int((time.monotonic() - started) * 1000)}"
    )
    # Off the request path: the span is queued from a worker thread, so the response never waits on the store.
    try:
        asyncio.get_running_loop().run_in_executor(
            None, _record_compose_span, kind, channel_id, getattr(request, "turn_key", None), started_ns,
            outcome, count, int((time.monotonic() - started) * 1000), diagnostics)
    except Exception as exc:  # noqa: BLE001 - tracing never fails a compose response
        logger.warning(f"compose span not scheduled: {exc!r}")
    if outcome == "ok":
        return {key: value.model_dump(mode="json")}
    return {key: None, "reason": outcome}


@app.post(
    "/compose_answer_card",
    operation_id="compose_answer_card",
    status_code=status.HTTP_200_OK,
    responses={
        200: {
            "description": (
                "{card: <verified AnswerCard: v, lead, sections, blocks (the sections' blocks, flat, for a page without sections)>} or {card: null, reason: 'no_model' | 'failed' | 'timeout' | 'not_needed'}. "
                "Always 200; a null card means the client keeps its deterministic view."
            )
        },
        401: {"description": "Invalid or expired JWT token"},
        422: {"description": f"More than {composer.MAX_RESULTS} results, or an answer over {composer.MAX_ANSWER_CHARS} characters"},
    },
)
async def compose_answer_card(
    request: composer.AnswerCardRequest,
    session: SessionData = Depends(get_session_and_ensure_runtime),
) -> dict[str, Any]:
    """Compose a verified answer card for a turn's results with the response-generation model (a UI helper, not an MCP tool)."""
    return await _compose_response("answer_card", "card", composer.compose_answer_card, request, session.channel_id)


@app.post(
    "/compose_question_form",
    operation_id="compose_question_form",
    status_code=status.HTTP_200_OK,
    responses={
        200: {
            "description": (
                "{form: <grounded QuestionForm>} or {form: null, reason: 'no_model' | 'failed' | 'timeout' | 'not_needed'}. "
                "Always 200; a null form means the client keeps the plain question."
            )
        },
        401: {"description": "Invalid or expired JWT token"},
        422: {"description": f"More than {composer.MAX_RESULTS} results, or a question over {composer.MAX_TEXT_CHARS} characters"},
    },
)
async def compose_question_form(
    request: composer.QuestionFormRequest,
    session: SessionData = Depends(get_session_and_ensure_runtime),
) -> dict[str, Any]:
    """Compose a grounded form for a question put to the user (a UI helper, not an MCP tool)."""
    return await _compose_response("question_form", "form", composer.compose_question_form, request, session.channel_id)


@app.post(
    "/initialize",
    operation_id="rest_initialize",
    response_model=InitializeResponse,
    status_code=status.HTTP_200_OK,
    responses={
        200: {"description": "Session successfully initialized, JWT tokens returned with optional startup_output (the startup turn's TurnOutput projection)"},
        202: {"description": "Session initialized; startup turn still running (poll /initialize or /turns)"},
        400: {"description": "Both startup_command and startup_action provided, or user_id missing when startup provided"},
        422: {"description": "Empty channel_id, invalid paths, or missing env vars"},
        500: {"description": "Internal error during initialization"},
        503: {"description": "The server is at its live-session ceiling and no idle session could be released; "
                             "see the Retry-After header"}
    }
)
async def initialize(
    request: InitializationRequest, response: Response
) -> InitializeResponse:
    """
    Initialize a FastWorkflow session for a channel.

    Mints tokens + ensures the session and never blocks on long work. If a
    startup_command/startup_action is present it runs as the first turn
    (wait-or-defer): 200 with startup_output if it finishes within the wait
    window, else 202 with startup_turn_key. The "already exists" branch returns
    the SAME startup execution's three-state status (§3.3).

    A channel that is finished with can be released with POST /end_session.
    """
    try:
        channel_id = request.channel_id
        user_id = request.user_id
        logger.info(f"Initializing session for channel_id: {channel_id}, user_id: {user_id}")

        # Validate XOR: can't have both startup_command and startup_action
        if request.startup_command and request.startup_action:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot provide both startup_command and startup_action. Choose one or neither."
            )

        # Validate: if startup provided, user_id is required
        if (request.startup_command or request.startup_action) and not user_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="user_id is required when startup_command or startup_action is provided"
            )

        # Check if user already has an active session
        async with session_manager.leased_session(channel_id) as existing_runtime:
            if existing_runtime:
                refuse_registered_token_reissue(existing_runtime)
                if request.experiment_bootstrap is not None:
                    raise HTTPException(
                        status_code=status.HTTP_409_CONFLICT,
                        detail=(
                            "an experiment bootstrap cannot bind an existing "
                            "session"
                        ),
                    )
                logger.info(f"Session for channel_id {channel_id} already exists, generating new tokens")
                if startup_turn_key := (
                    existing_runtime.startup_turn_key
                    or turn_registry.active_turn_key(channel_id)
                ):
                    execn = turn_registry.get(startup_turn_key)
                    if execn is not None:
                        # [R9] best-effort refresh of the logical key before
                        # rendering (a running startup may have minted it).
                        resolve_logical_turn_key(
                            execn, existing_runtime, turn_registry
                        )
                        code, resp = _initialize_response_from_execution(
                            channel_id, user_id, execn
                        )
                        response.status_code = code
                        return resp
                # No startup turn for this session — plain token refresh.
                return _tokens_only_response(channel_id, user_id)

        startup_command_str = request.startup_command or ARGS.startup_command

        # Precedence, top wins: the request's startup_action; the process flag --startup_action; the
        # request's startup_command, else the process flag --startup_command; then, only when none of
        # the four is given, the workflow folder's startup_action.json.
        if request.startup_action:
            startup_action = fastworkflow.Action(**request.startup_action)
        elif ARGS.startup_action:
            startup_action = fastworkflow.load_startup_action(ARGS.startup_action)
        elif startup_command_str:
            startup_action = None
        else:
            startup_action = fastworkflow.workflow_startup_action(ARGS.workflow_path)

        # Per-session workflow context [R24]: the request field overrides the
        # server-level --context CLI arg for this session; absent means the
        # current (server-level) behavior. Applied at creation only.
        launch_context = (
            request.context
            if request.context is not None
            else (json.loads(ARGS.context) if ARGS.context else None)
        )

        # Create the session (startup is NOT run during creation; it is the
        # first turn, submitted below under the registry).
        await ensure_user_runtime_exists(
            channel_id=channel_id,
            session_manager=session_manager,
            workflow_path=ARGS.workflow_path,
            context=launch_context,
            startup_command=None,
            startup_action=None,
            run_startup=False,
            stream_format=(request.stream_format if request.stream_format in ("ndjson", "sse") else "ndjson"),
            experiment_bootstrap=request.experiment_bootstrap,
        )

        # A session that replaced one the server dropped carries a notice; this response delivers it, once.
        dropped_notice = session_manager.take_session_notice(channel_id)

        # No startup requested — just return tokens.
        if not (startup_command_str or startup_action):
            tokens = _tokens_only_response(channel_id, user_id)
            tokens.session_notice = dropped_notice
            return tokens

        async with session_manager.leased_session(channel_id) as runtime:
            if not runtime:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Runtime not found after creation for channel_id: {channel_id}"
                )

            ctx = runtime.execution_context
            logger.info(
                f"Submitting startup turn for channel_id {channel_id}: "
                f"{'action' if startup_action else 'command'}"
            )
            work_fn = _build_startup_work_fn(ctx, startup_command_str, startup_action)
            idempotency_key = compute_idempotency_key(
                channel_id,
                "initialize_startup",
                startup_command_str,
                startup_action.model_dump() if startup_action is not None else None,
            )
            try:
                execn = await submit_turn(
                    runtime,
                    turn_registry,
                    work_fn,
                    session_manager,
                    wait_seconds=request.timeout_seconds,
                    kind="initialize_startup",
                    idempotency_key=idempotency_key,
                    user_id=user_id,
                )
            except ChannelBusyError as busy:
                # A different turn is already active on this channel; report its key.
                execn = busy.execution

            runtime.startup_turn_key = execn.turn_key
            code, resp = _initialize_response_from_execution(channel_id, user_id, execn)
            resp.session_notice = dropped_notice
            response.status_code = code
            return resp

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error initializing session for channel_id: {request.channel_id}: {e}")
        traceback.print_exc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal error in initialize() for channel_id: {request.channel_id}",
        ) from e


@app.post(
    "/refresh_token",
    operation_id="refresh_token",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    responses={
        200: {"description": "New access token issued successfully"},
        401: {"description": "Invalid or expired refresh token"},
        404: {"description": "Session not found (session may have been cleaned up)"}
    }
)
async def refresh_token(
    authorization: str = Header(..., description="Refresh token in Bearer format")
) -> TokenResponse:
    """
    Refresh an access token using a valid refresh token.
    Returns a new access token and a new refresh token.
    
    Requires the refresh token to be passed in the Authorization header (Bearer token format).
    """
    try:
        # Validate Bearer token format
        if not authorization.startswith("Bearer "):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid Authorization header format. Expected: Bearer <refresh_token>",
                headers={"WWW-Authenticate": "Bearer"}
            )

        # Extract token
        refresh_token_str = authorization[7:]  # Remove "Bearer " prefix

        # Verify refresh token
        try:
            payload = verify_token(refresh_token_str, expected_type="refresh")
        except JWTError as e:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=f"Invalid or expired refresh token: {str(e)}",
                headers={"WWW-Authenticate": "Bearer"},
            ) from e

        # Extract channel_id and optional user_id from payload
        channel_id = payload["sub"]
        user_id = payload.get("uid")

        # Verify session still exists
        runtime = await session_manager.get_session(channel_id)
        if not runtime:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"User session not found: {channel_id} (may have been cleaned up)"
            )

        # Generate new tokens with same user_id
        new_access_token = create_access_token(channel_id, user_id)
        new_refresh_token = create_refresh_token(channel_id, user_id)

        logger.info(f"Refreshed tokens for channel_id: {channel_id}, user_id: {user_id}")

        return TokenResponse(
            access_token=new_access_token,
            refresh_token=new_refresh_token,
            token_type="bearer",
            expires_in=JWT_ACCESS_TOKEN_EXPIRE_MINUTES * 60  # Convert to seconds
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error refreshing token: {e}")
        traceback.print_exc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal error in refresh_token()",
        ) from e


def _use_plan_refusal(ctx, use_plan: Optional[str]) -> Optional[JSONResponse]:
    """The 400 answer for a ``use_plan`` the session cannot honour (an unknown planning command, one outside the current
    context, or a question waiting for its reply); None when it is absent or fine."""
    if not use_plan:
        return None
    try:
        ctx.check_use_plan(use_plan)
    except UsePlanError as error:
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST,
                            content={"detail": str(error), "reason": "use_plan_refused"})
    return None


@app.post(
    "/invoke_agent",
    operation_id="rest_invoke_agent",
    response_model=None,  # Use custom response to include traces
    status_code=status.HTTP_200_OK,
    responses={
        200: {"description": TURN_RESPONSE_200_DESCRIPTION},
        202: {"description": TURN_RESPONSE_202_DESCRIPTION},
        401: {"description": "Invalid or expired JWT token"},
        404: {"description": "Session not found"},
        409: {"description": "Concurrent turn already in progress"},
        504: {"description": "Command execution timed out"}
    }
)
async def invoke_agent(
    request: AgentInvokeRequest,
    session: SessionData = Depends(get_session_and_ensure_runtime)
) -> JSONResponse:
    """
    Submit a natural language query to the agent.
    Leading '/' characters are stripped for compatibility.
    
    Requires a valid JWT access token in the Authorization header (Bearer token format).
    """
    cache_notice = apply_dspy_cache_choice(request.use_dspy_cache)
    channel_id = session.channel_id
    user_id = session.user_id
    try:
        async with session_manager.leased_session(channel_id) as runtime:
            if not runtime:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"User session not found: {channel_id}"
                )

            ctx = runtime.execution_context
            if bad_plan := _use_plan_refusal(ctx, request.use_plan):
                return bad_plan
            user_query = request.user_query.lstrip('/')
            # Approval binding (ADR-EXP-025): an HTTP or MCP request is a host surface. Its identity
            # is verified only when the JWT signature is checked (owner answer 2).
            approval_surface = approval_surface_for(user_id)
            delivered: dict = {}

            def _work():
                output = ctx.process_turn(
                    user_query, unattended=request.unattended,
                    approval_surface=approval_surface, approval_token=request.approval_token,
                    **({"use_plan": request.use_plan} if request.use_plan else {}))
                delivered.update(approval_binding.take_host_delivery(ctx.app_workflow))
                _hand_live_extras_to_execution(channel_id, delivered)
                return output

            execn = await _submit_turn_endpoint(
                runtime,
                kind="invoke_agent",
                work_fn=_work,
                # A retry differing only in `unattended` is a different turn.
                idempotency_args=(user_query, *(("unattended",) if request.unattended else ()),
                                  *(("use_plan", request.use_plan) if request.use_plan else ())),
                wait_seconds=request.timeout_seconds,
                user_id=user_id,
                http_bearer_token=session.http_bearer_token,
            )
            return with_cache_notice(_turn_json_response(execn, channel_id), cache_notice)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in invoke_agent for user {channel_id}: {e}")
        traceback.print_exc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal error in invoke_agent() for channel_id: {channel_id}",
        ) from e


@app.post(
    "/invoke_agent_stream",
    operation_id="invoke_agent",
    responses={
        200: {
            "description": (
                "Stream of 'trace' events (and a non-terminal 'timeout' event "
                "if the delivery deadline passes while the turn keeps running) "
                "followed by exactly one terminal 'output' event carrying the "
                "turn's TurnOutput projection "
                "{turn_key, status, failure_reason, answer, command_outputs, "
                "success}. A failed or awaiting_user turn arrives as an "
                "'output' event, not an 'error' one. Every frame carries 'seq' "
                "(0-based, gapless, unique per stream) and the execution's "
                "'turn_key'; the X-FW-Turn-Key response header carries that key "
                "ahead of the first frame."
            ),
            "content": {
                "application/x-ndjson": {},
                "text/event-stream": {}
            }
        },
        202: {
            "description": (
                "This exact query is already running on this channel (a retried "
                "or duplicated submission). No second run was started and no "
                "body is served — the frames belong to the caller already "
                "reading them. Body: {turn_key, exec_state:'running', "
                "logical_turn_key?, reason:'duplicate_submission'}; poll "
                "GET /turns/{turn_key} rather than submitting again."
            )
        },
        401: {"description": "Invalid or expired JWT token"},
        404: {"description": "Session not found"},
        409: {"description": "A DIFFERENT turn is already in progress"},
        504: {"description": "Command execution timed out"}
    }
)
async def invoke_agent_stream(
    request: AgentInvokeRequest,
    session: SessionData = Depends(get_session_and_ensure_runtime)
):
    """
    Submit a natural language query to the agent and stream responses.
    
    Streams via NDJSON or SSE based on the session's stream_format preference
    (set once at /initialize). The X-FW-Stream-Format response header states
    which one this body uses, so a client reads the framing it was actually
    sent instead of assuming.
    - NDJSON: {"type":...,"seq":<n>,"turn_key":...,"logical_turn_key":...,
      "data":<payload>}, one object per line.
    - SSE: `id: <seq>` / `event: <type>` / `data: <payload>`; the payload is
      the same `data` alone, and the turn identity is in the X-FW-Turn-Key
      header.

    EVENT TYPES: 'trace' (one public agent↔workflow interaction); 'timeout'
    (NON-terminal — the request's delivery deadline passed, the turn still owns
    its executor, and its traces and output still follow: show "still working",
    do not resubmit); 'output' (TERMINAL — the turn's public TurnOutput
    projection {turn_key, status, failure_reason, answer, command_outputs,
    success}; a failed or awaiting_user turn arrives here, with a suspended
    turn's clarification question in `answer`); 'error' (TERMINAL — the turn
    produced no output at all).

    ORDER, DEDUPLICATION AND RECOVERY (see turns.TurnStreamChannel): frames are
    delivered in gapless `seq` order, exactly one terminal frame ends the body
    and nothing follows it, and a client drops a `seq` it has already rendered.
    A dropped connection is recovered by polling GET /turns/{turn_key} and,
    for the interactions a live body missed, the non-destructive
    GET /turns/{turn_key}/trace — never by resubmitting the query, which would
    be a second turn. Start from the execution key on the response header, but
    keep the `logical_turn_key` that the frames and every answer carry: the
    execution key resolves only while the turn is live (a chat execution is
    not a retained kind), whereas the store is keyed by the logical one. The
    stored record is authoritative wherever it and a partially read stream
    disagree. A retried
    submission of the identical query rejoins the live execution and is
    answered 202 with its key rather than a second body, so no two consumers
    ever read one stream.

    Requires a valid JWT access token in the Authorization header (Bearer token format); an MCP client sends the
    same Bearer token on its connection (from /initialize or /admin/generate_mcp_token) and passes no token as an
    argument of the tool. Without it the call is refused with 401.
    Without an agent model (LLM_AGENT unset) a turn may complete with the artifact ``fw_not_run`` on its last
    command output: the parts and planning-command steps that were not run here, with a suggested plan for the client.
    Exposed as the 'invoke_agent' tool for MCP clients.
    """
    cache_notice = apply_dspy_cache_choice(request.use_dspy_cache)
    channel_id = session.channel_id
    user_id = session.user_id

    # The lease covers the gap between lookup and registry admission. Once the
    # turn is registered the registry pointer keeps the channel busy, which is
    # what protects the runtime after this handler returns and the body is
    # still being produced.
    async with session_manager.leased_session(channel_id) as runtime:
        if not runtime:
            return JSONResponse(
                status_code=status.HTTP_404_NOT_FOUND,
                content={"detail": f"User session not found: {channel_id}"}
            )

        if bad_plan := _use_plan_refusal(runtime.execution_context, request.use_plan):
            return bad_plan

        # Events are queued by the owning turn and drained by the response body.
        # Separating them is the point: a client that disconnects stops draining,
        # while the turn runs to completion and retires itself normally. The
        # channel owns frame order, sequencing and turn identity (see
        # TurnStreamChannel for the order/deduplication contract).
        stream = TurnStreamChannel()
        # None under the default channel surface: the turn then gets no surface and no token, as before.
        chat_surface = approval_surface_for(user_id, scope="chat")
        delivered: dict = {}

        # First use of a session that replaced a dropped one: the output frame says so, once.
        stream_notice = session_manager.take_session_notice(channel_id)

        async def streaming_work() -> fastworkflow.TurnOutput:
            async def on_trace(trace_json: dict) -> None:
                await stream.emit("trace", trace_json)

            async def on_progress(progress_json: dict) -> None:
                # The stage the turn is in (fastworkflow.core.turn_progress); a client
                # that does not know the frame type ignores it.
                await stream.emit("progress", progress_json)

            async def on_timeout(detail: str) -> None:
                # NOT an 'error': the deadline governs delivery, not ownership.
                # run_process_message_with_trace_stream reports it and keeps
                # going, so the remaining traces and the output still follow —
                # which an 'error' frame both contradicted (it is terminal) and
                # misdescribed (the turn had not failed).
                await stream.emit(
                    "timeout",
                    {
                        "detail": detail,
                        "timeout_seconds": request.timeout_seconds,
                        "still_running": True,
                    },
                )

            turn_output = await run_process_message_with_trace_stream(
                runtime,
                request.user_query.lstrip("/"),
                request.timeout_seconds,
                session_manager,
                on_trace,
                user_id=user_id,
                on_timeout=on_timeout,
                unattended=request.unattended,
                on_progress=on_progress,
                approval_surface=chat_surface,
                approval_token=request.approval_token,
                delivered=delivered,
                use_plan=request.use_plan,
            )
            # The token rides this one live frame only: it is merged into the frame, never into the
            # TurnOutput, so the stored record and GET /turns never hold it. The queue is drained once
            # and not retained or logged (TurnStreamChannel).
            frame = {**turn_output.model_dump(mode="json"), **delivered}
            if stream_notice:
                frame["session_notice"] = stream_notice
            await stream.emit("output", frame)
            return turn_output

        async def owned_turn(execn) -> None:
            # Bind before the work can emit anything: every frame of this body
            # then names the execution that produced it, and the logical key as
            # soon as the workflow mints it mid-turn.
            stream.bind(
                execn.turn_key,
                lambda: resolve_logical_turn_key(execn, runtime, turn_registry),
            )
            stream.on_frame = lambda frame: note_stream_frame(execn, frame)

            async def finish_stream() -> None:
                """Deliver the terminal event, then end the body.

                Handed to run_owned_turn as its on_done so the response completes
                as soon as the turn does, instead of waiting on the post-turn
                conversation labeling. The error event has to go out ahead of the
                sentinel: the body's drain loop stops at the sentinel, so anything
                emitted after it is never read.

                An error recorded AFTER the work returned its output (the
                post-work trim and window bookkeeping inside run_owned_turn are
                in the same try) is not a second ending: the channel refuses it,
                the client keeps the answer it already has, and the failure
                stays in the log and in the execution's record.
                """
                if execn.error is not None and not stream.terminated:
                    await stream.emit(
                        "error",
                        {
                            "detail": (
                                "Internal error in invoke_agent_stream() for "
                                f"channel_id: {channel_id}"
                            )
                        },
                    )
                stream.close()

            try:
                await run_owned_turn(
                    runtime,
                    turn_registry,
                    execn,
                    streaming_work,
                    session_manager,
                    on_done=finish_stream,
                )
            finally:
                # Kept as the guarantee, not the normal path: finish_stream has
                # already ended the body. Closing twice is a no-op, whereas a
                # missing sentinel - run_owned_turn raising before its finally,
                # or finish_stream itself failing - would hang the client
                # forever.
                stream.close()

        # Which execution this request launched, if any. A submission that
        # rejoins an identical in-flight turn never reaches the factory, and
        # must not be served a body: its frames belong to the consumer that is
        # already reading them.
        launched: dict[str, Any] = {}

        def launch(execn) -> asyncio.Task:
            launched["execution"] = execn
            return asyncio.create_task(owned_turn(execn))

        try:
            execn = await turn_registry.start_or_get_active(
                channel_id,
                kind="invoke_agent_stream",
                idempotency_key=compute_idempotency_key(
                    channel_id, "invoke_agent_stream", request.user_query,
                    *(("unattended",) if request.unattended else ()),
                    *(("use_plan", request.use_plan) if request.use_plan else ()),
                ),
                user_id=user_id,
                http_bearer_token=session.http_bearer_token,
                run_turn=launch,
            )
        except ChannelBusyError as busy:
            resolve_logical_turn_key(busy.execution, runtime, turn_registry)
            return JSONResponse(
                status_code=status.HTTP_409_CONFLICT,
                content={
                    "detail": (
                        f"A turn is already in progress for user: {channel_id} "
                        f"(active turn {busy.execution.turn_key})"
                    ),
                    "reason": "channel_busy",
                    "turn_key": busy.execution.turn_key,
                    "logical_turn_key": busy.execution.logical_turn_key,
                },
            )
        except AdmissionClosedError:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={"detail": "Server is shutting down"},
            )

        if execn is not launched.get("execution"):
            # Same channel, same query, still running: the registry deduped the
            # submission onto the live execution (no second run, no duplicate
            # LLM spend). There is no body to serve — the frames are being read
            # by the first caller — so answer the deferred shape every other
            # turn endpoint answers, and let the caller poll the key it just
            # learned instead of submitting the command again.
            resolve_logical_turn_key(execn, runtime, turn_registry)
            code, body = render_turn_response(execn)
            body["reason"] = "duplicate_submission"
            return JSONResponse(
                status_code=code,
                content=body,
                headers={STREAM_TURN_KEY_HEADER: execn.turn_key},
            )

        stream_format = runtime.stream_format

    async def body():
        async for frame in stream.frames():
            yield encode_stream_frame(frame, stream_format)

    # The execution key rides the response head, ahead of the first frame, so a
    # client whose body dies has its recovery handle without having to have
    # read anything.
    headers = {
        STREAM_TURN_KEY_HEADER: execn.turn_key,
        STREAM_FORMAT_HEADER: stream_format,
    }
    if cache_notice:
        headers[DSPY_CACHE_HEADER] = cache_notice
    if stream_format == "sse":
        headers.update({"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        return StreamingResponse(
            body(), media_type="text/event-stream", headers=headers
        )

    return StreamingResponse(
        body(), media_type="application/x-ndjson", headers=headers
    )


@app.post(
    "/invoke_assistant",
    operation_id="invoke_assistant",
    response_model=None,
    status_code=status.HTTP_200_OK,
    responses={
        200: {"description": TURN_RESPONSE_200_DESCRIPTION},
        202: {"description": TURN_RESPONSE_202_DESCRIPTION},
        401: {"description": "Invalid or expired JWT token"},
        404: {"description": "Session not found"},
        409: {"description": "Concurrent turn already in progress"},
        504: {"description": "Command execution timed out"}
    }
)
async def invoke_assistant(
    request: InvokeRequest,
    session: SessionData = Depends(get_session_and_ensure_runtime)
) -> JSONResponse:
    """
    Submit a query for deterministic/assistant execution (no planning).
    The query is processed as-is without agent mode.
    
    Requires a valid JWT access token in the Authorization header (Bearer token format).
    """
    cache_notice = apply_dspy_cache_choice(request.use_dspy_cache)
    channel_id = session.channel_id
    user_id = session.user_id
    try:
        async with session_manager.leased_session(channel_id) as runtime:
            if not runtime:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"User session not found: {channel_id}"
                )

            ctx = runtime.execution_context
            chat_surface = approval_surface_for(user_id, scope="chat")
            delivered: dict = {}

            def assistant_work_fn():
                # Resolve the assistant prefix inside the turn (under the lock).
                if ctx.assistant_round:
                    assistant_query = request.user_query
                else:
                    assistant_query = f"/{request.user_query.lstrip('/')}"
                output = ctx.process_turn(
                    assistant_query, unattended=request.unattended,
                    **turn_approval_kwargs(chat_surface, request.approval_token))
                if chat_surface is not None:
                    delivered.update(approval_binding.take_host_delivery(ctx.app_workflow))
                _hand_live_extras_to_execution(channel_id, delivered)
                return output

            execn = await _submit_turn_endpoint(
                runtime,
                kind="invoke_assistant",
                work_fn=assistant_work_fn,
                idempotency_args=(request.user_query,),
                wait_seconds=request.timeout_seconds,
                user_id=user_id,
                http_bearer_token=session.http_bearer_token,
            )
            return with_cache_notice(_turn_json_response(execn, channel_id), cache_notice)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in invoke_assistant for session {channel_id}: {e}")
        traceback.print_exc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal error in invoke_assistant() for channel_id: {channel_id}",
        ) from e


@app.post(
    "/perform_action",
    operation_id="perform_action",
    response_model=None,
    status_code=status.HTTP_200_OK,
    responses={
        200: {"description": TURN_RESPONSE_200_DESCRIPTION},
        202: {"description": TURN_RESPONSE_202_DESCRIPTION},
        401: {"description": "Invalid or expired JWT token"},
        404: {"description": "Session not found"},
        409: {"description": "Concurrent turn already in progress"},
        422: {"description": "Invalid action format"},
        504: {"description": "Action execution timed out"}
    }
)
async def perform_action(
    request: PerformActionRequest,
    session: SessionData = Depends(get_session_and_ensure_runtime)
) -> JSONResponse:
    """
    Execute a specific workflow action directly (bypasses parameter extraction).
    
    Requires a valid JWT access token in the Authorization header (Bearer token format).
    """
    channel_id = session.channel_id
    user_id = session.user_id
    try:
        async with session_manager.leased_session(channel_id) as runtime:
            if not runtime:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"User session not found: {channel_id}"
                )

            # Convert dict to fastworkflow.Action (422 on bad format, before submit).
            try:
                action = fastworkflow.Action(**request.action)
            except Exception as e:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"Invalid action format: {e}",
                ) from e

            ctx = runtime.execution_context
            perform_surface = approval_surface_for(user_id)
            delivered: dict = {}

            def _perform():
                output = ctx.process_action_turn(action, approval_surface=perform_surface)
                delivered.update(approval_binding.take_host_delivery(ctx.app_workflow))
                _hand_live_extras_to_execution(channel_id, delivered)
                return output

            execn = await _submit_turn_endpoint(
                runtime,
                kind="perform_action",
                work_fn=_perform,
                idempotency_args=(request.action,),
                wait_seconds=request.timeout_seconds,
                user_id=user_id,
                http_bearer_token=session.http_bearer_token,
            )
            return _turn_json_response(execn, channel_id)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in perform_action for session {channel_id}: {e}")
        traceback.print_exc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal error in perform_action() for channel_id: {channel_id}",
        ) from e


@app.post(
    "/cancel_pending",
    operation_id="cancel_pending",
    status_code=status.HTTP_200_OK,
    responses={
        200: {"description": "Pending ask_user clarification abandoned"},
        401: {"description": "Invalid or expired JWT token"},
        404: {"description": "Session not found"},
    },
)
async def cancel_pending(
    session: SessionData = Depends(get_session_and_ensure_runtime),
) -> dict[str, Any]:
    """
    Abandon a suspended Topology-B ask_user turn and clear durable pending state.
    """
    channel_id = session.channel_id
    async with session_manager.leased_session(channel_id) as runtime:
        if not runtime:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"User session not found: {channel_id}",
            )

        async with runtime.lock:
            cleared = runtime.execution_context.cancel_pending()
            session_manager.session_state_store.clear(channel_id)

        return {"status": "ok", "cleared": cleared}


@app.post(
    "/stop_turn",
    operation_id="stop_turn",
    response_model=StopTurnResponse,
    status_code=status.HTTP_200_OK,
    responses={
        200: {"description": "Answered: turn_running, key_matched and stop_requested say what was done. Asking "
                             "when no turn runs, or with a key that is not the running turn's, is a 200 that "
                             "recorded nothing"},
        401: {"description": "Invalid or expired JWT token"},
        404: {"description": "Session not found: the channel has no live session, so no turn of it is running"},
    },
)
async def stop_turn(
    request: Optional[StopTurnRequest] = None,
    session: SessionData = Depends(get_session_from_jwt),
) -> StopTurnResponse:
    """
    Ask the turn running on your channel to stop. It answers at once, while the turn runs.

    What a stop does: the turn's agent ends at its next step. The model call or command in flight finishes first
    (it is not cut short), the action that model call picked is not run, the later parts of the request are not
    run, and the turn then COMPLETES with an answer that says it was stopped and lists the commands it ran. That
    answer arrives where the turn's result always arrives: on the original call (the stream's 'output' frame, the
    invoke_agent response) and from GET /turns/{turn_key}. The channel stays busy (409) until then.

    What a stop does not do: it acts only on free-form agent work. A planning command that is running runs to its
    end: the stop takes effect after it, if the agent has more to do, and a turn that is that one planning command
    ends with its own answer. A deterministic turn (invoke_assistant, a "/" message) ignores it and runs to its
    end, and so does every turn of a server with no agent model. An agent turn that runs one command (one the
    request named or the local model was confident of) is NOT ignored: the command is not started when the stop is
    already recorded, and one that has started runs to its end, after which the turn completes with the stopped
    answer in place of a written one. It does not drop a question the turn asks: answer it, or use cancel_pending.

    Send the turn_key you hold for the turn (execution key or logical key): a key that is not the running turn's
    stops nothing, so a request that arrives late can never stop a later turn. With no turn_key it is the turn
    running now. Read the answer: stop_requested true means the stop was recorded, false means nothing was, with
    reason no_turn_running, key_mismatch, turn_starting (the turn has not begun yet: send the request again in a
    moment), turn_not_in_flight (the turn's run has not entered yet or has already ended: sending it again is
    harmless, and the next answer is stop_requested true or no_turn_running) or not_a_conversational_turn (a
    perform_action or the startup command is running). Safe to repeat;
    the server keeps nothing for it. Acts only on the channel of the token.
    """
    channel_id = session.channel_id
    # get_session_from_jwt, not get_session_and_ensure_runtime: a stop must never create, restore or initialise a
    # session (a channel with no live session has no running turn), and that dependency waits on session creation.
    # The lease takes the manager lock for the lookup only. runtime.lock is NOT taken: the running turn holds it,
    # which is why cancel_pending waits for the turn to end. Nothing below awaits.
    async with session_manager.leased_session(channel_id) as runtime:
        if not runtime:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"User session not found: {channel_id}",
            )
        outcome = request_turn_stop(
            turn_registry, runtime, request.turn_key if request else None
        )
    return StopTurnResponse(channel_id=channel_id, **outcome)


@app.post(
    "/end_session",
    operation_id="end_session",
    response_model=EndSessionResponse,
    status_code=status.HTTP_200_OK,
    responses={
        200: {"description": "The channel's live session was released, or it had none (ended false)"},
        401: {"description": "Invalid or expired JWT token"},
        409: {"description": "A turn is running, the channel is in use, or a question is pending and "
                             "discard_pending was not set"},
        503: {"description": "The session state could not be saved; the session was left live"},
    },
)
async def end_session(
    request: Optional[EndSessionRequest] = None,
    session: SessionData = Depends(get_session_from_jwt),
) -> EndSessionResponse:
    """
    End your channel's live session on the server. Call it when you are finished with a channel.

    Acts only on the channel of the token. Kept: every finished turn (get_turn and get_latest_turn still
    read them for their normal retention), the conversation history and all observability records. Dropped:
    the live session held in the server's memory. A session whose state can be checkpointed is saved first,
    so the next call on the channel restores it; a session that cannot be checkpointed (a workflow whose
    context class has no get_state hook, reported as pinned: true) loses its in-memory workflow state, and
    the next call on the channel starts from launch configuration and reports session_notice (context_dropped) once. Without this call a pinned session stays
    in server memory for the life of the process.

    Refused with 409 while a turn is running or another request is using the channel, and while a question
    is waiting for your answer (the message names it) unless discard_pending is true. Calling it on a
    channel with no live session succeeds with ended false.
    """
    channel_id = session.channel_id
    discard = bool(request and request.discard_pending)
    try:
        ending = await session_manager.end_session(channel_id, discard_pending=discard)
    except SessionEndRefused as refusal:
        code = (
            status.HTTP_503_SERVICE_UNAVAILABLE if refusal.reason == "not_saved"
            else status.HTTP_409_CONFLICT
        )
        raise HTTPException(status_code=code, detail=str(refusal)) from refusal
    return EndSessionResponse(
        channel_id=ending.channel_id,
        ended=ending.ended,
        pinned=ending.pinned,
        pending_discarded=ending.pending_discarded,
    )


def _settle_pending_for_new_conversation(runtime, session_manager) -> None:
    """New conversation settles the pending state at the moment the button is pressed (fix-newconv-pending).

    Approvals are cancelled; a paused question or review is parked with the conversation it belongs to, and comes back
    when that conversation is activated. The conversation's history is cleared as before, and the saved state is
    rewritten so a restart sees the same thing.
    """
    runtime.execution_context.park_pending_for_new_conversation()
    runtime.execution_context.clear_conversation_history()
    persist_pending_after_turn(session_manager, runtime, None)


@app.post(
    "/new_conversation",
    operation_id="new_conversation",
    status_code=status.HTTP_200_OK,
    responses={
        200: {"description": "New conversation started successfully"},
        401: {"description": "Invalid or expired JWT token"},
        404: {"description": "Session not found"},
        500: {"description": "Failed to generate topic/summary or persist conversation"}
    }
)
async def new_conversation(
    session: SessionData = Depends(get_session_and_ensure_runtime)
) -> dict[str, str]:
    """
    Persist the current conversation and start a new one.
    Generates topic and summary off the event loop; on failure, does not rotate.

    Rotate stays strict (fix-dzs.4). It is an explicit user action, and archiving
    a thread the user can no longer find - /activate_conversation looks
    conversations up by topic - is worse than telling them it did not happen.
    What changes is that the failure is now prompt: the generation is bounded at
    the LLM client, so this answers within that bound instead of hanging on an
    unresponsive provider.

    Requires a valid JWT access token in the Authorization header (Bearer token format).
    """
    channel_id = session.channel_id
    try:
        async with session_manager.leased_session(channel_id) as runtime:
            if not runtime:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"User session not found: {channel_id}"
                )

            # Serialize ctx mutation with turns; reject if a turn is active (§3.4).
            _reject_if_busy(channel_id)
            async with runtime.lock:
                # No persist-before-labeling step any more (it was fix-dzs.9's
                # answer to a rotate clearing history that the legacy store had
                # not recorded yet). Turn records are written synchronously at
                # finalize, so by the time a rotate runs, every turn it is about
                # to clear from memory is already in the turns table and the
                # label write below is well-defined without any preparation.

                # Summarize the whole conversation, not just the in-memory window
                if turns := _conversation_turns_for_summary(runtime):
                    # Through the shared helper, so a rotate and a lazy fill
                    # cannot both be generating for this channel at once and both
                    # inherit the blank-topic policy. force=True because a rotate
                    # is an explicit user action: it labels whether or not the
                    # refresh schedule says the label is due, and the turns are
                    # passed in because this call site is the only one that can
                    # summarize a conversation with no durable record yet.
                    #
                    # The generation happens in a worker thread inside the helper.
                    # DSPy is synchronous, so calling it here stalled the whole
                    # event loop - every other channel's request included - for
                    # the length of an LLM round trip. There is deliberately no
                    # asyncio.wait_for around it; see the helper's docstring.
                    #
                    # Still inside runtime.lock: this serializes conversation-state
                    # mutation, and the rotate below depends on it.
                    try:
                        topic, summary = await ensure_topic_and_summary(
                            runtime,
                            generate_topic_and_summary,
                            turns=turns,
                            force=True,
                        )
                    except Exception as e:
                        # "Labeling", not "generation": this covers the generation
                        # AND the write that follows it, and saying the wrong one
                        # sends an operator to the wrong place. The turns really are
                        # safe here - the incremental save above ran before any of
                        # this - so that half of the message is now a fact rather
                        # than a hope.
                        logger.error(
                            f"Could not label the conversation for session {channel_id}, "
                            f"not rotating: {type(e).__name__}: {e}"
                        )
                        raise HTTPException(
                            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                            detail=(
                                f"Could not label the conversation for channel_id: "
                                f"{channel_id}; it was NOT rotated. Its turns are "
                                f"durably recorded. Generation is given "
                                f"{TOPIC_GENERATION_MAX_RETRIES + 1} attempt(s) of "
                                f"{TOPIC_GENERATION_TIMEOUT_ENV_VAR}="
                                f"{topic_generation_timeout_seconds()}s each "
                                f"(LLM_CONVERSATION_STORE). "
                                f"Cause: {type(e).__name__}: {e}"
                            ),
                        ) from e

                    # Topic/summary were written by the helper above; the turns
                    # themselves were recorded as they happened.
                    if runtime.active_conversation_id > 0:
                        conv_id = runtime.active_conversation_id
                        logger.info(f"Finalized conversation {conv_id} with topic and summary for session {channel_id}")
                    else:
                        # Reachable only when the channel has never held a
                        # conversation id — i.e. minting failed at create time
                        # and again here. There is nothing to label and nothing
                        # to archive, so the rotate just starts clean.
                        logger.warning(f"Conversation history exists but no active_conversation_id for session {channel_id}")

                    # Reserve next conversation ID for the next conversation
                    # (one minting chokepoint [R1]; binds the id onto the WEC)
                    runtime.active_conversation_id = reserve_conversation_id(runtime)
                    _settle_pending_for_new_conversation(runtime, session_manager)

                    logger.info(f"Ready for new conversation {runtime.active_conversation_id} for session {channel_id}")
                    return {"status": "ok"}
                else:
                    # No turns to save, just clear history and start fresh. A paused question or review belongs to a
                    # turn that has no completed record yet, so it still needs its conversation rotated away from.
                    if runtime.execution_context.has_pending_state():
                        if conv_id := reserve_conversation_id(runtime):
                            runtime.active_conversation_id = conv_id
                    _settle_pending_for_new_conversation(runtime, session_manager)
                    logger.info(f"No turns to save for session {channel_id}, cleared history")
                    return {"status": "ok", "message": "No turns to save"}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in new_conversation for session {channel_id}: {e}")
        traceback.print_exc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal error in new_conversation() for channel_id: {channel_id}",
        ) from e


@app.get(
    "/conversations",
    operation_id="get_all_conversations",
    response_model=list[ConversationSummary],
    status_code=status.HTTP_200_OK,
    responses={
        200: {"description": "Conversations retrieved successfully"},
        401: {"description": "Invalid or expired JWT token"},
        404: {"description": "Session not found"}
    }
)
async def list_conversations(
    limit: int = 20,
    session: SessionData = Depends(get_session_and_ensure_runtime)
) -> list[ConversationSummary]:
    """
    List conversations for a session, ordered by updated_at desc.
    Returns up to `limit` entries.
    
    Requires a valid JWT access token in the Authorization header (Bearer token format).
    """
    channel_id = session.channel_id
    try:
        async with session_manager.leased_session(channel_id) as runtime:
            if not runtime:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"User session not found: {channel_id}"
                )
            store = runtime.observability_store
            if store is None:
                return []
            # Conversations with zero usable turns are excluded by the store
            # projection, so a reserved-but-unused id never shows up as a
            # phantom empty thread in the history list (ruling C7).
            return [
                ConversationSummary(**row)
                for row in store.list_conversation_summaries(
                    runtime.channel_id, limit
                )
            ]
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in list_conversations for session {channel_id}: {e}")
        traceback.print_exc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal error in list_conversations() for channel_id: {channel_id}",
        ) from e


@app.post(
    "/post_feedback",
    operation_id="post_feedback",
    status_code=status.HTTP_201_CREATED,
    responses={
        201: {"description": "Review note recorded"},
        400: {"description": "The note does not describe recorded evidence"},
        401: {"description": "Invalid or expired JWT token"},
        404: {
            "description": (
                "Session not found — or the note names a turn this channel "
                "does not own, which is indistinguishable from an unknown "
                "turn by design"
            )
        },
        422: {"description": "Malformed body, or category/subcategory do not pair"}
    }
)
async def post_feedback(
    request: PostFeedbackRequest,
    session: SessionData = Depends(get_session_and_ensure_runtime)
) -> dict[str, Any]:
    """
    Record one review note against a recorded turn, or a component of it.

    This is the single write surface for review notes, for people and for
    coding agents alike (fix-9eg.16). It replaced the old agent-memory post,
    which attached a score and free text to whatever turn was last completed
    and replayed it into the agent's conversation history; nothing here is fed
    back into a prompt.

    The note names the turn it is about. `category` and `subcategory` are the
    owner-confirmed enums (see GET /feedback_taxonomy) and are validated as a
    pair; `comment` is free-form and is stored verbatim. `paired` names a
    second execution when the note is a comparison. Everything the note claims
    about the evidence -- the turn, its spans, a declared experiment, task or
    attempt -- is checked against what the store actually recorded.

    Authorization is the same as GET /turns ([A39]): the JWT channel must own
    EVERY turn the note names, primary and paired alike, and one it does not
    own is a 404 identical to an unknown key. A `pass_id` on either side is
    resolved from that turn's recorded `fw.pass` spans, so a pass the evidence
    does not stamp is refused by name rather than answered with another pass's
    activity.

    Reads live on GET /feedback, so a read is never spelled as a post.

    Requires a valid JWT access token in the Authorization header (Bearer token format).
    """
    channel_id = session.channel_id
    try:
        async with session_manager.leased_session(channel_id) as runtime:
            if not runtime:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"User session not found: {channel_id}"
                )

            # Serialize with turns; reject if a turn is active (§3.4). The note
            # lands in the same DB the writer is appending evidence to.
            _reject_if_busy(channel_id)
            async with runtime.lock:
                # [R9] /invoke_agent hands back the EXECUTION key; the evidence
                # store is keyed by the LOGICAL one. Translate a retired
                # execution key the way GET /turns/{turn_key} does.
                request.turn_key = (
                    turn_registry.resolve_retired_logical_key(request.turn_key, channel_id)
                    or request.turn_key
                )
                try:
                    record_turn_feedback(runtime, request, logger)
                except FeedbackTurnNotFound as exc:
                    # 404, not 400, and the same 404 an unknown key gets: a
                    # write refused for ownership must not confirm that the
                    # turn exists, and it returns nothing about the notes
                    # already on it.
                    raise _turn_not_found(exc.turn_key) from exc
                except (observability_feedback.FeedbackError, ValueError) as exc:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=str(exc),
                    ) from exc
                logger.info(f"Recorded a review note for session {channel_id}")
                # Returns the turn's notes, including the one just recorded (spec 5.10).
                return {"status": "ok", "feedback": observability_feedback.present(
                    runtime.observability_store.list_human_feedback(request.turn_key)
                )}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in post_feedback for session {channel_id}: {e}")
        traceback.print_exc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal error in post_feedback() for channel_id: {channel_id}",
        ) from e


@app.get(
    "/feedback",
    operation_id="get_feedback",
    status_code=status.HTTP_200_OK,
    responses={
        200: {"description": "Recorded review notes for the turn"},
        401: {"description": "Invalid or expired JWT token"},
        404: {
            "description": (
                "Session not found, unknown turn, or a turn belonging to "
                "another channel (the last two are indistinguishable)"
            )
        }
    }
)
async def get_feedback(
    turn_key: str,
    session: SessionData = Depends(get_session_and_ensure_runtime)
) -> dict[str, Any]:
    """
    List the review notes recorded on one turn, oldest first.

    A distinct GET rather than a second meaning for POST /post_feedback: the
    write surface was renamed, the read was not folded into it. Notes written
    before the taxonomy existed come back with a null category and
    `classified: false` — unclassified, with their text untouched.

    The JWT channel must own the turn ([A39]). Anything else — a foreign turn
    or an unknown one — is the same 404, so this route cannot be used to
    confirm that another channel's turn key exists, let alone read the notes
    on it.
    """
    channel_id = session.channel_id
    try:
        async with session_manager.leased_session(channel_id) as runtime:
            if not runtime:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"User session not found: {channel_id}"
                )
            store = runtime.observability_store
            if store is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="no observability store is active for this channel",
                )
            # Ownership, not mere presence. The store is shared by every
            # channel this server serves, so a turn being IN it says nothing
            # about who may read the notes on it (fix-bnym).
            # [R9] Same key translation as POST /post_feedback.
            store_key = (
                turn_registry.resolve_retired_logical_key(turn_key, channel_id) or turn_key
            )
            try:
                assert_channel_owns_turn(store, runtime.channel_id, store_key)
            except FeedbackTurnNotFound as exc:
                raise _turn_not_found(turn_key) from exc
            return {
                "turn_key": turn_key,
                "feedback": observability_feedback.present(
                    store.list_human_feedback(store_key)
                ),
            }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in get_feedback for session {channel_id}: {e}")
        traceback.print_exc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal error in get_feedback() for channel_id: {channel_id}",
        ) from e


@app.get(
    "/feedback_taxonomy",
    operation_id="get_feedback_taxonomy",
    status_code=status.HTTP_200_OK,
    responses={200: {"description": "The categories, subcategories and prompts"}},
)
async def get_feedback_taxonomy() -> dict[str, Any]:
    """
    The owner-confirmed feedback categories and their subcategories.

    One source for the composer's selectors and for an agent that wants the
    enum values before posting, so the two cannot drift apart. Unauthenticated
    because it is a fixed vocabulary, not evidence.
    """
    return observability_feedback.taxonomy_payload()


@app.post(
    "/activate_conversation",
    operation_id="activate_conversation",
    status_code=status.HTTP_200_OK,
    responses={
        200: {"description": "Conversation activated successfully"},
        401: {"description": "Invalid or expired JWT token"},
        404: {"description": "Session or conversation not found"}
    }
)
async def activate_conversation(
    request: ActivateConversationRequest,
    session: SessionData = Depends(get_session_and_ensure_runtime)
) -> dict[str, str]:
    """
    Activate a conversation by its conversation_id.

    A conversation that is still unlabeled is labeled here, from its stored turns.
    This is the trigger that covers a conversation whose turns were recorded by a
    process that died before labeling anything: opening it is the moment a title
    becomes useful, since /activate_conversation is also how conversations are
    looked up by topic. A conversation that already has a title is not
    relabeled - that would spend an LLM call to re-describe the same turns.

    Labeling never fails the activation: on a generation failure the conversation
    is activated anyway and keeps its blank topic, which is the sentinel that
    makes the next eligible trigger retry.

    Requires a valid JWT access token in the Authorization header (Bearer token format).
    """
    channel_id = session.channel_id
    try:
        async with session_manager.leased_session(channel_id) as runtime:
            if not runtime:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"User session not found: {channel_id}"
                )

            # Read only the window that is about to be restored: the rest of the
            # conversation would be deserialized and then dropped.
            store = runtime.observability_store
            window = (
                store.get_memory_window(
                    runtime.channel_id,
                    request.conversation_id,
                    MAX_CONVERSATION_TURNS_IN_MEMORY,
                )
                if store is not None
                else []
            )
            if not window:
                # Zero usable turns reads as "not found", which is also what
                # /conversations shows: a conversation the history list does not
                # offer must not be activatable through a guessed id.
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Conversation not found with ID: {request.conversation_id}"
                )

            # Serialize ctx mutation with turns; reject if a turn is active (§3.4).
            _reject_if_busy(channel_id)
            async with runtime.lock:
                runtime.active_conversation_id = request.conversation_id
                runtime.execution_context.bind_observability_identity(
                    conversation_id=request.conversation_id
                )

                # Restore the newest window of the conversation; the rest stays
                # in the durable record. The window came from the read above, so
                # there is nothing left to slice here.
                runtime.execution_context._conversation_history = (
                    restore_history_from_turns(window)
                )
                # Feedback follows the conversation the user just opened, not
                # the last turn this process happened to run — which after an
                # activation belongs to a different conversation entirely
                # (ruling I3).
                runtime.execution_context.bind_last_completed_turn_key(
                    store.get_last_completed_turn_key(
                        runtime.channel_id, request.conversation_id
                    )
                )
                # The pending state parked for this conversation (if any) is live again: save it as such.
                persist_pending_after_turn(session_manager, runtime, None)
                logger.info(f"Activated conversation {request.conversation_id} for session {channel_id}")

                # After the activation, so the helper labels the conversation the
                # user just opened, and inside runtime.lock for the same reason
                # the rotate is: this serializes conversation-state mutation. The
                # helper reads the whole durable conversation itself rather than
                # reusing `conv` above, which now carries only the newest window -
                # summarizing a window would silently produce "topic of the last
                # N turns".
                await try_ensure_topic_and_summary(
                    runtime, generate_topic_and_summary
                )

                return {"status": "ok"}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in activate_conversation for session {channel_id}: {e}")
        traceback.print_exc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal error in activate_conversation() for channel_id: {channel_id}",
        ) from e


@app.post(
    "/admin/dump_all_conversations",
    operation_id="dump_all_conversations",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_admin_enabled)],
    responses={
        200: {"description": "Conversations dumped successfully"},
        401: {"description": "Missing or invalid Bearer token"},
        404: {"description": "Server started without --enable_admin_endpoints"},
        500: {"description": "Failed to dump conversations"}
    }
)
async def dump_all_conversations(
    request: DumpConversationsRequest,
    session: SessionData = Depends(get_session_from_jwt),
) -> dict[str, str]:
    """
    Admin endpoint: dump all conversations from all sessions to a JSONL file.
    Scans all .sqlite3 conversation stores in the base folder, not just active sessions.

    Requires --enable_admin_endpoints and a Bearer token. The dump spans every
    channel on the server, not just the caller's, so it is off by default.

    Reads the observability DB, which is the whole conversation record since the
    Phase-7 consolidation. The per-conversation shape is unchanged (ruling C7):
    the same hydrated object with 3-key turns inlined, reconstructed from
    conversations ⋈ turns ⋈ feedback.
    """
    try:
        os.makedirs(request.output_folder, exist_ok=True)
        timestamp = int(time.time())
        output_file = os.path.join(request.output_folder, f"all_conversations_{timestamp}.jsonl")

        all_conversations = []
        session_count = 0
        db_path = state_paths.observability_db(ARGS.workflow_path)
        if os.path.exists(db_path):
            store = ObservabilityStore(db_path)
            for channel_id in store.list_channels():
                all_conversations.extend(store.dump_all_conversations(channel_id))
                session_count += 1

        # Write to JSONL
        with open(output_file, 'w') as f:
            for conv in all_conversations:
                f.write(json.dumps(conv) + '\n')
        
        logger.info(
            f"Channel {session.channel_id} dumped {len(all_conversations)} "
            f"conversations from {session_count} users to {output_file}"
        )
        return {"file_path": output_file}

    except Exception as e:
        logger.error(f"Error in dump_all_conversations: {e}")
        traceback.print_exc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to dump conversations",
        ) from e


@app.post(
    "/admin/generate_mcp_token",
    operation_id="generate_mcp_token",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_admin_enabled)],
    responses={
        200: {"description": "MCP token generated successfully"},
        401: {"description": "Missing or invalid Bearer token"},
        404: {"description": "Server started without --enable_admin_endpoints"},
        422: {"description": "Empty channel_id"},
        500: {"description": "Failed to generate token"}
    }
)
async def generate_mcp_token(
    request: GenerateMCPTokenRequest,
    session: SessionData = Depends(get_session_from_jwt),
) -> TokenResponse:
    """
    Admin endpoint: Generate a long-lived access token for MCP client configuration.
    
    These tokens are meant to be configured in MCP client settings (e.g., Claude Desktop)
    and have extended expiration times (default 365 days) since they can't be easily refreshed.
    
    Args:
        channel_id: Identifier for the MCP user/client
        expires_days: Token expiration in days (default: 365 days / 1 year)
        
    Returns:
        TokenResponse with long-lived access_token (no refresh_token needed for MCP)
        
    Requires --enable_admin_endpoints and a Bearer token. The minted token is
    valid for a year and names any channel_id the caller asks for, so an open
    mint is a standing credential-issuing service; it is off by default.
    """
    try:
        # Generate long-lived access token with optional user_id
        access_token = create_access_token(request.channel_id, user_id=request.user_id, expires_days=request.expires_days)
        
        # Who asked is logged alongside who the token is for: the mint names any
        # channel_id the caller supplies, so the two are not the same fact.
        logger.info(
            f"Channel {session.channel_id} generated an MCP token for channel_id: "
            f"{request.channel_id}, user_id: {request.user_id}, expires in "
            f"{request.expires_days} days"
        )
        
        return TokenResponse(
            access_token=access_token,
            refresh_token="",  # Not needed for MCP (long-lived token)
            token_type="bearer",
            expires_in=request.expires_days * 24 * 60 * 60  # Convert to seconds
        )
    
    except Exception as e:
        logger.error(f"Error generating MCP token: {e}")
        traceback.print_exc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate MCP token",
        ) from e


# =========================================================================
# MCP Mount (tools over Streamable HTTP and optional SSE per session)
# IMPORTANT: Must be called AFTER all endpoints are defined so fastapi-mcp
# can discover and convert them to MCP tools automatically
# =========================================================================

mcp_mount = setup_mcp(
    app=app,
    session_manager=session_manager,
)

# ============================================================================
# Main
# ============================================================================

def main():
    """Entry point for the FastAPI MCP server.

    The DSPy memory policy is installed here, synchronously, before uvicorn
    creates the event loop and before any LM exists — DSPy's global config is
    owned by the thread that configures it first, and doing this from the async
    lifespan instead would leave the async owner unset for a request coroutine
    to claim. uvicorn.run() is given the app object, so multi-worker and
    --reload (which re-import the app in processes that never ran this) are not
    reachable from this entrypoint.
    """
    host = ARGS.host if hasattr(ARGS, 'host') else "0.0.0.0"
    port = ARGS.port if hasattr(ARGS, 'port') else 8000

    server_memory.install_policy()

    # A launcher that spawns this server passes --parent_pid so an unclean exit of the
    # launcher (SIGHUP / SIGKILL / crash) cannot leave this process orphaned.
    start_parent_liveness_watch(getattr(ARGS, "parent_pid", None))
    
    # uvicorn's log level, read before lifespan loads the env files: LOG_LEVEL under the one precedence rule (the
    # process, then the env file) and the one reader (`parse_log_level`, any case; a bad value keeps uvicorn's default).
    from fastworkflow.utils.logging import parse_log_level

    log_level = "info"  # uvicorn default
    text = os.environ.get("LOG_LEVEL")
    if text is None and getattr(ARGS, "env_file_path", None):
        text = dotenv_values(ARGS.env_file_path).get("LOG_LEVEL")
    if text and (level := parse_log_level(text)) is not None:
        log_level = logging.getLevelName(level).lower()
    
    # Add filter to suppress successful probe requests from uvicorn's access logger
    # This preserves access logs for other endpoints while eliminating probe spam
    # Probe failures (non-200) are still logged via ProbeLoggingFilterMiddleware at WARNING level
    logging.getLogger("uvicorn.access").addFilter(ProbeAccessLogFilter())
    
    uvicorn.run(app, host=host, port=port, log_level=log_level)

if __name__ == "__main__":
    main()
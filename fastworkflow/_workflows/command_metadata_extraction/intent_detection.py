import dataclasses
from typing import Optional
import os

import fastworkflow
from fastworkflow.utils.logging import logger
from fastworkflow.observability import tracing
from fastworkflow.observability.decision_signals import (
    DecisionUncertainty,
    UncertaintySignal,
    ambiguity_set_size,
    classifier_confidence,
    classifier_topk_margin,
    fuzzy_distance,
)
from fastworkflow.intent import intent_clarification, intent_detector, intent_loop
from fastworkflow.intent.router import GLOBAL_CONTEXT_FOLDER
from fastworkflow.intent.nlu_labels import is_escalation
from fastworkflow.train.artifact_versioning import VERSIONS_DIRNAME


# A low-confidence top-k prediction containing the built-in vague replies' class (the reserved label
# ``wildcard``, ``nlu_labels.ESCALATION_LABELS``) remains an ambiguity: the question offers the commands only, and the
# log says the class was dropped. This is product behaviour, not workflow configuration.


# What became of the vague replies' class on this decision (``vague_reply_outcome`` on the ``fw.intent`` span).
# FW-REQ-021 clause 1 asks for a first-class outcome rather than only the list of labels that were dropped: "the
# class was not among the labels" and "no link that could rank it was asked" are different facts, and
# ``vague_reply_labels_dropped`` being absent cannot tell them apart.
#
# Only the local or the remote model can rank the class, so a name layer and a reply read report NOT_EVALUATED
# rather than ABSENT.
VAGUE_REPLY_NOT_EVALUATED = "not_evaluated"
VAGUE_REPLY_ABSENT = "absent"
# The class was the link's one answer ("not here"): `resolve_fully_qualified_command_name` maps it to None and the
# walk goes on up the lookup path, which is the answer being acted on.
VAGUE_REPLY_ANSWERED = "answered"
# The link ranked the class among the commands and was not confident. The which-command question offers the commands
# only (it drops labels that name no command), so the "not here" answer is dropped (GAP-18, recorded here as an
# outcome instead of inferred from a log line).
VAGUE_REPLY_DROPPED_FROM_QUESTION = "dropped_from_question"

VAGUE_REPLY_OUTCOMES: frozenset[str] = frozenset({
    VAGUE_REPLY_NOT_EVALUATED,
    VAGUE_REPLY_ABSENT,
    VAGUE_REPLY_ANSWERED,
    VAGUE_REPLY_DROPPED_FROM_QUESTION,
})

# Maximum normalized Levenshtein distance the fuzzy pre-match will accept. Named so
# the span can record what a distance was compared against — a distance with no
# threshold beside it cannot be binned by a calibration report. The value is
# unchanged.
_FUZZY_PREMATCH_MAX_DISTANCE = intent_clarification.FUZZY_MAX_DISTANCE

# Identifies the matcher that produced a fuzzy distance, so a curve drawn from one
# matcher is not silently continued by another. The name carries the two properties
# that fix the units: a normalized Levenshtein distance, and the WHOLE request scored
# against each WHOLE name (`intent_clarification.misspelt`). Version 1 scored only the
# name's leading len(request) characters, so its distances are not comparable.
_FUZZY_MATCHER_VERSION = "levenshtein-whole/2"

# The ``layer`` of a decision on the ``fw.intent`` span (which layer of the intent loop or which link decided).
# The name layers' values are written by ``intent_loop`` (``exact_prefix``, ``known_name_foreign_context``,
# ``fuzzy_prematch``); a link's is the link (``local``, ``remote``: also the words of ``links_asked``, the links of
# the detection chain that were asked, in order); a reply read's is ``question_reply``.
LAYER_EXACT_NAME = "exact_prefix"
LAYER_FUZZY_NAME = "fuzzy_prematch"
LAYER_LOCAL = "local"
LAYER_REMOTE = "remote"
LAYER_REPLY = "question_reply"
# The layer between the exact-name match and the fuzzy name: the first token names a real command of this workflow,
# and no scope of the path owns it. Recorded as its own layer rather than folded into "nothing matched", because the
# two are opposite facts -- this one is a deterministic refusal to answer, and a span that says so is how a misroute
# is counted after the fact.
LAYER_KNOWN_NAME_FOREIGN_CONTEXT = "known_name_foreign_context"

# Reported when the classifier artifacts are not under the versioned layout. A
# tree that has never been trained under versioning has no version to report, and
# saying so is better than inventing one that would look comparable across runs.
_UNVERSIONED_ARTIFACT = "unversioned"

# Reported when the router did not say which model answered. Named rather than
# defaulted to "tiny", because a signal_version that claims the wrong tier is worse
# than one that admits it does not know.
_UNKNOWN_MODEL_TIER = "unknown-tier"


#: The hint is composed by the intent loop (the one place a foreign name is decided); kept under its name here.
foreign_context_hint = intent_loop.foreign_context_hint


def vague_reply_outcome_of(predictions: list[str]) -> str:
    """What became of the vague replies' class (``nlu_labels.is_escalation``) in *predictions*.

    A link returns one label when it was confident and its top-k when it was not
    (``CommandRouter.predict_with_details``), so a lone vague-reply label is one the
    runtime acted on — it resolves to ``command_name=None`` and the walk goes on up the
    lookup path. One ranked among several is the GAP-18 case: the which-command
    question drops labels that name no command, so the user sees the commands and the
    "not here" answer goes nowhere.

    Reports an outcome, never a decision: the caller stores the result on the span
    and the resolution path never reads it back.
    """
    if not any(is_escalation(prediction) for prediction in predictions):
        return VAGUE_REPLY_ABSENT
    if len(predictions) == 1:
        return VAGUE_REPLY_ANSWERED
    return VAGUE_REPLY_DROPPED_FROM_QUESTION


def _classifier_signal_version(model_artifact_path: str, model_tier: str) -> str:
    """Identity of the trained artifact behind a classifier signal.

    `signal_version` exists so that a retrained classifier is distinguishable: a
    confidence of 0.8 from one artifact is not the same measurement as a
    confidence of 0.8 from the next, and FW-REQ-021 clause 13 requires thresholds
    be re-validated when the producing artifact changes.

    Under the versioned artifact layout the per-context entry in
    ``___command_info`` is a compatibility link into
    ``___command_info/versions/<version>/<context>``, so one
    ``realpath`` recovers the published version without importing the trainer's
    resolver or re-reading its pointer file on every prediction. The ``*`` to
    ``global`` mapping mirrors ``CommandRouter.__init__``, which does the same
    substitution before opening the artifacts.
    """
    resolved = os.path.realpath(
        model_artifact_path.replace('*', GLOBAL_CONTEXT_FOLDER)
    )
    versions_parent = os.path.dirname(os.path.dirname(resolved))
    version = (
        os.path.basename(os.path.dirname(resolved))
        if os.path.basename(versions_parent) == VERSIONS_DIRNAME
        else _UNVERSIONED_ARTIFACT
    )
    return (
        f"intent-classifier/{version}"
        f"/{os.path.basename(resolved)}/{model_tier}"
    )


def _topk_margin_signals(
    classifier_details: dict, signal_version: str
) -> list[UncertaintySignal]:
    """The gap between the top two label probabilities, as a 0- or 1-item list.

    A list rather than an Optional so the caller has nothing to test. That is not
    style: `nlu_trace["local_model"]` belongs to `CommandRouter`, and the test
    doubles that inject labels return it EMPTY on purpose, so the emitter has to
    tolerate a router that reports no top-k exactly as it tolerates one that
    reports no `model_tier`. Pairing the kept scores with their own tail yields one
    pair for two scores and no pair at all for fewer, which gets that tolerance
    without comparing a captured measurement against anything (arch §17.3).

    The scores are positionally aligned with `topk_labels` and come from the single
    forward pass `predict_batch` already made, so this is a projection of a number
    that was computed and thrown away, not a new measurement.
    """
    top_two = list(classifier_details.get("topk_scores") or ())[:2]
    return [
        classifier_topk_margin(
            float(first) - float(second), signal_version=signal_version
        )
        for first, second in zip(top_two, top_two[1:])
    ]


def command_identity_uncertainty(nlu_trace: dict) -> DecisionUncertainty:
    """The §6.6.1 record for the command-identity decision *nlu_trace* describes.

    A pure function of the facts ``_predict_impl`` recorded, and deliberately
    one-way: it reads the capture bag and writes nothing back, so the resolution
    path cannot come to depend on what is being measured about it. That is the
    architecture §17.3 stop condition — capture only, no threshold, no branch.

    It reads ``layer``, which is the name of the branch that has already
    run, not a measurement of it. No confidence, distance, count, or assembled
    record is read by anything other than ``tracing.end_span``.
    """
    layer = nlu_trace.get("layer")
    signals: list[UncertaintySignal] = []
    signals_absent_reason = None
    # Every tier that enumerates candidates records how many; the tiers below that
    # do not enumerate resolved to exactly one command, or to none at all.
    candidate_count = nlu_trace.get("candidate_count", 1)

    if layer == LAYER_KNOWN_NAME_FOREIGN_CONTEXT:
        # The first token is a command name this workflow owns elsewhere. That
        # is a lookup against an inventory, not a measurement: there is no
        # confidence, distance or candidate set behind it, and the decision it
        # produced was "decline, let the parent chain answer". Reporting it as
        # deterministic keeps it out of every calibration curve, where a
        # confidence of 1.0 (or an uncaptured-measurement marker) would both be
        # false.
        signals_absent_reason = "deterministic-resolution"
        candidate_count = 0
    elif layer == LAYER_EXACT_NAME:
        # An exact command-name match has nothing to be unsure about. Emitting
        # confidence 1.0 here would enter a calibration curve as a real
        # measurement of a classifier that never ran.
        signals_absent_reason = "deterministic-resolution"
    elif layer == LAYER_REPLY:
        # A reply to the which-command question is read by code (a name, a number, a word). Nothing was measured and
        # nothing could have been, so this is deterministic in the same sense as an exact match rather than an
        # uncaptured measurement.
        signals_absent_reason = "deterministic-resolution"
    elif layer == LAYER_FUZZY_NAME:
        signals.extend([
            fuzzy_distance(
                nlu_trace["fuzzy_distance"], signal_version=_FUZZY_MATCHER_VERSION
            ),
            ambiguity_set_size(candidate_count, signal_version=_FUZZY_MATCHER_VERSION),
        ])
    elif layer == LAYER_REMOTE:
        # The remote model answered for the scope (the local model was not confident, or the
        # scope has none). Its probabilities are on the span as `remote_model`, but §6.6.1 has no
        # signal kind for an LLM's probability. The candidate count is what the remote model kept.
        signals_absent_reason = "not-instrumented"
    elif layer == LAYER_LOCAL:
        signal_version = nlu_trace["local_model_signal_version"]
        signals.append(
            classifier_confidence(
                nlu_trace["local_model"]["confidence"], signal_version=signal_version
            )
        )
        # classifier-topk-margin is missing on purpose: `predict_with_details`
        # returns the winning label's probability and the top-k label NAMES, and
        # `predict_single_sentence` drops `top_k_scores` from what `predict_batch`
        # computed. There is no second-best probability to subtract, and inventing
        # one is worse than its absence.
        #
        # That is no longer true: `predict_single_sentence` carries `top_k_scores`
        # through to `predict_with_details`, so the second-best probability is a
        # fact the same forward pass already produced. It stays absent when the
        # details dict does not carry it — a stubbed router, or an older record —
        # which is why the helper returns a list instead of raising on a missing
        # key.
        signals.extend(
            _topk_margin_signals(nlu_trace["local_model"], signal_version)
        )
        signals.append(
            ambiguity_set_size(candidate_count, signal_version=signal_version)
        )
    else:
        # No layer claimed the utterance. The fuzzy pre-match did run and compared
        # a distance against the threshold, but `intent_clarification.misspelt` returns
        # ``([], None)`` above the threshold and discards the value, so the one
        # measurement taken here is not recoverable at this call site.
        signals_absent_reason = "not-instrumented"
        candidate_count = 0

    return DecisionUncertainty(
        decision_kind="command-identity",
        signals=tuple(signals),
        candidate_count=candidate_count,
        reducible=nlu_trace.get("reducible"),
        signals_absent_reason=signals_absent_reason,
    )


def _recorded_command_identity_uncertainty(
    span, nlu_trace: dict
) -> Optional[dict]:
    """``command_identity_uncertainty`` in span-attribute form, never raising.

    Skipped entirely when *span* is None. ``start_span`` declines without a sink
    or an open turn and ``end_span`` then discards its attributes, so assembling a
    record nobody will store is pure overhead against this slice's declared
    budget — and it keeps the promise the test doubles in
    ``test_intent_detection_fuzzy_tie.py`` were written against, that a stubbed
    classifier's details reach nothing but a span that no-ops.

    ``tracing`` wraps every one of its own calls because a broken recorder must
    degrade to a log line rather than a failed turn, and this assembly runs just
    outside that guard, in the caller's frame. Capture that can lose a user's turn
    is precisely the behavior change Phase 0 exists to avoid.

    A record that violates its own contract is a bug in the recorder, so it is
    logged loudly and the attribute says what happened rather than going quietly
    absent — which would read as "this span predates the capture" — or null, which
    on the parameter-extraction side means "no decision". The pure function above
    still raises, which is what the tests exercise.
    """
    if span is None:
        return None
    try:
        return command_identity_uncertainty(nlu_trace).model_dump(mode="json")
    except Exception as exc:
        logger.warning(f"command-identity uncertainty capture failed: {exc!r}")
        return {"capture_error": type(exc).__name__}


def _labels_of(intent: intent_loop.Intent) -> list[str]:
    deciding = intent.deciding
    return [str(label) for label in deciding.labels] if deciding is not None else []


#: ``decided_by`` on an ``fw.intent`` span: who decided, by the chain's engine or the intent loop's layer. A pick at the
#: which-command question (``intent_loop.BY_CHOICE``) is no decision of ``intent_loop.resolve`` and so never reaches
#: this span: its read is written by ``traced_reply`` (``decided_by`` ``reply``).
DECIDED_BY = {
    intent_detector.ENGINE_CLASSIFIER: "local", intent_detector.ENGINE_MATCHER: "remote",
    intent_detector.ENGINE_QUESTION: "question", intent_loop.BY_EXACT_NAME: "name", intent_loop.BY_FUZZY_NAME: "fuzzy",
    intent_loop.BY_FOREIGN_NAME: "foreign_name",
}


#: ``fw.command``'s ``resolved_by``, by the decision's ``decided_by`` (any other is its own value): the one word of a
#: fact both spans hold (``name``, ``fuzzy``) is the same; the two links are ``model`` on the command's span.
RESOLVED_BY = {"name": "name", "fuzzy": "fuzzy", "local": "model", "remote": "model"}


def _facts_of(app_workflow, intent: intent_loop.Intent) -> dict:
    """The span facts of a decision, read off its engine answers (the keys the span contract names)."""
    trace: dict = {"vague_reply_outcome": VAGUE_REPLY_NOT_EVALUATED}
    # What the name layers found, key by key (the span contract is read from these lines).
    facts = intent.facts
    if "layer" in facts:
        trace["layer"] = facts["layer"]
    if "known_name_foreign_context" in facts:
        trace["known_name_foreign_context"] = facts["known_name_foreign_context"]
        trace["known_name_owner_contexts"] = facts["known_name_owner_contexts"]
        trace["known_name_foreign_context_hint"] = facts["known_name_foreign_context_hint"]
    if "fuzzy_distance" in facts:
        trace["fuzzy_distance"] = facts["fuzzy_distance"]
        trace["fuzzy_threshold"] = facts["fuzzy_threshold"]
    if "fuzzy_prematch_tie" in facts:
        trace["fuzzy_prematch_tie"] = facts["fuzzy_prematch_tie"]
    if "candidate_count" in facts:
        trace["candidate_count"] = facts["candidate_count"]
    answers = intent.answers
    head = matcher = unsure_remote = None
    for answer in answers:
        details = answer.details or {}
        if answer.engine == intent_detector.ENGINE_MATCHER:
            matcher = answer
            if isinstance(details.get("classifier"), dict):
                head = head or details["classifier"]
        else:
            head, unsure_remote = details, None
            if isinstance(details.get("matcher"), dict):
                # Neither link was sure (the chain's ``unsure_both``): the local answer stands carrying the remote
                # model's facts, which go on the span as ``remote_model``, not under ``local_model`` (copies: the
                # detector's details are runtime data).
                unsure_remote = details["matcher"]
                head = {key: value for key, value in details.items() if key != "matcher"}
    classifier_answer = next((a for a in reversed(answers) if a.engine == intent_detector.ENGINE_CLASSIFIER), None)
    if not answers:
        return trace
    deciding = intent.deciding
    context = intent.context or app_workflow._current_command_context_name
    if head is not None:
        trace["local_model"] = head
        trace["local_model_signal_version"] = _classifier_signal_version(
            f"{app_workflow.folderpath}/___command_info/{context}",
            head.get("model_tier", _UNKNOWN_MODEL_TIER))
        labels = [str(label) for label in (classifier_answer.labels if classifier_answer is not None else ())]
        if labels:
            trace["candidate_count"] = len(labels)
            trace["vague_reply_outcome"] = vague_reply_outcome_of(labels)
    failed = next((a.details for a in answers if a.details.get("matcher_error")), None)
    if matcher is None and unsure_remote is not None:
        trace["remote_model"] = unsure_remote
        trace["links_asked"] = [LAYER_LOCAL, LAYER_REMOTE]
    elif matcher is None and failed is not None:
        # The remote model was asked and its call failed: the local answer stands, carrying what happened.
        trace["remote_model"] = {"error": failed["matcher_error"], "error_class": failed.get("matcher_error_class"),
                                 "status_code": failed.get("matcher_status_code")}
        trace["links_asked"] = [LAYER_LOCAL, LAYER_REMOTE]
    elif matcher is not None:
        # The chain's answer carries the local model's facts as ``classifier``: the span holds them once, as
        # ``local_model`` (left out here when they are that), else under that word.
        remote = {key: value for key, value in matcher.details.items() if key != "classifier"}
        if isinstance(matcher.details.get("classifier"), dict) and matcher.details["classifier"] is not head:
            remote["local_model"] = matcher.details["classifier"]
        trace["remote_model"] = remote
        trace["links_asked"] = [LAYER_LOCAL, LAYER_REMOTE] if head is not None else [LAYER_REMOTE]
        trace["vague_reply_outcome"] = vague_reply_outcome_of([str(label) for label in matcher.labels])
        trace["candidate_count"] = len(matcher.labels) if matcher.kind != intent_detector.NOT_MINE else 0
    else:
        trace["links_asked"] = [LAYER_LOCAL]
    errored = next((a.details for a in answers if a.details.get("error_class") or a.details.get("matcher_error_class")), None)
    if errored is not None:
        trace["remote_failed"] = {
            "error_class": errored.get("error_class") or errored.get("matcher_error_class"),
            "status_code": errored.get("status_code") or errored.get("matcher_status_code")}
    trace["decided_by"] = DECIDED_BY.get(deciding.engine, deciding.engine)
    trace["link_fallback"] = deciding.fallback
    trace["layer"] = LAYER_REMOTE if deciding.engine == intent_detector.ENGINE_MATCHER else LAYER_LOCAL
    if intent.decided_by == intent_loop.BY_QUESTION:
        trace["candidates"] = list(intent.ambiguous)
        trace["candidate_count"] = len(intent.ambiguous)
        # The runtime is about to ask, and the answer resolves this: requirements §4.14's reducible uncertainty,
        # recorded where the asking happens.
        trace["reducible"] = True
        trace["decided_by"] = DECIDED_BY[intent_loop.BY_QUESTION]
    return trace


def _predict_impl(app_workflow, text: str, core: bool, nlu_trace: dict) -> intent_loop.Intent:
    """The decision (``intent_loop.resolve``) and the raw facts it leaves in *nlu_trace*; nothing else."""
    intent = intent_loop.resolve(app_workflow, text, core=core)
    nlu_trace.update(_facts_of(app_workflow, intent))
    if intent.outcome == intent_loop.AMBIGUOUS and intent.decided_by == intent_loop.BY_QUESTION:
        if vague_reply_labels := CommandNamePrediction.escalation_signals_in(_labels_of(intent)):
            logger.warning(
                f"Top-k escalation signal discarded for utterance '{text}'. "
                f"predictions={_labels_of(intent)}, suppressed={vague_reply_labels}. The classifier ranked "
                "an escalation label alongside local candidates; the user will be prompted with the local "
                "candidates only and the 'this belongs to an ancestor context' signal is dropped.")
            nlu_trace["vague_reply_labels_dropped"] = [str(label) for label in vague_reply_labels]
    return intent


def traced_decision(app_workflow, text: str, *, core: bool, part: Optional[int] = None) -> tuple[intent_loop.Intent, dict]:
    """``(intent, span facts)``: the decision ``intent_loop.resolve`` makes for *text* from where *app_workflow* stands, in
    ONE ``fw.intent`` span (a child of the part it decides: the plan path's caller opens the part's span, the direct
    path's part is found by ``tracing.direct_part_id``). THE writer of that span: the CME's intent stage (``CommandNamePrediction.predict``,
    ``core`` True) and the plan path's decision for a part of a turn (``resolution.part_intent``, ``core`` False, with
    *part*, its 1-based number) both call it.

    The span carries which layer decided (``layer``: an exact name, a fuzzy name, a foreign name, the local model or the
    remote model), the local model's confidence and threshold when it ran, and the candidate set on an ambiguity. Emission never affects the
    decision: the helpers no-op without a bound host/sink. It also carries the §6.6.1 ``DecisionUncertainty`` for the
    command-identity decision, assembled by ``command_identity_uncertainty`` from the facts below (written to the span and
    read by nothing else: FW-REQ-021 P0, representation only)."""
    host = tracing.current_host()
    nlu_trace: dict = {}
    if part is not None:
        nlu_trace["part"] = part     # the part's number is a fact of the decision like the rest: it goes out with the bag
    span = tracing.start_span(
        host,
        tracing.SPAN_INTENT,
        attributes={
            "context": app_workflow._current_command_context_name,
            "reads_reply": False,
            "choices_are": None,
            "utterance": text,
            **nlu_trace,
        },
        parent_span_id=tracing.direct_part_id(host) if part is None else None,
    )
    try:
        intent = _predict_impl(app_workflow, text, core, nlu_trace)
    except BaseException:
        # No DecisionUncertainty here: the prediction did not complete, so there is no decision to characterise.
        # The raw facts gathered so far still go out.
        tracing.end_span(host, span, status=tracing.STATUS_ERROR, attributes=nlu_trace)
        raise
    # A name layer decided with no engine asked: the layer says who decided.
    nlu_trace.setdefault("decided_by", DECIDED_BY.get(intent.decided_by))
    decided_by = nlu_trace["decided_by"]
    # The command this decision is for records how it was resolved (bd fix-qjne.34 step 6); a command's decision that
    # decided nothing (its exact name, no model call, one command), on any path, is not written: the command's span says it.
    tracing.note(tracing.SPAN_COMMAND, resolved_by=RESOLVED_BY.get(decided_by, decided_by))
    if (decided_by == "name" and intent.command is not None and intent.outcome != intent_loop.AMBIGUOUS
            and not tracing.had_children(span) and tracing.is_command_decision(host, span)):
        tracing.discard_span(host, span)
        return intent, nlu_trace
    tracing.end_span(
        host,
        span,
        status=tracing.STATUS_OK,
        attributes={
            **nlu_trace,
            "context": intent.context or app_workflow._current_command_context_name,
            "decision_uncertainty": _recorded_command_identity_uncertainty(span, nlu_trace),
            "command_name": intent.command,
            "is_core_command": intent.kind == intent_loop.KIND_CORE,
            "ambiguous": intent.outcome == intent_loop.AMBIGUOUS,
            # None = no command: the CME files a misunderstanding (or a routing hint) — exactly the routing
            # signal a debugging agent needs.
            "resolved": intent.command is not None,
        },
    )
    return intent, nlu_trace


class CommandNamePrediction:
    """The CME's intent stage: ``intent_loop.resolve`` for the request, wrapped in the ``fw.intent`` span.

    The decision is the intent loop's (one decision for the whole walk, the same one the plan path makes: exact name,
    foreign-name guard, fuzzy name, the local model over the whole walk, then the chain). What is this class's: the CME
    may answer the framework's core commands (``core=True``), the span, and the facts the span reads."""

    def __init__(self, cme_workflow: fastworkflow.Workflow):
        self.cme_workflow = cme_workflow
        self.app_workflow = cme_workflow.context["app_workflow"]
        self.app_workflow_folderpath = self.app_workflow.folderpath
        self.app_workflow_id = self.app_workflow.id
        #: The span facts of the last decision.
        self.trace: dict = {}

    def predict(self, command: str) -> intent_loop.Intent:
        """The intent of *command* from where the application workflow stands, in one ``fw.intent`` span
        (``traced_decision``, the one writer: the plan path's decisions are written by it too). The CME may answer the
        framework's core commands (``core=True``).

        A command that changes data or carries an approval mark and that a model alone chose (``intent_loop.unconfirmed_pick``, for the call's
        origin: a person's message, or the agent's own call) is not run on that guess: it becomes the one-candidate
        question "Did you mean the command 'X'?", which the user confirms by its name or ``yes`` (the deterministic
        path's form of the plan path's review). When the command's approval question will be asked anyway, that question
        is the yes and the match stands. The span keeps the decision as the chain made it."""
        from fastworkflow.review.approval_binding import current_origin

        intent, self.trace = traced_decision(self.app_workflow, command, core=True)
        if intent_loop.unconfirmed_pick(self.app_workflow, intent, current_origin()):
            return dataclasses.replace(intent, outcome=intent_loop.AMBIGUOUS, command=None, kind=None,
                                       ambiguous=(intent.command,), decided_by=intent_loop.BY_QUESTION)
        return intent

    @staticmethod
    def _labels_of(intent: intent_loop.Intent) -> list[str]:
        return _labels_of(intent)

    def _facts_of(self, intent: intent_loop.Intent) -> dict:
        return _facts_of(self.app_workflow, intent)

    @staticmethod
    def escalation_signals_in(route_choice_list: list[str]) -> list[str]:
        """Return the labels of the vague replies' class (``nlu_labels.ESCALATION_LABELS``) present in a prediction list."""
        return [route_choice for route_choice in route_choice_list if is_escalation(route_choice)]

    def read_reply(self, record: dict, reply: str) -> tuple[intent_loop.Answer, Optional[intent_loop.Intent]]:
        """The reply to the pending which-command question, read by the intent loop's one reader, in one
        ``fw.intent`` span (``traced_reply``, the one writer of a reply read: the plan path's reads are written by it
        too). The CME's reader also takes the phrases of the framework's core commands (``core_aliases()``)."""
        return traced_reply(self.app_workflow, record, reply, aliases=intent_loop.core_aliases())


def traced_reply(app_workflow, record: dict, reply: str, *, aliases,
                 part: Optional[int] = None) -> tuple[intent_loop.Answer, Optional[intent_loop.Intent]]:
    """The reply to a which-command question (*record*), read by the intent loop's one reader
    (``intent_loop.answer`` with *aliases*), in ONE ``fw.intent`` span (``reads_reply`` True, ``choices_are``
    ``ambiguity`` or ``misunderstanding``, ``decided_by`` ``reply``). THE writer of that span: the CME's reply read
    (``CommandNamePrediction.read_reply``, its part found by ``tracing.direct_part_id``) and the plan path's
    (``resolution._take_choice``, with *part*, the part's 1-based number, under the part's span the caller opens; bd
    fix-ncau) both call it, as ``traced_decision`` is the one writer of a decision.

    The span says how the reply read (``layer`` ``question_reply``) and which command it picked. Returns the
    answer and, for a pick, where the command lives (``intent_loop.choose``; None for any other answer, and for a
    command no scope of the path has). A command of another scope than the current one is recorded on the span as
    ``chosen_command_elsewhere``: it runs on that scope's record, as a climb would. Emission never affects the read."""
    # What the choices of the question were: the candidates of a request more than one command fits, or every command
    # because nothing fitted (the client's ``command_choice.ambiguous`` / ``misunderstood``).
    choices_are = "misunderstanding" if record.get("misunderstood") else "ambiguity"
    host = tracing.current_host()
    span = tracing.start_span(
        host, tracing.SPAN_INTENT,
        attributes={"context": app_workflow._current_command_context_name, "reads_reply": True,
                    "choices_are": choices_are, "utterance": reply,
                    **({"part": part} if part is not None else {})},
        parent_span_id=tracing.direct_part_id(host) if part is None else None)
    nlu_trace: dict = {"part": part} if part is not None else {}
    try:
        answered = intent_loop.answer(record, reply, aliases=aliases)
        chosen = intent_loop.choose(app_workflow, answered.name) if answered.kind == intent_loop.PICK else None
        if chosen is not None and chosen.context != app_workflow._current_command_context_name \
                and chosen.kind != intent_loop.KIND_CORE:
            nlu_trace["chosen_command_elsewhere"] = answered.name
    except BaseException:
        tracing.end_span(host, span, status=tracing.STATUS_ERROR, attributes=nlu_trace)
        raise
    nlu_trace["layer"] = LAYER_REPLY
    nlu_trace["vague_reply_outcome"] = VAGUE_REPLY_NOT_EVALUATED
    nlu_trace["candidate_count"] = len(record.get("choices") or ())
    tracing.end_span(
        host, span, status=tracing.STATUS_OK,
        attributes={**nlu_trace, "decided_by": "reply", "command_name": answered.name,
                    "resolved": answered.name is not None, "ambiguous": answered.kind == intent_loop.ASK_AGAIN,
                    "is_core_command": chosen is not None and chosen.kind == intent_loop.KIND_CORE,
                    "decision_uncertainty": _recorded_command_identity_uncertainty(span, nlu_trace)})
    return answered, chosen


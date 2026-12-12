import argparse
import contextlib
import functools
import os
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from typing import Optional
import importlib.util

from colorama import Fore, Style

import fastworkflow
from fastworkflow.utils.env import read_env_files
from fastworkflow.utils.logging import logger
from fastworkflow.utils import dspy_utils, python_utils
from fastworkflow.parameters import workflow_vocabulary
from fastworkflow import ModuleType
from fastworkflow.train import committed_rows, framework_gate, model_pipeline_training
from fastworkflow.intent.router import CommandRouter, get_route_layer_filepath_model, GLOBAL_CONTEXT_FOLDER
from fastworkflow.train.model_pipeline_training import TrainingDataError, preflight_benchmark, train, set_active_artifact_version
from fastworkflow.train.generate_param_examples import (
    generate_dspy_examples, missing_value_example, param_example_fingerprint)
from fastworkflow.core.command_directory import CommandDirectory, get_cached_command_directory
from fastworkflow.core.command_routing import RoutingDefinition, RoutingRegistry
from fastworkflow.core.command_context_model import CommandContextModel
from fastworkflow.train import (
    artifact_versioning,
    determinism,
    duplicate_detection,
    intent_model_layout,
    metrics_persistence,
    param_example_cache,
    personas,
    selective_training,
    training_report,
    utterance_cache,
)

# Cache the datasets availability check result
_DATASETS_AVAILABLE = None


def _datasets_available() -> bool:
    """Check if the datasets package is available in the environment.
    
    Returns:
        bool: True if datasets can be imported, False otherwise.
    """
    global _DATASETS_AVAILABLE
    if _DATASETS_AVAILABLE is None:
        _DATASETS_AVAILABLE = importlib.util.find_spec("datasets") is not None
    return _DATASETS_AVAILABLE


def _validate_command_inputs(
    workflow_path: str,
) -> duplicate_detection.DuplicateReport:
    """Report suspiciously similar command seeds and return the scan result."""
    duplicate_report = duplicate_detection.scan_workflow(workflow_path)
    duplicate_detection.write_report(workflow_path, duplicate_report)
    # Accepted pairs are printed too. A developer who recorded a decision in the
    # accept-list needs to see that it was read and applied, and a malformed accept-list
    # has to be visible or its author believes a pair is suppressed when it is not.
    # `notes` is deliberately NOT a trigger: it carries routine scan observations that a
    # clean workflow has as well, so including it would print the report on every run.
    if (
        duplicate_report.duplicates
        or duplicate_report.overlapping
        or duplicate_report.accepted
        or duplicate_report.unmatched_accepted_pairs
        or duplicate_report.accept_list_problems
    ):
        print(duplicate_detection.format_report(duplicate_report))

    crd = RoutingRegistry.get_definition(workflow_path)
    cmd_dir = crd.command_directory
    core_commands = set(cmd_dir.core_command_names)
    thin: list[tuple[str, int]] = []
    for command_name in sorted(cmd_dir.get_execution_commands()):
        if (
            command_name in core_commands
            or command_name.split("/")[-1]
            in duplicate_detection.NON_CAPABILITY_LABELS
        ):
            continue
        metadata = cmd_dir.get_utterance_metadata(command_name)
        if metadata is None:
            continue
        seed_count = len(metadata.plain_utterances)
        if seed_count < training_report.DEFAULT_MIN_SEED_UTTERANCES:
            thin.append((command_name, seed_count))
    if thin:
        details = ", ".join(f"{name} ({count})" for name, count in thin)
        print(
            f"{Fore.YELLOW}Seed guidance: {len(thin)} command(s) have fewer than "
            f"{training_report.DEFAULT_MIN_SEED_UTTERANCES} hand-written utterances: "
            f"{details}. Eight is advisory, based on one workflow; training will "
            f"continue.{Style.RESET_ALL}"
        )
    return duplicate_report


def _report_router_confusion(
    workflow_path: str,
    version_id: str,
    duplicate_report: duplicate_detection.DuplicateReport | None,
) -> list[duplicate_detection.ConfusionFinding]:
    """Ask the routers this run just trained which commands they cannot tell apart.

    The pre-flight scan in `_validate_command_inputs` is lexical, and its own docstring
    says what defeats it: a duplicate pair whose vocabulary is genuinely disjoint. This is
    the other half of R9b — `find_confusable_commands` against the real
    `CommandRouter.predict` — and until it was called here the case it exists for was
    never detected in a real training run.

    Warns and never raises. It runs after the money is spent, so blocking would only
    convert a diagnostic into a destroyed run; a pair reported here is answered by editing
    seeds, merging the commands, or recording the pair in the workflow's accept-list.

    Per context, because a router only knows its own label space: feeding it commands it
    was never trained on would score misroutes that cannot happen at runtime. The seeds
    are utterances the models trained on, which makes a non-zero rate a strong signal —
    the model failed to separate the pair with the answer in its training set.
    """
    findings: dict[tuple[str, str], duplicate_detection.ConfusionFinding] = {}
    try:
        seeds = duplicate_detection.utterances_from_workflow(workflow_path)
        contexts = duplicate_detection.contexts_from_workflow(workflow_path)
    except Exception as exc:  # noqa: BLE001 - a diagnostic must not fail a trained run
        logger.warning(
            f"Could not collect seeds for the post-training confusable-command scan of "
            f"{workflow_path}: {type(exc).__name__}: {exc}"
        )
        return []

    version_root = artifact_versioning.version_dir(workflow_path, version_id)
    for context_name, command_list in sorted(contexts.items()):
        scoped = {
            command: seeds[command] for command in command_list if command in seeds
        }
        if len(scoped) < 2:
            continue
        model_dir = version_root / artifact_versioning.context_folder_name(context_name)
        if not (model_dir / "threshold.json").is_file():
            continue
        try:
            router = CommandRouter(str(model_dir))
            context_findings = duplicate_detection.find_confusable_commands(
                scoped, router.predict
            )
        except Exception as exc:  # noqa: BLE001 - as above
            logger.warning(
                f"Post-training confusable-command scan skipped context "
                f"{context_name!r}: {type(exc).__name__}: {exc}"
            )
            continue
        for finding in context_findings:
            # A pair can be a label in several contexts. Keep the worst reading: that is
            # the one a developer needs to see, and the report has no context dimension.
            key = (finding.command_a, finding.command_b)
            existing = findings.get(key)
            if (
                existing is None
                or finding.symmetric_confusion > existing.symmetric_confusion
            ):
                findings[key] = finding

    if duplicate_report is None:
        return list(findings.values())

    duplicate_report.confusable = list(findings.values())
    duplicate_detection.apply_accept_list(
        duplicate_report, duplicate_detection.load_accept_list(workflow_path)
    )
    try:
        duplicate_detection.write_report(workflow_path, duplicate_report)
    except OSError as exc:
        logger.error(
            f"Could not update {duplicate_detection.REPORT_FILENAME} with the "
            f"post-training router findings: {type(exc).__name__}: {exc}. The file still "
            f"holds the pre-flight scan only, so its confusable list understates what was "
            f"found; the findings below are the complete result."
        )

    if duplicate_report.confusable:
        lines = [
            f"MODEL CONFUSION ({len(duplicate_report.confusable)}): the routers just "
            f"trained send these commands' own seed utterances to each other. Training is "
            f"complete and these models are published; this is a diagnostic.",
        ]
        lines.extend(
            duplicate_detection.format_confusion_line(confusion)
            for confusion in duplicate_report.confusable
        )
        lines.append(
            f"  Merge the pair, make their seeds more distinctive, or record the pair in "
            f"{duplicate_detection.accept_list_path(workflow_path)}."
        )
        rendered = "\n".join(lines)
        print(f"{Fore.YELLOW}{rendered}{Style.RESET_ALL}")
    return duplicate_report.confusable


def _save_run_provenance(
    workflow_path: str,
    version_id: str,
    recorder: determinism.ProvenanceRecorder,
    plan,
    previous_provenance,
) -> str:
    """Persist this run's provenance and stamp a copy into its artifact version.

    Written twice, deliberately. The top-level copy is the stable path the per-command
    training report reads. The copy inside the version is what makes a
    version self-describing: without it the next train overwrites the top-level file and
    an older version can no longer say which personas and seed produced its utterances,
    which is most of what rolling back to it is worth.

    Returns the top-level provenance path.
    """
    try:
        provenance_path = recorder.save()
    except OSError as exc:
        # Fatal, not suppressed: `_require_publishable_training_report` reads
        # training_provenance.json, and a failed save leaves the PREVIOUS run's file in
        # place. The gate would then pass or fail on data describing different artifacts,
        # which is worse than not publishing -- refusing leaves the previous version
        # current and complete, and this run's version beside it for inspection.
        logger.error(
            f"Could not save training provenance for {workflow_path}: "
            f"{type(exc).__name__}: {exc}"
        )
        raise TrainingDataError(
            "Training provenance could not be written, so the publication gate would "
            f"evaluate a previous run's records: {exc}"
        ) from exc

    if (
        plan.contexts_carried_forward
        and not selective_training.merge_training_provenance(
            workflow_path, plan, previous_provenance
        )
    ):
        raise selective_training.SelectiveTrainingError(
            "Could not merge carried-forward training provenance."
        )

    try:
        shutil.copy2(
            provenance_path,
            artifact_versioning.version_dir(workflow_path, version_id)
            / determinism.PROVENANCE_FILENAME,
        )
    except OSError as exc:
        # Deliberately not fatal: the top-level provenance for THIS run is already
        # correct, so the gate and the report are sound and the trained models are worth
        # publishing. What is lost is the version's ability to describe itself after the
        # next run overwrites the top-level file, so it is stated rather than suppressed.
        logger.error(
            f"Could not copy training provenance into artifact version {version_id}: "
            f"{type(exc).__name__}: {exc}. The version will not be able to report which "
            f"seed and personas produced it once the next run overwrites "
            f"{provenance_path}."
        )
    return provenance_path


def _repair_noop_publication(
    workflow_path: str, current_version: str | None
) -> None:
    """Repair current-version reader paths before applying no-op retention."""
    if current_version is None:
        raise TrainingDataError(
            "Training plan is empty, but no current artifact version is available; "
            "cannot repair compatibility entries or apply retention."
        )

    # One critical section: a concurrent train must not slip a publish between this
    # repair and the prune that follows it.
    with artifact_versioning.publication_lock(workflow_path):
        artifact_versioning.publish_version(workflow_path, current_version)
        previous_version = artifact_versioning.read_manifest(
            workflow_path, current_version
        ).get("previous_version")
        artifact_versioning.retain_current_and_previous(
            workflow_path, previous_version
        )


def _require_publishable_training_report(report) -> None:
    """Refuse publication when the training-data safety gate cannot pass."""
    if report is None:
        raise TrainingDataError(
            "Training-data safety report could not be produced; refusing to publish "
            "models."
        )
    if report.has_blocking_problems:
        names = ", ".join(row.command_name for row in report.blocking_rows)
        raise TrainingDataError(
            "Training data is structurally incomplete; refusing to publish models for: "
            f"{names}"
        )


def _with_workflow_persona_source(train_func):
    """Install one workflow-specific persona source for each training invocation.

    Training recurses into child workflows, so teardown restores the source that was
    active before this invocation rather than always clearing it. The outermost call still
    tears down to None, while a parent resumes with its own source after a child finishes.
    """
    @functools.wraps(train_func)
    def wrapped(workflow_path: str, *args, **kwargs):
        previous_source = personas.get_persona_source()
        source = personas.persona_source_for_workflow(workflow_path)
        personas.set_persona_source(source)
        try:
            return train_func(workflow_path, *args, **kwargs)
        finally:
            personas.set_persona_source(previous_source)

    return wrapped


@_with_workflow_persona_source
def train_workflow(workflow_path: str, regenerate_utterances: bool = False, accept_changed_framework_answers: bool = False):
    # Resolve once, here: the command files this run records in its training signature take their
    # spelling from this path, so a relative one would bake the current directory into the version
    # and a later run from elsewhere would see a different signature.
    workflow_path = os.path.abspath(workflow_path)
    # Ensure context model is parsed so downstream helpers have contexts
    CommandContextModel.load(workflow_path)
    RoutingDefinition.build(workflow_path)
    # Ensure the command directory is persisted so that downstream helpers
    # (e.g. DSPy example generation) can read it from disk without first
    # needing to rebuild it in-memory.
    cmd_dir = CommandDirectory.load(workflow_path)
    cmd_dir.save()
    RoutingRegistry.get_definition(workflow_path, load_cached=False)

    #first, recursively train all child workflows
    workflows_dir = os.path.join(workflow_path, "_workflows")
    if os.path.isdir(workflows_dir):
        for child_workflow in os.listdir(workflows_dir):
            if "__pycache__" in child_workflow:
                continue
            child_workflow_path = os.path.join(workflows_dir, child_workflow)
            if os.path.isdir(child_workflow_path):
                print(f"{Fore.YELLOW}Training child workflow: {child_workflow_path}{Style.RESET_ALL}")
                train_workflow(
                    child_workflow_path,
                    regenerate_utterances=regenerate_utterances,
                    accept_changed_framework_answers=accept_changed_framework_answers,
                )

    commands_dir = os.path.join(workflow_path, "_commands")
    if not os.path.isdir(commands_dir):
        logger.info(f"No _commands directory found at {workflow_path}, skipping training")
        return
    
    # Check if datasets package is available for training
    # Command directory and routing artifacts are generated above regardless
    if not _datasets_available():
        logger.warning(
            f"datasets package not found in environment. Skipping intent detection training "
            f"and DSPy few-shot parameter extraction for workflow: {workflow_path}. "
            f"Other artifacts such as command_directory.json and routing_definition.json have been generated successfully."
        )
        return

    # Wall-clock start of this workflow's training work, persisted into the
    # observability train_runs row at publication time (Phase 6, fix-kw7.7).
    train_started_at = datetime.now(timezone.utc)

    duplicate_report = _validate_command_inputs(workflow_path)

    # Before anything that costs money. `train()` checks this too, but it is reached only
    # after `_generate_dspy_examples_helper` below has already made paid DSPy calls, so a
    # leaked benchmark used to abort a run that had already spent on every command with
    # parameters. Placed above the no-op early return as well: a leak that goes unreported
    # on an up-to-date workflow is a leak that surfaces at the worst possible moment, the
    # next time something does need retraining.
    preflight_benchmark(workflow_path)

    # Bring any pre-versioning artifacts under version control BEFORE writing anything,
    # so this run cannot merge new work into a set that has no rollback point.
    if migrated := artifact_versioning.migrate_legacy_to_version(workflow_path):
        print(f"{Fore.YELLOW}Migrated existing artifacts into version "
              f"{migrated}{Style.RESET_ALL}")

    # The planning signature and the manifest carry the MODEL seed, so a run under another
    # --train-seed is never carried forward as if it were the same training.
    seed = determinism.get_model_seed()
    previous_version = artifact_versioning.resolve_current_version(workflow_path)
    cache_mode = (
        utterance_cache.MODE_REGENERATE
        if regenerate_utterances
        else utterance_cache.MODE_REUSE
    )

    # create a workflow and refresh the parameter-example artifacts before deciding that
    # the intent models are already current. Model-context fingerprints do not cover a
    # deleted or corrupt <command>_param_labeled.json, so an early no-op would otherwise
    # skip repairing runtime parameter extraction.
    workflow = fastworkflow.Workflow.create(
        workflow_path,
        workflow_id_str=f"train_{workflow_path}"
    )

    # The other LLM-driven generation path (bd fix-czb), installed the same way and for the
    # same reason as the utterance cache below: generate_dspy_examples is reached with only a
    # command name and a parameter model, so it cannot be handed a workflow path. Without it,
    # two runs at the same seed write different <command>_param_labeled.json -- measured 0/1
    # identical on hello_world and 0/5 on messaging_app_4; with it, 1/1 and 5/5.
    param_cache = param_example_cache.ParamExampleCache(
        workflow_path, mode=cache_mode)
    param_example_cache.set_param_example_cache(param_cache)
    try:
        _generate_dspy_examples_helper(workflow)
    finally:
        param_example_cache.set_param_example_cache(None)

    if param_cache.enabled:
        print(f"{Fore.CYAN}{param_cache.format_summary()}{Style.RESET_ALL}")

    # EXPERIMENT-ONLY (Phase 9 step 1). The arm is part of every context's signature, so a
    # switch of arm marks every head dirty and a same-arm rerun is selective as usual.
    arm = model_pipeline_training.active_experiment_arm()
    # EXPERIMENT-ONLY (Phase 9 step 3). The head layout is part of every context's signature, so
    # artifacts of the flattened and scoped layouts never mix. None is today's layout.
    head_scope = model_pipeline_training.active_experiment_head_scope()
    # The artifact layout (INTENT_MODEL_LAYOUT in the workflow env): read here, when training
    # starts, and nowhere at run time. It is a global input of the signature, so a change of
    # layout is a full retrain into the other layout.
    layout = intent_model_layout.layout_for_workflow(workflow_path)
    # True for the layouts with one model for the workflow (``embedding``, ``workflow``).
    workflow_layout = layout in intent_model_layout.ONE_MODEL_LAYOUTS
    if layout == intent_model_layout.EMBEDDING:
        embedding = intent_model_layout.embedding_settings(workflow_path)
        print(f"{Fore.CYAN}Intent model layout: {layout} (frozen encoder {embedding['encoder']}, "
              f"{embedding['pooling']} pooling; one linear head for the workflow, commit threshold "
              f"{embedding['commit_threshold']:.2f}).{Style.RESET_ALL}")
    else:
        print(f"{Fore.CYAN}Intent model layout: {layout}.{Style.RESET_ALL}")
    try:
        plan, training_signature = selective_training.compute_training_plan(
            workflow_path,
            selective_training.contexts_for_training(workflow_path),
            changed_only=True,
            seed=seed,
            carry_forward_from=previous_version,
            cache_mode=cache_mode,
            reserved_class_arm=arm,
            head_scope=head_scope,
            intent_model_layout_name=layout,
        )
    except Exception:
        workflow.close()
        raise
    if not plan.contexts_to_train:
        try:
            _repair_noop_publication(workflow_path, previous_version)
        finally:
            workflow.close()
        print(f"{Fore.GREEN}Training artifacts are already up to date.{Style.RESET_ALL}")
        return
    print(f"{Fore.CYAN}{selective_training.format_plan(plan)}{Style.RESET_ALL}")

    version_id = artifact_versioning.new_version_id()
    # Phase 9 step 4: every version records the not-here construction it was built with, which
    # is what `artifact_versioning.construction_record_problem` checks at load.
    manifest_record, run_metadata = model_pipeline_training.construction_records(
        arm, head_scope, workflow_path)
    artifact_versioning.write_manifest(
        workflow_path,
        version_id,
        seed=seed,
        previous_version=previous_version,
        **manifest_record,
        # A one-model layout is named; a per-context manifest is unchanged, and a manifest
        # without the key is per-context.
        **({intent_model_layout.MANIFEST_KEY: layout} if workflow_layout else {}),
    )

    # generate_diverse_utterances cannot return provenance (its signature is public API
    # called from user-authored command files), so it pushes into this recorder instead.
    recorder = determinism.ProvenanceRecorder(workflow_path)
    # Always recorded, shipped runs included: score_not_here and the provenance readers take the
    # arm from here, and the resolved name (sparse_1 for a shipped run) is what it should say.
    recorder.run_metadata = (
        {**run_metadata, intent_model_layout.MANIFEST_KEY: layout}
        if workflow_layout else run_metadata
    )
    determinism.set_provenance_recorder(recorder)
    # Same reason, same shape: generation reaches the cache through a module-level handle
    # because it cannot be handed a workflow path. This is what makes two runs at the same
    # seed train on the same data -- seeding alone does not, because the LLM redraws every
    # run (measured: 0/5 commands identical at a fixed seed before this landed).
    cache = utterance_cache.UtteranceCache(workflow_path, mode=cache_mode)
    utterance_cache.set_utterance_cache(cache)
    set_active_artifact_version(workflow_path, version_id)
    # `train()` rewrites heldout_evaluation.json from only the contexts it trained, so a
    # selective run would silently shrink the report. Snapshot it first.
    previous_heldout = selective_training.capture_heldout_evaluation(workflow_path)
    previous_provenance = selective_training.capture_training_provenance(
        workflow_path, plan.carry_forward_from
    )
    started = time.monotonic()
    model_pipeline_training._HOLDOUT_EXPORT = {} if arm is not None else None
    try:
        # The samples the signature records (design 2.50) are the samples the heads train on.
        used_samples = train(
            workflow,
            contexts_to_train=(
                None if plan.is_full_retrain else set(plan.contexts_to_train)
            ),
            not_here_samples={
                context_name: context_signature.not_here_samples
                for context_name, context_signature in training_signature.contexts.items()
            },
            intent_model_layout=layout if workflow_layout else None,
        )
        for context_name, samples in used_samples.items():
            recorded = training_signature.contexts[context_name].not_here_samples
            if samples != recorded:
                raise RuntimeError(
                    f"context {context_name!r} trained on not-here samples that differ from "
                    f"the ones its signature records; nothing was published"
                )
        if arm is not None:
            model_pipeline_training.write_holdout_export(workflow_path, arm, seed)
    finally:
        model_pipeline_training._HOLDOUT_EXPORT = None
        set_active_artifact_version(workflow_path, None)
        determinism.set_provenance_recorder(None)
        utterance_cache.set_utterance_cache(None)
        workflow.close()

    if cache.enabled:
        print(f"{Fore.CYAN}{cache.format_summary()}{Style.RESET_ALL}")

    _save_run_provenance(
        workflow_path, version_id, recorder, plan, previous_provenance
    )

    # Runs BEFORE publishing, and raises rather than degrading. A selective run's version
    # holds only the contexts it retrained; `publish_version` removes the compatibility
    # entry of every context its version lacks, so carrying the rest forward is not an
    # optimisation, it is what stops the run from un-training the workflow. Failing here
    # leaves the previous version current and complete.
    if carried := selective_training.carry_forward_contexts(
        workflow_path, plan, version_id
    ):
        print(f"{Fore.CYAN}Carried forward {len(carried)} context(s) from version "
              f"{plan.carry_forward_from}: {', '.join(carried)}{Style.RESET_ALL}")
    selective_training.merge_heldout_evaluation(
        workflow_path, plan, previous_heldout)

    # Runs here, after carry-forward, because it needs EVERY context's router present in
    # this version -- a selective run's own contexts are not enough.
    _report_router_confusion(workflow_path, version_id, duplicate_report)

    # Written into the version, not to a fixed top-level path, so that rolling the models
    # back also rolls the selective-training baseline back to the one describing the
    # artifacts that rollback restored. There is no rollback CLI: the procedure is
    # `artifact_versioning.publish_version(workflow_path, <old version id>)` from Python,
    # against a version id from `artifact_versioning.list_versions(workflow_path)`.
    selective_training.save_training_signature(
        workflow_path, version_id, training_signature)

    # The contribution fields are what makes the version checkable by something that is
    # not the planner: `publish_version` re-derives this run's closure from them alone
    # and refuses to advance `current` if they contradict each other or the version the
    # carried-forward models actually came from (AR3).
    artifact_versioning.write_manifest(
        workflow_path,
        version_id,
        train_duration_seconds=time.monotonic() - started,
        contexts_retrained=sorted(plan.contexts_to_train),
        contexts_carried_forward=sorted(plan.contexts_carried_forward),
        **selective_training.context_contribution_manifest_fields(
            training_signature, plan
        ),
        **_embedding_head_manifest_fields(workflow_path, version_id, layout),
    )
    report = training_report.report_training_data(
        workflow_path, print_report=False, write=True, version_id=version_id)
    _require_publishable_training_report(report)
    if committed_rows.uses_committed_rows(workflow_path):
        # A framework head publishes only through its gate (bd fix-w8oo.4): the held-out test set's bar, and the
        # reviewed head's answer on every reference reply unless --accept-changed-framework-answers. A failure raises here, so
        # the current head stays current.
        gate = framework_gate.require_gate(
            workflow_path, version_id, accept_changed_answers=accept_changed_framework_answers)
        if gate.rows:
            print(f"{Fore.CYAN}Framework head gate passed: {gate.right}/{gate.rows} test replies right, "
                  f"{len(gate.confident_wrong)} confident wrong, {len(gate.changed_answers)} reference "
                  f"answers changed.{Style.RESET_ALL}")
    # Only a SUCCESSFUL train becomes current. A failed one leaves the previous version
    # published and complete, with its own partial version beside it rather than on top
    # of it -- which is strictly stronger than the pre-versioning behaviour this replaces.
    # Publish and prune are held together: a concurrent train that published between the
    # two would have its own version pruned here as an unretained leftover.
    with artifact_versioning.publication_lock(workflow_path):
        artifact_versioning.publish_version(workflow_path, version_id)
        artifact_versioning.retain_current_and_previous(
            workflow_path, previous_version)
    print(f"{Fore.GREEN}Training complete.{Style.RESET_ALL}")

    # Persist this run's metrics into the observability store, AT publication
    # time and only for a successful publish (design §4 "Train metrics
    # unpersisted"). Both helpers are read-only over the just-published JSON
    # artifacts and never raise — a metrics-persistence failure must never
    # fail a training run that has already published.
    metrics_persistence.persist_train_run_metrics(
        workflow_path,
        started_at=train_started_at,
        completed_at=datetime.now(timezone.utc),
        metrics=metrics_persistence.collect_train_metrics(
            workflow_path, version_id=version_id
        ),
    )

    # Only after training has successfully (re)generated artifacts do we prune
    # leftovers from commands/contexts that no longer exist. Running this *after*
    # the writes (rather than wiping up-front) means a failed train leaves the
    # previous, complete ___command_info intact and runnable.
    _prune_stale_artifacts(workflow_path)

def _embedding_head_manifest_fields(workflow_path: str, version_id: str, layout: str) -> dict:
    """``{"intent_embedding_head": {...}}`` for a version trained in the ``embedding`` layout: the
    encoder, the head's commit threshold, the cross-fit facts (rows, accuracy, confused pairs),
    the times and the bytes, read back from the head's own ``scopes.json``. Empty for
    the other layouts. Also prints the one line that says what was used and how long it took."""
    if layout != intent_model_layout.EMBEDDING:
        return {}
    from fastworkflow.train import embedding_head

    summary = embedding_head.read_summary(str(
        artifact_versioning.version_dir(workflow_path, version_id)
        / intent_model_layout.WORKFLOW_MODEL_DIRNAME))
    if summary is None:
        return {}
    print(
        f"{Fore.CYAN}Intent model: layout {layout}, encoder {summary['encoder']} "
        f"({summary['pooling']} pooling), {summary['labels']} labels, {summary['rows']} rows. "
        f"The head took {summary['train_seconds']:.1f} s (embedding {summary['embed_seconds']:.1f} s, "
        f"fit {summary['fit_seconds']:.1f} s, cross-fit {summary['cross_fit_seconds']:.1f} s) "
        f"and is {summary['bytes']:,} bytes.{Style.RESET_ALL}")
    return {"intent_embedding_head": summary}


#: Parameter-example settings of the trainer. The cache-report reads these too, so the
#: variant key it checks is the one the trainer would ask for.
PARAM_EXAMPLE_COUNT = 15
PARAM_VALIDATION_THRESHOLD = 0.3


def parameter_model_of(folderpath: str, command_metadata: dict):
    """The command's parameter model class, or None when its module cannot be loaded."""
    module = python_utils.get_module(command_metadata["parameter_path"], folderpath)
    if not module:
        return None
    module_class_name = command_metadata["parameters_class"]
    if "." in module_class_name:
        (outer, inner) = module_class_name.split(".")
        return getattr(getattr(module, outer), inner)
    return getattr(module, module_class_name)


def _remember_all_rejected(command_name: str, fields, completion_fn, rejected_examples) -> None:
    """Cache a generation whose examples parsed and were ALL rejected (bd fix-74k3), under the key
    `generate_dspy_examples` looked it up by, so the next train asks the model no more for it.

    Done here and not inside `generate_dspy_examples`, whose source is a key input of every
    parameter-example cache entry: editing it would make every command of every workflow ask
    the model again on its next train."""
    cache = param_example_cache.get_param_example_cache()
    if cache is None or not rejected_examples:
        return
    fingerprint = param_example_fingerprint(
        fields.model_fields, command_name, PARAM_EXAMPLE_COUNT, PARAM_VALIDATION_THRESHOLD,
        completion_fn=completion_fn)
    if fingerprint is not None:
        cache.store_all_rejected(fingerprint, determinism.get_training_seed(), rejected_examples)


def _generate_dspy_examples_helper(workflow, completion_fn=None):
    """Write each parameterised command's `<command>_param_labeled.json`, from the committed rows of
    a framework workflow, else generated (through the installed `ParamExampleCache`).

    `completion_fn` is the generator; None is the production one (`LLM_SYNDATA_GEN`). A command
    whose generated examples were all rejected is cached as such and named once in an author
    notice at the end (`param_example_cache.all_rejected_notice`)."""
    json_path=get_route_layer_filepath_model(workflow.folderpath,"command_directory.json")
    # json_path = "./examples/sample_workflow/___command_info/command_directory.json"
    commands = _get_commands_with_parameters(json_path)
    # A framework workflow's parameter examples are committed (bd fix-w8oo.1): copied into place, never generated.
    committed = committed_rows.uses_committed_rows(workflow.folderpath)
    notices: list[str] = []
    for command_name in commands.keys():
        command_metadata = commands[command_name]
        fields = parameter_model_of(workflow.folderpath, command_metadata)
        if fields is not None and committed:
            output_dir = os.path.join(workflow.folderpath, "___command_info")
            os.makedirs(output_dir, exist_ok=True)
            with open(os.path.join(output_dir, f"{command_name}_param_labeled.json"), "w") as f:
                json.dump(committed_rows.param_examples(workflow.folderpath, command_name), f, indent=2)
        elif fields is not None:
            # LLM_SYNDATA_GEN, else the base model, with the key that follows it (dspy_utils.resolve_role).
            generator = completion_fn or dspy_utils.role_completion("LLM_SYNDATA_GEN")
            examples, rejected_examples = generate_dspy_examples(
            field_annotations=fields.model_fields,
            command_name=command_name,
            num_examples=PARAM_EXAMPLE_COUNT,
            validation_threshold=PARAM_VALIDATION_THRESHOLD,  # You can adjust this threshold as needed
            completion_fn=generator,
            )
            if not examples and rejected_examples:
                _remember_all_rejected(command_name, fields, generator, rejected_examples)
                notices.append(param_example_cache.all_rejected_notice(command_name, rejected_examples))
            # Appended after generation so the example cache is unchanged, and only
            # beside real examples: alone it would teach "every field is missing".
            if examples and (negative := missing_value_example(command_name, fields.model_fields)):
                examples = [*examples, negative]
            output_dir = os.path.join(workflow.folderpath, "___command_info")
            os.makedirs(output_dir, exist_ok=True)

            # Format the examples for JSON
            examples_data = {
                "command_name": command_name,
                "valid_examples": examples,
                "rejected_examples": rejected_examples
            }

            # Save to JSON file
            output_file = os.path.join(output_dir, f"{command_name}_param_labeled.json")
            with open(output_file, 'w') as f:
                json.dump(examples_data, f, indent=2)
        else:
            None

    for notice in notices:
        print(f"{Fore.YELLOW}{notice}{Style.RESET_ALL}")

    # The workflow's vocabulary: a top-level, unversioned snapshot derived from command metadata.
    # The runtime reads it while its fingerprint matches and derives it in memory otherwise.
    workflow_vocabulary.write_workflow_vocabulary(workflow.folderpath)

def _prune_stale_artifacts(workflow_path: str):
    """Remove orphaned per-command and per-context training artifacts.

    An artifact is "orphaned" only when the command or context it belongs to no
    longer exists in the freshly built routing definition / command directory.
    This is intentionally conservative: it never touches the JSON snapshots
    themselves, and it never removes a model folder whose context is still known
    (so checked-in / still-valid models such as ErrorCorrection are preserved).

    Because orphans are looked up by name/context at run time, they are harmless;
    this is purely a cleanliness pass and is safe to run after a successful train.
    """
    info_dir = os.path.join(workflow_path, "___command_info")
    if not os.path.isdir(info_dir):
        return

    # Expected per-command DSPy artifacts: one per command that has parameters.
    cmd_dir_json = os.path.join(info_dir, "command_directory.json")
    expected_param_files: set[str] = set()
    if os.path.isfile(cmd_dir_json):
        commands = _get_commands_with_parameters(cmd_dir_json)
        expected_param_files = {f"{name}_param_labeled.json" for name in commands}

    # Expected per-context model folders: every context known to routing, with
    # "*" mapped to the global folder. Folders for unknown contexts are orphans.
    crd = RoutingRegistry.get_definition(workflow_path)
    expected_ctx_folders = {GLOBAL_CONTEXT_FOLDER}
    for ctx_name in crd.contexts.keys():
        expected_ctx_folders.add(GLOBAL_CONTEXT_FOLDER if ctx_name == "*" else ctx_name)

    for entry in os.listdir(info_dir):
        full_path = os.path.join(info_dir, entry)
        if entry in artifact_versioning.RESERVED_TOPLEVEL_NAMES:
            # `versions/` holds every version's real bytes and `current` points at one of
            # them. Neither is ever an orphan, and neither may be pruned.
            continue
        if (
            entry.endswith("_param_labeled.json")
            and os.path.isfile(full_path)
            and entry not in expected_param_files
        ):
            with contextlib.suppress(OSError):
                os.remove(full_path)
                logger.info(f"Pruned orphaned param artifact: {full_path}")
        elif (
            os.path.isdir(full_path)
            and os.path.isfile(os.path.join(full_path, "threshold.json"))
            and entry not in expected_ctx_folders
        ):
            # Under versioning this entry is a compatibility pointer into a version.
            # shutil.rmtree REFUSES to follow a symlink, so without unrouting it first
            # this branch would silently stop cleaning orphans and leave the pointer
            # behind. Unrouting removes only the pointer; the version's bytes survive and
            # remain recoverable by republishing that version.
            if artifact_versioning.unroute_context(workflow_path, entry):
                logger.info(f"Unrouted orphaned context: {full_path}")
                continue
            with contextlib.suppress(OSError):
                shutil.rmtree(full_path)
                logger.info(f"Pruned orphaned context model folder: {full_path}")


def _get_commands_with_parameters(json_path):
    """
    Parse command_directory.json file and create a mapping between command names 
    and their parameter extraction signature module paths for commands that have
    a non-null command_parameters_class.
    
    Args:
        json_path: Path to the command_directory.json file
        
    Returns:
        dict: Dictionary mapping command names to parameter_extraction_signature_module_path
    """
    # Load the JSON file
    with open(json_path, 'r') as f:
        command_directory = json.load(f)
    
    # Extract the command metadata
    commands_metadata = command_directory.get("map_command_2_metadata", {})
    
    # Initialize result dictionary
    commands_with_parameters = {}
    
    # Iterate through each command entry
    for command_key, metadata in commands_metadata.items():
        if metadata.get("framework"):
            # Framework machinery is never trained.
            continue
        # Check if command_parameters_class is not null
        if metadata.get("command_parameters_class") is not None:
            # We want to train on the full command path including the ContextFolder prefix
            command_name = command_key.split("/")[-1]
            
            # Get the parameter extraction module path
            param_extraction_path = metadata.get("parameter_extraction_signature_module_path")
            
            # Add to result dictionary
            commands_with_parameters[command_name] = {
                "parameter_path": param_extraction_path,
                "full_command_key": command_key,
                "parameters_class": metadata.get("command_parameters_class"),
                "input_class": metadata.get("input_for_param_extraction_class")
            }
    
    return commands_with_parameters

#: The framework's own workflows (``fastworkflow/_workflows/<name>``), trained before any application's.
FRAMEWORK_WORKFLOWS = ("command_metadata_extraction", "plan_metadata_extraction")


def _internal_workflow_trained(
    fastworkflow_folderpath: str,
    internal_name: str,
) -> bool:
    workflow_folderpath = os.path.join(
        fastworkflow_folderpath,
        "_workflows",
        internal_name,
    )
    if not os.path.isdir(workflow_folderpath):
        return False
    try:
        trained_contexts = set(
            selective_training.contexts_for_training(workflow_folderpath)
        )
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as exc:
        logger.warning(
            "Could not discover trainable contexts for "
            f"{workflow_folderpath}: {exc}"
        )
        return False

    for context_name in trained_contexts:
        context_folder = (
            GLOBAL_CONTEXT_FOLDER if context_name == "*" else context_name
        )
        context_artifact_dir = os.path.join(
            workflow_folderpath, "___command_info", context_folder
        )
        if intent_model_layout.is_workflow_scope_folder(context_artifact_dir):
            # A one-model layout (the framework's own workflows are in the embedding layout):
            # the context holds a pointer and the version's one model, not the per-context files.
            if not intent_model_layout.workflow_context_complete(context_artifact_dir):
                return False
            continue
        for artifact_name in selective_training.REQUIRED_CONTEXT_ARTIFACTS:
            if not os.path.exists(os.path.join(context_artifact_dir, artifact_name)):
                return False

    if artifact_versioning.construction_record_problem(workflow_folderpath) is not None:
        return False

    signature = selective_training.load_training_signature(
        workflow_folderpath,
        artifact_versioning.resolve_current_version(workflow_folderpath),
    )
    if signature is None:
        return False
    current = selective_training.compute_command_fingerprints(workflow_folderpath)
    from fastworkflow.train.model_pipeline_training import BUILT_IN_VAGUE_SOURCE

    if BUILT_IN_VAGUE_SOURCE in signature.command_fingerprints:
        # A head trained on the built-in vague replies signed them as an input (fix-1hs8).
        current[BUILT_IN_VAGUE_SOURCE] = selective_training.built_in_vague_fingerprint()
    return not selective_training.changed_commands(signature.command_fingerprints, current)


def is_fast_workflow_trained(fastworkflow_folderpath: str):
    """True when shipped internal workflows have fresh, complete training artifacts."""
    return all(_internal_workflow_trained(fastworkflow_folderpath, name) for name in FRAMEWORK_WORKFLOWS)


#: ``fastworkflow train`` with no model to generate utterances with.
NO_SYNDATA_MODEL = ("no model to generate training utterances with: set LLM_SYNDATA_GEN, or LLM_AGENT or LLM_PLANNER "
                    "(it falls back to them), in the workflow's env file.")


def syndata_model_problem() -> Optional[str]:
    """``NO_SYNDATA_MODEL`` when ``LLM_SYNDATA_GEN`` resolves to no model (``dspy_utils.resolve_role``), else None."""
    return None if dspy_utils.resolve_role("LLM_SYNDATA_GEN").model else NO_SYNDATA_MODEL


def syndata_key_notice(passwords_file_path) -> Optional[str]:
    """One line when the utterance generator's model needs a key and none follows it, naming the setting it reads."""
    from fastworkflow.utils.model_roles import key_var_of

    role = dspy_utils.resolve_role("LLM_SYNDATA_GEN")
    if not role.needs_key or role.key:
        return None
    key_var = key_var_of(role.inherited_from or role.role)
    return (f"No key for the utterance generator's model {role.model} "
            f"({key_var}{', or LITELLM_API_KEY_SYNDATA_GEN' if role.inherited_from else ''}): is the passwords file "
            f"missing or its path wrong? Path: {passwords_file_path}")


def train_main(args):
    """Main function to train the workflow."""
    # Resolve the workflow path to absolute path to handle relative paths correctly
    workflow_path = os.path.abspath(args.workflow_folderpath)
    
    if not os.path.isdir(workflow_path):
        print(
            f"{Fore.RED}Error: The specified workflow path '{workflow_path}' is not a valid directory.{Style.RESET_ALL}"
        )
        exit(1)
    fastworkflow_folderpath = fastworkflow.get_fastworkflow_package_path()
    if os.path.realpath(workflow_path) == os.path.realpath(fastworkflow_folderpath):
        # The package holds workflows but is not one: training it wrote artefacts into the package itself.
        print(f"{Fore.RED}Error: the fastworkflow package is not a workflow. Its own workflows are trained by "
              f"`fastworkflow train <your workflow>` when they need it, or one at a time: `fastworkflow train "
              f"{os.path.join(fastworkflow_folderpath, '_workflows', '<name>')}`.{Style.RESET_ALL}", file=sys.stderr)
        exit(1)

    # A command file that does not load would be missing from the model: stop before any training work.
    from fastworkflow.core.workflow_checks import load_problems

    if problems := load_problems(workflow_path):
        print(f"{Fore.RED}Error: {len(problems)} command file(s) do not load; training stopped before it started:"
              f"{Style.RESET_ALL}", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        exit(1)

    env_vars = read_env_files(args.env_file_path, args.passwords_file_path)
    if not os.path.isfile(args.env_file_path):
        raise ValueError(f"Env file not found: {args.env_file_path}")
    if not env_vars:
        print(f'Env file path: {args.env_file_path}')
        raise ValueError("Env file loaded no variables! Is the env file missing? or path is incorrect?")

    fastworkflow.init(env_vars=env_vars)

    # The utterance generator's model: LLM_SYNDATA_GEN, else the base model (LLM_AGENT, else LLM_PLANNER).
    if problem := syndata_model_problem():
        print(f"{Fore.RED}Error: {problem}{Style.RESET_ALL}", file=sys.stderr)
        exit(1)
    if notice := syndata_key_notice(args.passwords_file_path):
        print(notice)

    regenerate_utterances = getattr(args, "regenerate_utterances", False)
    accept_changed_framework_answers = getattr(args, "accept_changed_framework_answers", False)
    # Check if the framework's own workflows have been trained, and train them if not. The
    # regeneration flag is forwarded when their training is already required; it does not force
    # otherwise-unneeded retraining. Training one of them names it directly, so the check is skipped.
    if (
        not intent_model_layout.is_framework_workflow(workflow_path) and
        not is_fast_workflow_trained(fastworkflow_folderpath)
    ):
        for name in FRAMEWORK_WORKFLOWS:
            train_workflow(
                fastworkflow.get_internal_workflow_path(name),
                regenerate_utterances=regenerate_utterances,
                accept_changed_framework_answers=accept_changed_framework_answers,
            )

    train_workflow(
        workflow_path,
        regenerate_utterances=regenerate_utterances,
        accept_changed_framework_answers=accept_changed_framework_answers,
    )
    # Printed last so the actionable table is closest to the prompt. Already written to
    # disk by train_workflow, hence write=False.
    training_report.report_training_data(workflow_path, print_report=True, write=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train the intent detection pipeline for a workflow"
    )
    parser.add_argument("workflow_folderpath", help="Path to the workflow folder")
    parser.add_argument("env_file_path", help="Path to the environment file")
    parser.add_argument("passwords_file_path", help="Path to the passwords file")
    parser.add_argument(
        "--regenerate-utterances",
        action="store_true",
        help="Ignore the generated-utterance cache and call the LLM again.",
    )
    parser.add_argument(
        "--accept-changed-framework-answers",
        action="store_true",
        help="Publish a retrained framework head whose answers to the recorded replies changed (its test-set bar "
             "still applies). For a maintainer who changed its committed rows on purpose.",
    )
    args = parser.parse_args()
    train_main(args)
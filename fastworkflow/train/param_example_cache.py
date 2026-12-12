"""Persist and reuse LLM-generated DSPy parameter examples (bd fix-czb, spec R2/R6).

Why this exists
---------------
R6 made the INTENT training data reproducible: two runs of `examples/hello_world` at
`TRAINING_SEED=42` went from 0/5 to 5/5 commands with identical utterance sets, with
`training_provenance.json` byte-identical. It covers exactly one of the two LLM calls
that training makes.

The other one is `fastworkflow.train.generate_param_examples.generate_dspy_examples`.
It asks an LLM for ~15 `dspy.Example(...)` lines per parameterised command and writes
them to `___command_info/<command>_param_labeled.json`, which the runtime loads as
few-shot examples for parameter extraction. It runs at temperature 0.9, it takes no
seed, and no seed could reach it anyway. So "two runs at the same `TRAINING_SEED`
produce identical artifacts" — R2's acceptance criterion — stayed false with R6 alone.

The fix is the same shape as R6's, because the problem is the same shape: content-
address the generation configuration, and reuse the draw instead of redrawing.

Relationship to `utterance_cache`
---------------------------------
This is a sibling module, not a copy and not a generalisation of `UtteranceCache`.
The generic parts are IMPORTED from `utterance_cache` rather than duplicated:
`Fingerprint`, `source_digest`, `callable_identity`, `normalize_mode`, `slugify` and
`atomic_write_model`. What is NOT shared is the payload, and that is the whole reason
for a second module: an utterance entry is a list of strings with per-utterance
persona attribution; a parameter example entry is two lists of dicts (accepted and
rejected examples) for which persona attribution is meaningless. Forcing both into one
entry type would have meant a model with four fields that are always empty for one of
its two users.

Where the cache lives, and why
------------------------------
    <workflow>/___command_info/param_example_cache/<command-slug>.<variant-key>.json

Same four constraints as R6, decided the same way and for the same reasons:

* **Not inside `versions/<id>/`.** Versions are immutable snapshots (R4) and the
  cache is mutable and shared by all of them — automatic bounded retention must not
  silently delete the reuse that makes the next run reproducible.
* **Not in `~/.cache`.** That makes "did this workflow train reproducibly?" a
  property of one laptop, and it does not survive a container build.
* **Not committed by accident.** `___command_info*` is already in `.gitignore`.
* **Inspectable.** One JSON file per command variant, holding the examples verbatim.

`CACHE_DIRNAME` is listed in `artifact_versioning.RESERVED_TOPLEVEL_NAMES`, which is
what exempts it from `_prune_stale_artifacts`, from `publish_version`'s stale sweep
and from `migrate_legacy_to_version` — exactly as R6 did for `utterance_cache`.

Two-part key
------------
An entry is addressed by **(variant key, seed)**, as in R6. Note what the seed does
and does not mean here: the fixed trainer seed has no causal influence on this prompt at all
(unlike utterance generation, where persona selection is seed-derived). It is still
part of the address, for two reasons. First, a seed sweep — the standard way R1 and
the convergence loop measure run-to-run variance — must vary the whole pipeline; if
parameter examples were shared across seeds, the sweep would hold a nuisance variable
fixed by accident and understate the variance of "train this workflow". Second, it
keeps the two caches' semantics identical, so "is this run reproducible?" has one
answer rather than two. The cost is one extra LLM call per parameterised command when
the seed changes.

Modes
-----
`fastworkflow train --regenerate-utterances` passes `regenerate` directly to both
generated-data caches. Programmatic callers can still construct a cache with an explicit
mode. Historical cross-seed aggregation was intentionally removed from both caches because
it was unreachable through the shipped trainer. It was especially undefined here:
unioning parameter examples would change the SIZE of the few-shot set the runtime uses,
which is a behaviour change dressed up as a cache mode, and nothing has measured whether
more few-shot examples help or hurt.

Never cached: a generation that parsed to no examples at all. Freezing that draw
would turn one transient parse failure or truncated response into a command that
trains with no few-shot examples on every subsequent run, with nothing left to explain
why. Same ruling as R6, same reason.

Cached, with its reason: a generation whose examples parsed and were ALL rejected for
their values (bd fix-74k3; `rejected_for_values`: a set with an example that did not parse
is not cached). That is not a transient failure: the model answered in the right
format and every value failed the checks, which a command's Input usually explains (a
value it cannot write into a request, a required field it never fills). Not caching it
made every train ask the model again for that command and still run it zero-shot. The
entry holds no accepted example, the rejected ones and `all_rejected_reason`
(`rejection_summary`); it is keyed like any entry, so a change to the command's Input
asks again, and `--regenerate-utterances` asks again. The trainer stores it
(`store_all_rejected`, called by `train.__main__` after the generation returns) and
prints `all_rejected_notice` once per train; `fastworkflow check` prints the same notice
from the command's `<command>_param_labeled.json`.

Retention and miss diagnosis are also R6's, and are shared code rather than a second
implementation: `utterance_cache.prune_orphaned_variants` keeps the
`MAX_VARIANTS_PER_COMMAND` most recently written variants of each command after every
write, and `utterance_cache.describe_fingerprint_divergence` turns a miss into one INFO
line naming the inputs that changed. See that module's docstring for the policy and
why it is safe.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from datetime import date, datetime, time, timezone
from decimal import Decimal
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ValidationError

from fastworkflow.train.determinism import COMMAND_INFO_FOLDERNAME
from fastworkflow.train.utterance_cache import (
    DEFAULT_CACHE_MODE,
    MAX_VARIANTS_PER_COMMAND,
    MODE_REGENERATE,
    MODE_REUSE,
    Fingerprint,
    atomic_write_model,
    describe_fingerprint_divergence,
    normalize_mode,
    prune_orphaned_variants,
    slugify,
    variant_key_of,
)
from fastworkflow.utils.logging import logger
from fastworkflow.utils.python_utils import legacy_module_names

# Bumped by hand when the on-disk shape changes in a way older readers cannot
# interpret. A file with a different value is ignored (a miss), never migrated.
CACHE_FORMAT_VERSION: int = 1

CACHE_DIRNAME: str = "param_example_cache"
CACHE_README_FILENAME: str = "README.md"

_CACHE_README = """\
# Generated DSPy parameter-example cache — DELETING THIS COSTS MONEY AND REPRODUCIBILITY

Each file here holds the `dspy.Example(...)` draws that one command's parameter
extractor is few-shot prompted with, as produced by an LLM at temperature 0.9. They
are kept so that two training runs with the fixed trainer seed write the same
`<command>_param_labeled.json`. Without them, seeding does nothing at all for this
path: nothing in the request is seeded, and the sampling temperature is high on
purpose so the examples are diverse.

* One file per (command, generation-configuration) pair; the hex suffix is the
  fingerprint of that configuration.
* Inside, `entries` is keyed by the training seed.
* An entry is reused only when every fingerprint input matches — the command name,
  the parameter model's field annotations exactly as they are rendered into the
  prompt, how many examples were asked for, the validation threshold, the
  temperature, and the text of the prompt-building and example-parsing code. Edit any
  of them and the command regenerates. The generator model is not an input: changing
  it reuses these files.
* A generation that parsed to no examples at all is never written here. One whose
  examples all parsed and were ALL rejected for their values is, with no accepted example and `all_rejected_reason`
  saying why, so the next train does not ask the model again for that command.

Force regeneration with `fastworkflow train ... --regenerate-utterances`, which
refreshes both generated artifacts.
"""


def _utc_now() -> str:
    """UTC timestamp, used only as human-facing metadata on an entry."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def resolve_cache_mode() -> str:
    """Return the normal production mode.

    The CLI passes ``regenerate`` directly to the cache constructor when requested;
    cache policy is not workflow environment configuration.
    """
    return DEFAULT_CACHE_MODE


def _canonicalize_unserialisable(value: Any) -> Any:
    """Render one non-JSON value as something a digest can depend on run to run.

    This replaces a `default=repr` hook, which was a silent trap (bd fix-k0i.46). Most
    objects inherit `object.__repr__`, whose text embeds `id(value)`; digesting that
    produces a DIFFERENT variant key on every run, so the command misses its cache
    forever and pays one LLM call per training run. The miss is invisible by
    construction — it looks exactly like a first run — so nothing would ever have
    pointed at it.

    The types below are the ones a workflow's parameter model can realistically put
    into a field-details record, and each is rendered by its own identity rather than
    by its address. Everything else raises: a digest that cannot be computed
    *correctly* must not be computed approximately, because the failure mode of an
    approximation is two different configurations sharing one entry — a stale hit,
    which is the one direction this cache may never go. `param_example_fingerprint`
    turns that raise into "this command is not cacheable this run", loudly.
    """
    if isinstance(value, Enum):
        # Labelled by the member AND its class, so two enums that happen to share a
        # value stay distinct constraints. Only reached for a plain `Enum`: a member of
        # a `str`- or `int`-mixin enum IS a str or an int, so `json.dumps` encodes it
        # directly as its value and never consults this hook. That is stable, which is
        # all this function promises; what distinguishes two mixin enums sharing a
        # value is `field_annotations_digest`, which covers the annotation itself.
        return {
            "__enum__": f"{type(value).__module__}.{type(value).__qualname__}",
            "name": value.name,
            "value": value.value,
        }
    if isinstance(value, re.Pattern):
        return {"__pattern__": value.pattern, "flags": int(value.flags)}
    if isinstance(value, type):
        return {"__type__": f"{value.__module__}.{value.__qualname__}"}
    if isinstance(value, (set, frozenset)):
        # Sorted by canonical text, because set iteration order for strings varies with
        # the per-process hash salt and would move the digest between runs. The items
        # themselves are left alone: `json.dumps` will encode the returned list and
        # re-enter this hook for any member that needs it.
        return sorted(
            value,
            key=lambda item: json.dumps(
                item, sort_keys=True, default=_canonicalize_unserialisable
            ),
        )
    if isinstance(value, (bytes, bytearray)):
        return {"__bytes__": bytes(value).hex()}
    if isinstance(value, (datetime, date, time)):
        return {"__temporal__": value.isoformat()}
    if isinstance(value, Decimal):
        return {"__decimal__": str(value)}
    raise TypeError(
        f"{type(value).__module__}.{type(value).__qualname__} cannot be digested into "
        f"a parameter-example cache key: it has no run-stable representation. Add one "
        f"to param_example_cache._canonicalize_unserialisable."
    )


def run_stable_form(value: Any) -> Any:
    """Return *value* with every part JSON cannot encode replaced by its stand-in.

    `_canonical_digest` reaches the same substitutions lazily, through
    ``json.dumps(default=_canonicalize_unserialisable)``. This applies them eagerly, for
    the caller that needs the VALUE rather than the digest: the line of
    `generate_param_examples` that shows the model a field's declared examples used
    ``repr`` directly, so an example inheriting ``object.__repr__`` put a memory address
    *inside the prompt* (bd fix-r4p). An unstable cache key costs one wasted
    regeneration; an address in the prompt is noise the model conditions on, and it moves
    every run, so the examples it produced are irreproducible for a reason no diff shows.

    Builtin subclasses are narrowed to the builtin, because that is precisely what
    ``json.dumps`` does with them: a ``str``-mixin enum member IS a ``str``, so the
    encoder writes its value and never consults the hook. Rendering such a value one way
    in the prompt and another way in the key would give up the point of sharing the
    canonicaliser.

    Narrowed through the BASE class's own dunder rather than through ``str()`` or
    ``int()``, which dispatch to the subclass. That is not pedantry: ``str(mode)`` for a
    ``class Mode(str, Enum)`` member is ``'Mode.EXPRESS'`` on this interpreter, while
    ``json.dumps(mode)`` is ``'"express"'`` — using ``str()`` here would have shown the
    model a name the key had never seen.

    Raises `TypeError` for a value with no run-stable representation, exactly as the
    digest path does, rather than approximating one. A caller that must not fail on that
    handles it — see `generate_param_examples.render_field_examples`.
    """
    if value is None:
        return None
    # bool before int: `bool` is an `int` subclass, and `int(True)` would render the
    # prompt's `True` as `1`.
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int):
        return int.__int__(value)
    if isinstance(value, float):
        return float.__float__(value)
    if isinstance(value, str):
        return str.__str__(value)
    if isinstance(value, dict):
        return {run_stable_form(key): run_stable_form(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        # A tuple becomes a list, which is what `json.dumps` encodes it as.
        return [run_stable_form(item) for item in value]
    # The hook's own output is JSON-native at the top level but can nest a value that is
    # not (an `Enum` whose member value is a `Decimal`), so recurse into it.
    return run_stable_form(_canonicalize_unserialisable(value))


def _canonical_digest(payload: Any) -> str:
    """Stable short digest of any JSON-serialisable structure.

    Stable is the operative word: the same field details must digest to the same
    string in a fresh process tomorrow. See `_canonicalize_unserialisable` for what
    happens to values JSON cannot encode, and why they are not simply `repr`d.
    """
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        default=_canonicalize_unserialisable,
    )
    # A workflow's types name their module under the folder's namespace (library__3fa2b1c4.x);
    # the bare name is what keys written before that namespace used, so they still match.
    canonical = legacy_module_names(canonical)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def compute_fingerprint(
    *,
    command_name: str,
    field_annotations_text: str,
    field_details: Any,
    num_examples: Optional[int],
    validation_threshold: Optional[float],
    temperature: Optional[float],
    api_base: Optional[str] = None,
    completion_backend: str = "",
    generator_source_digest: str = "",
) -> Fingerprint:
    """Build the variant key for one command's parameter-example configuration.

    Every argument is something that changes what the LLM would produce, or what would
    be written to disk from what it produced:

    * `field_annotations_text` — `str(ParameterModel.model_fields)`, which the prompt
      interpolates inside a ```python fence. **This is the input whose silent staleness
      would be worst**: a developer adds a field to a command's parameter model, and
      without this the runtime keeps few-shot prompting with examples that cannot
      possibly mention it. The prompt's copy has embedded memory addresses stripped out
      of it (`generate_param_examples._address_free`, bd fix-r4p) and the text digested
      here does not, so the two differ for a parameter model holding a non-JSON-native
      example. That is safe in the only direction that matters: the raw text is strictly
      MORE discriminating, so it can cost a miss and never cause a stale hit — and such
      a command does not reach a key at all today, because `field_details` raises in
      `_canonicalize_unserialisable` first and `param_example_fingerprint` returns None.
    * `field_details` — the structured extraction of the same annotations, which is
      rendered into the prompt a second time as the "Fields to extract" section AND
      drives which parameters the validator looks for. Digested separately from the
      raw text because `extract_field_details` can change what it pulls out of an
      unchanged annotation.
    * `command_name` — interpolated into the prompt three times.
    * `num_examples` — asked for literally, three times.
    * `validation_threshold` — does not reach the LLM, but decides which examples land
      in `rejected_examples`, and that list is part of the cached artifact.
    * `temperature` — see the module docstring; kept explicit rather than left to the
      source digest so that a future decision to lower it invalidates every entry
      loudly instead of silently reusing high-temperature draws.
    * `api_base` — the same model name pointed at a different proxy is a different
      generator. The model itself is deliberately NOT an input (bd fix-ygxo): examples
      written by one model are reused under another.
    * `completion_backend` — an injected completion function can never share an entry
      with the real one.
    * `generator_source_digest` — the prompt template and the parsing code.

    `max_tokens` is deliberately absent: it is a literal inside
    `generate_dspy_examples`, so the source digest already covers it. The API KEY is
    absent too — it identifies a caller, not a generator, and R6 excludes it for the
    same reason. The API base is hashed rather than stored because it can name an
    internal host and this file is meant to be readable and shareable.
    """
    api_base_digest = (
        hashlib.sha256(str(api_base).encode("utf-8")).hexdigest()[:12]
        if api_base
        else ""
    )
    inputs = {
        "cache_format_version": CACHE_FORMAT_VERSION,
        "command_name": str(command_name),
        "field_annotations_digest": _canonical_digest(str(field_annotations_text)),
        "field_details_digest": _canonical_digest(field_details),
        "num_examples": num_examples,
        "validation_threshold": validation_threshold,
        "temperature": temperature,
        "api_base_digest": api_base_digest,
        "completion_backend": completion_backend,
        "generator_source_digest": generator_source_digest,
    }
    return Fingerprint(
        command_name=str(command_name), variant_key=variant_key_of(inputs), inputs=inputs
    )


class ParamExampleCacheEntry(BaseModel):
    """One command's generated parameter examples at one seed.

    Holds both halves of what `generate_dspy_examples` returns, because both are
    written to `<command>_param_labeled.json` and a cache that reproduced only the
    accepted half would still leave that file differing between two runs.
    """

    seed: int
    created_at: str = ""
    valid_examples: list[dict] = []
    rejected_examples: list[dict] = []
    # Set only on an entry whose generation parsed and had every example rejected
    # (bd fix-74k3): why they were rejected, `rejection_summary` of the rejected ones.
    all_rejected_reason: str = ""

    def is_usable(self) -> bool:
        """A hit must never hand back an empty example set by accident.

        An entry with no accepted examples is a miss, so the caller regenerates
        instead of few-shot prompting with nothing, unless it is the recorded result
        of a generation whose examples were all rejected (`all_rejected_reason` and the
        rejected examples themselves): asking again would give the same answer at the
        same cost.
        """
        return bool(self.valid_examples) or self.is_all_rejected()

    def is_all_rejected(self) -> bool:
        """The recorded result of a generation whose examples were all rejected."""
        return (not self.valid_examples and bool(self.all_rejected_reason)
                and rejected_for_values(self.rejected_examples))


class ParamExampleCacheFile(BaseModel):
    """On-disk shape: one variant, every seed generated for it."""

    cache_format_version: int = CACHE_FORMAT_VERSION
    command_name: str
    variant_key: str
    fingerprint_inputs: dict = {}
    entries: dict[str, ParamExampleCacheEntry] = {}


class ParamExampleCache:
    """Reads and writes the per-workflow parameter-example cache.

    Every method degrades to "regenerate" rather than raising: a cache is an
    optimisation plus a determinism aid, and it must never be the reason a training
    run fails. Corrupt files are counted and logged, not repaired — the next
    successful generation overwrites them.
    """

    def __init__(self, workflow_folderpath: str, mode: Optional[str] = None) -> None:
        self.workflow_folderpath = workflow_folderpath
        self.mode = normalize_mode(mode) if mode is not None else resolve_cache_mode()
        self._lock = threading.Lock()
        self._counters: dict[str, int] = {
            "hit": 0,
            "all_rejected": 0,
            "miss": 0,
            "stored": 0,
            "unreadable": 0,
            "write_failed": 0,
            "pruned": 0,
        }

    # -- configuration -------------------------------------------------

    @property
    def enabled(self) -> bool:
        """Always true: shipped cache policy is exact-seed reuse or regeneration."""
        return True

    @property
    def reads_enabled(self) -> bool:
        """`regenerate` still WRITES: it refreshes the cache rather than bypassing it.

        `reuse` is the only reading mode; see the module docstring for why no cross-seed
        union is defined on parameter examples.
        """
        return self.mode == MODE_REUSE

    # -- paths ---------------------------------------------------------

    @property
    def root(self) -> str:
        """`<workflow>/___command_info/param_example_cache`. Not created by reading."""
        return os.path.join(
            self.workflow_folderpath, COMMAND_INFO_FOLDERNAME, CACHE_DIRNAME
        )

    def entry_path(self, fingerprint: Fingerprint) -> str:
        """Path of the file holding every seed's entry for *fingerprint*."""
        stem = slugify(fingerprint.command_name)
        return os.path.join(self.root, f"{stem}.{fingerprint.variant_key}.json")

    # -- reading -------------------------------------------------------

    def _read_file(self, fingerprint: Fingerprint) -> Optional[ParamExampleCacheFile]:
        """Load a variant file, or None when absent, unreadable, or the wrong shape."""
        path = self.entry_path(fingerprint)
        if not os.path.isfile(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            cached = ParamExampleCacheFile(**payload)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValidationError,
                TypeError) as exc:
            self._bump("unreadable")
            logger.warning(
                f"Ignoring unreadable parameter-example cache entry {path}: {exc}. "
                f"Examples for '{fingerprint.command_name}' will be regenerated."
            )
            return None
        if cached.cache_format_version != CACHE_FORMAT_VERSION:
            logger.info(
                f"Parameter-example cache entry {path} is format v"
                f"{cached.cache_format_version}, this build reads v"
                f"{CACHE_FORMAT_VERSION}; regenerating."
            )
            return None
        if cached.variant_key != fingerprint.variant_key:
            # Only reachable if a file was renamed or hand-edited. The filename is
            # derived from the key, so disagreement means the content is not what the
            # name claims, and trusting it would be exactly the stale-reuse bug.
            logger.warning(
                f"Parameter-example cache entry {path} records variant key "
                f"{cached.variant_key!r} but is filed under "
                f"{fingerprint.variant_key!r}; ignoring it."
            )
            return None
        return cached

    def lookup(
        self, fingerprint: Fingerprint, seed: int
    ) -> Optional[ParamExampleCacheEntry]:
        """Return the entry for exactly (*fingerprint*, *seed*), or None.

        A read that is disabled by `regenerate` counts as a miss, because the caller's
        next move is identical to a miss's: it calls the LLM. Returning before the
        counter ran made `format_summary` report "0 reused, 0 generated, 12 written"
        after twelve real completions, so a developer auditing what
        `--regenerate-utterances` costs read zero calls (bd fix-k0i.37).
        """
        if not self.reads_enabled:
            self._bump("miss")
            return None
        cached = self._read_file(fingerprint)
        entry = None if cached is None else cached.entries.get(str(int(seed)))
        if entry is None or not entry.is_usable():
            self._bump("miss")
            self._report_miss(fingerprint, seed, cached)
            return None
        self._bump("hit")
        if entry.is_all_rejected():
            self._bump("all_rejected")
        return entry

    def _report_miss(
        self,
        fingerprint: Fingerprint,
        seed: int,
        cached: Optional[ParamExampleCacheFile],
    ) -> None:
        """Say at INFO WHY this lookup missed, in one line.

        Same reasoning and the same shared helper as R6's cache: the counters alone say
        only that a miss happened, which leaves a developer hand-diffing
        `fingerprint_inputs` to learn whether it was the parameter model, the model
        string, or the prompt code that cost them the reuse (bd fix-k0i.36).
        """
        if cached is not None:
            available = ", ".join(sorted(cached.entries)) or "none"
            logger.info(
                f"Parameter-example cache miss for '{fingerprint.command_name}': "
                f"variant {fingerprint.variant_key} is on disk but has no usable entry "
                f"for seed {seed} (seeds present: {available})."
            )
            return
        if divergence := describe_fingerprint_divergence(self.root, fingerprint):
            logger.info(
                f"Parameter-example cache miss for '{fingerprint.command_name}' "
                f"(seed {seed}): {divergence}."
            )

    # -- writing -------------------------------------------------------

    def store(
        self,
        fingerprint: Fingerprint,
        seed: int,
        valid_examples: list[dict],
        rejected_examples: Optional[list[dict]] = None,
    ) -> bool:
        """Write (or replace) the entry for (*fingerprint*, *seed*). Never raises.

        Refuses to store an empty accepted set, so a degraded generation cannot poison
        the cache. Concurrency: the variant file is re-read immediately before writing
        and the other seeds' entries are merged forward, then a uniquely named
        temporary in the same directory is `os.replace`d over the target. `os.replace`
        is atomic on POSIX and Windows, so a concurrent reader sees either the old file
        or the new one, never a half-written one. Two writers racing on the SAME
        variant can still lose one update — the loser regenerates next run, which is
        the safe direction — but neither can corrupt the file.
        """
        if not self.enabled:
            return False
        cleaned = [example for example in (valid_examples or []) if example]
        if not cleaned:
            logger.debug(
                f"Not caching an empty parameter-example set for "
                f"'{fingerprint.command_name}'."
            )
            return False

        entry = ParamExampleCacheEntry(
            seed=int(seed),
            created_at=_utc_now(),
            valid_examples=cleaned,
            rejected_examples=list(rejected_examples or []),
        )
        return self._write_entry(fingerprint, entry)

    def store_all_rejected(
        self,
        fingerprint: Fingerprint,
        seed: int,
        rejected_examples: list[dict],
    ) -> bool:
        """Record that this command's generation parsed and had EVERY example rejected
        (bd fix-74k3), so the next train does not ask the model again. Never raises.

        Stores nothing unless every rejected example parsed and was refused for its values
        (`rejected_for_values`): a draw that parsed to no examples at all, or one with an
        example that did not parse, is the transient case `store` refuses, and stays uncached.
        Writes nothing when the entry for this seed already holds the same result (the
        generation was itself a hit on it), so a train that reused it leaves the file
        as it was. True only when an entry was written.
        """
        rejected = list(rejected_examples or [])
        if not self.enabled or not rejected_for_values(rejected):
            return False
        reason = rejection_summary(rejected)
        existing = self._read_file(fingerprint)
        previous = None if existing is None else existing.entries.get(str(int(seed)))
        if (previous is not None and previous.is_all_rejected()
                and previous.rejected_examples == rejected
                and previous.all_rejected_reason == reason):
            return False
        entry = ParamExampleCacheEntry(
            seed=int(seed),
            created_at=_utc_now(),
            valid_examples=[],
            rejected_examples=rejected,
            all_rejected_reason=reason,
        )
        self._bump("all_rejected")
        return self._write_entry(fingerprint, entry)

    def _write_entry(self, fingerprint: Fingerprint, entry: ParamExampleCacheEntry) -> bool:
        """Write *entry* into its variant file, keeping the other seeds'. Never raises."""
        seed = entry.seed
        path = self.entry_path(fingerprint)
        try:
            with self._lock:
                self._ensure_root()
                existing = self._read_file(fingerprint)
                entries = dict(existing.entries) if existing is not None else {}
                entries[str(int(seed))] = entry
                payload = ParamExampleCacheFile(
                    cache_format_version=CACHE_FORMAT_VERSION,
                    command_name=fingerprint.command_name,
                    variant_key=fingerprint.variant_key,
                    fingerprint_inputs=fingerprint.inputs,
                    entries=entries,
                )
                atomic_write_model(path, payload)
                # Inside the lock and after the write, so the file just written is the
                # newest and cannot be the one pruned. Every edit to a parameter model
                # orphans that command's previous variant, and nothing else ever
                # collects them.
                pruned = prune_orphaned_variants(self.root, fingerprint.command_name)
        except OSError as exc:
            self._bump("write_failed")
            logger.warning(
                f"Could not write the parameter-example cache entry for "
                f"'{fingerprint.command_name}' to {path}: {exc}. Training continues; "
                f"the next run will regenerate."
            )
            return False
        self._bump("stored")
        if pruned:
            for _path in pruned:
                self._bump("pruned")
            logger.info(
                f"Pruned {len(pruned)} superseded parameter-example cache variant(s) "
                f"for '{fingerprint.command_name}', keeping the "
                f"{MAX_VARIANTS_PER_COMMAND} most recent: "
                f"{', '.join(os.path.basename(p) for p in pruned)}."
            )
        return True

    def _ensure_root(self) -> None:
        """Create the cache directory and drop the "this costs money" README."""
        os.makedirs(self.root, exist_ok=True)
        readme = os.path.join(self.root, CACHE_README_FILENAME)
        if not os.path.isfile(readme):
            with open(readme, "w", encoding="utf-8") as f:
                f.write(_CACHE_README)

    # -- reporting -----------------------------------------------------

    def _bump(self, counter: str) -> None:
        self._counters[counter] = self._counters.get(counter, 0) + 1

    @property
    def stats(self) -> dict[str, int]:
        """Counts of hits, misses, stores and failures for this run."""
        return dict(self._counters)

    def format_summary(self) -> str:
        """One line for the end of a training run.

        Deliberately NOT recorded in any artifact, for the same reason R6 keeps its
        summary out of `training_provenance.json`: whether a set of examples came from
        the cache or from the LLM is a property of the run, not of the data, and
        recording it would make two otherwise identical runs produce different files —
        defeating the byte-comparison this cache exists to make possible.
        """
        stats = self.stats
        return (
            f"Parameter-example cache ({self.mode}) at {self.root}: "
            f"{stats['hit']} reused, {stats['miss']} generated, "
            f"{stats['stored']} written"
            + (f", {stats['unreadable']} unreadable" if stats["unreadable"] else "")
            + (
                f", {stats['write_failed']} write failures"
                if stats["write_failed"]
                else ""
            )
            + (f", {stats['pruned']} superseded pruned" if stats.get("pruned") else "")
            + (
                f", {stats['all_rejected']} with every example rejected"
                if stats.get("all_rejected")
                else ""
            )
        )


def _rejection_kind(rejected: dict) -> tuple[str, tuple[str, ...]]:
    """What one rejected example's record says was wrong, and the fields it names.

    Read from the record shapes `generate_dspy_examples` writes: a value the request
    does not write (no `reason`, `invalid_params`), a required value left out
    (`missing_required`), a value of the wrong type or outside the allowed values
    (`Malformed parameter values`), a field the Input does not have (`unknown_fields`);
    any other reason is kept as written.
    """
    if not isinstance(rejected, dict):
        return ("a record that could not be read", ())
    reason = rejected.get("reason")
    if reason is None and rejected.get("invalid_params"):
        names = sorted({str(p.get("param")) for p in rejected["invalid_params"] if isinstance(p, dict)})
        return (_NOT_WRITTEN, tuple(names))
    if rejected.get("missing_required"):
        return (_LEFT_OUT, tuple(sorted(map(str, rejected["missing_required"]))))
    if reason == "Malformed parameter values":
        names = sorted({str(p.get("param")) for p in rejected.get("invalid_params") or [] if isinstance(p, dict)})
        return (_MALFORMED, tuple(names))
    if rejected.get("unknown_fields"):
        return (_UNKNOWN_FIELD, tuple(sorted(map(str, rejected["unknown_fields"]))))
    return (str(reason or "no reason recorded"), ())


_NOT_WRITTEN = "a value the request does not write"
_LEFT_OUT = "a required value left out"
_MALFORMED = "a value of the wrong type or outside the allowed values"
_UNKNOWN_FIELD = "a field the Input does not have"
#: The rejections of an example that parsed: its values were judged and refused. Any other
#: rejection (it did not parse, no command text) says the answer was not in the asked form.
_VALUE_REJECTIONS = frozenset({_NOT_WRITTEN, _LEFT_OUT, _MALFORMED, _UNKNOWN_FIELD})


def rejected_for_values(rejected_examples: list[dict]) -> bool:
    """True when there is a rejected example and every one parsed and was refused for its values.

    Only such a result is cached as "all rejected" (`ParamExampleCache.store_all_rejected`): its
    cause is the command's Input or what the model makes of it, and asking again gives the same
    answer. An example that did not parse (a trailing comma after ``.with_inputs("command")``, a
    duplicate keyword) says the answer was not in the asked form, which another draw may fix,
    so a set with one of those is not cached, as a draw that parsed to nothing is not."""
    kinds = [_rejection_kind(rejected)[0] for rejected in rejected_examples or []]
    return bool(kinds) and all(kind in _VALUE_REJECTIONS for kind in kinds)


def rejection_summary(rejected_examples: list[dict]) -> str:
    """Why a set of generated parameter examples was rejected, in one line (bd fix-74k3).

    One part per kind of rejection, most frequent first (ties by text), each with its
    count and the fields it names: ``12 with a value the request does not write
    (title); 3 with a required value left out (member_uid)``. Determinate: the same
    records give the same text.
    """
    counts: dict[tuple[str, tuple[str, ...]], int] = {}
    for rejected in rejected_examples or []:
        kind = _rejection_kind(rejected)
        counts[kind] = counts.get(kind, 0) + 1
    parts = []
    for (label, names), count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        parts.append(f"{count} with {label}" + (f" ({', '.join(names)})" if names else ""))
    return "; ".join(parts)


def all_rejected_notice(command_name: str, rejected_examples: list[dict]) -> str:
    """The author notice for a command whose generated parameter examples were all rejected.

    One text for the trainer (printed once per train) and ``fastworkflow check`` (read
    from the command's ``<command>_param_labeled.json``)."""
    head = (
        f"notice: {command_name}: all {len(rejected_examples)} generated parameter examples were "
        f"rejected ({rejection_summary(rejected_examples)}), so its parameter extraction runs with "
        "no examples. ")
    if rejected_for_values(rejected_examples):
        return head + (
            "Its Input's field descriptions and examples are what the generator reads. "
            "Training reuses this result until the Input changes; "
            "`fastworkflow train --regenerate-utterances` asks the model again.")
    return head + (
        "Some examples could not be read (the answer was not in the asked form), so this result "
        "is not cached and the next train asks the model again.")


_active_cache_lock = threading.Lock()
_active_cache: Optional[ParamExampleCache] = None


def set_param_example_cache(cache: Optional[ParamExampleCache]) -> None:
    """Install (or clear, with None) the cache that generation consults.

    Same shape as `determinism.set_provenance_recorder` and
    `utterance_cache.set_utterance_cache`, and for the same reason:
    `generate_dspy_examples` is reached from a call site that passes only a command
    name and a parameter model, so it cannot be handed a workflow path. The trainer
    installs one for the duration of a run.
    """
    global _active_cache
    with _active_cache_lock:
        _active_cache = cache


def get_param_example_cache() -> Optional[ParamExampleCache]:
    """Return the installed cache, or None when nothing is caching.

    None is normal outside a training run — anything calling
    `generate_dspy_examples` directly gets the unchanged, uncached behaviour.
    """
    with _active_cache_lock:
        return _active_cache

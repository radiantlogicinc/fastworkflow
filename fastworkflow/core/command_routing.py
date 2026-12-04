"""Command routing system for FastWorkflow.

This module consolidates three previously separate concerns:
1. Command discovery and context mapping (was command_router.py)
2. Full routing definition with inheritance, core commands, and class loading (was command_routing_definition.py)
3. Utterance helpers for commands (was utterance_definition.py)

It exposes two primary classes:
- RoutingDefinition: The main class that handles command routing logic
- RoutingRegistry: A singleton registry that caches RoutingDefinition instances
"""


from __future__ import annotations

import contextlib
import inspect
import json
import os
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional, Set, Type, ClassVar

from pydantic import BaseModel, ConfigDict, PrivateAttr

from fastworkflow import ModuleType
from fastworkflow.core.entry_declarations import check_retired_entry_declarations
from fastworkflow.core.command_directory import (
    CommandDirectory,
    is_visible_planning,
    UtteranceMetadata,
    compute_commands_source_fingerprint,
    get_cached_command_directory,
    CommandLoadError,
    command_load_errors,
)
from fastworkflow.core.command_context_model import CommandContextModel, read_declarations
from fastworkflow.utils import python_utils
from fastworkflow.utils.logging import logger



def response_call_arity_problem(response_generation_class) -> str | None:
    """Why ``ResponseGenerator.__call__`` does not have its one form (design 3.14), or None: three arguments after
    ``self``, ``(workflow, command, input)``, none with a default, where ``input`` is None for a command with no
    ``Input``. A two-argument ``__call__`` is refused, naming the form (fix-3rsq.12.3, decision C); so is a defaulted
    argument, naming it. The command's load error (``planning_commands.resolve_field_sources``)."""
    call = getattr(response_generation_class, "__call__", None)
    if call is None or call is object.__call__:
        return None
    if inspect.iscoroutinefunction(call):
        return ("ResponseGenerator.__call__ is async def here; it must be a plain def: the framework calls it "
                "synchronously, so a coroutine would never run")
    try:
        parameters = list(inspect.signature(call).parameters.values())
    except (TypeError, ValueError):
        return None
    if parameters and parameters[0].name in ("self", "cls"):
        parameters = parameters[1:]
    positional = [p for p in parameters
                  if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    varargs = any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in parameters)
    form = ("ResponseGenerator.__call__ must take three arguments, (self, workflow, command, input), "
            "where input is None for a command with no Input")
    if len(positional) == 3 and not varargs:
        defaulted = [p.name for p in positional if p.default is not inspect.Parameter.empty]
        if not defaulted:
            return None
        return (f"{form}; {', '.join(defaulted)} has a default here, which it must not have: the framework always "
                f"passes all three (input is None when the command has no Input), so remove the default")
    return (f"{form}; it takes {len(positional)}{' and *args' if varargs else ''} here. Return the command's "
            "Output, a str or a CommandResponse, and refuse with raise fastworkflow.Refused(message)")

class RoutingDefinition(BaseModel):
    """
    Defines the available commands for each context in a workflow.
    
    This class consolidates the functionality previously spread across:
    - Simple context-to-commands and command-to-contexts mapping
    - Full routing with inheritance, core commands
    - Access to command utterances
    
    It builds these mappings from the workflow's context model and command directory.
    """
    workflow_folderpath: str
    command_directory: CommandDirectory
    context_model: CommandContextModel
    
    # Resolved command lists for each context (with inheritance applied)
    contexts: dict[str, list[str]]
    
    # Simple mappings for quick lookups (previously in simple router)
    # Maps context → commands (set)
    command_directory_map: Dict[str, Set[str]] = {}
    # Maps command → contexts (set)
    routing_definition_map: Dict[str, Set[str]] = {}

    # ``not_loading()``, computed once per definition.
    _not_loading: Optional[frozenset[str]] = PrivateAttr(default=None)

    # Single, process-wide cache of imported command classes, keyed by (workflow folder, command key).
    # Keyed by name alone, a second workflow in the same process would get the first one's class for
    # any command name they share (fix-3rsq.phase10-routing-class-cache).
    _GLOBAL_COMMAND_CLASS_CACHE: ClassVar[dict[tuple[str, str], Type[Any]]] = {}

    def not_loading(self) -> frozenset[str]:
        """The execution commands that are registered (their file was read) but do not load: a check of their
        classes failed (``command_load_errors``). The one set the run-time command sets leave out (``build``: no exact
        name, remote candidate or listing reaches such a command) and a trained head's answer is checked against
        (``intent_detector.ClassifierEngine``: such a label is "not here"). A file that cannot be read at all is not
        registered, so it is not here either (``CommandDirectory.load_errors``)."""
        if self._not_loading is None:
            directory = self.command_directory
            self._not_loading = frozenset(name for name in directory.get_execution_commands()
                                          if command_load_errors(directory, name))
        return self._not_loading

    def withheld_planning(self) -> frozenset[str]:
        """The workflow's planning commands while ``FW_DISABLE_PLANNING_COMMANDS`` is on (the framework's own are
        machinery and never withheld), else none. No scope's planning names hold them
        (``get_planning_command_names``) and a trained head's answer naming one is "not here"
        (``intent_detector.ClassifierEngine``). Read on each call, never saved with the definition."""
        from fastworkflow.core.planning_switch import planning_commands_disabled

        if not planning_commands_disabled():
            return frozenset()
        return frozenset(name for name, metadata in self.command_directory.map_command_2_metadata.items()
                         if is_visible_planning(metadata))

    # ------------------------------------------------------------------
    # Command Router functionality
    # ------------------------------------------------------------------
    
    def get_commands_for_context(self, context_name: str) -> Set[str]:
        """Return the set of commands for *context_name* (empty set if unknown)."""
        return self.command_directory_map.get(context_name, set())

    def get_contexts_for_command(self, command_name: str) -> Set[str]:
        """Return the set of contexts that can execute *command_name*."""
        return self.routing_definition_map.get(command_name, set())

    # ------------------------------------------------------------------
    # Command Routing Definition functionality
    # ------------------------------------------------------------------
    
    def get_command_names(self, context: str) -> list[str]:
        """Returns the list of command names available in the given context."""
        if context not in self.contexts:
            raise ValueError(f"Context '{context}' not found in the workflow.")
        commands = self.contexts[context]
        if 'wildcard' in commands:
            commands = [cmd for cmd in commands if cmd != 'wildcard']
        return commands

    def get_planning_command_names(self, context: str) -> list[str]:
        """The planning commands runnable in *context*, inherited as its execution commands are:
        its own, then each base's in ``context_model`` order, a simple name an earlier scope
        already gives left out. A global planning command (no context folder) belongs to ``*``.

        Kept apart from ``contexts``, which routing and training read for execution commands only.
        """
        withheld = self.withheld_planning()
        planning = sorted(
            name for name, metadata in self.command_directory.map_command_2_metadata.items()
            if is_visible_planning(metadata) and name not in withheld
        )
        if not planning:
            return []
        names: list[str] = []
        taken: set[str] = set()
        for scope in (context, *self.context_model.ordered_base_contexts(context)):
            for name in planning:
                owner, _, simple = name.rpartition("/")
                if (owner or "*") == scope and simple not in taken:
                    taken.add(simple)
                    names.append(name)
        return names

    def get_command_class(self, command_name: str, module_type: ModuleType) -> Optional[Type[Any]]:
        """
        Retrieves a command's implementation class from the cache or loads it.
        The context is no longer needed for lookup, as command names are unique.
        """
        cache_key = (os.path.abspath(self.workflow_folderpath), f"{command_name}:{module_type.name}")

        cls = type(self)

        # First check the **global** cache shared by every RoutingDefinition of this workflow folder
        if cache_key in cls._GLOBAL_COMMAND_CLASS_CACHE:
            return cls._GLOBAL_COMMAND_CLASS_CACHE[cache_key]

        # Not cached yet – load it now.
        result = self._load_command_class(command_name, module_type)

        # Store it so every future RoutingDefinition of this folder benefits.
        cls._GLOBAL_COMMAND_CLASS_CACHE[cache_key] = result
        return result

    def _load_command_class(self, command_name: str, module_type: ModuleType) -> Optional[Type[Any]]:
        """Loads a command's class from its source file."""
        try:
            # Lazily hydrate metadata so that Signature-related fields are available
            self.command_directory.ensure_command_hydrated(command_name)

            command_metadata = self.command_directory.get_command_metadata(command_name)
        except KeyError:
            # This is the expected path for commands in the context model that have no .py file.
            return None

        # every problem found in the command's file fails the load of that command, whichever class is asked for
        if errors := command_load_errors(self.command_directory, command_name):
            raise CommandLoadError("; ".join(errors))
        if module_type == ModuleType.INPUT_FOR_PARAM_EXTRACTION_CLASS:
            module_file_path = command_metadata.parameter_extraction_signature_module_path
            module_class_name = command_metadata.input_for_param_extraction_class
        elif module_type == ModuleType.COMMAND_PARAMETERS_CLASS:
            module_file_path = command_metadata.parameter_extraction_signature_module_path
            module_class_name = command_metadata.command_parameters_class
        elif module_type == ModuleType.RESPONSE_GENERATION_INFERENCE:
            module_file_path = command_metadata.response_generation_module_path
            module_class_name = command_metadata.response_generation_class_name
        else:
            raise ValueError(f"Invalid module type '{module_type}'")

        # If the command does not define the requested module/class (e.g. no Signature
        # for parameter-extraction), bail out early.  Returning ``None`` signals to
        # callers that the implementation is not available, which higher-level logic
        # already handles gracefully.
        if not module_file_path or not module_class_name:
            return None

        # Use the cached module loader
        module = python_utils.get_module(str(module_file_path), self.workflow_folderpath)

        # Handle nested classes like 'Signature.Input'
        if '.' in module_class_name:
            parts = module_class_name.split('.')
            cls_obj = module
            for part in parts:
                cls_obj = getattr(cls_obj, part, None)
        else:
            cls_obj = getattr(module, module_class_name, None)

        if module_type == ModuleType.INPUT_FOR_PARAM_EXTRACTION_CLASS:
            # a load error for a check option on a field of a type it does not apply to (design 2.46)
            from fastworkflow.planning.planning_commands import option_params
            input_model = getattr(cls_obj, "Input", None)
            if isinstance(input_model, type) and issubclass(input_model, BaseModel):
                option_params(input_model, f"{module_file_path}: {command_name}",
                              planning=bool(command_metadata.is_planning))
                self._check_paged_output(command_name, input_model, str(module_file_path))
            # the retired db_lookup is a load error that names its replacement, a model validator on Input; so is the
            # removed Signature.validate_extracted_parameters (spec 3.1), which names the same replacement
            from fastworkflow.parameters.signatures import reject_retired_db_lookup, removed_validate_hook_message
            reject_retired_db_lookup(
                cls_obj, input_model if isinstance(input_model, type) else None,
                f"{module_file_path}: {command_name}")
            if message := removed_validate_hook_message(cls_obj, f"{module_file_path}: {command_name}"):
                raise ValueError(message)
            # an Input validator that reads info.context says what it needs when built with no context
            if isinstance(input_model, type) and issubclass(input_model, BaseModel):
                from fastworkflow.planning import reserved_input_name_message
                from fastworkflow.parameters.input_validation import guard_input_validators
                if message := reserved_input_name_message(input_model, f"{module_file_path}: {command_name}"):
                    raise ValueError(message)
                guard_input_validators(input_model, f"{module_file_path}: {command_name}")
        return cls_obj


    def _check_paged_output(self, command_name: str, input_model: type, where: str) -> None:
        """A load error for a paged command (design 2.49, 3.14) whose ``Signature.Output`` does not
        declare ``total: int``. A paged command is one whose Input has an int ``start``
        (``facts.PAGING_PARAMETERS``); the message also says to rename the field when it is not a page."""
        from fastworkflow.observation_offloading.facts import paging_parameters
        from fastworkflow.planning.planning_commands import PlanningCommandFormatError

        paging = paging_parameters(input_model)
        if not paging:
            return
        from fastworkflow.engine.command_executor import _declared_output_model

        output_model = _declared_output_model(
            self.get_command_class(command_name, ModuleType.RESPONSE_GENERATION_INFERENCE))
        total = getattr(output_model, "model_fields", {}).get("total")
        if total is not None and total.annotation is int:
            return
        raise PlanningCommandFormatError(
            f"{where}: Input.{paging[0]} makes {command_name} a paged command, but its Output declares "
            f"no total; declare total: int, how many rows there are on every page, or rename "
            f"{paging[0]} if it is not a page"
        )

    # ------------------------------------------------------------------
    # Utterance Definition functionality
    # ------------------------------------------------------------------
    
    def get_command_utterances(self, command_name: str) -> UtteranceMetadata:
        """Gets the utterance metadata for a single, specific command."""
        if utterance_metadata := self.command_directory.get_utterance_metadata(
            command_name
        ):
            return utterance_metadata

        raise KeyError(
            f"Could not find utterance metadata for command '{command_name}'. "
            "It might be missing from the _commands directory."
        )

    def get_sample_utterances(self, command_context: str) -> list[str]:
        """Gets a sample utterance for each command in the given context."""
        command_names = self.get_command_names(command_context)
        sample_utterances = []
        for command_name in command_names:
            command_utterances = self.get_command_utterances(command_name)
            if not command_utterances:
                continue

            if command_utterances.template_utterances:
                sample_utterances.append(f"{command_name}: {command_utterances.template_utterances[0]}")
            elif command_utterances.plain_utterances:
                sample_utterances.append(f"{command_name}: {command_utterances.plain_utterances[0]}")
        
        return sample_utterances

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self):
        """Save the routing definition to JSON, excluding the command_directory"""
        save_path = f"{CommandDirectory.get_commandinfo_folderpath(self.workflow_folderpath)}/routing_definition.json"
        
        # Create a dict without command_directory
        save_dict = self.model_dump(exclude={'command_directory'})
        
        # Convert sets to lists for JSON serialization
        if 'command_directory_map' in save_dict:
            save_dict['command_directory_map'] = {k: list(v) for k, v in save_dict['command_directory_map'].items()}
        if 'routing_definition_map' in save_dict:
            save_dict['routing_definition_map'] = {k: list(v) for k, v in save_dict['routing_definition_map'].items()}

        # Stamp the source fingerprint so the persisted routing definition can be
        # invalidated when commands/contexts change. Unlike command_directory.json,
        # this file previously had no staleness check at all.
        save_dict['source_fingerprint'] = compute_commands_source_fingerprint(self.workflow_folderpath)

        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(save_dict, f, indent=4)

    @classmethod
    def load(cls, workflow_folderpath):
        """Load the routing definition from JSON"""
        load_path = f"{CommandDirectory.get_commandinfo_folderpath(workflow_folderpath)}/routing_definition.json"
        with open(load_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        data["workflow_folderpath"] = workflow_folderpath

        # Use cached command directory
        command_directory = get_cached_command_directory(workflow_folderpath)
        data["command_directory"] = command_directory

        return cls.model_validate(data)

    @classmethod
    def build(cls, workflow_folderpath: str) -> "RoutingDefinition":
        """
        Builds the routing definition by loading the context model
        and discovering commands from the filesystem.
        
        The command context model now uses qualified names for commands in context subdirectories,
        in the format 'ContextName/command_name'. This method ensures these qualified names
        are properly handled when building the routing definition.
        """       
        # Validate that the workflow directory exists and has a _commands folder
        commands_dir = Path(workflow_folderpath) / "_commands"
        if not commands_dir.is_dir():
            raise RuntimeError(f"Workflow path '{workflow_folderpath}' does not contain '_commands' directory")
            
        # Use cached command directory to avoid repeated filesystem scanning
        command_directory = get_cached_command_directory(workflow_folderpath)
        context_model = CommandContextModel.load(workflow_folderpath)

        # Use dynamically discovered core commands
        core_commands = command_directory.core_command_names
        logger.debug(f"Core commands: {str(core_commands)}, Workflow folderpath {workflow_folderpath}")

        routing_definition = cls(
            workflow_folderpath=workflow_folderpath,
            command_directory=command_directory,
            context_model=context_model,
            contexts={},
        )
        # An execution command whose file imports but fails a check does not load (``command_load_errors``): it is in
        # no scope's command set, so no exact name, remote candidate or listing reaches it (``not_loading``).
        not_loading = routing_definition.not_loading()
        resolved_contexts = {}
        for context_name in context_model._command_contexts:
            # Get commands for this context from the context model
            context_commands = [name for name in context_model.commands(context_name) if name not in not_loading]

            # Add core commands to every context
            resolved_contexts[context_name] = sorted(set(context_commands) | set(core_commands))

        # Ensure global context '*' also exists with core commands (if not in model)
        if '*' not in resolved_contexts:
            resolved_contexts['*'] = sorted(core_commands)
        routing_definition.contexts = resolved_contexts

        # ------------------------------------------------------------
        # Eager module pre-import
        # ------------------------------------------------------------
        # Import every command implementation we know about right now so
        # that later look-ups hit the in-process cache and do not have to
        # contend for the importlib module lock at request time.  This
        # increases build() cost slightly but removes ~300 ms of latency
        # from the first real user message.
        all_command_names: list[str] = command_directory.get_execution_commands()

        for cmd_name in all_command_names:
            # The vast majority of run-time look-ups are for the inference
            # implementation.  Loading the other two module types is cheap
            # so we bring them all in here to fully populate the cache.
            for _mtype in (
                ModuleType.INPUT_FOR_PARAM_EXTRACTION_CLASS,
                ModuleType.COMMAND_PARAMETERS_CLASS,
                ModuleType.RESPONSE_GENERATION_INFERENCE,
            ):
                # We purposefully ignore load failures (e.g., commands that
                # do not define a Signature); higher-level logic already
                # handles missing implementations.
                with contextlib.suppress(Exception):
                    routing_definition.get_command_class(cmd_name, _mtype)

        # Build the simple mappings for quick lookups
        routing_definition._build_simple_mappings()

        # Only save if we were able to build successfully
        if resolved_contexts != {"*": []}:
            routing_definition.save()
        elif not workflow_folderpath.endswith('fastworkflow'):
            logger.error(f"Could not build command_routing_definition.json for workflow folderpath {workflow_folderpath}")

        return routing_definition

    def scan(self, use_cache=True):
        """
        Legacy method for backward compatibility with tests.
        In the consolidated code, scanning is done during build().
        
        Args:
            use_cache: Whether to use cached command directory (ignored, included for API compatibility)
            
        Returns:
            self: Returns self for method chaining
            
        Raises:
            RuntimeError: If the workflow path lacks a _commands folder
        """
        # Check if _commands directory exists
        commands_dir = Path(self.workflow_folderpath) / "_commands"
        if not commands_dir.is_dir():
            raise RuntimeError(f"Workflow path '{self.workflow_folderpath}' does not contain '_commands' directory")
            
        self._build_simple_mappings()
        return self

    def _build_simple_mappings(self):
        """Build the simple mappings from the contexts data."""
        self.command_directory_map = {}
        self.routing_definition_map = {}
        
        # Build command_directory_map: context -> set of commands
        for context, commands in self.contexts.items():
            self.command_directory_map[context] = set(commands)
        
        # Build routing_definition_map: command -> set of contexts
        for context, commands in self.contexts.items():
            for command in commands:
                if command not in self.routing_definition_map:
                    self.routing_definition_map[command] = set()
                self.routing_definition_map[command].add(context)

    model_config = ConfigDict(arbitrary_types_allowed=True)


def _check_approval_annotations(workflow_folderpath: str, definition: "RoutingDefinition") -> None:
    """Snapshot each command's approval annotation (imported lazily: approval_annotations imports this module).
    A mistake in a command's declarations is that command's load error (``command_declarations
    .declaration_problems``, read by ``command_load_errors``), so such a command is skipped here."""
    from fastworkflow.core.approval_annotations import check_approval_annotations

    check_approval_annotations(workflow_folderpath, definition)


class RoutingRegistry:
    """
    A registry that holds a single, active RoutingDefinition per workflow.
    It builds the definition on-demand the first time it's requested for a workflow.
    """
    _definitions: dict[str, RoutingDefinition] = {}

    @classmethod
    def get_definition(cls, workflow_folderpath: str, load_cached: bool = True) -> RoutingDefinition:
        """
        Gets the routing definition for a workflow.
        If it doesn't exist, it will be built and cached.
        """
        workflow_folderpath = str(Path(workflow_folderpath).resolve())

        if load_cached:
            if workflow_folderpath in cls._definitions:
                return cls._definitions[workflow_folderpath]

            # Attempt to load the persisted definition, but only trust it when its
            # stamped source fingerprint still matches the live _commands tree.
            # This is the staleness check the persisted routing definition
            # previously lacked: without it, adding/removing/renaming a command
            # left routing_definition.json pointing at the old command set until
            # it was manually deleted.
            definition = None
            if cls._persisted_definition_is_fresh(workflow_folderpath):
                try:
                    definition = RoutingDefinition.load(workflow_folderpath)
                except Exception:
                    definition = None

            if definition is None:
                definition = RoutingDefinition.build(workflow_folderpath)
                definition.save()
            # Checked on every path, a persisted definition included: one saved before the
            # retirement of enter_command would otherwise load without the load error (design 3.15). So are the
            # context declarations: one saved before context_inheritance_model.json was removed would load without
            # the removed file's load error.
            read_declarations(workflow_folderpath)
            check_retired_entry_declarations(workflow_folderpath, definition.context_model)
            _check_approval_annotations(workflow_folderpath, definition)
            cls._definitions[workflow_folderpath] = definition
            return definition

        # build fresh definition and persist via .save()
        definition = RoutingDefinition.build(workflow_folderpath)
        check_retired_entry_declarations(workflow_folderpath, definition.context_model)
        _check_approval_annotations(workflow_folderpath, definition)
        cls._definitions[workflow_folderpath] = definition
        return definition

    @staticmethod
    def _persisted_definition_is_fresh(workflow_folderpath: str) -> bool:
        """Return True if routing_definition.json exists and its stamped
        source fingerprint matches the current _commands tree.

        A missing file, unreadable JSON, missing/legacy fingerprint, or a
        fingerprint mismatch all count as *not fresh*, forcing a rebuild.
        """
        load_path = (
            f"{CommandDirectory.get_commandinfo_folderpath(workflow_folderpath)}"
            f"/routing_definition.json"
        )
        if not os.path.isfile(load_path):
            return False
        try:
            with open(load_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            return False

        if stored_fingerprint := data.get("source_fingerprint"):
            return stored_fingerprint == compute_commands_source_fingerprint(workflow_folderpath)
        else:
            return False

    @classmethod
    def clear_registry(cls):
        """Clears the registry. Useful for testing."""
        cls._definitions.clear()
        
        # Clear the global command class cache to ensure fresh command loading
        RoutingDefinition._GLOBAL_COMMAND_CLASS_CACHE.clear()
        
        # Also clear the CommandDirectory cache to ensure fresh data on reload
        import fastworkflow.core.command_directory
        if hasattr(fastworkflow.core.command_directory.get_cached_command_directory, 'cache_clear'):
            fastworkflow.core.command_directory.get_cached_command_directory.cache_clear()
        
        # Clear the python_utils module import cache
        import fastworkflow.utils.python_utils
        if hasattr(fastworkflow.utils.python_utils.get_module, 'cache_clear'):
            fastworkflow.utils.python_utils.get_module.cache_clear()

        # Clear the field-source resolution cache (and per-command Signature cache;
        # inline import avoids circular import: planning_commands -> command_context_model -> command_directory)
        import fastworkflow.planning.planning_commands  # circular import: planning_commands -> command_context_model
        if hasattr(fastworkflow.planning.planning_commands.resolve_field_sources, 'cache_clear'):
            fastworkflow.planning.planning_commands.resolve_field_sources.cache_clear() 
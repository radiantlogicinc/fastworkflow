"""
Example MCP Server for FastWorkflow integration.

This demonstrates how to wrap FastWorkflow's CommandExecutor 
to provide MCP-compliant tool execution.
"""

import inspect
import logging
import os
from typing import Dict, Any, List, Optional, Union
from pydantic import BaseModel
import fastworkflow
from fastworkflow.engine.active_workflow import get_active_workflow
from fastworkflow.engine.command_executor import CommandExecutor
from fastworkflow.engine.workflow_execution_context import WorkflowExecutionContext
from fastworkflow.core.command_directory import CommandDirectory
from fastworkflow.core.command_routing import RoutingDefinition, RoutingRegistry, ModuleType
from uuid import uuid4
from fastworkflow.core.command_metadata_api import CommandMetadataAPI
from fastworkflow.utils import python_utils

logger = logging.getLogger(__name__)


def command_signature_models(
    directory: CommandDirectory, qualified_name: str, workflow_folderpath: str
) -> tuple[Optional[type], Optional[type]]:
    """The ``(Input, Output)`` model classes of a command's ``Signature``, each None when absent.

    Read the way ``CommandMetadataAPI.get_params_for_all_commands`` reads them, so the MCP tools and
    ``GET /command_schemas`` agree on what a command takes and returns.
    """
    directory.ensure_command_hydrated(qualified_name)
    meta = directory.get_command_metadata(qualified_name)
    module = python_utils.get_module(
        meta.response_generation_module_path, meta.workflow_folderpath or workflow_folderpath
    )
    signature = getattr(module, "Signature", None)

    def model(attr: str) -> Optional[type]:
        cls = getattr(signature, attr, None)
        return cls if inspect.isclass(cls) and issubclass(cls, BaseModel) else None

    return model("Input"), model("Output")


def _json_schema(model: Optional[type], qualified_name: str, side: str) -> Optional[dict]:
    """``model.model_json_schema()``, or None when there is no model or it cannot be built."""
    if model is None:
        return None
    try:
        return model.model_json_schema()
    except Exception as e:  # a schema that cannot be built must not take the listing down
        logger.warning("%s: no %s schema could be built (%s)", qualified_name, side, e)
        return None


def is_listed_command(metadata, workflow_folderpath: str) -> bool:
    """False for the commands no client listing shows: framework commands (``fastworkflow/review/commands``)
    and the internal command metadata extraction workflow's commands, unless that workflow is the subject."""
    if metadata.framework:
        return False
    cme_root = os.path.realpath(fastworkflow.get_internal_workflow_path("command_metadata_extraction"))

    def inside_cme(path: Optional[str]) -> bool:
        real = os.path.realpath(path)
        return real == cme_root or real.startswith(cme_root + os.sep)

    owner = metadata.workflow_folderpath or workflow_folderpath
    return not inside_cme(owner) or inside_cme(workflow_folderpath)


def command_schema_listing(workflow_folderpath: str) -> Dict[str, Dict[str, Any]]:
    """Every listed command of a workflow, by qualified name: ``{"kind": "execution" | "planning",
    "input": <JSON Schema or None>, "output": <JSON Schema or None>}``. Served by ``GET /command_schemas``."""
    directory = CommandDirectory.load(workflow_folderpath)
    withheld = RoutingRegistry.get_definition(workflow_folderpath).withheld_planning()   # FW_DISABLE_PLANNING_COMMANDS
    listing: Dict[str, Dict[str, Any]] = {}
    for qualified_name, metadata in directory.map_command_2_metadata.items():
        if not is_listed_command(metadata, workflow_folderpath) or qualified_name in withheld:
            continue
        try:
            input_model, output_model = command_signature_models(directory, qualified_name, workflow_folderpath)
        except Exception as e:
            logger.warning("%s: its signature could not be read (%s)", qualified_name, e)
            input_model, output_model = None, None
        listing[qualified_name] = {
            "kind": "planning" if metadata.is_planning else "execution",
            "input": _json_schema(input_model, qualified_name, "input"),
            "output": _json_schema(output_model, qualified_name, "output"),
        }
    return listing


class FastWorkflowMCPServer:
    """
    MCP Server wrapper for FastWorkflow CommandExecutor.
    
    This class provides MCP-compliant interfaces while leveraging
    the existing FastWorkflow command execution infrastructure.
    """
    
    def __init__(
        self,
        chat_session: Union[fastworkflow.ChatSession, WorkflowExecutionContext],
    ):
        """
        Initialize the MCP server.
        
        Args:
            chat_session: Active FastWorkflow chat session or execution context
        """
        self.chat_session = chat_session

    def _active_workflow(self) -> fastworkflow.Workflow:
        """Contextvar stack top, or the bound app workflow when outside a turn."""
        workflow = get_active_workflow()
        if workflow is not None:
            return workflow
        bound = self.chat_session.app_workflow
        if bound is None:
            raise RuntimeError("No active workflow: bind an app workflow before using the MCP server")
        return bound
    
    def list_tools(self) -> List[Dict[str, Any]]:
        """
        Return MCP-compliant tool definitions.
        
        Returns:
            List of tool definitions in MCP format
        """
        # Get available commands from workflow
        workflow = self._active_workflow()
        workflow_folderpath = workflow.folderpath
        # Use cached routing definition instead of rebuilding every time
        routing = RoutingRegistry.get_definition(workflow_folderpath)

        # Get active context name from chat session
        active_ctx_name = workflow._current_command_context_name
        active_ctx = active_ctx_name if active_ctx_name in routing.contexts else '*'
        command_names = routing.get_command_names(active_ctx)
        cmd_directory = CommandDirectory.load(workflow_folderpath)
        command_names = [
            qualified_name
            for qualified_name in command_names
            if not cmd_directory.map_command_2_metadata.get(qualified_name)
            or not cmd_directory.map_command_2_metadata[qualified_name].is_planning
            or cmd_directory.map_command_2_metadata[qualified_name].framework
        ]

        # Centralized command metadata (docstrings, inputs, plain_utterances)
        cme_path = fastworkflow.get_internal_workflow_path("command_metadata_extraction")
        enhanced_meta = CommandMetadataAPI.get_enhanced_command_info(
            subject_workflow_path=workflow_folderpath,
            cme_workflow_path=cme_path,
            active_context_name=active_ctx_name,
            include_planning=False,
        )
        meta_by_fq = {m.get("qualified_name"): m for m in enhanced_meta.get("commands", [])}

        # Centralized parameters for building schemas
        params_by_cmd = CommandMetadataAPI.get_params_for_all_commands(workflow_folderpath)

        tools = []
        for command_name in command_names:
            # Centralized metadata for this command (if any)
            meta_for_cmd = meta_by_fq.get(command_name)
            # Build JSON schema from centralized API params
            input_schema = {
                "type": "object",
                "properties": {},
                "required": []
            }

            # Build input schema and required fields
            field_descriptions = []
            for param in params_by_cmd.get(command_name, {}).get("inputs", []):
                field_name = param.get("name") or "param"
                prop = {"type": "string"}
                if desc := param.get("description"):
                    prop["description"] = desc
                    field_descriptions.append(desc)
                else:
                    field_descriptions.append(field_name)
                if param.get("required"):
                    input_schema["required"].append(field_name)
                input_schema["properties"][field_name] = prop

            # Use centralized display generator for a single command for rich description
            description = CommandMetadataAPI.get_command_display_text_for_command(
                subject_workflow_path=workflow_folderpath,
                cme_workflow_path=cme_path,
                active_context_name=active_ctx_name,
                qualified_command_name=command_name,
                for_agents=True,
                omit_command_name=True,
            )

            # Add standard FastWorkflow parameters
            # input_schema["properties"]["command"] = {
            #     "type": "string",
            #     "description": "Natural language command or query"
            # }

            # input_schema["properties"]["workitem_path"] = {
            #     "type": "string",
            #     "description": "Command context (optional)",
            #     "default": active_ctx
            # }

            tool_def = {
                "name": command_name.split("/")[-1],
                "description": description,
                "inputSchema": input_schema,
                "annotations": {
                    # A readable default label from the command name; a client may show its own.
                    "title": command_name.replace("_", " ").title(),
                    "readOnlyHint": False,  # Assume tools can modify state
                    "destructiveHint": False,  # Conservative default
                    "idempotentHint": False,
                    "openWorldHint": True  # FastWorkflow can interact with external systems
                }
            }
            # A command that declares a Signature.Output advertises its result schema (MCP outputSchema)
            try:
                _, output_model = command_signature_models(cmd_directory, command_name, workflow_folderpath)
            except Exception as e:
                logger.warning("%s: its signature could not be read (%s)", command_name, e)
                output_model = None
            output_schema = _json_schema(output_model, command_name, "output")
            if output_schema is not None:
                tool_def["outputSchema"] = output_schema
            # Attach plain_utterances from centralized metadata if present
            if meta_for_cmd and meta_for_cmd.get("plain_utterances"):
                tool_def["annotations"]["plain_utterances"] = meta_for_cmd["plain_utterances"]
            tools.append(tool_def)

        return tools
    
    def call_tool(self, name: str, arguments: Dict[str, Any]) -> fastworkflow.MCPToolResult:
        """
        Execute a tool call in MCP format.
        
        Args:
            name: Tool name (command name)
            arguments: Tool arguments
            
        Returns:
            MCPToolResult: Result in MCP format
        """
        # Create MCP tool call
        tool_call = fastworkflow.MCPToolCall(
            name=name,
            arguments=arguments
        )
        
        workflow = self._active_workflow()
        # Execute using MCP-compliant method
        return CommandExecutor.perform_mcp_tool_call(
            workflow,
            tool_call,
            command_context=self._resolve_context_for_call()
        )
    
    def handle_json_rpc_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """
        Handle JSON-RPC 2.0 request in MCP format.
        
        Args:
            request: JSON-RPC request
            
        Returns:
            JSON-RPC response
        """
        try:
            method = request.get("method")
            params = request.get("params", {})
            request_id = request.get("id")
            
            if method == "tools/list":
                result = {"tools": self.list_tools()}
            elif method == "tools/call":
                tool_result = self.call_tool(
                    params.get("name"),
                    params.get("arguments", {})
                )
                result = tool_result.model_dump()
                # structuredContent is optional in MCP: omit it rather than send null
                if result.get("structuredContent") is None:
                    result.pop("structuredContent", None)
            else:
                raise ValueError(f"Unknown method: {method}")
            
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": result
            }
            
        except Exception as e:
            return {
                "jsonrpc": "2.0", 
                "id": request.get("id"),
                "error": {
                    "code": -32603,  # Internal error
                    "message": str(e)
                }
            }

    # ---------------------------------------------------------------------
    def _resolve_context_for_call(self) -> str:
        """Return the context that has registered commands.

        Falls back to the first available path if the active context is none.
        """
        workflow = self._active_workflow()
        return workflow._current_command_context_name


# Example usage
def create_mcp_server_for_workflow(workflow_path: str) -> FastWorkflowMCPServer:
    """
    Create an MCP server for a FastWorkflow workflow.
    
    Args:
        workflow_path: Path to workflow definition
        
    Returns:
        FastWorkflowMCPServer: Configured MCP server
    """
    # Initialize FastWorkflow (would need actual env vars in practice)
    fastworkflow.init({})
    
    # Ensure routing definition exists (build once if missing)
    try:
        RoutingRegistry.get_definition(workflow_path)
    except Exception:
        RoutingDefinition.build(workflow_path)

    # Fail fast if the workflow has not been trained. Otherwise intent detection
    # crashes on the first command when CommandRouter cannot find the model
    # artifacts (e.g. ___command_info/global/threshold.json).
    from fastworkflow.intent.router import is_workflow_trained
    trained, missing_contexts = is_workflow_trained(workflow_path)
    # A context with no trained head may run on the model matcher (intent_detector.startup_report decides).
    from fastworkflow.intent import intent_detector
    from fastworkflow.utils.logging import logger as _logger
    engine_problems, engine_notices = intent_detector.startup_report(workflow_path, missing_contexts, build=True)
    for notice in engine_notices:
        # The chain line. A warning only when a context has no trained local model.
        (_logger.info if trained else _logger.warning)(notice)
    if not trained and engine_problems:
        workflow_name = os.path.basename(os.path.normpath(workflow_path))
        raise RuntimeError(
            f"Workflow '{workflow_name}' is not trained "
            f"(missing model artifacts for context(s): {', '.join(missing_contexts)}). "
            f"Train it first with: fastworkflow train {workflow_path} <env_file> <passwords_file>"
        )

    # Create workflow chat session and start the workflow so an active workflow exists
    chat_session = fastworkflow.ChatSession()
    # Start in keep-alive mode so creation does not block on the workflow loop
    chat_session.start_workflow(
        workflow_path,
        workflow_id_str=str(uuid4()),
        keep_alive=True,
    )
    
    return FastWorkflowMCPServer(chat_session)
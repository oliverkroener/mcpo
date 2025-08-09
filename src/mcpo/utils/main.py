import json
import traceback
import asyncio
import os
from typing import Any, Dict, ForwardRef, List, Optional, Type, Union
import logging
from fastapi import HTTPException

from mcp import ClientSession, StdioServerParameters, types
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client
from mcp.types import (
    CallToolResult,
    PARSE_ERROR,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    INVALID_PARAMS,
    INTERNAL_ERROR,
)

from mcp.shared.exceptions import McpError

from pydantic import Field, create_model
from pydantic.fields import FieldInfo

MCP_ERROR_TO_HTTP_STATUS = {
    PARSE_ERROR: 400,
    INVALID_REQUEST: 400,
    METHOD_NOT_FOUND: 404,
    INVALID_PARAMS: 422,
    INTERNAL_ERROR: 500,
}

logger = logging.getLogger(__name__)


def normalize_server_type(server_type: str) -> str:
    """Normalize server_type to a standard value."""
    if server_type in ["streamable_http", "streamablehttp", "streamable-http"]:
        return "streamable-http"
    return server_type


async def call_tool_with_session(endpoint_name: str, arguments: dict, app_state):
    """Call tool using the managed session with simple fallback"""
    
    # First try the stored session if it exists and app is marked as connected
    if app_state and getattr(app_state, 'is_connected', False) and getattr(app_state, 'session', None):
        try:
            logger.debug(f"Calling {endpoint_name} with managed session")
            result = await app_state.session.call_tool(endpoint_name, arguments=arguments)
            logger.debug(f"Tool call {endpoint_name} successful with managed session")
            return result
        except Exception as e:
            logger.warning(f"Managed session failed for {endpoint_name}: {type(e).__name__}: {e}")
            # The session monitor will detect this and reconnect
            # For immediate fallback, try a fresh connection
    
    # Fallback to fresh connection if session is not available or failed
    logger.debug(f"Using fresh connection fallback for {endpoint_name}")
    return await call_tool_with_fresh_connection(endpoint_name, arguments, app_state)


async def call_tool_with_fresh_connection(endpoint_name: str, arguments: dict, app_state):
    """Always create a fresh connection and session for each tool call"""
    logger.debug(f"Creating fresh connection for tool call: {endpoint_name}")
    
    server_type = normalize_server_type(getattr(app_state, "server_type", "stdio"))
    command = getattr(app_state, "command", None)
    args = getattr(app_state, "args", [])
    args = args if isinstance(args, list) else [args]
    env = getattr(app_state, "env", {})
    connection_timeout = getattr(app_state, "connection_timeout", 10)
    
    # Handle None connection_timeout
    if connection_timeout is None:
        connection_timeout = 10
    tool_call_timeout = max(connection_timeout * 3, 60)  # At least 60 seconds
    
    # Create new connection based on server type
    if server_type == "stdio":
        server_params = StdioServerParameters(
            command=command,
            args=args,
            env={**os.environ, **env},
        )
        client_context = stdio_client(server_params)
    elif server_type == "sse":
        headers = getattr(app_state, "headers", None)
        client_context = sse_client(
            url=args[0],
            sse_read_timeout=connection_timeout or 900,
            headers=headers,
        )
    elif server_type == "streamable-http":
        headers = getattr(app_state, "headers", None)
        client_context = streamablehttp_client(url=args[0], headers=headers)
    else:
        raise ValueError(f"Unsupported server type: {server_type}")
    
    # Use the connection context and ensure proper cleanup
    session = None
    try:
        logger.debug(f"Establishing connection for {endpoint_name}")
        # Enter the context and create session
        async with client_context as (reader, writer, *_):
            async with ClientSession(reader, writer) as session:
                result = await session.initialize()
                logger.debug(f"Fresh session initialized for {endpoint_name}")
                logger.debug(f"Making tool call {endpoint_name} with timeout: {tool_call_timeout}s")
                result = await session.call_tool(endpoint_name, arguments=arguments)
        
                logger.debug(f"Tool call {endpoint_name} completed successfully")
                return result
        
    except asyncio.TimeoutError:
        logger.error(f"Tool call {endpoint_name} timed out after {tool_call_timeout}s")
        raise
    except Exception as e:
        logger.error(f"Tool call {endpoint_name} failed: {type(e).__name__}: {e}")
        raise
    finally:
        # Always clean up the session and context
        if session:
            try:
                setattr(session, "_closed", True)
                logger.debug(f"Session marked as closed for {endpoint_name}")
            except Exception as e:
                logger.debug(f"Error marking session as closed: {e}")
        
        # Clean up the context
        try:
            await client_context.__aexit__(None, None, None)
            logger.debug(f"Connection context cleaned up for {endpoint_name}")
        except Exception as cleanup_error:
            logger.debug(f"Error during context cleanup for {endpoint_name}: {cleanup_error}")

def process_tool_response(result: CallToolResult) -> list:
    """Universal response processor for all tool endpoints"""
    response = []
    for content in result.content:
        if isinstance(content, types.TextContent):
            text = content.text
            if isinstance(text, str):
                try:
                    text = json.loads(text)
                except json.JSONDecodeError:
                    pass
            response.append(text)
        elif isinstance(content, types.ImageContent):
            image_data = f"data:{content.mimeType};base64,{content.data}"
            response.append(image_data)
        elif isinstance(content, types.EmbeddedResource):
            # TODO: Handle embedded resources
            response.append("Embedded resource not supported yet.")
    return response


def name_needs_alias(name: str) -> bool:
    """Check if a field name needs aliasing (if it starts with '_')."""
    return name.startswith("_")


def generate_alias_name(original_name: str, existing_names: set) -> str:
    """
    Generate an alias field name by stripping unwanted chars, and avoiding conflicts with existing names.

    Args:
        original_name: The original field name (should start with '_')
        existing_names: Set of existing names to avoid conflicts with

    Returns:
        An alias name that doesn't conflict with existing names
    """
    alias_name = original_name.lstrip("_")
    # Handle potential naming conflicts
    original_alias_name = alias_name
    suffix_counter = 1
    while alias_name in existing_names:
        alias_name = f"{original_alias_name}_{suffix_counter}"
        suffix_counter += 1
    return alias_name


def _process_schema_property(
    _model_cache: Dict[str, Type],
    prop_schema: Dict[str, Any],
    model_name_prefix: str,
    prop_name: str,
    is_required: bool,
    schema_defs: Optional[Dict] = None,
) -> tuple[Union[Type, List, ForwardRef, Any], FieldInfo]:
    """
    Recursively processes a schema property to determine its Python type hint
    and Pydantic Field definition.

    Returns:
        A tuple containing (python_type_hint, pydantic_field).
        The pydantic_field contains default value and description.
    """
    if "$ref" in prop_schema:
        ref = prop_schema["$ref"]
        if ref.startswith("#/properties/"):
            # Remove common prefix in pathes.
            prefix_path = model_name_prefix.split("_form_model_")[-1]
            ref_path = ref.split("#/properties/")[-1]
            # Translate $ref path to model_name_prefix style.
            ref_path = ref_path.replace("/properties/", "_model_")
            ref_path = ref_path.replace("/items", "_item")
            # If $ref path is a prefix substring of model_name_prefix path,
            # there exists a circular reference.
            # The loop should be broke with a return to avoid exception.
            if prefix_path.startswith(ref_path):
                # TODO: Find the exact type hint for the $ref.
                return Any, Field(default=None, description="")
        ref = ref.split("/")[-1]
        assert ref in schema_defs, "Custom field not found"
        prop_schema = schema_defs[ref]

    prop_type = prop_schema.get("type")
    prop_desc = prop_schema.get("description", "")

    default_value = ... if is_required else prop_schema.get("default", None)
    pydantic_field = Field(default=default_value, description=prop_desc)

    # Handle the case where prop_type is missing but 'anyOf' key exists
    # In this case, use data type from 'anyOf' to determine the type hint
    if "anyOf" in prop_schema:
        type_hints = []
        for i, schema_option in enumerate(prop_schema["anyOf"]):
            type_hint, _ = _process_schema_property(
                _model_cache,
                schema_option,
                f"{model_name_prefix}_{prop_name}",
                f"choice_{i}",
                False,
                schema_defs=schema_defs,
            )
            type_hints.append(type_hint)
        return Union[tuple(type_hints)], pydantic_field

    # Handle the case where prop_type is a list of types, e.g. ['string', 'number']
    if isinstance(prop_type, list):
        # Create a Union of all the types
        type_hints = []
        for type_option in prop_type:
            # Create a temporary schema with the single type and process it
            temp_schema = dict(prop_schema)
            temp_schema["type"] = type_option
            type_hint, _ = _process_schema_property(
                _model_cache, temp_schema, model_name_prefix, prop_name, False, schema_defs=schema_defs
            )
            type_hints.append(type_hint)

        # Return a Union of all possible types
        return Union[tuple(type_hints)], pydantic_field

    if prop_type == "object":
        nested_properties = prop_schema.get("properties", {})
        nested_required = prop_schema.get("required", [])
        nested_fields = {}

        nested_model_name = f"{model_name_prefix}_{prop_name}_model".replace(
            "__", "_"
        ).rstrip("_")

        if nested_model_name in _model_cache:
            return _model_cache[nested_model_name], pydantic_field

        for name, schema in nested_properties.items():
            is_nested_required = name in nested_required
            nested_type_hint, nested_pydantic_field = _process_schema_property(
                _model_cache,
                schema,
                nested_model_name,
                name,
                is_nested_required,
                schema_defs,
            )

            if name_needs_alias(name):
                other_names = set().union(
                    nested_properties, nested_fields, _model_cache
                )
                alias_name = generate_alias_name(name, other_names)
                aliased_field = Field(
                    default=nested_pydantic_field.default,
                    description=nested_pydantic_field.description,
                    alias=name,
                )
                nested_fields[alias_name] = (nested_type_hint, aliased_field)
            else:
                nested_fields[name] = (nested_type_hint, nested_pydantic_field)

        if not nested_fields:
            return Dict[str, Any], pydantic_field

        NestedModel = create_model(nested_model_name, **nested_fields)
        _model_cache[nested_model_name] = NestedModel

        return NestedModel, pydantic_field

    elif prop_type == "array":
        items_schema = prop_schema.get("items")
        if not items_schema:
            # Default to list of anything if items schema is missing
            return List[Any], pydantic_field

        # Recursively determine the type of items in the array
        item_type_hint, _ = _process_schema_property(
            _model_cache,
            items_schema,
            f"{model_name_prefix}_{prop_name}",
            "item",
            False,  # Items aren't required at this level,
            schema_defs,
        )
        list_type_hint = List[item_type_hint]
        return list_type_hint, pydantic_field

    elif prop_type == "string":
        return str, pydantic_field
    elif prop_type == "integer":
        return int, pydantic_field
    elif prop_type == "boolean":
        return bool, pydantic_field
    elif prop_type == "number":
        return float, pydantic_field
    elif prop_type == "null":
        return None, pydantic_field
    else:
        return Any, pydantic_field


def get_model_fields(form_model_name, properties, required_fields, schema_defs=None):
    model_fields = {}

    _model_cache: Dict[str, Type] = {}

    for param_name, param_schema in properties.items():
        is_required = param_name in required_fields
        python_type_hint, pydantic_field_info = _process_schema_property(
            _model_cache,
            param_schema,
            form_model_name,
            param_name,
            is_required,
            schema_defs,
        )

        # Handle parameter names with leading underscores (e.g., __top, __filter) which Pydantic v2 does not allow
        if name_needs_alias(param_name):
            other_names = set().union(properties, model_fields, _model_cache)
            alias_name = generate_alias_name(param_name, other_names)
            aliased_field = Field(
                default=pydantic_field_info.default,
                description=pydantic_field_info.description,
                alias=param_name,
            )
            # Use the generated type hint and Field info
            model_fields[alias_name] = (python_type_hint, aliased_field)
        else:
            model_fields[param_name] = (python_type_hint, pydantic_field_info)

    return model_fields


def get_tool_handler(
    session,  # Kept for compatibility but not used
    endpoint_name,
    form_model_fields,
    response_model_fields=None,
    app_state=None,
):
    if form_model_fields:
        FormModel = create_model(f"{endpoint_name}_form_model", **form_model_fields)
        ResponseModel = (
            create_model(f"{endpoint_name}_response_model", **response_model_fields)
            if response_model_fields
            else Any
        )

        def make_endpoint_func(
            endpoint_name: str, FormModel, session: ClientSession, app_state=None
        ):  # Parameterized endpoint
            async def tool(form_data):
                args = form_data.model_dump(exclude_none=True, by_alias=True)
                logger.info(f"Calling endpoint: {endpoint_name}, with args: {args}")
                logger.debug(f"Using session-aware tool calling for parameterized tool")
                
                try:
                    # Use session-aware tool calling
                    result = await call_tool_with_session(endpoint_name, args, app_state)
                    logger.debug(f"Tool call result: isError={result.isError}")

                    if result.isError:
                        error_message = "Unknown tool execution error"
                        error_data = None  # Initialize error_data
                        if result.content:
                            if isinstance(result.content[0], types.TextContent):
                                error_message = result.content[0].text
                        logger.error(f"Tool execution error: {error_message}")
                        detail = {"message": error_message}
                        if error_data is not None:
                            detail["data"] = error_data
                        raise HTTPException(
                            status_code=500,
                            detail=detail,
                        )

                    response_data = process_tool_response(result)
                    final_response = (
                        response_data[0] if len(response_data) == 1 else response_data
                    )
                    logger.debug(f"Tool call successful, response: {type(final_response)}")
                    return final_response

                except McpError as e:
                    logger.info(
                        f"MCP Error calling {endpoint_name}: {traceback.format_exc()}"
                    )
                    status_code = MCP_ERROR_TO_HTTP_STATUS.get(e.error.code, 500)
                    raise HTTPException(
                        status_code=status_code,
                        detail=(
                            {"message": e.error.message, "data": e.error.data}
                            if e.error.data is not None
                            else {"message": e.error.message}
                        ),
                    )
                except Exception as e:
                    logger.info(
                        f"Unexpected error calling {endpoint_name}: {traceback.format_exc()}"
                    )
                    raise HTTPException(
                        status_code=500,
                        detail={"message": "Unexpected error", "error": str(e)},
                    )

            return tool

        tool_handler = make_endpoint_func(endpoint_name, FormModel, session, app_state)
    else:

        def make_endpoint_func_no_args(
            endpoint_name: str, session: ClientSession, app_state=None
        ):  # Parameterless endpoint
            async def tool():  # No parameters
                logger.info(f"Calling endpoint: {endpoint_name}, with no args")
                logger.debug(f"Using session-aware tool calling for no-args tool")
                
                try:
                    # Use session-aware tool calling
                    result = await call_tool_with_session(endpoint_name, {}, app_state)
                    logger.debug(f"Tool call result: isError={result.isError}")

                    if result.isError:
                        error_message = "Unknown tool execution error"
                        if result.content:
                            if isinstance(result.content[0], types.TextContent):
                                error_message = result.content[0].text
                        logger.error(f"Tool execution error: {error_message}")
                        detail = {"message": error_message}
                        raise HTTPException(
                            status_code=500,
                            detail=detail,
                        )

                    response_data = process_tool_response(result)
                    final_response = (
                        response_data[0] if len(response_data) == 1 else response_data
                    )
                    logger.debug(f"Tool call successful, response: {type(final_response)}")
                    return final_response

                except McpError as e:
                    logger.info(
                        f"MCP Error calling {endpoint_name}: {traceback.format_exc()}"
                    )
                    status_code = MCP_ERROR_TO_HTTP_STATUS.get(e.error.code, 500)
                    # Propagate the error received from MCP as an HTTP exception
                    raise HTTPException(
                        status_code=status_code,
                        detail=(
                            {"message": e.error.message, "data": e.error.data}
                            if e.error.data is not None
                            else {"message": e.error.message}
                        ),
                    )
                except Exception as e:
                    logger.info(
                        f"Unexpected error calling {endpoint_name}: {traceback.format_exc()}"
                    )
                    raise HTTPException(
                        status_code=500,
                        detail={"message": "Unexpected error", "error": str(e)},
                    )

            return tool

        tool_handler = make_endpoint_func_no_args(endpoint_name, session, app_state)

    return tool_handler

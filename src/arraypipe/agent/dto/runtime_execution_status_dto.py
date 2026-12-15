from __future__ import annotations

from arraypipe.application import Application
from collections.abc import Mapping
from dataclasses import dataclass, field

from arraypipe.agent.dto.common import SCHEMA_VERSION, SchemaVersionedErrorsFields
from arraypipe.agent.dto.execution_connection import (
    ExecutionConnectionFields,
    ExecutionConnectionSpec,
)
from arraypipe.array_callable.custom_functions.manager import CUSTOM_FUNCTION_NAMESPACE
from python_introspect import JsonObject, JsonValue

from formbridge.contracts import AgentError

MAX_EXECUTION_STATUS_TRACEBACK_CHARS = 3000


@dataclass(frozen=True, slots=True, kw_only=True)
class RuntimeExecutionStatus(ExecutionConnectionFields, SchemaVersionedErrorsFields):
    execution_id: str | None
    status: str
    response: JsonObject = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        *,
        connection: ExecutionConnectionSpec,
        execution_id: str | None,
        status: str,
        response: JsonObject | None = None,
        errors: tuple[AgentError, ...] = (),
    ) -> RuntimeExecutionStatus:
        return cls(
            schema_version=SCHEMA_VERSION,
            connection=connection,
            execution_id=execution_id,
            status=status,
            response={} if response is None else response,
            errors=errors,
        )


def execution_status_from_response(
    response: JsonObject,
    *,
    fallback: str,
) -> str:
    execution = response.get("execution")
    if isinstance(execution, dict) and "status" in execution:
        return str(execution["status"])
    if "status" in response:
        return str(response["status"])
    return fallback


def bounded_execution_status_response(response: JsonObject) -> JsonObject:
    return _bounded_execution_status_mapping(response)


def _record_bounded_entry(
    result: dict[str, JsonValue],
    name: str,
    item: JsonValue,
) -> None:
    if name == "traceback" and isinstance(item, str):
        if len(item) > MAX_EXECUTION_STATUS_TRACEBACK_CHARS:
            result[name] = item[:MAX_EXECUTION_STATUS_TRACEBACK_CHARS]
            result[f"{name}_truncated"] = True
            result[f"{name}_original_chars"] = len(item)
            return
    result[name] = _bounded_execution_status_value(item)


def _bounded_execution_status_mapping(mapping: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    result: dict[str, JsonValue] = {}
    for key, item in mapping.items():
        _record_bounded_entry(result, str(key), item)
    return result


def _bounded_execution_status_value(value: JsonValue) -> JsonValue:
    if isinstance(value, Mapping):
        return _bounded_execution_status_mapping(value)
    if isinstance(value, tuple):
        return tuple(_bounded_execution_status_value(item) for item in value)
    if isinstance(value, list):
        return [_bounded_execution_status_value(item) for item in value]
    return value


def execution_status_failure_error(
    response: JsonObject,
    status: str,
) -> AgentError | None:
    if status != "failed":
        return None
    return AgentError(
        code="execution_failed",
        message=_execution_failure_message(response),
        hint=_execution_failure_hint(response),
    )


def _execution_failure_hint(response: JsonObject) -> str:
    failure_text = _execution_failure_text(response)
    if (
        "cannot import name" in failure_text
        and CUSTOM_FUNCTION_NAMESPACE in failure_text
    ):
        return (
            "The runtime could not import a custom function. Ensure the MCP/UI "
            "process and ZMQ runtime server share the same XDG_DATA_HOME and "
            "application custom_functions directory; if the function was just "
            "persisted, restart or reload the runtime server before retrying. "
            "Long tracebacks are truncated in the MCP status payload."
        )
    return (
        "Inspect response.execution.error and the runtime server log. "
        "Long tracebacks are truncated in the MCP status payload."
    )


def _execution_failure_text(response: JsonObject) -> str:
    execution = response.get("execution")
    if not isinstance(execution, Mapping):
        return ""
    values = (
        execution.get("error"),
        execution.get("traceback"),
    )
    return "\n".join(str(value) for value in values if value is not None)


def _execution_failure_message(response: JsonObject) -> str:
    execution = response.get("execution")
    if isinstance(execution, Mapping):
        error = execution.get("error")
        if isinstance(error, str) and error:
            return error
    error = response.get("error")
    if isinstance(error, str) and error:
        return error
    return f"{Application.active().display_name} execution failed."


def runtime_execution_status_from_response(
    *,
    connection: ExecutionConnectionSpec,
    execution_id: str | None,
    response: JsonObject,
) -> RuntimeExecutionStatus:
    bounded_response = bounded_execution_status_response(response)
    status = execution_status_from_response(bounded_response, fallback="unknown")
    failure_error = execution_status_failure_error(bounded_response, status)
    return RuntimeExecutionStatus.create(
        connection=connection,
        execution_id=execution_id,
        status=status,
        response=bounded_response,
        errors=() if failure_error is None else (failure_error,),
    )


def runtime_execution_status_error(
    *,
    connection: ExecutionConnectionSpec,
    execution_id: str | None,
    error: AgentError,
) -> RuntimeExecutionStatus:
    return RuntimeExecutionStatus.create(
        connection=connection,
        execution_id=execution_id,
        status="status_error",
        errors=(error,),
    )

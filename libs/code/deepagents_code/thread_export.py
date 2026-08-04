"""Export persisted thread tool activity as an approval audit trail.

Client HITL writes persist the decision but not whether the client obtained it
from a human dialog or a local allow-list. Those records deliberately use the
broader ``client`` source instead of inventing manual provenance.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict, cast

if TYPE_CHECKING:
    from pathlib import Path

    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

ThreadExportFormat = Literal["json", "jsonl", "text"]
ApprovalDecision = Literal["approve", "reject", "pending", "not-required", "unknown"]
ApprovalSource = Literal["auto", "client", "hook", "yolo", "none", "unknown"]


class ToolAuditEvent(TypedDict):
    """One persisted tool call and its matching result and approval decision."""

    schema_version: int
    thread_id: str
    ts: str | None
    tool_call_id: str | None
    tool: str
    args: dict[str, object]
    result: object | None
    status: str | None
    approval: ApprovalDecision
    approval_source: ApprovalSource
    approval_reason: str | None
    checkpoint_id: str
    result_checkpoint_id: str | None
    original_args: NotRequired[dict[str, object]]


class _AuditState(TypedDict):
    """Mutable construction state omitted from the exported schema."""

    event: ToolAuditEvent
    interrupt_matched: bool
    match_args: dict[str, object]
    original_match_args: NotRequired[dict[str, object]]


class _PersistedCheckpoint(TypedDict):
    """One decoded root checkpoint and its ordered pending writes."""

    checkpoint_id: str
    checkpoint: object
    metadata: dict[str, object]
    writes: list[tuple[str, str, object]]


def _checkpoint_timestamp(checkpoint: _PersistedCheckpoint) -> str | None:
    payload = checkpoint["checkpoint"]
    value = payload.get("ts") if isinstance(payload, Mapping) else None
    if isinstance(value, str):
        return value
    metadata_value = checkpoint["metadata"].get("updated_at")
    return metadata_value if isinstance(metadata_value, str) else None


def _decode_metadata(value: object, warnings: list[str]) -> dict[str, object]:
    if isinstance(value, bytes):
        try:
            value = value.decode("utf-8")
        except UnicodeDecodeError:
            warnings.append("Checkpoint metadata was not valid UTF-8.")
            return {}
    if not isinstance(value, str) or not value:
        return {}
    try:
        decoded = json.loads(value)
    except ValueError:
        warnings.append("Checkpoint metadata was not valid JSON.")
        return {}
    if not isinstance(decoded, dict):
        return {}
    return {str(key): item for key, item in decoded.items()}


def _decode_typed(
    serde: JsonPlusSerializer,
    type_name: object,
    value: object,
    *,
    description: str,
    warnings: list[str],
) -> object | None:
    if not isinstance(type_name, str) or value is None:
        warnings.append(f"Skipped {description} without a typed payload.")
        return None
    if isinstance(value, memoryview):
        value = value.tobytes()
    if isinstance(value, bytearray):
        value = bytes(value)
    if not isinstance(value, bytes):
        warnings.append(f"Skipped {description} with a non-bytes payload.")
        return None
    try:
        return serde.loads_typed((type_name, value))
    except Exception as exc:  # noqa: BLE001  # One corrupt local row is recoverable.
        warnings.append(f"Skipped undecodable {description}: {exc}")
        return None


def _connect_read_only(path: Path) -> sqlite3.Connection:
    """Open an existing session database without permitting writes.

    Returns:
        A row-oriented SQLite connection opened with ``mode=ro``.
    """
    resolved = path.expanduser().resolve()
    connection = sqlite3.connect(f"{resolved.as_uri()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def _load_persisted_checkpoints(
    thread_id: str,
) -> tuple[bool, list[_PersistedCheckpoint], list[str]]:
    """Decode one root thread from SQLite through a read-only connection.

    Returns:
        Thread existence, decoded checkpoints, and recoverable decode warnings.

    Raises:
        ValueError: If the file is not a supported sessions database.
    """
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    from deepagents_code.sessions import get_db_path

    path = get_db_path()
    if not path.is_file():
        return False, [], []

    warnings: list[str] = []
    serde = JsonPlusSerializer()
    with _connect_read_only(path) as connection:
        tables = {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        missing = {"checkpoints", "writes"} - tables
        if missing:
            names = ", ".join(sorted(missing))
            msg = f"Unsupported sessions database; missing tables: {names}"
            raise ValueError(msg)

        rows = connection.execute(
            "SELECT checkpoint_id, type, checkpoint, metadata "
            "FROM checkpoints WHERE thread_id = ? AND checkpoint_ns = '' "
            "ORDER BY checkpoint_id ASC",
            (thread_id,),
        ).fetchall()
        if not rows:
            return False, [], warnings

        checkpoints: list[_PersistedCheckpoint] = []
        by_id: dict[str, _PersistedCheckpoint] = {}
        for row in rows:
            checkpoint_id = str(row["checkpoint_id"])
            payload = _decode_typed(
                serde,
                row["type"],
                row["checkpoint"],
                description=f"checkpoint {checkpoint_id}",
                warnings=warnings,
            )
            checkpoint = _PersistedCheckpoint(
                checkpoint_id=checkpoint_id,
                checkpoint=payload if payload is not None else {},
                metadata=_decode_metadata(row["metadata"], warnings),
                writes=[],
            )
            checkpoints.append(checkpoint)
            by_id[checkpoint_id] = checkpoint

        write_rows = connection.execute(
            "SELECT checkpoint_id, task_id, idx, channel, type, value "
            "FROM writes WHERE thread_id = ? AND checkpoint_ns = '' "
            "ORDER BY checkpoint_id ASC, task_id ASC, idx ASC",
            (thread_id,),
        ).fetchall()
        for row in write_rows:
            checkpoint_id = str(row["checkpoint_id"])
            checkpoint = by_id.get(checkpoint_id)
            if checkpoint is None:
                warnings.append(
                    f"Skipped write for missing checkpoint {checkpoint_id}."
                )
                continue
            task_id = str(row["task_id"])
            channel = str(row["channel"])
            value = _decode_typed(
                serde,
                row["type"],
                row["value"],
                description=(
                    f"write {checkpoint_id}/{task_id}/{row['idx']} on {channel}"
                ),
                warnings=warnings,
            )
            if value is not None:
                checkpoint["writes"].append((task_id, channel, value))

    return True, checkpoints, warnings


def _message_role(message: object) -> str:
    if isinstance(message, Mapping):
        raw = message.get("role") or message.get("type") or ""
    else:
        raw = getattr(message, "type", "")
    return str(raw)


def _message_value(message: object, name: str) -> object:
    if isinstance(message, Mapping):
        return message.get(name)
    return getattr(message, name, None)


def _tool_call_args(value: object) -> dict[str, object]:
    if not isinstance(value, Mapping):
        return {}
    return {str(key): item for key, item in value.items()}


def _redact_value(value: object) -> object:
    from deepagents_code.hooks.transcript import redact_transcript_value

    return redact_transcript_value(value)


def _redact_args(value: Mapping[str, object]) -> dict[str, object]:
    redacted = _redact_value(dict(value))
    if not isinstance(redacted, dict):
        return {}
    return {str(key): item for key, item in redacted.items()}


def _redact_reason(value: object) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    redacted = _redact_value(value)
    return redacted if isinstance(redacted, str) else None


def _tool_calls(message: object) -> list[Mapping[str, object]]:
    if _message_role(message) not in {"ai", "assistant"}:
        return []
    raw = _message_value(message, "tool_calls")
    if not isinstance(raw, list):
        return []
    return [
        cast("Mapping[str, object]", item) for item in raw if isinstance(item, Mapping)
    ]


def _reduce_messages(messages: list[object], delta: object) -> list[object]:
    from langgraph.graph.message import add_messages
    from langgraph.types import Overwrite

    if isinstance(delta, Overwrite):
        return list(delta.value) if isinstance(delta.value, list) else []
    # LangGraph's overload excludes the runtime `Overwrite`/decoded-object shape
    # accepted by the reducer; session replay already relies on this behavior.
    return cast(
        "list[object]",
        add_messages(messages, delta),  # ty: ignore[invalid-argument-type]
    )


def _record_message_state(
    messages: list[object],
    states: dict[str, _AuditState],
    order: list[str],
    *,
    thread_id: str,
    checkpoint_id: str,
    timestamp: str | None,
) -> list[str]:
    """Record tool calls/results visible after one messages-channel reduction.

    Returns:
        Internal event keys first observed in this checkpoint.
    """
    checkpoint_keys: list[str] = []
    for message_index, message in enumerate(messages):
        for call_index, call in enumerate(_tool_calls(message)):
            raw_id = call.get("id")
            tool_call_id = str(raw_id) if raw_id else None
            key = tool_call_id or f"{checkpoint_id}:{message_index}:{call_index}"
            name = str(call.get("name") or "unknown")
            args = _tool_call_args(call.get("args"))
            existing = states.get(key)
            if existing is None:
                event = ToolAuditEvent(
                    schema_version=1,
                    thread_id=thread_id,
                    ts=timestamp,
                    tool_call_id=tool_call_id,
                    tool=name,
                    args=_redact_args(args),
                    result=None,
                    status=None,
                    approval="unknown",
                    approval_source="unknown",
                    approval_reason=None,
                    checkpoint_id=checkpoint_id,
                    result_checkpoint_id=None,
                )
                states[key] = _AuditState(
                    event=event,
                    interrupt_matched=False,
                    match_args=args,
                )
                order.append(key)
                checkpoint_keys.append(key)
            else:
                event = existing["event"]
                if existing["match_args"] != args:
                    event.setdefault("original_args", event["args"])
                    existing.setdefault("original_match_args", existing["match_args"])
                    existing["match_args"] = args
                    event["args"] = _redact_args(args)
                event["tool"] = name

        if _message_role(message) not in {"tool", "ToolMessage"}:
            continue
        raw_tool_call_id = _message_value(message, "tool_call_id")
        if not raw_tool_call_id:
            continue
        tool_call_id = str(raw_tool_call_id)
        state = states.get(tool_call_id)
        if state is None:
            continue
        event = state["event"]
        result = _message_value(message, "content")
        redacted_result = _redact_value(result)
        raw_status = _message_value(message, "status")
        status = str(raw_status) if raw_status else None
        if (
            event["result_checkpoint_id"] is None
            or event["result"] != redacted_result
            or event["status"] != status
        ):
            event["result"] = redacted_result
            event["status"] = status
            event["result_checkpoint_id"] = checkpoint_id
    return checkpoint_keys


def _set_approval(
    state: _AuditState,
    decision: ApprovalDecision,
    source: ApprovalSource,
    *,
    reason: str | None = None,
) -> None:
    event = state["event"]
    event["approval"] = decision
    event["approval_source"] = source
    event["approval_reason"] = reason


def _apply_auto_plan(
    value: object,
    states: dict[str, _AuditState],
    checkpoint_keys: Sequence[str],
) -> None:
    if not isinstance(value, Mapping):
        return
    mode = value.get("mode_at_proposal")
    raw_gated = value.get("manual_gated_ids")
    gated = {str(item) for item in raw_gated} if isinstance(raw_gated, list) else set()
    raw_decisions = value.get("decisions")
    decisions = raw_decisions if isinstance(raw_decisions, list) else []

    for key in checkpoint_keys:
        state = states[key]
        tool_call_id = state["event"]["tool_call_id"]
        if tool_call_id is not None and tool_call_id not in gated:
            _set_approval(state, "not-required", "none")

    if mode == "yolo":
        for tool_call_id in gated:
            if state := states.get(tool_call_id):
                _set_approval(state, "approve", "yolo")
        return

    if mode == "manual":
        for tool_call_id in gated:
            if state := states.get(tool_call_id):
                _set_approval(state, "pending", "client")
        return

    if mode != "auto":
        return
    for raw_decision in decisions:
        if not isinstance(raw_decision, Mapping):
            continue
        tool_call_id = raw_decision.get("tool_call_id")
        if not isinstance(tool_call_id, str) or not (state := states.get(tool_call_id)):
            continue
        disposition = raw_decision.get("disposition")
        reason = _redact_reason(raw_decision.get("reason"))
        if disposition in {"deterministic_allow", "classifier_allow"}:
            _set_approval(state, "approve", "auto", reason=reason)
        elif disposition == "policy_deny":
            _set_approval(state, "reject", "auto", reason=reason)
        elif disposition in {"classifier_unavailable", "require_human"}:
            _set_approval(state, "pending", "client", reason=reason)


def _apply_hook_outcomes(value: object, states: dict[str, _AuditState]) -> None:
    if not isinstance(value, Mapping):
        return
    for raw_id, raw_outcome in value.items():
        tool_call_id = str(raw_id)
        state = states.get(tool_call_id)
        if (
            state is None
            or state["interrupt_matched"]
            or not isinstance(raw_outcome, Mapping)
        ):
            continue
        behavior = raw_outcome.get("behavior")
        reason = _redact_reason(raw_outcome.get("reason"))
        if behavior == "allow":
            _set_approval(state, "approve", "hook", reason=reason)
        elif behavior == "deny":
            _set_approval(state, "reject", "hook", reason=reason)


def _interrupt_values(value: object) -> list[object]:
    if isinstance(value, (list, tuple)):
        return [getattr(item, "value", item) for item in value]
    return [getattr(value, "value", value)]


def _resume_values(value: object) -> list[object]:
    return list(value) if isinstance(value, list) else [value]


def _match_action(
    request: Mapping[str, object],
    states: dict[str, _AuditState],
    order: Sequence[str],
    checkpoint_keys: Sequence[str],
) -> _AuditState | None:
    name = str(request.get("name") or "")
    args = _tool_call_args(request.get("args"))
    candidates: list[_AuditState] = []
    local_keys = [key for key in checkpoint_keys if key in states]
    fallback_keys = [key for key in reversed(order) if key not in local_keys]
    for key in [*local_keys, *fallback_keys]:
        state = states[key]
        event = state["event"]
        if state["interrupt_matched"] or event["tool"] != name:
            continue
        candidates.append(state)
        compare_args = state.get("original_match_args", state["match_args"])
        if compare_args == args:
            return state
    return candidates[0] if candidates else None


def _apply_interrupt_group(
    interrupts: Sequence[object],
    resumes: Sequence[object],
    states: dict[str, _AuditState],
    order: Sequence[str],
    checkpoint_keys: Sequence[str],
) -> None:
    for index, raw_interrupt in enumerate(interrupts):
        if not isinstance(raw_interrupt, Mapping):
            continue
        raw_requests = raw_interrupt.get("action_requests")
        if not isinstance(raw_requests, list):
            continue
        resume = resumes[index] if index < len(resumes) else None
        raw_decisions = resume.get("decisions") if isinstance(resume, Mapping) else None
        decisions = raw_decisions if isinstance(raw_decisions, list) else []
        for request_index, raw_request in enumerate(raw_requests):
            if not isinstance(raw_request, Mapping):
                continue
            state = _match_action(
                cast("Mapping[str, object]", raw_request),
                states,
                order,
                checkpoint_keys,
            )
            if state is None:
                continue
            state["interrupt_matched"] = True
            if request_index >= len(decisions) or not isinstance(
                decisions[request_index], Mapping
            ):
                _set_approval(state, "pending", "client")
                continue
            decision = cast("Mapping[str, object]", decisions[request_index])
            decision_type = decision.get("type")
            reason = _redact_reason(decision.get("message"))
            if decision_type in {"approve", "edit"}:
                _set_approval(state, "approve", "client", reason=reason)
                edited = decision.get("edited_action")
                if isinstance(edited, Mapping):
                    edited_args = _tool_call_args(edited.get("args"))
                    event = state["event"]
                    if edited_args and edited_args != state["match_args"]:
                        event.setdefault("original_args", event["args"])
                        state.setdefault("original_match_args", state["match_args"])
                        state["match_args"] = edited_args
                        event["args"] = _redact_args(edited_args)
            elif decision_type == "reject":
                _set_approval(state, "reject", "client", reason=reason)
            else:
                _set_approval(state, "unknown", "client")


def _checkpoint_channel(checkpoint: object, channel: str) -> object | None:
    if not isinstance(checkpoint, Mapping):
        return None
    channel_values = checkpoint.get("channel_values")
    if not isinstance(channel_values, Mapping):
        return None
    return channel_values.get(channel)


def _build_thread_audit(
    thread_id: str,
) -> tuple[bool, list[ToolAuditEvent], list[str]]:
    from deepagents_code.sessions import _checkpoint_messages

    exists, checkpoints, warnings = _load_persisted_checkpoints(thread_id)
    if not exists:
        return False, [], warnings

    states: dict[str, _AuditState] = {}
    order: list[str] = []
    messages: list[object] = []
    for checkpoint in checkpoints:
        checkpoint_id = checkpoint["checkpoint_id"]
        timestamp = _checkpoint_timestamp(checkpoint)
        writes = checkpoint["writes"]
        checkpoint_keys: list[str] = []

        snapshot = _checkpoint_messages(checkpoint["checkpoint"])
        if snapshot is not None:
            messages = list(snapshot)
            checkpoint_keys.extend(
                _record_message_state(
                    messages,
                    states,
                    order,
                    thread_id=thread_id,
                    checkpoint_id=checkpoint_id,
                    timestamp=timestamp,
                )
            )

        for _task_id, channel, value in writes:
            if channel != "messages":
                continue
            try:
                messages = _reduce_messages(messages, value)
            except Exception as exc:  # noqa: BLE001  # A corrupt row is recoverable.
                warnings.append(
                    f"Skipped invalid messages write in checkpoint "
                    f"{checkpoint_id}: {exc}"
                )
                continue
            checkpoint_keys.extend(
                _record_message_state(
                    messages,
                    states,
                    order,
                    thread_id=thread_id,
                    checkpoint_id=checkpoint_id,
                    timestamp=timestamp,
                )
            )

        snapshot_plan = _checkpoint_channel(
            checkpoint["checkpoint"], "_auto_decision_plan"
        )
        if snapshot_plan is not None:
            _apply_auto_plan(snapshot_plan, states, checkpoint_keys)
        for _task_id, channel, value in writes:
            if channel == "_auto_decision_plan":
                _apply_auto_plan(value, states, checkpoint_keys)

        snapshot_hooks = _checkpoint_channel(
            checkpoint["checkpoint"], "_hooks_pre_tool_outcomes"
        )
        if snapshot_hooks is not None:
            _apply_hook_outcomes(snapshot_hooks, states)
        for _task_id, channel, value in writes:
            if channel == "_hooks_pre_tool_outcomes":
                _apply_hook_outcomes(value, states)

        by_task: dict[str, dict[str, object]] = {}
        for task_id, channel, value in writes:
            if channel in {"__interrupt__", "__resume__"}:
                by_task.setdefault(task_id, {})[channel] = value
        for group in by_task.values():
            raw_interrupts = group.get("__interrupt__")
            if raw_interrupts is None:
                continue
            raw_resumes = group.get("__resume__")
            _apply_interrupt_group(
                _interrupt_values(raw_interrupts),
                _resume_values(raw_resumes) if raw_resumes is not None else [],
                states,
                order,
                checkpoint_keys,
            )

    return True, [states[key]["event"] for key in order], warnings


async def load_thread_audit(
    thread_id: str,
) -> tuple[bool, list[ToolAuditEvent], list[str]]:
    """Load persisted tool-call events for one thread.

    Args:
        thread_id: Exact thread identifier.

    Returns:
        Thread existence, ordered audit events, and recoverable decode warnings.
    """
    return await asyncio.to_thread(_build_thread_audit, thread_id)


def _write_jsonl(events: Sequence[ToolAuditEvent]) -> None:
    for event in events:
        sys.stdout.write(json.dumps(event, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _write_json(thread_id: str, events: Sequence[ToolAuditEvent]) -> None:
    from deepagents_code.output import write_json

    write_json(
        "threads export",
        {"thread_id": thread_id, "events": list(events)},
    )


def _text_preview(value: object, *, limit: int = 4000) -> str:
    rendered = (
        value
        if isinstance(value, str)
        else json.dumps(value, ensure_ascii=False, default=str)
    )
    return rendered if len(rendered) <= limit else f"{rendered[:limit]}…"


def _write_text(thread_id: str, events: Sequence[ToolAuditEvent]) -> None:
    from rich.text import Text

    from deepagents_code.config import console

    if not events:
        console.print(f"No tool calls found for thread {thread_id}.", highlight=False)
        return
    for event in events:
        header = Text()
        header.append(event["ts"] or "unknown time", style="dim")
        header.append(f"  {event['tool']}", style="bold")
        header.append(
            f"  [{event['approval_source']}:{event['approval']}]", style="cyan"
        )
        console.print(header)
        console.print(Text(f"  args: {_text_preview(event['args'])}"))
        if event["result"] is not None:
            console.print(Text(f"  result: {_text_preview(event['result'])}"))
        if event["approval_reason"]:
            console.print(Text(f"  approval reason: {event['approval_reason']}"))
        console.print()


async def export_thread_command(
    thread_id: str, *, export_format: ThreadExportFormat = "jsonl"
) -> bool:
    """Export one thread's tool-call and approval history.

    Args:
        thread_id: Exact thread identifier.
        export_format: Output format: JSON envelope, JSONL, or text.

    Returns:
        `True` when the thread exists, otherwise `False`.
    """
    exists, events, warnings = await load_thread_audit(thread_id)
    for warning in warnings:
        print(f"Warning: {warning}", file=sys.stderr)  # noqa: T201
    if not exists:
        print(f"Thread {thread_id!r} not found.", file=sys.stderr)  # noqa: T201
        return False
    if export_format == "json":
        _write_json(thread_id, events)
    elif export_format == "text":
        _write_text(thread_id, events)
    else:
        _write_jsonl(events)
    return True

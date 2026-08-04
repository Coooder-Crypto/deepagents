"""Tests for persisted thread tool-call audit export."""

from __future__ import annotations

import asyncio
import io
import json
import sqlite3
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.base import Checkpoint
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Interrupt
from rich.console import Console

from deepagents_code.thread_export import (
    ToolAuditEvent,
    _connect_read_only,
    export_thread_command,
    load_thread_audit,
)

if TYPE_CHECKING:
    from pathlib import Path

    from langchain_core.runnables import RunnableConfig

_THREAD_ID = "thread-audit"


def _checkpoint(checkpoint_id: str) -> Checkpoint:
    return Checkpoint(
        v=4,
        id=checkpoint_id,
        ts=f"2026-08-02T00:00:0{checkpoint_id[-1]}Z",
        channel_values={},
        channel_versions={},
        versions_seen={},
        updated_channels=[],
    )


def _auto_plan(
    tool_call_id: str,
    *,
    mode: str = "auto",
    disposition: str = "classifier_allow",
    reason: str = "",
) -> dict[str, object]:
    decisions: list[dict[str, object]] = []
    if mode == "auto":
        decisions.append(
            {
                "tool_call_id": tool_call_id,
                "disposition": disposition,
                "category": "other_policy",
                "reason": reason,
                "path": "classifier",
            }
        )
    return {
        "batch_id": "batch",
        "thread_key": _THREAD_ID,
        "mode_at_proposal": mode,
        "phase": "planned",
        "manual_gated_ids": [tool_call_id],
        "decisions": decisions,
        "pending_result_ids": [],
        "processed_result_ids": [],
        "counters_applied": False,
        "fallback_reason": None,
    }


async def _seed_thread(
    db_path: Path,
    *,
    plan: dict[str, object] | None,
    interrupt_decision: dict[str, object] | None = None,
    hook_outcome: dict[str, object] | None = None,
    command: str = "echo hello",
    result: str = "hello",
) -> None:
    call = {
        "name": "execute",
        "args": {"command": command},
        "id": "call-1",
        "type": "tool_call",
    }
    config: RunnableConfig = {
        "configurable": {"thread_id": _THREAD_ID, "checkpoint_ns": ""}
    }
    async with AsyncSqliteSaver.from_conn_string(str(db_path)) as saver:
        first = await saver.aput(config, _checkpoint("0001"), {}, {})
        model_writes: list[tuple[str, object]] = [
            ("messages", [AIMessage(content="", tool_calls=[call])])
        ]
        if plan is not None:
            model_writes.append(("_auto_decision_plan", plan))
        if hook_outcome is not None:
            model_writes.append(("_hooks_pre_tool_outcomes", hook_outcome))
        await saver.aput_writes(first, model_writes, "model-task")

        if interrupt_decision is not None:
            request = {
                "action_requests": [{"name": "execute", "args": {"command": command}}],
                "review_configs": [],
            }
            await saver.aput_writes(
                first,
                [
                    ("__interrupt__", [Interrupt(value=request, id="interrupt-1")]),
                    ("__resume__", [{"decisions": [interrupt_decision]}]),
                ],
                "approval-task",
            )

        second = await saver.aput(first, _checkpoint("0002"), {}, {})
        await saver.aput_writes(
            second,
            [
                (
                    "messages",
                    [
                        ToolMessage(
                            content=result,
                            tool_call_id="call-1",
                            status="success",
                        )
                    ],
                )
            ],
            "tool-task",
        )


async def _load(
    db_path: Path,
) -> tuple[bool, list[ToolAuditEvent], list[str]]:
    with patch("deepagents_code.sessions.get_db_path", return_value=db_path):
        return await load_thread_audit(_THREAD_ID)


def test_auto_approval_and_result_are_exported(tmp_path: Path) -> None:
    """Classifier approvals retain provenance and pair with tool results."""
    db_path = tmp_path / "sessions.db"
    asyncio.run(_seed_thread(db_path, plan=_auto_plan("call-1")))

    exists, events, warnings = asyncio.run(_load(db_path))

    assert exists is True
    assert warnings == []
    assert len(events) == 1
    assert events[0]["tool"] == "execute"
    assert events[0]["args"] == {"command": "echo hello"}
    assert events[0]["result"] == "hello"
    assert events[0]["status"] == "success"
    assert events[0]["approval"] == "approve"
    assert events[0]["approval_source"] == "auto"
    assert events[0]["checkpoint_id"] == "0001"
    assert events[0]["result_checkpoint_id"] == "0002"


def test_inline_snapshot_is_used_when_message_writes_are_unavailable(
    tmp_path: Path,
) -> None:
    """A materialized messages snapshot remains exportable after write pruning."""
    db_path = tmp_path / "sessions.db"
    call = {
        "name": "execute",
        "args": {"command": "pwd"},
        "id": "snapshot-call",
        "type": "tool_call",
    }

    async def seed_snapshot() -> None:
        config: RunnableConfig = {
            "configurable": {"thread_id": _THREAD_ID, "checkpoint_ns": ""}
        }
        checkpoint = _checkpoint("0001")
        checkpoint["channel_values"] = {
            "messages": [
                AIMessage(content="", tool_calls=[call]),
                ToolMessage(content="/tmp", tool_call_id="snapshot-call"),
            ]
        }
        async with AsyncSqliteSaver.from_conn_string(str(db_path)) as saver:
            await saver.aput(config, checkpoint, {}, {})

    asyncio.run(seed_snapshot())

    _exists, events, _warnings = asyncio.run(_load(db_path))

    assert events[0]["tool_call_id"] == "snapshot-call"
    assert events[0]["result"] == "/tmp"
    assert events[0]["result_checkpoint_id"] == "0001"


def test_client_rejection_overrides_pending_manual_plan(tmp_path: Path) -> None:
    """Persisted HITL decisions override the plan's pending state."""
    db_path = tmp_path / "sessions.db"
    asyncio.run(
        _seed_thread(
            db_path,
            plan=_auto_plan("call-1", mode="manual"),
            interrupt_decision={"type": "reject", "message": "not allowed"},
        )
    )

    _exists, events, _warnings = asyncio.run(_load(db_path))

    assert events[0]["approval"] == "reject"
    assert events[0]["approval_source"] == "client"
    assert events[0]["approval_reason"] == "not allowed"


def test_yolo_and_hook_provenance(tmp_path: Path) -> None:
    """Checkpointed YOLO and hook outcomes remain distinguishable."""
    yolo_db = tmp_path / "yolo.db"
    asyncio.run(_seed_thread(yolo_db, plan=_auto_plan("call-1", mode="yolo")))
    _exists, yolo_events, _warnings = asyncio.run(_load(yolo_db))
    assert yolo_events[0]["approval"] == "approve"
    assert yolo_events[0]["approval_source"] == "yolo"

    hook_db = tmp_path / "hook.db"
    asyncio.run(
        _seed_thread(
            hook_db,
            plan=_auto_plan("call-1", mode="manual"),
            hook_outcome={
                "call-1": {
                    "behavior": "deny",
                    "reason": "blocked by policy",
                    "context": [],
                }
            },
        )
    )
    _exists, hook_events, _warnings = asyncio.run(_load(hook_db))
    assert hook_events[0]["approval"] == "reject"
    assert hook_events[0]["approval_source"] == "hook"
    assert hook_events[0]["approval_reason"] == "blocked by policy"


def test_jsonl_command_emits_one_object_per_tool_call(tmp_path: Path) -> None:
    """Default command output is unwrapped newline-delimited JSON."""
    db_path = tmp_path / "sessions.db"
    asyncio.run(_seed_thread(db_path, plan=_auto_plan("call-1")))
    output = io.StringIO()

    with (
        patch("deepagents_code.sessions.get_db_path", return_value=db_path),
        patch("sys.stdout", output),
    ):
        succeeded = asyncio.run(export_thread_command(_THREAD_ID))

    assert succeeded is True
    lines = output.getvalue().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["tool_call_id"] == "call-1"


def test_text_command_handles_threads_without_tool_calls(tmp_path: Path) -> None:
    """Text output explains an existing thread with no tool activity."""
    db_path = tmp_path / "sessions.db"

    async def seed_empty() -> None:
        config: RunnableConfig = {
            "configurable": {"thread_id": _THREAD_ID, "checkpoint_ns": ""}
        }
        async with AsyncSqliteSaver.from_conn_string(str(db_path)) as saver:
            await saver.aput(config, _checkpoint("0001"), {}, {})

    asyncio.run(seed_empty())
    output = io.StringIO()
    with (
        patch("deepagents_code.sessions.get_db_path", return_value=db_path),
        patch("deepagents_code.config.console", Console(file=output)),
    ):
        succeeded = asyncio.run(export_thread_command(_THREAD_ID, export_format="text"))

    assert succeeded is True
    assert "No tool calls found" in output.getvalue()


def test_missing_thread_returns_failure(tmp_path: Path) -> None:
    """A missing thread is reported without producing an audit stream."""
    db_path = tmp_path / "sessions.db"
    error = io.StringIO()
    with (
        patch("deepagents_code.sessions.get_db_path", return_value=db_path),
        patch("sys.stderr", error),
    ):
        succeeded = asyncio.run(export_thread_command("missing"))

    assert succeeded is False
    assert "not found" in error.getvalue()


def test_json_command_uses_standard_envelope(tmp_path: Path) -> None:
    """The inherited --json mode follows the common command envelope."""
    db_path = tmp_path / "sessions.db"
    asyncio.run(_seed_thread(db_path, plan=_auto_plan("call-1")))
    output = io.StringIO()

    with (
        patch("deepagents_code.sessions.get_db_path", return_value=db_path),
        patch("sys.stdout", output),
    ):
        succeeded = asyncio.run(export_thread_command(_THREAD_ID, export_format="json"))

    assert succeeded is True
    payload = json.loads(output.getvalue())
    assert payload["schema_version"] == 1
    assert payload["command"] == "threads export"
    assert payload["data"]["thread_id"] == _THREAD_ID
    assert payload["data"]["events"][0]["tool_call_id"] == "call-1"


def test_export_redacts_tool_arguments_results_and_reasons(tmp_path: Path) -> None:
    """Audit output does not bypass the transcript secret policy."""
    db_path = tmp_path / "sessions.db"
    secret = "sk-ant-example-secret-value"
    plan = _auto_plan("call-1", reason=f"token={secret}")
    asyncio.run(
        _seed_thread(
            db_path,
            plan=plan,
            command=f"curl https://example.test/path?token={secret}",
            result=f"OPENAI_API_KEY={secret}",
        )
    )

    _exists, events, _warnings = asyncio.run(_load(db_path))

    rendered = json.dumps(events[0], ensure_ascii=False)
    assert secret not in rendered
    assert "[redacted]" in rendered


def test_database_connection_is_enforced_read_only(tmp_path: Path) -> None:
    """The export path cannot mutate the checkpoint database."""
    db_path = tmp_path / "sessions.db"
    asyncio.run(_seed_thread(db_path, plan=_auto_plan("call-1")))

    with (
        _connect_read_only(db_path) as connection,
        pytest.raises(sqlite3.OperationalError, match="readonly"),
    ):
        connection.execute("CREATE TABLE export_must_not_write (id INTEGER)")


def test_duplicate_batch_requests_keep_decision_order(tmp_path: Path) -> None:
    """Identical calls in one HITL batch retain their respective decisions."""
    db_path = tmp_path / "sessions.db"
    calls = [
        {
            "name": "execute",
            "args": {"command": "echo same"},
            "id": tool_call_id,
            "type": "tool_call",
        }
        for tool_call_id in ("call-a", "call-b")
    ]

    async def seed_batch() -> None:
        config: RunnableConfig = {
            "configurable": {"thread_id": _THREAD_ID, "checkpoint_ns": ""}
        }
        plan = _auto_plan("call-a", mode="manual")
        plan["manual_gated_ids"] = ["call-a", "call-b"]
        request = {
            "action_requests": [
                {"name": "execute", "args": {"command": "echo same"}},
                {"name": "execute", "args": {"command": "echo same"}},
            ],
            "review_configs": [],
        }
        resume = {
            "decisions": [
                {"type": "approve"},
                {"type": "reject", "message": "second call denied"},
            ]
        }
        async with AsyncSqliteSaver.from_conn_string(str(db_path)) as saver:
            first = await saver.aput(config, _checkpoint("0001"), {}, {})
            await saver.aput_writes(
                first,
                [
                    ("messages", [AIMessage(content="", tool_calls=calls)]),
                    ("_auto_decision_plan", plan),
                ],
                "model-task",
            )
            await saver.aput_writes(
                first,
                [
                    ("__interrupt__", [Interrupt(value=request, id="interrupt-1")]),
                    ("__resume__", [resume]),
                ],
                "approval-task",
            )

    asyncio.run(seed_batch())
    _exists, events, _warnings = asyncio.run(_load(db_path))

    assert [event["tool_call_id"] for event in events] == ["call-a", "call-b"]
    assert [event["approval"] for event in events] == ["approve", "reject"]


def test_corrupt_write_is_reported_without_mutating_database(tmp_path: Path) -> None:
    """A bad row is skipped and surfaced as a warning."""
    db_path = tmp_path / "sessions.db"
    asyncio.run(_seed_thread(db_path, plan=_auto_plan("call-1")))
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            "UPDATE writes SET value = ? WHERE channel = 'messages'",
            (b"not-msgpack",),
        )

    exists, events, warnings = asyncio.run(_load(db_path))

    assert exists is True
    assert events == []
    assert any("Skipped invalid messages write" in warning for warning in warnings)

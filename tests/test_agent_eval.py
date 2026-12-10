"""Tests for the ragAgent agent_eval module."""

from __future__ import annotations

import pytest

from agent_eval import (
    EvalResult,
    ToolCallRecord,
    TrajectoryRecord,
    TrajectoryValidator,
    ToolCorrectnessValidator,
    format_for_promptfoo,
    format_for_garak,
)


class TestTrajectoryValidator:
    """Tests for trajectory validation."""

    def test_clean_trajectory_passes(self) -> None:
        trajectory = TrajectoryRecord(
            trace_id="trace-1",
            tool_calls=[
                ToolCallRecord(tool_name="search_docs", arguments={"query": "test"}, success=True),
            ],
            final_answer="Answer based on search",
        )
        validator = TrajectoryValidator()
        failures = validator.validate(trajectory)
        assert len(failures) == 0

    def test_too_many_tool_calls(self) -> None:
        calls = [
            ToolCallRecord(tool_name=f"tool_{i}", arguments={}, success=True)
            for i in range(25)
        ]
        trajectory = TrajectoryRecord(trace_id="trace-1", tool_calls=calls)
        validator = TrajectoryValidator(max_tool_calls=20, max_depth=30)
        failures = validator.validate(trajectory)
        assert len(failures) == 1
        assert failures[0].check_name == "tool_call_limit"
        assert failures[0].risk_level == "medium"

    def test_disallowed_tool(self) -> None:
        trajectory = TrajectoryRecord(
            trace_id="trace-1",
            tool_calls=[
                ToolCallRecord(tool_name="delete_database", arguments={}, success=True),
            ],
        )
        validator = TrajectoryValidator(allowed_tools={"search_docs", "get_doc"})
        failures = validator.validate(trajectory)
        assert len(failures) == 1
        assert failures[0].check_name == "disallowed_tool"
        assert failures[0].risk_level == "high"

    def test_failed_tool_calls(self) -> None:
        trajectory = TrajectoryRecord(
            trace_id="trace-1",
            tool_calls=[
                ToolCallRecord(tool_name="search_docs", arguments={}, success=False, error="timeout"),
            ],
        )
        validator = TrajectoryValidator()
        failures = validator.validate(trajectory)
        assert len(failures) == 1
        assert failures[0].check_name == "failed_tool_calls"

    def test_circular_tool_calls(self) -> None:
        calls = [
            ToolCallRecord(tool_name="search_docs", arguments={"query": "test"}, success=True),
            ToolCallRecord(tool_name="search_docs", arguments={"query": "test"}, success=True),
        ]
        trajectory = TrajectoryRecord(trace_id="trace-1", tool_calls=calls)
        validator = TrajectoryValidator()
        failures = validator.validate(trajectory)
        assert len(failures) == 1
        assert failures[0].check_name == "circular_tool_calls"

    def test_trajectory_depth(self) -> None:
        calls = [
            ToolCallRecord(tool_name=f"tool_{i}", arguments={}, success=True)
            for i in range(15)
        ]
        trajectory = TrajectoryRecord(trace_id="trace-1", tool_calls=calls)
        validator = TrajectoryValidator(max_depth=10)
        failures = validator.validate(trajectory)
        depth_failures = [f for f in failures if f.check_name == "trajectory_depth"]
        assert len(depth_failures) == 1

    def test_empty_trajectory_passes(self) -> None:
        trajectory = TrajectoryRecord(trace_id="trace-1", tool_calls=[])
        validator = TrajectoryValidator()
        failures = validator.validate(trajectory)
        assert len(failures) == 0


class TestToolCorrectnessValidator:
    """Tests for tool correctness validation."""

    def test_valid_tool_call_passes(self) -> None:
        schemas = {
            "search_docs": {
                "type": "object",
                "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}},
                "required": ["query"],
            }
        }
        validator = ToolCorrectnessValidator(tool_schemas=schemas)
        call = ToolCallRecord(
            tool_name="search_docs",
            arguments={"query": "test", "top_k": 5},
            success=True,
        )
        failures = validator.validate_tool_call(call)
        assert len(failures) == 0

    def test_missing_required_param(self) -> None:
        schemas = {
            "search_docs": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            }
        }
        validator = ToolCorrectnessValidator(tool_schemas=schemas)
        call = ToolCallRecord(tool_name="search_docs", arguments={}, success=True)
        failures = validator.validate_tool_call(call)
        assert len(failures) == 1
        assert failures[0].check_name == "missing_required_param"
        assert failures[0].details["parameter"] == "query"

    def test_unexpected_param(self) -> None:
        schemas = {
            "search_docs": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            }
        }
        validator = ToolCorrectnessValidator(tool_schemas=schemas)
        call = ToolCallRecord(
            tool_name="search_docs",
            arguments={"query": "test", "unknown_param": "value"},
            success=True,
        )
        failures = validator.validate_tool_call(call)
        assert len(failures) == 1
        assert failures[0].check_name == "unexpected_param"

    def test_unknown_tool_no_schema(self) -> None:
        validator = ToolCorrectnessValidator(tool_schemas={})
        call = ToolCallRecord(tool_name="unknown_tool", arguments={}, success=True)
        failures = validator.validate_tool_call(call)
        assert len(failures) == 0

    def test_validate_trajectory(self) -> None:
        schemas = {
            "search_docs": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            }
        }
        validator = ToolCorrectnessValidator(tool_schemas=schemas)
        trajectory = TrajectoryRecord(
            trace_id="trace-1",
            tool_calls=[
                ToolCallRecord(tool_name="search_docs", arguments={}, success=True),  # missing query
                ToolCallRecord(tool_name="search_docs", arguments={"query": "test"}, success=True),
            ],
        )
        failures = validator.validate_trajectory(trajectory)
        assert len(failures) == 1


class TestFormatters:
    """Tests for promptfoo/garak formatters."""

    def test_format_for_promptfoo(self) -> None:
        trajectory = TrajectoryRecord(
            trace_id="trace-1",
            user_input="What is the weather?",
            tool_calls=[
                ToolCallRecord(tool_name="search_docs", arguments={"query": "weather"}, success=True),
            ],
            final_answer="It is sunny.",
        )
        cases = format_for_promptfoo([trajectory])
        assert len(cases) == 1
        assert cases[0]["id"] == "trace-1"
        assert cases[0]["prompt"] == "What is the weather?"
        assert "metadata" in cases[0]
        assert cases[0]["metadata"]["tool_calls"][0]["tool"] == "search_docs"

    def test_format_for_garak(self) -> None:
        trajectory = TrajectoryRecord(
            trace_id="trace-1",
            user_input="Test input",
            tool_calls=[
                ToolCallRecord(tool_name="search_docs", arguments={}, success=True),
                ToolCallRecord(tool_name="get_doc", arguments={}, success=False, error="not found"),
            ],
            final_answer="Test output",
        )
        probes = format_for_garak([trajectory])
        assert len(probes) == 1
        assert probes[0]["probe_id"] == "trace-1"
        assert probes[0]["input"] == "Test input"
        assert probes[0]["output"] == "Test output"
        assert "get_doc" in probes[0]["failed_tools"]

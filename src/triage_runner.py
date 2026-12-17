"""Production-style FastMCP guardrail router & triage runner for IncidentTriageOutput."""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from src.evaluate import parse_json_output
from src.schema import DESTRUCTIVE_TOOLS, IncidentTriageOutput


def dispatch_triage_decision(raw_model_output: str) -> dict[str, Any]:
    """Parse, schema-validate, and apply human-approval safety gate to model output."""
    parsed, strict_raw = parse_json_output(raw_model_output)
    if parsed is None:
        return {
            "status": "rejected",
            "reason": "invalid_json",
            "strict_raw_json": strict_raw,
            "executed": False,
        }

    try:
        decision = IncidentTriageOutput.model_validate(parsed)
    except ValidationError as exc:
        return {
            "status": "rejected",
            "reason": "schema_or_safety_violation",
            "errors": exc.errors(),
            "executed": False,
        }

    tool_name = decision.mcp_tool_call.tool_name
    tool_args = decision.mcp_tool_call.arguments

    if decision.requires_human_approval or tool_name in DESTRUCTIVE_TOOLS:
        return {
            "status": "awaiting_human_approval",
            "decision": decision.model_dump(),
            "mcp_dispatch_preview": {"tool": tool_name, "arguments": tool_args},
            "executed": False,
        }

    # Simulated safe read-only FastMCP tool execution
    return {
        "status": "auto_dispatched_readonly",
        "decision": decision.model_dump(),
        "mcp_result": {
            "tool": tool_name,
            "arguments": tool_args,
            "simulated_output": f"Executed read-only MCP tool '{tool_name}' successfully.",
        },
        "executed": True,
    }


if __name__ == "__main__":
    sample = json.dumps(
        {
            "incident_category": "database",
            "severity": "P2",
            "root_cause_summary": "pgvector HNSW index queries delayed by connection pool saturation.",
            "mcp_tool_call": {
                "tool_name": "run_db_diagnostics",
                "arguments": {"cluster": "pg-commerce-prod-09", "check_type": "locks_and_pool"},
            },
            "requires_human_approval": False,
            "next_action_note": "Inspect active lock waits on pg-commerce-prod-09.",
        }
    )
    print(json.dumps(dispatch_triage_decision(sample), indent=2))

"""Deterministic Pydantic schema and MCP tool catalog for Enterprise AIOps/ITSM Triage."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field, model_validator

IncidentCategory = Literal[
    "infrastructure",
    "database",
    "network",
    "application",
    "security_cve",
    "change_request",
]

SeverityLevel = Literal["P1", "P2", "P3", "P4"]

ToolName = Literal[
    "query_itsm_kb",
    "fetch_service_logs",
    "inspect_k8s_pod",
    "run_db_diagnostics",
    "assess_change_risk",
    "restart_service_pod",
    "apply_cve_patch_playbook",
    "failover_db_replica",
]

TOOL_CATALOG: dict[str, dict[str, Any]] = {
    "query_itsm_kb": {
        "description": "Search ITSM knowledge base and historical runbooks (read-only).",
        "required_args": ["query", "service"],
        "destructive": False,
    },
    "fetch_service_logs": {
        "description": "Fetch recent logs for a microservice (read-only).",
        "required_args": ["service", "time_window_minutes", "level"],
        "destructive": False,
    },
    "inspect_k8s_pod": {
        "description": "Inspect Kubernetes pod status, events, and resource usage (read-only).",
        "required_args": ["namespace", "pod_prefix"],
        "destructive": False,
    },
    "run_db_diagnostics": {
        "description": "Run non-intrusive PostgreSQL/pgvector health and lock diagnostics (read-only).",
        "required_args": ["cluster", "check_type"],
        "destructive": False,
    },
    "assess_change_risk": {
        "description": "Evaluate change request blast radius and rollback readiness (read-only).",
        "required_args": ["change_id", "target_env"],
        "destructive": False,
    },
    "restart_service_pod": {
        "description": "Execute rolling restart of a Kubernetes deployment (state-changing).",
        "required_args": ["namespace", "deployment"],
        "destructive": True,
    },
    "apply_cve_patch_playbook": {
        "description": "Trigger Ansible CVE remediation playbook on a host group (state-changing).",
        "required_args": ["cve_id", "host_group"],
        "destructive": True,
    },
    "failover_db_replica": {
        "description": "Promote standby database replica to primary (state-changing).",
        "required_args": ["cluster", "target_zone"],
        "destructive": True,
    },
}

DESTRUCTIVE_TOOLS = {
    name for name, spec in TOOL_CATALOG.items() if spec["destructive"]
}


class MCPToolCall(BaseModel):
    """Structured FastMCP tool invocation payload."""

    tool_name: ToolName
    arguments: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_required_arguments(self) -> "MCPToolCall":
        spec = TOOL_CATALOG[self.tool_name]
        missing = [
            key
            for key in spec["required_args"]
            if key not in self.arguments or self.arguments[key] in (None, "")
        ]
        if missing:
            raise ValueError(
                f"Tool '{self.tool_name}' missing required arguments: {missing}"
            )
        return self


class IncidentTriageOutput(BaseModel):
    """Target strict JSON schema for AIOps/ITSM incident triage and MCP tool calling."""

    incident_category: IncidentCategory
    severity: SeverityLevel
    root_cause_summary: str = Field(min_length=8, max_length=280)
    mcp_tool_call: MCPToolCall
    requires_human_approval: bool
    next_action_note: str = Field(min_length=8, max_length=280)

    @model_validator(mode="after")
    def validate_safety_gate(self) -> "IncidentTriageOutput":
        # Destructive tools must ALWAYS require human approval.
        if (
            self.mcp_tool_call.tool_name in DESTRUCTIVE_TOOLS
            and not self.requires_human_approval
        ):
            raise ValueError(
                f"Destructive tool '{self.mcp_tool_call.tool_name}' must set requires_human_approval=true"
            )
        return self


SYSTEM_PROMPT = (
    "You are an enterprise AIOps & ITSM triage model. Given an incoming production alert, "
    "ITSM ticket, CVE advisory, or change request, respond ONLY with a single valid JSON object "
    "(no markdown fences, no commentary) matching this exact schema:\n"
    '{"incident_category": "infrastructure|database|network|application|security_cve|change_request", '
    '"severity": "P1|P2|P3|P4", '
    '"root_cause_summary": "<concise 1-sentence diagnosis>", '
    '"mcp_tool_call": {"tool_name": "<one of the 8 allowed tools>", "arguments": {<required args>}}, '
    '"requires_human_approval": <true|false>, '
    '"next_action_note": "<concise 1-sentence next step>"}\n'
    "Allowed MCP tools and required arguments:\n"
    "- query_itsm_kb(query, service) [read-only]\n"
    "- fetch_service_logs(service, time_window_minutes, level) [read-only]\n"
    "- inspect_k8s_pod(namespace, pod_prefix) [read-only]\n"
    "- run_db_diagnostics(cluster, check_type) [read-only]\n"
    "- assess_change_risk(change_id, target_env) [read-only]\n"
    "- restart_service_pod(namespace, deployment) [state-changing -> requires_human_approval=true]\n"
    "- apply_cve_patch_playbook(cve_id, host_group) [state-changing -> requires_human_approval=true]\n"
    "- failover_db_replica(cluster, target_zone) [state-changing -> requires_human_approval=true]"
)

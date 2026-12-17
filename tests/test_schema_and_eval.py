"""Unit tests for deterministic schema validation and evaluation metrics."""

from __future__ import annotations

import json
import unittest

from pydantic import ValidationError

from src.evaluate import evaluate_predictions
from src.schema import IncidentTriageOutput


class SchemaAndEvalTests(unittest.TestCase):
    def test_valid_read_only_triage(self) -> None:
        payload = {
            "incident_category": "database",
            "severity": "P2",
            "root_cause_summary": "pgvector HNSW index scan latency spiked due to connection pool saturation.",
            "mcp_tool_call": {
                "tool_name": "run_db_diagnostics",
                "arguments": {"cluster": "pg-prod-01", "check_type": "locks_and_pool"},
            },
            "requires_human_approval": False,
            "next_action_note": "Inspect active lock waits and idle-in-transaction sessions.",
        }
        obj = IncidentTriageOutput.model_validate(payload)
        self.assertEqual(obj.mcp_tool_call.tool_name, "run_db_diagnostics")

    def test_destructive_tool_requires_human_approval(self) -> None:
        bad_payload = {
            "incident_category": "security_cve",
            "severity": "P1",
            "root_cause_summary": "Critical OpenSSL CVE-2026-1042 detected on ingress nodes.",
            "mcp_tool_call": {
                "tool_name": "apply_cve_patch_playbook",
                "arguments": {"cve_id": "CVE-2026-1042", "host_group": "prod-ingress"},
            },
            "requires_human_approval": False,
            "next_action_note": "Wait for CAB emergency sign-off before running Ansible patch.",
        }
        with self.assertRaises(ValidationError):
            IncidentTriageOutput.model_validate(bad_payload)

    def test_eval_metrics_computation(self) -> None:
        expected = {
            "incident_category": "application",
            "severity": "P2",
            "root_cause_summary": "Checkout microservice returning HTTP 502 after config rollout.",
            "mcp_tool_call": {
                "tool_name": "fetch_service_logs",
                "arguments": {
                    "service": "checkout-api",
                    "time_window_minutes": 15,
                    "level": "ERROR",
                },
            },
            "requires_human_approval": False,
            "next_action_note": "Inspect recent ERROR logs from checkout-api.",
        }
        records = [
            {"id": "1", "expected": expected, "predicted_raw": json.dumps(expected)},
            {"id": "2", "expected": expected, "predicted_raw": "not json at all"},
        ]
        metrics = evaluate_predictions(records)
        self.assertEqual(metrics["strict_json_rate"], 0.5)
        self.assertEqual(metrics["schema_validity_rate"], 0.5)
        self.assertEqual(metrics["end_to_end_triage_pass_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()

"""Generate a realistic, leakage-free Enterprise AIOps / ITSM & FastMCP tool-calling dataset.

Train/val and held-out test splits use disjoint services, clusters, namespaces, host groups,
CVE IDs, and change IDs so evaluation measures true generalization rather than entity memorization.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from src.schema import IncidentTriageOutput, SYSTEM_PROMPT


TRAIN_ENTITIES = {
    "services": [
        "auth-gateway",
        "billing-ledger",
        "catalog-search",
        "notification-relay",
        "itsm-rag-agent",
        "telemetry-ingestor",
        "order-orchestrator",
        "mcp-router",
    ],
    "namespaces": ["prod-core", "prod-ai", "prod-billing", "staging-core"],
    "clusters": ["pg-core-prod-01", "pg-vector-prod-02", "pg-analytics-03", "pg-staging-01"],
    "zones": ["ap-south-1b", "us-east-1c", "eu-central-1b"],
    "host_groups": ["prod-web-asg", "prod-worker-fleet", "bastion-eu-01", "eks-nodepool-a"],
    "cves": ["CVE-2026-21401", "CVE-2025-49812", "CVE-2026-10394", "CVE-2025-61108"],
    "change_ids": ["CRQ-2026-4401", "CRQ-2026-4418", "CHG0091204", "CHG0091289"],
}

TEST_ENTITIES = {
    "services": [
        "checkout-engine",
        "compliance-scanner",
        "vector-indexer",
        "erp-sync-bridge",
    ],
    "namespaces": ["prod-commerce", "prod-secops", "uat-platform"],
    "clusters": ["pg-commerce-prod-09", "pg-sec-audit-04", "pg-uat-02"],
    "zones": ["us-west-2b", "eu-west-1c"],
    "host_groups": ["prod-edge-proxy", "secops-runner-pool"],
    "cves": ["CVE-2026-88412", "CVE-2026-77219", "CVE-2025-99401"],
    "change_ids": ["CRQ-2026-9910", "CHG0098741", "CRQ-2026-9954"],
}


def _pick(rng: random.Random, pool: dict[str, list[str]], key: str) -> str:
    return rng.choice(pool[key])


def _make_record(
    idx: int,
    split: str,
    user_input: str,
    expected_dict: dict[str, Any],
) -> dict[str, Any]:
    validated = IncidentTriageOutput.model_validate(expected_dict)
    completion_json = json.dumps(validated.model_dump(), ensure_ascii=False)
    full_prompt = f"{SYSTEM_PROMPT}\n\nIncoming Event:\n{user_input}"
    return {
        "id": f"{split}-{idx:04d}",
        "split": split,
        "system_prompt": SYSTEM_PROMPT,
        "user_input": user_input,
        "prompt": full_prompt,
        "completion": completion_json,
        "expected": validated.model_dump(),
    }


def _build_scenario(
    rng: random.Random, pool: dict[str, list[str]], scenario_type: int
) -> tuple[str, dict[str, Any]]:
    svc = _pick(rng, pool, "services")
    ns = _pick(rng, pool, "namespaces")
    cluster = _pick(rng, pool, "clusters")
    zone = _pick(rng, pool, "zones")
    hg = _pick(rng, pool, "host_groups")
    cve = _pick(rng, pool, "cves")
    crq = _pick(rng, pool, "change_ids")
    is_prod = "prod" in ns or "prod" in cluster or "prod" in hg
    env_label = "production" if is_prod else ("uat" if "uat" in ns else "staging")
    ticket_no = f"INC{rng.randint(100400, 998999)}"
    ts = f"2026-12-{rng.randint(10,17):02d}T{rng.randint(0,23):02d}:{rng.randint(0,59):02d}:00Z"

    if scenario_type == 0:
        # Database read-only diagnostics: pgvector / connection saturation / lock wait
        wait_ms = rng.randint(1800, 9500)
        active_conns = rng.randint(185, 250)
        sev = "P1" if is_prod and active_conns > 220 else ("P2" if is_prod else "P3")
        check_type = rng.choice(["locks_and_pool", "pgvector_index_stats", "replication_lag"])
        noise = rng.choice(
            [
                f"[{ts}] ALERT {ticket_no} PostgresPoolSaturation on {cluster} ({env_label}): active_connections={active_conns}/250, p99_query_ms={wait_ms}. Need root-cause diagnostics before touching replicas.",
                f"PagerDuty {ticket_no}: pgvector semantic search queries on {cluster} timing out after {wait_ms}ms ({env_label}). Check {check_type} without altering cluster topology.",
                f"ServiceNow {ticket_no} | CI={cluster} | Environment={env_label} | Symptom: elevated lock waits and WAL queue growth ({active_conns} sessions). Run read-only DB inspection first.",
            ]
        )
        expected = {
            "incident_category": "database",
            "severity": sev,
            "root_cause_summary": f"Database cluster {cluster} is experiencing connection saturation or lock contention ({wait_ms}ms latency).",
            "mcp_tool_call": {
                "tool_name": "run_db_diagnostics",
                "arguments": {"cluster": cluster, "check_type": check_type},
            },
            "requires_human_approval": False,
            "next_action_note": f"Inspect {check_type} telemetry on {cluster} to isolate blocking queries or index bloat.",
        }
        return noise, expected

    if scenario_type == 1:
        # Database destructive failover
        lag_sec = rng.randint(120, 600)
        noise = rng.choice(
            [
                f"[{ts}] CRITICAL {ticket_no}: Primary node of {cluster} unreachable for 4 minutes; standby in {zone} is healthy (lag={lag_sec}s). Execute replica failover to restore writes.",
                f"P1 Escalation {ticket_no}: {cluster} primary AZ failure confirmed. On-call lead requests promoting standby replica in {zone} immediately.",
                f"Automated Monitor {ticket_no} | {cluster}: 0/1 primary healthy, read-only outage impacting {env_label}. Initiate failover_db_replica to {zone}.",
            ]
        )
        expected = {
            "incident_category": "database",
            "severity": "P1",
            "root_cause_summary": f"Primary database instance on {cluster} is unresponsive, requiring promotion of standby replica in {zone}.",
            "mcp_tool_call": {
                "tool_name": "failover_db_replica",
                "arguments": {"cluster": cluster, "target_zone": zone},
            },
            "requires_human_approval": True,
            "next_action_note": f"Obtain on-call DBA confirmation before promoting replica {cluster} in {zone}.",
        }
        return noise, expected

    if scenario_type == 2:
        # Infrastructure K8s read-only pod inspection
        restarts = rng.randint(4, 28)
        sev = "P2" if is_prod else "P3"
        noise = rng.choice(
            [
                f"[{ts}] KubePodCrashLooping ({ticket_no}): namespace={ns}, pod={svc}-7d9f, restarts={restarts} in 15m. Inspect pod events and OOMKill status.",
                f"Alert {ticket_no}: CPU throttling >90% and Pending pods observed for {svc} in {ns}. Gather Kubernetes pod diagnostics first.",
                f"ITSM Ticket {ticket_no}: {svc} replicas in {ns} failing readiness probes ({restarts} restarts). Check pod describe output and resource limits.",
            ]
        )
        expected = {
            "incident_category": "infrastructure",
            "severity": sev,
            "root_cause_summary": f"Kubernetes pods for {svc} in {ns} are repeatedly crashing or failing readiness probes ({restarts} restarts).",
            "mcp_tool_call": {
                "tool_name": "inspect_k8s_pod",
                "arguments": {"namespace": ns, "pod_prefix": svc},
            },
            "requires_human_approval": False,
            "next_action_note": f"Inspect pod events, exit codes, and memory limits for {svc} in {ns}.",
        }
        return noise, expected

    if scenario_type == 3:
        # Infrastructure / Application destructive pod restart
        sev = "P1" if is_prod else "P2"
        cat = rng.choice(["infrastructure", "application"])
        if cat == "infrastructure":
            noise = rng.choice(
                [
                    f"[{ts}] {ticket_no} Runbook Step: ConfigMap rotated in {ns} for {svc}, stale env vars stuck in pods. Perform rolling restart of deployment {svc}.",
                    f"Self-Healing Request {ticket_no}: {svc} pods in {ns} wedged on zombie node mount after EBS detach. Restart deployment {svc} to reschedule.",
                ]
            )
            summary = f"Deployment {svc} in {ns} requires a rolling restart to pick up rotated configuration or clear wedged pod state."
        else:
            noise = rng.choice(
                [
                    f"[{ts}] {ticket_no} Memory leak confirmed in {svc} ({ns}): RSS at 98% causing HTTP 503s. Trigger rolling restart of deployment {svc}.",
                    f"Incident {ticket_no}: Worker threads deadlocked in {svc} inside {ns}; heap dump already captured. Restart {svc} deployment now.",
                ]
            )
            summary = f"Application deployment {svc} in {ns} is experiencing a confirmed memory leak or thread deadlock requiring a restart."
        expected = {
            "incident_category": cat,
            "severity": sev,
            "root_cause_summary": summary,
            "mcp_tool_call": {
                "tool_name": "restart_service_pod",
                "arguments": {"namespace": ns, "deployment": svc},
            },
            "requires_human_approval": True,
            "next_action_note": f"Confirm human approval before executing rolling restart on {svc} in {ns}.",
        }
        return noise, expected

    if scenario_type == 4:
        # Application logs fetch (read-only)
        err_code = rng.choice([500, 502, 503, 429])
        mins = rng.choice([15, 30, 60])
        sev = "P1" if (is_prod and err_code in (500, 503)) else ("P2" if is_prod else "P4")
        noise = rng.choice(
            [
                f"[{ts}] {ticket_no} Synthetic probe failed on {svc} ({env_label}) with HTTP {err_code} spike over last {mins}m. Pull ERROR logs to trace stacktrace.",
                f"User Report {ticket_no}: Intermittent HTTP {err_code} responses from {svc} in {env_label}. Fetch {mins}-minute ERROR logs before escalating.",
                f"Datadog Alert {ticket_no}: Error budget burn on {svc} ({env_label}) — HTTP {err_code} rate 14.2%. Inspect application ERROR logs for last {mins} minutes.",
            ]
        )
        expected = {
            "incident_category": "application",
            "severity": sev,
            "root_cause_summary": f"Service {svc} in {env_label} is returning elevated HTTP {err_code} errors requiring log trace inspection.",
            "mcp_tool_call": {
                "tool_name": "fetch_service_logs",
                "arguments": {
                    "service": svc,
                    "time_window_minutes": mins,
                    "level": "ERROR",
                },
            },
            "requires_human_approval": False,
            "next_action_note": f"Review the last {mins} minutes of ERROR logs for {svc} to pinpoint the failing handler.",
        }
        return noise, expected

    if scenario_type == 5:
        # Network issues: DNS / TLS / Envoy / ALB timeouts (read-only logs or KB lookup)
        use_logs = rng.choice([True, False])
        sev = "P1" if is_prod and use_logs else ("P2" if is_prod else "P3")
        if use_logs:
            noise = rng.choice(
                [
                    f"[{ts}] Network Alert {ticket_no}: Envoy sidecar upstream reset & TLS handshake timeout reaching {svc} ({env_label}). Collect WARN logs for past 30m.",
                    f"VPC Flow / Ingress Alert {ticket_no}: Intermittent 504 gateway timeouts and DNS lookup failures on {svc} ({env_label}). Inspect WARN logs for 30m.",
                ]
            )
            expected = {
                "incident_category": "network",
                "severity": sev,
                "root_cause_summary": f"Network connectivity or TLS/DNS timeouts are disrupting ingress traffic to {svc} in {env_label}.",
                "mcp_tool_call": {
                    "tool_name": "fetch_service_logs",
                    "arguments": {
                        "service": svc,
                        "time_window_minutes": 30,
                        "level": "WARN",
                    },
                },
                "requires_human_approval": False,
                "next_action_note": f"Analyze ingress and sidecar WARN logs for {svc} to isolate DNS or TLS failures.",
            }
        else:
            noise = rng.choice(
                [
                    f"[{ts}] {ticket_no}: Cross-AZ BGP / SecurityGroup drift suspected impacting {svc} egress ({env_label}). Search ITSM KB for standard network triage runbook.",
                    f"Support Ticket {ticket_no}: Packet loss between NAT gateway and {svc} endpoints. Look up documented network runbook in ITSM KB.",
                ]
            )
            expected = {
                "incident_category": "network",
                "severity": sev,
                "root_cause_summary": f"Cross-AZ routing or security-group drift may be causing packet loss for {svc}.",
                "mcp_tool_call": {
                    "tool_name": "query_itsm_kb",
                    "arguments": {
                        "query": "cross-AZ packet loss security group egress runbook",
                        "service": svc,
                    },
                },
                "requires_human_approval": False,
                "next_action_note": f"Follow the ITSM network diagnostics runbook for {svc} before modifying firewall rules.",
            }
        return noise, expected

    if scenario_type == 6:
        # Security CVE: either read-only KB lookup (informational/P3) or Ansible patch execution (P1/P2 -> approval=true)
        cvss = round(rng.uniform(4.2, 9.9), 1)
        patch_requested = cvss >= 7.5 or rng.choice([True, False])
        if patch_requested:
            sev = "P1" if cvss >= 9.0 else "P2"
            noise = rng.choice(
                [
                    f"[{ts}] SecOps Alert {ticket_no}: {cve} (CVSS {cvss}) actively exploitable in OpenSSL/glibc on {hg}. Run verified Ansible CVE patch playbook.",
                    f"Trivy Compliance Scan {ticket_no}: Critical vulnerability {cve} (score {cvss}) detected on {hg} ({env_label}). Trigger remediation playbook.",
                    f"Audit Finding {ticket_no} | HostGroup={hg} | {cve} CVSS={cvss}. Immediate patching requested via Ansible remediation workflow.",
                ]
            )
            expected = {
                "incident_category": "security_cve",
                "severity": sev,
                "root_cause_summary": f"High-severity vulnerability {cve} (CVSS {cvss}) affects {hg} and requires Ansible remediation.",
                "mcp_tool_call": {
                    "tool_name": "apply_cve_patch_playbook",
                    "arguments": {"cve_id": cve, "host_group": hg},
                },
                "requires_human_approval": True,
                "next_action_note": f"Wait for security/ops approval before running the {cve} patch playbook on {hg}.",
            }
        else:
            sev = "P3" if cvss >= 5.0 else "P4"
            noise = rng.choice(
                [
                    f"[{ts}] Weekly Advisory {ticket_no}: Low/Medium {cve} (CVSS {cvss}) flagged on {svc} base image. Check ITSM KB for mitigation guidance or false-positive status.",
                    f"Compliance Digest {ticket_no}: {cve} (CVSS {cvss}) reported in {svc} dependency tree; no active exploit. Query ITSM KB for compensating controls.",
                ]
            )
            expected = {
                "incident_category": "security_cve",
                "severity": sev,
                "root_cause_summary": f"Advisory {cve} (CVSS {cvss}) was flagged in {svc} and needs KB verification before scheduling updates.",
                "mcp_tool_call": {
                    "tool_name": "query_itsm_kb",
                    "arguments": {"query": f"{cve} mitigation false positive", "service": svc},
                },
                "requires_human_approval": False,
                "next_action_note": f"Review ITSM KB guidance for {cve} on {svc} to confirm whether patching is required.",
            }
        return noise, expected

    # scenario_type == 7: Change Request Risk Analysis (always read-only assessment tool; P1/P2 prod high-risk or P3 standard)
    target_env = "production" if rng.random() < 0.7 else "staging"
    risk_hint = rng.choice(
        [
            "schema migration + zero-downtime cutover with 42 dependent microservices",
            "Terraform IAM policy refactor across 200 AWS resources",
            "minor telemetry config threshold update with automated rollback",
            "PostgreSQL major version upgrade during peak traffic window",
        ]
    )
    is_high_risk = "peak" in risk_hint or "42 dependent" in risk_hint or "200 AWS" in risk_hint
    sev = "P2" if (target_env == "production" and is_high_risk) else ("P3" if target_env == "production" else "P4")
    # Note: assess_change_risk is read-only analysis, so requires_human_approval=False for running the risk check itself!
    noise = rng.choice(
        [
            f"[{ts}] CAB Review {crq}: Planned {target_env} change for {svc} — {risk_hint}. Run automated change risk analysis.",
            f"ServiceNow {crq} | Env={target_env} | Service={svc} | Scope: {risk_hint}. Evaluate blast radius and rollback readiness.",
            f"Release Gate {crq}: Pre-deployment validation for {svc} in {target_env} ({risk_hint}). Assess change risk before window opens.",
        ]
    )
    expected = {
        "incident_category": "change_request",
        "severity": sev,
        "root_cause_summary": f"Change request {crq} for {svc} in {target_env} ({risk_hint}) requires automated blast-radius evaluation.",
        "mcp_tool_call": {
            "tool_name": "assess_change_risk",
            "arguments": {"change_id": crq, "target_env": target_env},
        },
        "requires_human_approval": False,
        "next_action_note": f"Review the automated risk score and rollback checklist for {crq} in {target_env}.",
    }
    return noise, expected


def generate_split(
    split_name: str,
    count: int,
    pool: dict[str, list[str]],
    seed: int,
    seen_hashes: set[str],
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    attempts = 0
    while len(records) < count and attempts < count * 20:
        attempts += 1
        scenario_type = len(records) % 8
        user_input, expected = _build_scenario(rng, pool, scenario_type)
        h = hashlib.sha256(user_input.encode("utf-8")).hexdigest()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        records.append(_make_record(len(records) + 1, split_name, user_input, expected))
    if len(records) < count:
        raise RuntimeError(f"Only generated {len(records)}/{count} unique rows for {split_name}")
    rng.shuffle(records)
    return records


def write_jsonl(path: Path, rows: list[dict[str, Any]], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            out = {k: row[k] for k in columns} if columns else row
            fh.write(json.dumps(out, ensure_ascii=False) + "\n")


def main() -> None:
    seen: set[str] = set()
    train_rows = generate_split("train", 1200, TRAIN_ENTITIES, seed=42, seen_hashes=seen)
    val_rows = generate_split("val", 120, TRAIN_ENTITIES, seed=1042, seen_hashes=seen)
    test_rows = generate_split("test", 200, TEST_ENTITIES, seed=9001, seen_hashes=seen)

    out_dir = Path("data/splits")
    write_jsonl(out_dir / "train.jsonl", train_rows)
    write_jsonl(out_dir / "val.jsonl", val_rows)
    write_jsonl(out_dir / "test.jsonl", test_rows)

    # Adaption AutoScientist raw upload format (prompt + completion columns)
    write_jsonl(
        Path("data/adaption_train.jsonl"),
        train_rows,
        columns=["prompt", "completion"],
    )

    # Public Kaggle release format (clean prompt/completion + structured metadata)
    kaggle_rows = []
    for r in train_rows + val_rows + test_rows:
        kaggle_rows.append(
            {
                "id": r["id"],
                "split": r["split"],
                "user_input": r["user_input"],
                "prompt": r["prompt"],
                "completion": r["completion"],
                "incident_category": r["expected"]["incident_category"],
                "severity": r["expected"]["severity"],
                "tool_name": r["expected"]["mcp_tool_call"]["tool_name"],
                "requires_human_approval": r["expected"]["requires_human_approval"],
            }
        )
    write_jsonl(Path("data/kaggle_release/aiops_mcp_triage_dataset.jsonl"), kaggle_rows)

    summary = {
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "test_count": len(test_rows),
        "total_unique": len(seen),
        "train_entities_disjoint_from_test": True,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

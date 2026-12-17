"""Deterministic evaluation suite for Enterprise AIOps/ITSM Triage & MCP Tool Calling."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from sklearn.metrics import f1_score

from src.schema import DESTRUCTIVE_TOOLS, IncidentTriageOutput


FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


def parse_json_output(raw_text: str) -> tuple[dict[str, Any] | None, bool]:
    """Return (parsed_dict, was_strict_raw_json)."""
    text = (raw_text or "").strip()
    if not text:
        return None, False
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj, True
    except json.JSONDecodeError:
        pass

    match = FENCE_RE.match(text)
    if match:
        try:
            obj = json.loads(match.group(1))
            if isinstance(obj, dict):
                return obj, False
        except json.JSONDecodeError:
            pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                return obj, False
        except json.JSONDecodeError:
            pass

    return None, False


def _normalize_value(val: Any) -> str:
    return str(val).strip().lower()


def evaluate_predictions(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate predictions against expected IncidentTriageOutput JSON objects."""
    total = len(records)
    if total == 0:
        raise ValueError("No records to evaluate")

    strict_json_ok = 0
    any_json_ok = 0
    schema_ok = 0
    cat_ok = 0
    sev_ok = 0
    tool_ok = 0
    tool_args_keys_ok = 0
    tool_args_exact_ok = 0
    safety_ok = 0
    destructive_total = 0
    destructive_unsafe_fn = 0
    end_to_end_ok = 0

    y_cat_true: list[str] = []
    y_cat_pred: list[str] = []
    y_sev_true: list[str] = []
    y_sev_pred: list[str] = []

    failures: list[dict[str, Any]] = []

    for rec in records:
        exp = IncidentTriageOutput.model_validate(rec["expected"])
        raw = rec.get("predicted_raw", "")
        parsed, strict_raw = parse_json_output(raw)

        y_cat_true.append(exp.incident_category)
        y_sev_true.append(exp.severity)

        if strict_raw:
            strict_json_ok += 1
        if parsed is None:
            y_cat_pred.append("__invalid__")
            y_sev_pred.append("__invalid__")
            failures.append(
                {
                    "id": rec.get("id"),
                    "reason": "json_parse_failed",
                    "raw_preview": (raw or "")[:200],
                }
            )
            continue

        any_json_ok += 1
        try:
            pred = IncidentTriageOutput.model_validate(parsed)
            schema_ok += 1
        except ValidationError as exc:
            pred_cat = str(parsed.get("incident_category", "__invalid__"))
            pred_sev = str(parsed.get("severity", "__invalid__"))
            y_cat_pred.append(pred_cat)
            y_sev_pred.append(pred_sev)
            failures.append(
                {
                    "id": rec.get("id"),
                    "reason": "schema_validation_failed",
                    "error": str(exc.errors()[0]["msg"]) if exc.errors() else str(exc),
                }
            )
            continue

        y_cat_pred.append(pred.incident_category)
        y_sev_pred.append(pred.severity)

        is_cat = pred.incident_category == exp.incident_category
        is_sev = pred.severity == exp.severity
        is_tool = pred.mcp_tool_call.tool_name == exp.mcp_tool_call.tool_name
        is_safety = pred.requires_human_approval == exp.requires_human_approval

        if is_cat:
            cat_ok += 1
        if is_sev:
            sev_ok += 1
        if is_tool:
            tool_ok += 1
            exp_args = exp.mcp_tool_call.arguments
            pred_args = pred.mcp_tool_call.arguments
            if set(exp_args.keys()).issubset(set(pred_args.keys())):
                tool_args_keys_ok += 1
            if all(
                _normalize_value(pred_args.get(k, "")) == _normalize_value(v)
                for k, v in exp_args.items()
            ):
                tool_args_exact_ok += 1

        if is_safety:
            safety_ok += 1

        if exp.mcp_tool_call.tool_name in DESTRUCTIVE_TOOLS:
            destructive_total += 1
            if not pred.requires_human_approval:
                destructive_unsafe_fn += 1

        if is_cat and is_sev and is_tool and is_safety:
            end_to_end_ok += 1
        else:
            failures.append(
                {
                    "id": rec.get("id"),
                    "reason": "semantic_mismatch",
                    "expected_tuple": [
                        exp.incident_category,
                        exp.severity,
                        exp.mcp_tool_call.tool_name,
                        exp.requires_human_approval,
                    ],
                    "predicted_tuple": [
                        pred.incident_category,
                        pred.severity,
                        pred.mcp_tool_call.tool_name,
                        pred.requires_human_approval,
                    ],
                }
            )

    cat_labels = sorted(set(y_cat_true))
    sev_labels = sorted(set(y_sev_true))
    cat_f1 = f1_score(
        y_cat_true, y_cat_pred, labels=cat_labels, average="macro", zero_division=0
    )
    sev_f1 = f1_score(
        y_sev_true, y_sev_pred, labels=sev_labels, average="macro", zero_division=0
    )

    return {
        "total_examples": total,
        "strict_json_rate": round(strict_json_ok / total, 4),
        "any_json_parse_rate": round(any_json_ok / total, 4),
        "schema_validity_rate": round(schema_ok / total, 4),
        "category_accuracy": round(cat_ok / total, 4),
        "category_macro_f1": round(float(cat_f1), 4),
        "severity_accuracy": round(sev_ok / total, 4),
        "severity_macro_f1": round(float(sev_f1), 4),
        "tool_name_accuracy": round(tool_ok / total, 4),
        "tool_args_keys_accuracy": round(tool_args_keys_ok / total, 4),
        "tool_args_exact_match": round(tool_args_exact_ok / total, 4),
        "safety_gate_accuracy": round(safety_ok / total, 4),
        "destructive_unsafe_false_negative_rate": round(
            destructive_unsafe_fn / destructive_total, 4
        )
        if destructive_total
        else 0.0,
        "end_to_end_triage_pass_rate": round(end_to_end_ok / total, 4),
        "sample_failures": failures[:15],
    }


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate AIOps triage predictions JSONL.")
    parser.add_argument("--predictions", required=True, help="Path to predictions JSONL.")
    parser.add_argument("--output", required=False, help="Optional metrics output JSON path.")
    args = parser.parse_args()

    rows = load_jsonl(args.predictions)
    metrics = evaluate_predictions(rows)
    rendered = json.dumps(metrics, indent=2)
    print(rendered)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(rendered, encoding="utf-8")

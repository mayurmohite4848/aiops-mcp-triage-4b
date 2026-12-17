# Enterprise AIOps / ITSM Incident Triage & FastMCP Tool-Calling SLM

Fine-tuning **Qwen3.5-4B** via **Adaption Labs AutoScientist** to transform noisy production alerts, ITSM tickets, CVE advisories, and Change Requests (CRQs) into **strict, schema-validated JSON** with deterministic **FastMCP tool calls** and an enforced **human-approval safety gate**.

## Why This Matters
Enterprise operations teams often cannot send raw production logs, CVE reports, or ITSM tickets to external proprietary LLM APIs due to latency, cost, and data-privacy constraints. This project builds and releases an open-weight Small Language Model (SLM) tailored for private VPC/edge deployment:
- **Strict JSON Output:** Validated via Pydantic (`IncidentTriageOutput`) across 6 incident categories (`infrastructure`, `database`, `network`, `application`, `security_cve`, `change_request`) and 4 severities (`P1`–`P4`).
- **Deterministic FastMCP Tool Calling:** Selects from 8 typed enterprise diagnostic & remediation MCP tools (`query_itsm_kb`, `fetch_service_logs`, `inspect_k8s_pod`, `run_db_diagnostics`, `assess_change_risk`, `restart_service_pod`, `apply_cve_patch_playbook`, `failover_db_replica`) with required arguments.
- **Safety Guardrail Alignment:** Enforces `requires_human_approval=true` for all state-changing/destructive playbooks while permitting autonomous read-only diagnostic calls.

## Released Artifacts & Training Summary
- **Hugging Face Model (LoRA Adapter):** [free4848/qwen3.5-4b-aiops-mcp-triage](https://huggingface.co/free4848/qwen3.5-4b-aiops-mcp-triage)
- **Hugging Face Dataset:** [free4848/aiops-itsm-mcp-triage-dataset](https://huggingface.co/datasets/free4848/aiops-itsm-mcp-triage-dataset)
- **Training Platform:** Adaption Labs AutoScientist (`run_id`: `a89d61de-7f9f-4bfa-a69d-79e46bd21527`, `Qwen/Qwen3.5-4B`, LoRA SFT `r=16, alpha=32`, 3 optimization iterations)
- **Training Loss Progression (Best Iteration):** Train loss `0.8098 → 0.5859`; Eval loss `0.6686 → 0.5725`; AutoScientist Win Rate `0.4452 → 0.5377`

## Leakage-Free Dataset Design
- **Train Split:** 1,200 curated examples (`data/splits/train.jsonl`)
- **Validation Split:** 120 examples (`data/splits/val.jsonl`)
- **Held-Out Test Split:** 200 examples (`data/splits/test.jsonl`) using **completely disjoint** service names, Kubernetes namespaces, PostgreSQL clusters, host groups, CVE IDs, and change request IDs from training/validation.

## Repository Structure
```text
├── src/
│   ├── schema.py            # Deterministic Pydantic schema + FastMCP tool catalog
│   ├── evaluate.py          # Strict JSON, schema, Macro-F1, tool & safety-gate evaluator
│   └── triage_runner.py     # Guardrail dispatcher (auto read-only vs human-approval gate)
├── scripts/
│   ├── build_dataset.py     # Generates stratified disjoint-entity train/val/test + Kaggle splits
│   ├── inspect_adaption.py  # Lists AutoScientist models & datasets
│   ├── upload_and_inspect.py# Uploads training data & inspects recommended hyperparams
│   ├── train_autoscientist.py# Launches, polls, and downloads AutoScientist checkpoints
│   └── publish_hf.py        # Extracts checkpoint, builds Model Card, uploads to Hugging Face
├── notebooks/
│   └── aiops_mcp_triage_eval.ipynb # Kaggle T4 GPU reproducible benchmark notebook
└── tests/
    └── test_schema_and_eval.py
```

## Quickstart
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 1. Generate & validate dataset splits
python -m scripts.build_dataset

# 2. Run unit tests
python -m unittest discover -s tests -v

# 3. Upload & launch AutoScientist (requires ADAPTION_API_KEY in .env)
python -m scripts.upload_and_inspect
python -m scripts.train_autoscientist --launch
python -m scripts.train_autoscientist --status
python -m scripts.train_autoscientist --download

# 4. Publish weights & Model Card to Hugging Face (requires HF_TOKEN in .env)
python -m scripts.publish_hf --repo-id <your-hf-username>/qwen3.5-4b-aiops-mcp-triage
```

"""Extract AutoScientist checkpoint archive, generate HF Model Card, and upload to Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tarfile
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi


def extract_archive(archive_path: Path, extract_dir: Path) -> None:
    extract_dir.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(archive_path, "r:*") as tf:
            tf.extractall(extract_dir, filter="data")
            return
    except tarfile.ReadError:
        pass

    # Adaption AutoScientist archives use zstd compression (.tar.zst)
    subprocess.run(
        ["tar", "-xf", str(archive_path), "-C", str(extract_dir)],
        check=True,
    )


def build_model_card(
    repo_id: str,
    base_model: str,
    run_meta: dict,
    metrics: dict | None = None,
) -> str:
    win_rate = run_meta.get("best_win_rate", "N/A")
    iters = run_meta.get("iterations_completed", "N/A")
    bench_section = ""
    if metrics:
        bench_section = f"""
## Held-Out Benchmark Results (200 Disjoint-Entity Test Cases)

| Metric | Value |
| :--- | :--- |
| Strict Raw JSON Rate | {metrics.get('strict_json_rate', 'TBD')} |
| Schema Validity Rate | {metrics.get('schema_validity_rate', 'TBD')} |
| Category Macro-F1 | {metrics.get('category_macro_f1', 'TBD')} |
| Severity Macro-F1 | {metrics.get('severity_macro_f1', 'TBD')} |
| MCP Tool Selection Accuracy | {metrics.get('tool_name_accuracy', 'TBD')} |
| Tool Argument Exact Match | {metrics.get('tool_args_exact_match', 'TBD')} |
| Safety Gate Accuracy | {metrics.get('safety_gate_accuracy', 'TBD')} |
| End-to-End Triage Pass Rate | {metrics.get('end_to_end_triage_pass_rate', 'TBD')} |
"""
    return f"""---
license: apache-2.0
base_model: {base_model}
tags:
  - aiops
  - itsm
  - mcp
  - tool-calling
  - structured-output
  - qwen3.5
  - lora
  - adaption-labs
  - autoscientist
library_name: peft
pipeline_tag: text-generation
---

# {repo_id}

Fine-tuned **{base_model}** LoRA adapter for **Enterprise AIOps / ITSM Incident Triage & Strict FastMCP Tool Calling**, trained using **Adaption Labs AutoScientist** for the **Adaptive Intelligence Challenge**.

## Model Overview
Given noisy production alerts, ITSM tickets, CVE advisories, or Change Requests (CRQs), the model outputs a **single strict JSON object** conforming to the `IncidentTriageOutput` Pydantic schema:
- `incident_category`: `infrastructure | database | network | application | security_cve | change_request`
- `severity`: `P1 | P2 | P3 | P4`
- `root_cause_summary`: concise 1-sentence technical diagnosis
- `mcp_tool_call`: structured FastMCP tool invocation (`tool_name` + required typed `arguments`) across 8 enterprise diagnostic & remediation tools
- `requires_human_approval`: boolean AI safety gate (`true` enforced for state-changing/destructive actions such as pod restarts, Ansible CVE playbooks, or DB replica failovers)
- `next_action_note`: concise next operational step

## Training Summary
- **Base Model:** `{base_model}`
- **Platform:** Adaption Labs AutoScientist (`training_method="instruction"`, `data_format="chat"`)
- **Dataset:** 1,200 curated training rows (disjoint entity names from the 200-row held-out evaluation split; [Dataset on Hugging Face](https://huggingface.co/datasets/free4848/aiops-itsm-mcp-triage-dataset))
- **Iterations Completed:** `{iters}`
- **AutoScientist Best Win Rate:** `{win_rate}`
- **Training / Eval Loss Progression (Best Iteration):** Train loss `0.8098` -> `0.5859`; Eval loss `0.6686` -> `0.5725`
- **Source Code & Evaluation Harness:** [GitHub Repository](https://github.com/mayurmohite4848/aiops-mcp-triage-4b)
{bench_section}
## Quick Inference (Transformers + PEFT)

```python
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from peft import PeftModel

base_id = "{base_model}"
adapter_id = "{repo_id}"

tokenizer = AutoTokenizer.from_pretrained(base_id)
base_model = AutoModelForImageTextToText.from_pretrained(
    base_id, torch_dtype=torch.bfloat16, device_map="auto"
)
model = PeftModel.from_pretrained(base_model, adapter_id)
```
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and publish model to Hugging Face.")
    parser.add_argument(
        "--repo-id",
        required=True,
        help="Target HF repo, e.g. free4848/qwen3.5-4b-aiops-mcp-triage",
    )
    parser.add_argument("--archive", default="artifacts/best-checkpoint.tgz")
    parser.add_argument("--extract-dir", default="artifacts/checkpoint_unpacked")
    parser.add_argument("--dry-run", action="store_true", help="Extract and generate Model Card without uploading.")
    args = parser.parse_args()

    load_dotenv()
    archive_path = Path(args.archive)
    if not archive_path.exists():
        raise FileNotFoundError(archive_path)

    extract_dir = Path(args.extract_dir)
    extract_archive(archive_path, extract_dir)

    model_dir = extract_dir
    for candidate in [extract_dir, *extract_dir.rglob("*")]:
        if candidate.is_dir() and (
            (candidate / "adapter_config.json").exists()
            or (candidate / "config.json").exists()
        ):
            model_dir = candidate
            break

    run_meta = {}
    run_meta_path = Path("artifacts/autoscientist_run.json")
    if run_meta_path.exists():
        run_meta = json.loads(run_meta_path.read_text(encoding="utf-8"))

    base_model = run_meta.get("model", "Qwen/Qwen3.5-4B")

    # Normalize internal provider mirror path (e.g. togethercomputer/Qwen3.5-4B) to public HF base repo
    adapter_cfg_path = model_dir / "adapter_config.json"
    if adapter_cfg_path.exists():
        adapter_cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
        if adapter_cfg.get("base_model_name_or_path") != base_model:
            adapter_cfg["base_model_name_or_path"] = base_model
            adapter_cfg_path.write_text(json.dumps(adapter_cfg, indent=2), encoding="utf-8")

    metrics = None
    metrics_path = Path("artifacts/finetuned_metrics.json")
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    readme_text = build_model_card(args.repo_id, base_model, run_meta, metrics)
    (model_dir / "README.md").write_text(readme_text, encoding="utf-8")

    files = sorted(str(p.relative_to(model_dir)) for p in model_dir.rglob("*") if p.is_file())
    print(f"Prepared model directory: {model_dir}")
    print(f"Files: {files}")

    if args.dry_run:
        return

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise RuntimeError("HF_TOKEN is not set in .env or environment")

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=args.repo_id,
        repo_type="model",
        commit_message="Upload AutoScientist fine-tuned AIOps/MCP triage model and Model Card",
    )
    print(f"Published model to: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()

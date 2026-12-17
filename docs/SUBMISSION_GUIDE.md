# Adaptive Intelligence Challenge — Submission & Resume Guide

## 1. HackCulture Form Fields

- **Theme:** `Build, Customize & Release Your Model`
- **Problem Statement:** `Build, Customize & Release Your Model`
- **Project Title:** `AIOps-MCP-Triage-4B: Fine-Tuning Qwen3.5-4B for Strict JSON Tool-Calling & Safety Gates`
- **Briefly describe your idea:**
  > Small open-weight language models (4B) frequently miss exact tool arguments or fail safety constraints in production tool-calling workflows. To measure and improve this, I built a 1,520-sample synthetic benchmark across 6 operational incident categories and 8 typed Model Context Protocol (FastMCP) tools, using a strictly disjoint-entity held-out test set (200 unseen services, namespaces, clusters, CVE IDs, and CRQs) to prevent entity memorization. Using Adaption Labs AutoScientist (3 LoRA SFT iterations on `Qwen/Qwen3.5-4B`, reducing eval loss from 0.6686 to 0.5725 and raising internal win rate from 0.4452 to 0.5377), I fine-tuned and open-sourced the adapter weights, Pydantic guardrail runtime, and reproducible Kaggle T4 benchmark. On the 200 unseen test cases, fine-tuning improved MCP tool-argument exact match from 66.5% to 71.5% (+5.0%), tool selection from 92.5% to 95.0% (+2.5%), and safety-gate accuracy to 97.5% while preserving 100% strict JSON output.

- **Project GitHub repository:** `https://github.com/mayurmohite4848/aiops-mcp-triage-4b`
- **Kaggle Link (`*`):** `https://www.kaggle.com/code/mayurdmohite/aiops-mcp-triage-eval`
- **Hugging Face Link (`*`):** `https://huggingface.co/free4848/qwen3.5-4b-aiops-mcp-triage`
- **Additional URL (optional):** `https://huggingface.co/datasets/free4848/aiops-itsm-mcp-triage-dataset`

---

## 2. Ready-to-Publish LinkedIn Post (Required `*`)

> Tested whether a compact 4B open-weight model (`Qwen/Qwen3.5-4B`) can reliably emit **strict JSON tool calls** and enforce **destructive-action safety gates** without relying on large proprietary APIs—built for the Adaptive Intelligence Challenge.
>
> **Experimental setup:**
> - **Disjoint-Entity Benchmark (1,520 rows):** 1,200 train / 120 val / 200 held-out test examples across 6 incident categories and 8 typed **Model Context Protocol (MCP)** tools. Test rows use completely unseen service names, namespaces, DB clusters, and IDs to prevent memorization.
> - **LoRA Fine-Tuning (Adaption AutoScientist):** 3 optimization iterations (`r=16`, cosine schedule), cutting eval loss from `0.6686` → `0.5725` and lifting win rate from `0.4452` → `0.5377`.
> - **Pydantic Safety Gate:** State-changing actions (pod restarts, patch playbooks, DB failovers) are blocked unless `requires_human_approval=true`.
>
> **Held-Out Results (`n=200` unseen test cases on Kaggle T4, Base vs. Fine-Tuned):**
> - **Strict JSON Rate:** `100%` → `100%`
> - **MCP Tool Selection Accuracy:** `92.5%` → **`95.0%`** (`+2.5%`)
> - **Tool Argument Exact Match:** `66.5%` → **`71.5%`** (`+5.0%`)
> - **Safety-Gate Accuracy:** `97.0%` → **`97.5%`**
> - **Key bottleneck found:** End-to-end exact pass (`33.5%`) is still capped by `P1`–`P4` severity calibration (`0.317` Macro-F1) because org-specific SLA cutoffs weren't encoded in the prompt and SFT ran 1 epoch (`24` steps)—a clear target for rubric prompting + DPO alignment next.
>
> Open weights, dataset, and reproducible benchmark:
> - Hugging Face Model: https://huggingface.co/free4848/qwen3.5-4b-aiops-mcp-triage
> - Dataset: https://huggingface.co/datasets/free4848/aiops-itsm-mcp-triage-dataset
> - Kaggle Benchmark Notebook: https://www.kaggle.com/code/mayurdmohite/aiops-mcp-triage-eval
> - GitHub Repo: https://github.com/mayurmohite4848/aiops-mcp-triage-4b
>
> #MachineLearning #SmallLanguageModels #FineTuning #MCP #OpenWeights #MLOps #AdaptionLabs #HackCulture

---

## 3. Resume Bullet
> **AIOps-MCP-Triage-4B — Structured Tool-Calling & Safety-Gate SLM** | *Python, Qwen3.5-4B, LoRA, Pydantic, Hugging Face*
> - Curated a 1,520-example synthetic tool-calling dataset with disjoint-entity train/test splits and fine-tuned `Qwen/Qwen3.5-4B` via LoRA SFT (Adaption AutoScientist), reducing eval loss from `0.6686` to `0.5725`.
> - Built a Pydantic guardrail runtime enforcing strict JSON schemas and human-approval gates across 8 MCP tools; benchmarked base vs. fine-tuned models on 200 unseen test cases on Kaggle T4, lifting MCP tool-argument exact match from `66.5%` to `71.5%` (`+5.0%`), tool selection to `95.0%`, and safety-gate accuracy to `97.5%`.

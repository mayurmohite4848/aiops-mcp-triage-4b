# Adaptive Intelligence Challenge — Submission & Resume Guide

## 1. HackCulture Form Fields

- **Theme:** `Build, Customize & Release Your Model`
- **Problem Statement:** `Build, Customize & Release Your Model`
- **Project Title:** `AIOps-MCP-Triage-4B: Fine-Tuning Qwen3.5-4B for Strict JSON Tool-Calling & Safety Gates`
- **Briefly describe your idea:**
  > Small open-weight language models (4B) frequently fail in production tool-calling pipelines because they break strict JSON schemas, omit required tool arguments, or trigger state-changing actions without human confirmation. To study and solve this, I built a 1,520-sample synthetic benchmark across 6 operational incident categories and 8 typed Model Context Protocol (FastMCP) tools, using a strictly disjoint-entity held-out test set (200 unseen services, namespaces, clusters, CVE IDs, and CRQs) to prevent entity memorization. Using Adaption Labs AutoScientist (3 LoRA SFT iterations on `Qwen/Qwen3.5-4B`, reducing eval loss from 0.6686 to 0.5725 and improving win rate from 0.4452 to 0.5377), I fine-tuned and open-sourced the adapter weights, Pydantic validation runtime, and reproducible Kaggle evaluation notebook comparing zero-shot vs. fine-tuned performance on schema validity, tool-argument accuracy, and destructive-action safety gates.

---

## 2. Draft LinkedIn Post (Required `*` — Technical Lab-Note Tone)

> Sharing a weekend/hackathon experiment for the **Adaptive Intelligence Challenge**: testing whether a compact 4B open-weight model (`Qwen3.5-4B`) can reliably emit **strict JSON tool calls** and enforce **destructive-action safety gates** without relying on large proprietary APIs.
>
> **Why zero-shot SLMs struggle here:**
> Even small formatting slips—markdown wrappers around JSON, missing tool arguments, or marking a state-changing action as auto-executable—break downstream **MCP (Model Context Protocol)** orchestrators.
>
> **What I built & measured:**
> - **Disjoint-Entity Benchmark (1,520 rows):** 1,200 train / 120 val / 200 held-out test examples across 6 incident categories and 8 typed MCP tools. The test split uses completely unseen service names, namespaces, DB clusters, and IDs so evaluation measures real schema & routing generalization rather than memorization.
> - **LoRA Fine-Tuning via Adaption AutoScientist:** 3 automated optimization iterations on `Qwen/Qwen3.5-4B` (`r=16`, cosine LR schedule), cutting eval loss from `0.6686` → `0.5725` and raising win rate from `0.4452` → `0.5377`.
> - **Safety-Gated Runtime & Open Evaluation:** Strict Pydantic validator (`IncidentTriageOutput`) that blocks state-changing tools (pod restarts, patch playbooks, DB failovers) unless `requires_human_approval=true`, plus a reproducible Kaggle T4 benchmark notebook (`<BASE_VS_FT_SUMMARY>`).
>
> Open weights, dataset, and evaluation code:
> - Hugging Face Model: `https://huggingface.co/free4848/qwen3.5-4b-aiops-mcp-triage`
> - Dataset: `https://huggingface.co/datasets/free4848/aiops-itsm-mcp-triage-dataset`
> - Kaggle Eval Notebook: `<KAGGLE_NOTEBOOK_LINK>`
> - GitHub Repo: `https://github.com/mayurmohite4848/aiops-mcp-triage-4b`
>
> #MachineLearning #SmallLanguageModels #FineTuning #MCP #OpenWeights #MLOps #AdaptionLabs #HackCulture

---

## 3. Resume Bullet (After Adding Kaggle Eval Numbers)
> **AIOps-MCP-Triage-4B — Structured Tool-Calling & Safety-Gate SLM** | *Python, Qwen3.5-4B, LoRA, Pydantic, Hugging Face*
> - Curated a 1,520-example synthetic tool-calling dataset with disjoint-entity train/test splits and fine-tuned `Qwen/Qwen3.5-4B` via LoRA SFT (Adaption AutoScientist), reducing eval loss from `0.6686` to `0.5725`.
> - Built a Pydantic guardrail runtime enforcing strict JSON schemas and human-approval gates across 8 MCP tools; benchmarked base vs. fine-tuned models on 200 unseen test cases (`<X%>` schema validity, `<Y%>` end-to-end pass rate).

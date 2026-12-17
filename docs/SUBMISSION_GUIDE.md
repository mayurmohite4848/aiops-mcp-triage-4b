# Adaptive Intelligence Challenge — Submission & Resume Guide

## 1. HackCulture Form Fields

- **Theme:** `Build, Customize & Release Your Model`
- **Problem Statement:** `Build, Customize & Release Your Model`
- **Project Title:** `AIOps-MCP-Triage-4B: Enterprise Incident Triage & Safety-Gated FastMCP Tool-Calling SLM`
- **Briefly describe your idea:**
  > Enterprises running AIOps and ITSM automation struggle to deploy generic small language models in private VPCs because zero-shot SLMs frequently break strict JSON schemas, hallucinate MCP tool arguments, or trigger state-changing remediations without human oversight. Using Adaption Labs' AutoScientist (`Qwen/Qwen3.5-4B` LoRA SFT), I curated a 1,520-example Enterprise AIOps/ITSM & FastMCP dataset spanning infrastructure, database/pgvector, network, application, security CVE, and change-request triage across 8 typed MCP tools. To prevent memorization, the 200-example held-out evaluation split uses completely disjoint service names, Kubernetes namespaces, database clusters, CVE IDs, and CRQs. The fine-tuned model outputs strict Pydantic-validated JSON with deterministic MCP tool calls and an enforced human-approval safety gate for destructive actions (pod restarts, Ansible CVE patching, DB replica failover), beating the zero-shot baseline on schema validity, tool accuracy, and safety-gate alignment.

---

## 2. Draft LinkedIn Post (Required `*`)

> Excited to share my submission for the **Adaptive Intelligence Challenge** (hosted on HackCulture with **Adaption Labs**)!
>
> In enterprise AIOps and ITSM workflows, teams want fast, private Small Language Models (`4B`) that can run inside a VPC—not just expensive cloud APIs. The challenge? Zero-shot SLMs often break strict JSON schemas, pass missing arguments to **Model Context Protocol (FastMCP)** tools, or fail to pause for human approval before destructive remediations.
>
> Over the past few hours, I built and released **AIOps-MCP-Triage-4B**:
> - **Curated Dataset (1,520 rows):** Noisy production alerts, ServiceNow-style tickets, CVE advisories, and Change Requests across 6 categories and 8 FastMCP diagnostic/remediation tools—with a **strictly disjoint-entity 200-row held-out test set** to verify real generalization.
> - **Automated Training Loop:** Fine-tuned `Qwen/Qwen3.5-4B` using **Adaption Labs AutoScientist**.
> - **Safety-Gated FastMCP Execution:** Enforces Pydantic schema validation and a `requires_human_approval` gate for state-changing playbooks (pod restarts, Ansible CVE patches, DB failovers) while auto-dispatching read-only diagnostics.
>
> Check out the open weights, dataset, and reproducible benchmark:
> - Hugging Face Model: `https://huggingface.co/free4848/qwen3.5-4b-aiops-mcp-triage`
> - Kaggle Dataset & Eval Notebook: `<KAGGLE_LINK>`
> - GitHub Repo: `https://github.com/mayurmohite4848/aiops-mcp-triage-4b`
>
> #AIEngineer #AIOps #MCP #SmallLanguageModels #OpenWeights #FineTuning #AdaptionLabs #HackCulture

---

## 3. Resume Bullet (After Publishing & Running Eval)
> **AIOps-MCP-Triage-4B — Enterprise Incident Triage & FastMCP Tool-Calling SLM** | *Python, Qwen3.5-4B, Adaption AutoScientist, LoRA, Pydantic, Hugging Face*
> - Curated a 1,520-example leakage-free AIOps/ITSM & FastMCP tool-calling dataset (disjoint-entity held-out test set) and fine-tuned `Qwen/Qwen3.5-4B` via LoRA SFT on Adaption Labs AutoScientist.
> - Enforced strict Pydantic schema validation across 8 diagnostic/remediation MCP tools and a human-approval safety gate for destructive actions, achieving `<X%>` schema validity and `<Y%>` end-to-end triage accuracy over the zero-shot baseline (published on Hugging Face & Kaggle).

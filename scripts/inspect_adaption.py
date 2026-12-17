"""Inspect Adaption Labs SDK connectivity, available AutoScientist models, and existing datasets/runs."""

from __future__ import annotations

import json
import os
from dotenv import load_dotenv
from adaption import Adaption


def main() -> None:
    load_dotenv()
    api_key = os.environ.get("ADAPTION_API_KEY")
    if not api_key:
        raise RuntimeError("ADAPTION_API_KEY is not set in environment or .env")

    client = Adaption(api_key=api_key)

    print("=== AutoScientist Models ===")
    models_resp = client.autoscientist.list_models()
    models_data = []
    for m in getattr(models_resp, "models", []) or []:
        models_data.append(m.model_dump() if hasattr(m, "model_dump") else vars(m))
    print(json.dumps(models_data, indent=2, default=str))

    print("\n=== Existing Datasets (latest) ===")
    try:
        datasets_resp = client.datasets.list()
        print(json.dumps(datasets_resp.model_dump() if hasattr(datasets_resp, "model_dump") else str(datasets_resp), indent=2, default=str)[:2000])
    except Exception as exc:
        print(f"datasets.list skipped: {exc}")

    print("\n=== Existing AutoScientist Runs (latest) ===")
    try:
        runs_resp = client.autoscientist.list()
        print(json.dumps(runs_resp.model_dump() if hasattr(runs_resp, "model_dump") else str(runs_resp), indent=2, default=str)[:2000])
    except Exception as exc:
        print(f"autoscientist.list skipped: {exc}")


if __name__ == "__main__":
    main()

"""Upload curated training split to Adaption Labs and inspect AutoScientist hyperparameter recommendations."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from adaption import Adaption


def main() -> None:
    load_dotenv()
    client = Adaption(api_key=os.environ["ADAPTION_API_KEY"])

    train_path = Path("data/adaption_train.jsonl")
    if not train_path.exists():
        raise FileNotFoundError(train_path)

    print("Uploading data/adaption_train.jsonl (processing_mode='raw')...")
    upload = client.datasets.upload_file(
        train_path,
        name="aiops-itsm-mcp-triage-v2",
        processing_mode="raw",
        column_mapping={"prompt": "prompt", "completion": "completion"},
    )
    dataset_id = upload.dataset_id
    print(f"Uploaded dataset_id: {dataset_id}")

    # Poll until dataset finishes materializing
    for _ in range(60):
        status = client.datasets.get_status(dataset_id)
        print(f"Status: {status.status}, row_count: {status.row_count}")
        if status.status in ("succeeded", "ready", "failed", "awaiting_input"):
            break
        time.sleep(2)

    ds_info = client.datasets.get(dataset_id)
    Path("artifacts").mkdir(parents=True, exist_ok=True)
    Path("artifacts/dataset_info.json").write_text(
        json.dumps(ds_info.model_dump(), indent=2, default=str),
        encoding="utf-8",
    )

    for model_id in ["Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-4B"]:
        print(f"\n=== recommend_hyperparams({model_id}) ===")
        rec = client.autoscientist.recommend_hyperparams(
            dataset_id=dataset_id,
            model=model_id,
        )
        print(json.dumps(rec.model_dump(), indent=2, default=str))


if __name__ == "__main__":
    main()

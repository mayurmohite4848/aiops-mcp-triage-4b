"""Launch, monitor, and download an Adaption AutoScientist fine-tuning run."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from adaption import Adaption


RUN_STATE_PATH = Path("artifacts/autoscientist_run.json")


def save_run(run_obj: object) -> dict:
    data = run_obj.model_dump() if hasattr(run_obj, "model_dump") else dict(run_obj)  # type: ignore[arg-type]
    RUN_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    RUN_STATE_PATH.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage AutoScientist run.")
    parser.add_argument("--launch", action="store_true", help="Launch new AutoScientist run.")
    parser.add_argument("--status", action="store_true", help="Check status of saved run.")
    parser.add_argument("--download", action="store_true", help="Download best checkpoint if ready.")
    parser.add_argument("--dataset-id", default="57d95fc0-f2dc-4495-99cf-c9743f084203")
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--max-iterations", type=int, default=3)
    parser.add_argument("--target-win-rate", type=float, default=0.8)
    args = parser.parse_args()

    load_dotenv()
    client = Adaption(api_key=os.environ["ADAPTION_API_KEY"])

    if args.launch:
        run = client.autoscientist.create(
            dataset_id=args.dataset_id,
            model=args.model,
            training_method="instruction",
            data_format="chat",
            column_mapping={
                "prompt": "original_prompt",
                "completion": "original_completion",
            },
            max_iterations=args.max_iterations,
            target_win_rate=args.target_win_rate,
            idempotency_key=f"aiops-mcp-{args.dataset_id}-{args.model}".replace("/", "-"),
        )
        data = save_run(run)
        print(json.dumps(data, indent=2, default=str))
        return

    if not RUN_STATE_PATH.exists():
        raise FileNotFoundError(f"No saved run at {RUN_STATE_PATH}; pass --launch first.")
    saved = json.loads(RUN_STATE_PATH.read_text(encoding="utf-8"))
    run_id = saved.get("id") or saved.get("experiment_id")
    if not run_id:
        raise RuntimeError(f"Could not find run id in {RUN_STATE_PATH}")

    if args.status:
        run = client.autoscientist.get(run_id)
        data = save_run(run)
        print(json.dumps(data, indent=2, default=str))

    if args.download:
        run = client.autoscientist.get(run_id)
        data = save_run(run)
        if data.get("status") != "succeeded" or not data.get("download_available"):
            raise RuntimeError(
                f"Run {run_id} not downloadable yet (status={data.get('status')}, download_available={data.get('download_available')})"
            )
        out_tgz = Path("artifacts/best-checkpoint.tgz")
        with client.autoscientist.with_streaming_response.download(run_id) as resp:
            resp.stream_to_file(out_tgz)
        print(f"Downloaded checkpoint to {out_tgz} ({out_tgz.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

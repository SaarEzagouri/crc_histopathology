"""Run the four baseline/SFT evaluation comparisons in fresh processes."""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from crc_histopathology.training.utils import read_json, utc_now, write_json_atomic


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create all eight fixed baseline/SFT evaluation conditions."
    )
    parser.add_argument("--repository-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/medgemma_brev/pilot_config.json"),
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("reports/brev_pilot"),
    )
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--gpu-indices", default="0,1,2,3")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _resolve(root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _run_job(
    root: Path,
    config: dict[str, Any],
    dataset: dict[str, Any],
    model: dict[str, Any],
    results_dir: Path,
    gpu_index: int,
    dry_run: bool,
) -> dict[str, Any]:
    language = str(dataset["language"])
    model_key = str(model["key"])
    precision = str(model["training_precision"])
    case_dir = (
        results_dir
        / "cases"
        / language
        / model_key
        / precision
        / f"batch-{int(model['batch_size'])}"
    )
    adapter = case_dir / "adapter"
    output_dir = results_dir / "evaluations" / language / model_key
    command = [
        sys.executable,
        "-m",
        "crc_histopathology.training.evaluate_sft",
        "--repository-root",
        str(root),
        "--model-id",
        model["id"],
        "--language",
        language,
        "--precision",
        precision,
        "--dataset",
        dataset["path"],
        "--adapter",
        str(adapter),
        "--output-dir",
        str(output_dir),
        "--batch-size",
        str(
            model.get(
                "evaluation_batch_size",
                config["evaluation"]["generation_batch_size"],
            )
        ),
        "--max-new-tokens",
        str(config["evaluation"]["max_new_tokens"]),
        "--bootstrap-replicates",
        str(config["evaluation"].get("bootstrap_replicates", 200)),
        "--bootstrap-seed",
        str(config["evaluation"].get("bootstrap_seed", 42)),
    ]
    prefix = f"CUDA_VISIBLE_DEVICES={gpu_index} "
    print(prefix + "+ " + " ".join(command), flush=True)
    if dry_run:
        return {
            "model": model_key,
            "language": language,
            "status": "dry-run",
            "gpu_index": gpu_index,
            "command": command,
        }
    if not adapter.is_dir():
        return {
            "model": model_key,
            "language": language,
            "status": "failed",
            "gpu_index": gpu_index,
            "error": f"Missing adapter: {adapter}",
        }
    output_dir.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    environment.setdefault("TOKENIZERS_PARALLELISM", "false")
    environment.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"
    )
    log_path = output_dir / "console.log"
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            command,
            cwd=root,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
            text=True,
        )
    if completed.returncode != 0:
        return {
            "model": model_key,
            "language": language,
            "status": "failed",
            "gpu_index": gpu_index,
            "elapsed_seconds": time.perf_counter() - started,
            "log": str(log_path),
            "command": command,
        }
    summary = read_json(output_dir / "evaluation_summary.json")
    return {
        "model": model_key,
        "language": language,
        "status": "completed",
        "gpu_index": gpu_index,
        "elapsed_seconds": time.perf_counter() - started,
        "summary_path": str(output_dir / "evaluation_summary.json"),
        "baseline_accuracy": summary["conditions"][0]["accuracy"],
        "sft_accuracy": summary["conditions"][1]["accuracy"],
        "accuracy_delta": summary["delta"]["accuracy"],
        "command": command,
    }


def main() -> int:
    args = _parse_args()
    root = args.repository_root.resolve()
    config = read_json(_resolve(root, args.config))
    results_dir = _resolve(root, args.results_dir)
    gpu_indices = [
        int(value.strip())
        for value in args.gpu_indices.split(",")
        if value.strip()
    ]
    if args.max_workers < 1 or args.max_workers > len(gpu_indices):
        raise ValueError(
            "max_workers must be positive and no greater than the GPU count."
        )
    jobs = [
        (dataset, model)
        for model in config["models"]
        for dataset in config["datasets"]
    ]
    matrix: dict[str, Any] = {
        "schema_version": "1.0",
        "created_at": utc_now(),
        "condition_count": 8,
        "max_workers": args.max_workers,
        "gpu_indices": gpu_indices,
        "one_job_per_gpu": True,
        "jobs": [],
    }
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=args.max_workers
    ) as executor:
        futures = [
            executor.submit(
                _run_job,
                root,
                config,
                dataset,
                model,
                results_dir,
                gpu_indices[index % len(gpu_indices)],
                args.dry_run,
            )
            for index, (dataset, model) in enumerate(jobs)
        ]
        for future in concurrent.futures.as_completed(futures):
            matrix["jobs"].append(future.result())
    matrix["wall_elapsed_seconds"] = time.perf_counter() - started
    matrix["status"] = (
        "dry-run"
        if args.dry_run
        else (
            "failed"
            if any(job["status"] == "failed" for job in matrix["jobs"])
            else "completed"
        )
    )
    output = results_dir / "evaluation_matrix.json"
    write_json_atomic(output, matrix)
    print(f"Evaluation matrix: {output}")
    return 1 if matrix["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())

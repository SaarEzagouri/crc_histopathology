"""Run isolated MedGemma sweeps, optionally parallel on one GPU per stream."""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from crc_histopathology.training.utils import (
    is_cuda_oom,
    read_json,
    slugify,
    utc_now,
    write_json_atomic,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run four fixed English/Hebrew 4B/27B MedGemma SFT jobs."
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
    parser.add_argument("--model", action="append", dest="models")
    parser.add_argument(
        "--language",
        action="append",
        dest="languages",
        choices=("en", "he"),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="Concurrent streams. Use at most one worker per physical GPU.",
    )
    parser.add_argument(
        "--gpu-indices",
        help="Comma-separated physical GPU indices assigned to workers.",
    )
    return parser.parse_args()


def _resolve(root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _case_key(
    language: str, model: str, precision: str, batch_size: int
) -> str:
    return f"{language}/{model}/{precision}/batch-{batch_size}"


def _command(
    root: Path,
    config: dict[str, Any],
    dataset: dict[str, Any],
    model: dict[str, Any],
    precision: dict[str, Any],
    batch_size: int,
    case_dir: Path,
    max_steps: int | None,
) -> list[str]:
    benchmark = config["benchmark"]
    lora = config["lora"]
    steps = max_steps if max_steps is not None else int(benchmark["max_steps"])
    return [
        sys.executable,
        "-m",
        "crc_histopathology.training.train_sft",
        "--repository-root",
        str(root),
        "--model-id",
        model["id"],
        "--precision",
        precision["name"],
        "--dataset",
        dataset["path"],
        "--output-dir",
        str(case_dir),
        "--per-device-train-batch-size",
        str(batch_size),
        "--per-device-eval-batch-size",
        str(benchmark["per_device_eval_batch_size"]),
        "--gradient-accumulation-steps",
        str(
            model.get(
                "gradient_accumulation_steps",
                benchmark["gradient_accumulation_steps"],
            )
        ),
        "--max-steps",
        str(steps),
        "--num-train-epochs",
        str(benchmark["num_train_epochs"]),
        "--train-limit",
        str(benchmark["train_limit"]),
        "--eval-limit",
        str(benchmark["eval_limit"]),
        "--warmup-steps",
        str(benchmark["warmup_steps"]),
        "--learning-rate",
        str(benchmark["learning_rate"]),
        "--max-grad-norm",
        str(benchmark["max_grad_norm"]),
        "--lora-rank",
        str(lora["rank"]),
        "--lora-alpha",
        str(lora["alpha"]),
        "--lora-dropout",
        str(lora["dropout"]),
        "--seed",
        str(config["seed"]),
        "--dataloader-num-workers",
        str(benchmark["dataloader_num_workers"]),
        *(
            ["--save-adapter"]
            if bool(benchmark.get("save_adapter", False))
            else []
        ),
    ]


def _case_result(
    case_dir: Path,
    command: list[str],
    exit_code: int,
) -> dict[str, Any]:
    manifest_path = case_dir / "run_manifest.json"
    log_path = case_dir / "console.log"
    log = (
        log_path.read_text(encoding="utf-8", errors="replace")
        if log_path.exists()
        else ""
    )
    if manifest_path.exists():
        payload = read_json(manifest_path)
        status = str(payload.get("status", "failed"))
        if status not in {"completed", "oom"}:
            status = "oom" if is_cuda_oom(log) else "failed"
            payload["status"] = status
            payload["failure"] = {
                "message": "Training subprocess exited before completion."
            }
            write_json_atomic(manifest_path, payload)
    else:
        status = "oom" if is_cuda_oom(log) else "failed"
        payload = {
            "schema_version": "1.0",
            "status": status,
            "failure": {"message": "Training process did not write a manifest."},
        }
        write_json_atomic(manifest_path, payload)
    return {
        "case": case_dir.name,
        "status": status,
        "exit_code": exit_code,
        "manifest": str(manifest_path),
        "command": command,
    }


def _largest_passing(cases: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[str, str, str], dict[str, int | None]] = {}
    for case in cases:
        if case["status"] == "dry-run":
            continue
        key = (case["language"], case["model"], case["precision"])
        state = grouped.setdefault(
            key,
            {"largest_passing_batch_size": None, "first_oom_batch_size": None},
        )
        batch = int(case["batch_size"])
        if case["status"] == "completed":
            current = state["largest_passing_batch_size"]
            if current is None or batch > current:
                state["largest_passing_batch_size"] = batch
        elif case["status"] == "oom":
            current = state["first_oom_batch_size"]
            if current is None or batch < current:
                state["first_oom_batch_size"] = batch
    return {
        f"{language}:{model}:{precision}": values
        for (language, model, precision), values in grouped.items()
    }


def _resume_result(
    *,
    key: str,
    language: str,
    model: str,
    precision: str,
    batch_size: int,
    manifest_path: Path,
    gpu_index: int | None,
) -> dict[str, Any]:
    previous = read_json(manifest_path)
    return {
        "key": key,
        "language": language,
        "model": model,
        "precision": precision,
        "batch_size": batch_size,
        "gpu_index": gpu_index,
        "status": previous["status"],
        "exit_code": 0 if previous["status"] == "completed" else 86,
        "manifest": str(manifest_path),
        "resumed": True,
    }


def _run_stream(
    *,
    root: Path,
    results_dir: Path,
    config: dict[str, Any],
    dataset: dict[str, Any],
    model: dict[str, Any],
    precision: dict[str, Any],
    batch_sizes: list[int],
    max_steps: int | None,
    overwrite: bool,
    dry_run: bool,
    continue_after_oom: bool,
    gpu_index: int | None,
) -> list[dict[str, Any]]:
    language = str(dataset["language"])
    model_key = str(model["key"])
    precision_key = str(precision["name"])
    results: list[dict[str, Any]] = []
    for batch_size in batch_sizes:
        key = _case_key(language, model_key, precision_key, batch_size)
        case_dir = (
            results_dir
            / "cases"
            / slugify(language)
            / slugify(model_key)
            / slugify(precision_key)
            / f"batch-{batch_size}"
        )
        manifest_path = case_dir / "run_manifest.json"
        if (
            manifest_path.exists()
            and not overwrite
            and read_json(manifest_path).get("status") in {"completed", "oom"}
        ):
            result = _resume_result(
                key=key,
                language=language,
                model=model_key,
                precision=precision_key,
                batch_size=batch_size,
                manifest_path=manifest_path,
                gpu_index=gpu_index,
            )
            results.append(result)
            print(f"[GPU {gpu_index}] skip {key}: {result['status']}")
            if result["status"] == "oom" and not continue_after_oom:
                break
            continue

        case_dir.mkdir(parents=True, exist_ok=True)
        command = _command(
            root,
            config,
            dataset,
            model,
            precision,
            batch_size,
            case_dir,
            max_steps,
        )
        prefix = (
            f"CUDA_VISIBLE_DEVICES={gpu_index} "
            if gpu_index is not None
            else ""
        )
        print(prefix + "+ " + " ".join(command), flush=True)
        if dry_run:
            results.append(
                {
                    "key": key,
                    "language": language,
                    "model": model_key,
                    "precision": precision_key,
                    "batch_size": batch_size,
                    "gpu_index": gpu_index,
                    "status": "dry-run",
                    "command": command,
                }
            )
            continue

        environment = os.environ.copy()
        environment.setdefault("TOKENIZERS_PARALLELISM", "false")
        environment.setdefault(
            "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"
        )
        if gpu_index is not None:
            environment["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
        log_path = case_dir / "console.log"
        case_started = time.perf_counter()
        with log_path.open("w", encoding="utf-8") as log:
            completed = subprocess.run(
                command,
                cwd=root,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
        result = _case_result(case_dir, command, completed.returncode)
        elapsed = time.perf_counter() - case_started
        result.update(
            {
                "key": key,
                "language": language,
                "model": model_key,
                "precision": precision_key,
                "batch_size": batch_size,
                "gpu_index": gpu_index,
                "elapsed_seconds": elapsed,
            }
        )
        manifest = read_json(Path(result["manifest"]))
        manifest.setdefault(
            "settings",
            {
                "model_id": model["id"],
                "precision": precision["name"],
                "dataset_path": str(dataset["path"]),
                "language": language,
                "output_dir": str(case_dir),
                "per_device_train_batch_size": batch_size,
                "gradient_accumulation_steps": int(
                    model.get(
                        "gradient_accumulation_steps",
                        config["benchmark"]["gradient_accumulation_steps"],
                    )
                ),
            },
        )
        manifest["settings"].setdefault("language", language)
        manifest["settings"].setdefault("dataset_path", str(dataset["path"]))
        manifest["settings"].setdefault("assigned_gpu_index", gpu_index)
        manifest.setdefault("elapsed_seconds", elapsed)
        write_json_atomic(Path(result["manifest"]), manifest)
        results.append(result)
        print(
            f"[GPU {gpu_index}] {key}: {result['status']} ({elapsed:.1f}s)"
        )
        if result["status"] == "oom" and not continue_after_oom:
            break
        if result["status"] == "failed":
            break
    return results


def _selected_rows(
    values: list[dict[str, Any]],
    selected: set[str],
    key: str,
) -> list[dict[str, Any]]:
    rows = [value for value in values if not selected or value[key] in selected]
    missing = selected.difference(str(value[key]) for value in rows)
    if missing:
        raise ValueError(f"Unknown {key} values: {', '.join(sorted(missing))}")
    return rows


def main() -> int:
    args = _parse_args()
    root = args.repository_root.resolve()
    config = read_json(_resolve(root, args.config))
    results_dir = _resolve(root, args.results_dir)
    selected_models = set(args.models or ())
    selected_languages = set(args.languages or ())
    model_rows = _selected_rows(config["models"], selected_models, "key")
    dataset_rows = _selected_rows(
        config["datasets"], selected_languages, "language"
    )
    if args.max_workers < 1:
        raise ValueError("max_workers must be at least 1.")
    fixed_batch_sizes: dict[str, list[int]] = {}
    target_effective_batch = int(config["benchmark"]["effective_batch_size"])
    for model in model_rows:
        batch_size = int(model["batch_size"])
        if batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        accumulation = int(
            model.get(
                "gradient_accumulation_steps",
                config["benchmark"]["gradient_accumulation_steps"],
            )
        )
        if batch_size * accumulation != target_effective_batch:
            raise ValueError(
                f"{model['key']} effective batch is {batch_size * accumulation}, "
                f"expected {target_effective_batch}."
            )
        fixed_batch_sizes[str(model["key"])] = [batch_size]

    if args.gpu_indices:
        gpu_indices = [
            int(value.strip())
            for value in args.gpu_indices.split(",")
            if value.strip()
        ]
    else:
        gpu_indices = list(config["parallelism"]["cuda_visible_devices"])
    if len(set(gpu_indices)) != len(gpu_indices):
        raise ValueError("GPU indices must be unique.")
    if args.max_workers > len(gpu_indices) and not args.dry_run:
        raise ValueError(
            f"max_workers={args.max_workers} exceeds {len(gpu_indices)} "
            "configured GPUs; use one process per GPU."
        )
    max_workers = min(args.max_workers, len(gpu_indices))

    # Start both 27B language jobs before the shorter 4B jobs.
    model_rows = sorted(
        model_rows,
        key=lambda model: 0 if str(model["key"]).startswith("medgemma-27b") else 1,
    )
    streams: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = [
        (dataset, model, {"name": str(model["training_precision"])})
        for model in model_rows
        for dataset in dataset_rows
    ]
    results_dir.mkdir(parents=True, exist_ok=True)
    matrix: dict[str, Any] = {
        "schema_version": "2.0",
        "started_at": utc_now(),
        "config_path": str(_resolve(root, args.config)),
        "dry_run": args.dry_run,
        "max_workers": max_workers,
        "gpu_indices": gpu_indices,
        "experiment_count": 4,
        "case_stream_count": len(streams),
        "cases": [],
    }
    matrix_path = results_dir / "matrix_summary.json"
    started = time.perf_counter()
    if args.dry_run:
        for index, (dataset, model, precision) in enumerate(streams):
            gpu_index = gpu_indices[index % len(gpu_indices)]
            matrix["cases"].extend(
                _run_stream(
                    root=root,
                    results_dir=results_dir,
                    config=config,
                    dataset=dataset,
                    model=model,
                    precision=precision,
                    batch_sizes=fixed_batch_sizes[str(model["key"])],
                    max_steps=None,
                    overwrite=args.overwrite,
                    dry_run=True,
                    continue_after_oom=False,
                    gpu_index=gpu_index,
                )
            )
    else:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=max_workers
        ) as executor:
            futures = []
            for index, (dataset, model, precision) in enumerate(streams):
                futures.append(
                    executor.submit(
                        _run_stream,
                        root=root,
                        results_dir=results_dir,
                        config=config,
                        dataset=dataset,
                        model=model,
                        precision=precision,
                        batch_sizes=fixed_batch_sizes[str(model["key"])],
                        max_steps=None,
                        overwrite=args.overwrite,
                        dry_run=False,
                        continue_after_oom=False,
                        gpu_index=gpu_indices[index % len(gpu_indices)],
                    )
                )
            for future in concurrent.futures.as_completed(futures):
                matrix["cases"].extend(future.result())
                write_json_atomic(matrix_path, matrix)

    matrix["finished_at"] = utc_now()
    matrix["wall_elapsed_seconds"] = time.perf_counter() - started
    matrix["sum_subprocess_elapsed_seconds"] = sum(
        float(case.get("elapsed_seconds") or 0.0)
        for case in matrix["cases"]
        if case["status"] != "dry-run"
    )
    matrix["thresholds"] = _largest_passing(matrix["cases"])
    matrix["status"] = (
        "dry-run"
        if args.dry_run
        else (
            "failed"
            if any(case["status"] == "failed" for case in matrix["cases"])
            else (
                "blocked"
                if any(case["status"] == "oom" for case in matrix["cases"])
                else "completed"
            )
        )
    )
    write_json_atomic(matrix_path, matrix)
    print(f"Matrix summary: {matrix_path}")
    return 1 if matrix["status"] in {"failed", "blocked"} else 0


if __name__ == "__main__":
    raise SystemExit(main())

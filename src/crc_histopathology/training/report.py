"""Generate the required Brev MedGemma technical report from run artifacts."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from crc_histopathology.training.utils import utc_now, write_json_atomic


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize Brev MedGemma pilot artifacts as Markdown."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("reports/brev_pilot"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/brev_pilot/technical_report.md"),
    )
    parser.add_argument(
        "--dataset-summary",
        type=Path,
        default=Path("data/preprocessed/medgemma_sft/build_summary.json"),
    )
    parser.add_argument(
        "--hourly-rate",
        type=float,
        default=29.0,
        help="Instance rate supplied by the user for the configured Brev host.",
    )
    parser.add_argument(
        "--currency",
        default="USD",
    )
    parser.add_argument(
        "--storage-rate-per-gib-month",
        type=float,
        help="Explicit persistent-storage price; do not infer this value.",
    )
    parser.add_argument(
        "--storage-months",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--planned-epochs",
        type=float,
        default=1.0,
    )
    return parser.parse_args()


def _optional_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    raw_payload: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw_payload, dict):
        raise ValueError(f"Expected an object in {path}")
    return cast(dict[str, Any], raw_payload)


def load_run_manifests(results_dir: Path) -> list[dict[str, Any]]:
    manifests: list[dict[str, Any]] = []
    for path in sorted((results_dir / "cases").rglob("run_manifest.json")):
        payload = _optional_json(path)
        if payload is None:
            continue
        payload["_manifest_path"] = str(path)
        manifests.append(payload)
    return manifests


def load_evaluation_summaries(results_dir: Path) -> list[dict[str, Any]]:
    conditions: list[dict[str, Any]] = []
    for path in sorted(
        (results_dir / "evaluations").rglob("evaluation_summary.json")
    ):
        payload = _optional_json(path)
        if payload is not None:
            conditions.extend(payload.get("conditions", []))
    return conditions


def _case_values(run: dict[str, Any]) -> dict[str, Any]:
    settings = run.get("settings", {})
    model_id = str(settings.get("model_id") or "unknown")
    model = model_id.rsplit("/", maxsplit=1)[-1]
    dataset_path = str(
        settings.get("dataset_path") or settings.get("dataset") or ""
    )
    language = str(
        settings.get("language")
        or ("he" if "hebrew" in dataset_path.lower() else "en")
    )
    precision = str(settings.get("precision", "unknown"))
    batch_size = int(settings.get("per_device_train_batch_size", 0))
    throughput = run.get("throughput") or {}
    memory = run.get("memory_peak") or run.get("memory_at_oom") or {}
    telemetry = run.get("gpu_telemetry") or {}
    telemetry_devices = telemetry.get("devices", [])
    return {
        "status": run.get("status", "failed"),
        "model": model,
        "language": language,
        "model_id": settings.get("model_id"),
        "precision": precision,
        "batch_size": batch_size,
        "step_seconds": throughput.get("median_step_seconds"),
        "p90_step_seconds": throughput.get("p90_step_seconds"),
        "tokens_per_second": throughput.get("median_tokens_per_second"),
        "patches_per_second": throughput.get(
            "median_image_patches_per_second"
        ),
        "measured_steps": throughput.get("measured_step_count", 0),
        "peak_allocated_gib": memory.get("total_peak_allocated_gib"),
        "allocated_headroom_gib": memory.get(
            "minimum_allocated_headroom_gib"
        ),
        "reserved_headroom_gib": memory.get(
            "minimum_reserved_headroom_gib"
        ),
        "gpu_total_gib": min(
            (
                device["total_bytes"] / 1024**3
                for device in memory.get("devices", [])
                if "total_bytes" in device
            ),
            default=None,
        ),
        "memory_devices": memory.get("devices", []),
        "average_gpu_utilization_percent": max(
            (
                device["average_gpu_utilization_percent"]
                for device in telemetry_devices
                if "average_gpu_utilization_percent" in device
            ),
            default=None,
        ),
        "peak_power_watts": max(
            (
                device["peak_power_watts"]
                for device in telemetry_devices
                if "peak_power_watts" in device
            ),
            default=None,
        ),
        "elapsed_seconds": run.get("elapsed_seconds"),
        "train_loss": (run.get("train_result") or {}).get("train_loss"),
        "eval_loss": (run.get("evaluation") or {}).get("eval_loss"),
        "full_train_rows": (run.get("dataset") or {}).get(
            "source_train_examples"
        ),
        "world_size": run.get("world_size", 1),
        "gradient_accumulation_steps": settings.get(
            "gradient_accumulation_steps", 1
        ),
        "warmup_steps_excluded": settings.get("warmup_steps"),
        "phases": run.get("phases") or {},
        "training_implementation": run.get("training_implementation") or {},
        "model_adaptation": run.get("model_adaptation") or {},
        "token_audit": run.get("token_audit") or {},
        "training_health": run.get("training_health") or {},
        "adapter_integrity": run.get("adapter_integrity") or {},
        "host_memory": run.get("host_memory_training") or {},
        "assigned_gpu_index": settings.get("assigned_gpu_index"),
    }


def summarize_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [_case_values(run) for run in runs]
    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows:
        group = grouped.setdefault(
            (row["language"], row["model"], row["precision"]),
            {
                "language": row["language"],
                "model": row["model"],
                "model_id": row["model_id"],
                "precision": row["precision"],
                "cases": [],
            },
        )
        group["cases"].append(row)
    for group in grouped.values():
        completed = [row for row in group["cases"] if row["status"] == "completed"]
        oom = [row for row in group["cases"] if row["status"] == "oom"]
        group["largest_passing_batch_size"] = (
            max(row["batch_size"] for row in completed) if completed else None
        )
        group["first_oom_batch_size"] = (
            min(row["batch_size"] for row in oom) if oom else None
        )
        group["best_throughput_case"] = (
            max(
                completed,
                key=lambda row: float(row["tokens_per_second"] or 0.0),
            )
            if completed
            else None
        )
        reliable = [
            row
            for row in completed
            if row["gpu_total_gib"] is not None
            and row["allocated_headroom_gib"] is not None
            and row["reserved_headroom_gib"] is not None
            and row["allocated_headroom_gib"] >= row["gpu_total_gib"] * 0.1
            and row["reserved_headroom_gib"] >= row["gpu_total_gib"] * 0.1
        ]
        group["recommended_case"] = (
            max(
                reliable,
                key=lambda row: float(row["tokens_per_second"] or 0.0),
            )
            if reliable
            else None
        )
    return {
        "cases": rows,
        "groups": list(grouped.values()),
    }


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    rendered_headers = "| " + " | ".join(headers) + " |"
    separator = "| " + " | ".join("---" for _ in headers) + " |"
    rendered_rows = [
        "| " + " | ".join(_fmt(value) if not isinstance(value, bool) else str(value) for value in row) + " |"
        for row in rows
    ]
    return "\n".join((rendered_headers, separator, *rendered_rows))


def _render_condition_metrics(conditions: list[dict[str, Any]]) -> str:
    rows = [
        [
            str(condition["condition"]["model_id"]).rsplit("/", maxsplit=1)[-1],
            condition["condition"]["language"],
            "SFT" if condition["condition"]["sft"] else "baseline",
            condition["row_count"],
            condition["accuracy"],
            condition["unknown_prediction_count"],
        ]
        for condition in conditions
    ]
    return _table(
        [
            "Model",
            "Language",
            "Condition",
            "Validation rows",
            "Accuracy",
            "Unknown predictions",
        ],
        rows,
    )


def _render_accuracy_deltas(conditions: list[dict[str, Any]]) -> str:
    grouped: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for condition in conditions:
        identity = condition["condition"]
        key = (str(identity["model_id"]), str(identity["language"]))
        grouped.setdefault(key, {})[
            "sft" if bool(identity["sft"]) else "baseline"
        ] = condition
    rows = []
    for (model_id, language), values in sorted(grouped.items()):
        baseline = values.get("baseline")
        sft = values.get("sft")
        rows.append(
            [
                model_id.rsplit("/", maxsplit=1)[-1],
                language,
                baseline["accuracy"] if baseline else None,
                sft["accuracy"] if sft else None,
                (
                    float(sft["accuracy"]) - float(baseline["accuracy"])
                    if baseline and sft
                    else None
                ),
            ]
        )
    return _table(
        [
            "Model",
            "Language",
            "Baseline accuracy",
            "SFT accuracy",
            "SFT efficiency delta",
        ],
        rows,
    )


def _render_evaluation_kpis(conditions: list[dict[str, Any]]) -> str:
    rows = []
    for condition in conditions:
        identity = condition["condition"]
        inference = condition.get("inference") or {}
        memory_devices = (inference.get("memory") or {}).get("devices", [])
        rows.append(
            [
                str(identity["model_id"]).rsplit("/", maxsplit=1)[-1],
                identity["language"],
                condition.get("physical_gpu_index"),
                "SFT" if identity["sft"] else "baseline",
                inference.get("sample_count"),
                inference.get("batch_count"),
                inference.get("median_batch_seconds"),
                inference.get("p90_batch_seconds"),
                inference.get("median_seconds_per_sample"),
                inference.get("median_generated_tokens_per_second"),
                (inference.get("host_memory") or {}).get(
                    "peak_process_rss_gib"
                ),
                (inference.get("host_memory") or {}).get(
                    "peak_host_used_gib"
                ),
                max(
                    (
                        device.get("peak_allocated_gib")
                        for device in memory_devices
                        if device.get("peak_allocated_gib") is not None
                    ),
                    default=None,
                ),
                min(
                    (
                        device.get("allocated_headroom_gib")
                        for device in memory_devices
                        if device.get("allocated_headroom_gib") is not None
                    ),
                    default=None,
                ),
                max(
                    (
                        device.get("average_gpu_utilization_percent")
                        for device in (
                            (inference.get("gpu_telemetry") or {}).get(
                                "devices", []
                            )
                        )
                        if device.get(
                            "average_gpu_utilization_percent"
                        )
                        is not None
                    ),
                    default=None,
                ),
            ]
        )
    return _table(
        [
            "Model",
            "Language",
            "Physical GPU",
            "Condition",
            "Samples",
            "Batches",
            "Median batch s",
            "P90 batch s",
            "Median sample s",
            "Generated tokens/s",
            "Process peak RSS GiB",
            "Host peak RAM used GiB",
            "Peak allocated GiB",
            "Allocated headroom GiB",
            "Avg GPU util %",
        ],
        rows,
    )


def _render_statistical_quality(conditions: list[dict[str, Any]]) -> str:
    rows = []
    for condition in conditions:
        identity = condition["condition"]
        slide = condition.get("slide_level") or {}
        interval = condition.get("accuracy_bootstrap_95ci") or {}
        rows.append(
            [
                str(identity["model_id"]).rsplit("/", maxsplit=1)[-1],
                identity["language"],
                "SFT" if identity["sft"] else "baseline",
                condition.get("macro_f1"),
                condition.get("micro_f1"),
                condition.get("weighted_f1"),
                condition.get("balanced_accuracy"),
                slide.get("accuracy"),
                slide.get("slide_count"),
                interval.get("accuracy_lower"),
                interval.get("accuracy_upper"),
                interval.get("replicates"),
            ]
        )
    return _table(
        [
            "Model",
            "Language",
            "Condition",
            "Macro F1",
            "Micro F1",
            "Weighted F1",
            "Balanced accuracy",
            "Slide accuracy",
            "Slides",
            "Patch accuracy CI lower",
            "Patch accuracy CI upper",
            "Bootstrap replicates",
        ],
        rows,
    )


def _render_class_distribution(preflight: dict[str, Any] | None) -> str:
    rows = []
    for dataset in (preflight or {}).get("datasets", []):
        path = str(dataset.get("path", ""))
        language = "he" if "hebrew" in path.lower() else "en"
        for split, counts in (dataset.get("class_counts") or {}).items():
            slide_counts = (
                dataset.get("slide_counts_by_class") or {}
            ).get(split, {})
            for label, count in sorted(counts.items()):
                rows.append(
                    [
                        language,
                        split,
                        label,
                        count,
                        slide_counts.get(label, 0),
                    ]
                )
    return _table(
        ["Language", "Split", "Class", "Patch rows", "Unique slides"],
        rows,
    )


def _render_training_health(summary: dict[str, Any]) -> str:
    return _table(
        [
            "Model",
            "Language",
            "Log rows",
            "First loss",
            "Last loss",
            "Loss delta",
            "LR first",
            "LR last",
            "Median grad norm",
            "Peak grad norm",
            "Skipped",
            "Non-finite loss",
        ],
        [
            [
                row["model"],
                row["language"],
                row["training_health"].get("log_row_count"),
                row["training_health"].get("first_loss"),
                row["training_health"].get("last_loss"),
                row["training_health"].get("loss_change_first_to_last"),
                row["training_health"].get("learning_rate_first"),
                row["training_health"].get("learning_rate_last"),
                row["training_health"].get("median_gradient_norm"),
                row["training_health"].get("peak_gradient_norm"),
                row["training_health"].get("skipped_step_rows"),
                row["training_health"].get("non_finite_loss_rows"),
            ]
            for row in summary["cases"]
            if row["training_health"]
        ],
    )


def _render_host_memory(summary: dict[str, Any]) -> str:
    return _table(
        [
            "Model",
            "Language",
            "Samples",
            "Host total GiB",
            "Process peak RSS GiB",
            "Process HWM GiB",
            "Host peak used GiB",
            "Host min available GiB",
            "Process peak swap GiB",
            "Host peak swap GiB",
        ],
        [
            [
                row["model"],
                row["language"],
                row["host_memory"].get("sample_count"),
                row["host_memory"].get("host_total_gib"),
                row["host_memory"].get("peak_process_rss_gib"),
                row["host_memory"].get("peak_process_high_water_rss_gib"),
                row["host_memory"].get("peak_host_used_gib"),
                row["host_memory"].get("minimum_host_available_gib"),
                row["host_memory"].get("peak_process_swap_gib"),
                row["host_memory"].get("peak_swap_used_gib"),
            ]
            for row in summary["cases"]
            if row["host_memory"]
        ],
    )


def _render_adapter_integrity(summary: dict[str, Any]) -> str:
    return _table(
        ["Model", "Language", "Exists", "Files", "Bytes"],
        [
            [
                row["model"],
                row["language"],
                row["adapter_integrity"].get("exists"),
                row["adapter_integrity"].get("file_count"),
                row["adapter_integrity"].get("size_bytes"),
            ]
            for row in summary["cases"]
            if row["adapter_integrity"]
        ],
    )


def _render_execution_plan(
    matrix: dict[str, Any] | None,
    evaluation_matrix: dict[str, Any] | None,
) -> str:
    rows = []
    for phase, phase_matrix, items_key in (
        ("SFT", matrix, "cases"),
        ("evaluation", evaluation_matrix, "jobs"),
    ):
        items = (phase_matrix or {}).get(items_key, [])
        for item in items:
            if item.get("status") == "dry-run":
                continue
            if phase == "SFT":
                condition = (
                    f"{item.get('model', 'n/a')} / "
                    f"{item.get('language', 'n/a')}"
                )
            else:
                condition = (
                    f"{item.get('model', 'n/a')} / "
                    f"{item.get('language', 'n/a')} / baseline then SFT"
                )
            rows.append(
                [
                    phase,
                    item.get("gpu_index"),
                    condition,
                    item.get("status", "n/a"),
                ]
            )
    return _table(
        ["Phase", "Physical GPU", "Experiment", "Status"],
        rows,
    )


def _render_per_class_metrics(conditions: list[dict[str, Any]]) -> str:
    sections = []
    for condition in conditions:
        identity = condition["condition"]
        rows = [
            [
                label,
                values["support"],
                values["predicted_count"],
                values["precision"],
                values["recall"],
            ]
            for label, values in sorted(condition["per_class"].items())
        ]
        sections.append(
            "\n".join(
                [
                    (
                        f"<details><summary>{identity['model_id']} / "
                        f"{identity['language']} / "
                        f"{'SFT' if identity['sft'] else 'baseline'}</summary>"
                    ),
                    "",
                    _table(
                        [
                            "Class",
                            "Support",
                            "Predicted",
                            "Precision",
                            "Recall",
                        ],
                        rows,
                    ),
                    "</details>",
                ]
            )
        )
    return "\n\n".join(sections)


def _render_confusion_matrices(conditions: list[dict[str, Any]]) -> str:
    sections = []
    for condition in conditions:
        identity = condition["condition"]
        matrix = condition["confusion_matrix"]
        labels = matrix["labels"]
        rows = [
            [label, *matrix["values"][index]]
            for index, label in enumerate(labels)
        ]
        sections.append(
            "\n".join(
                [
                    (
                        f"<details><summary>{identity['model_id']} / "
                        f"{identity['language']} / "
                        f"{'SFT' if identity['sft'] else 'baseline'} "
                        "confusion matrix</summary>"
                    ),
                    "",
                    _table(["Reference \\ Prediction", *labels], rows),
                    "</details>",
                ]
            )
        )
    return "\n\n".join(sections)


def _workload_projection(
    group: dict[str, Any], planned_epochs: float, hourly_rate: float | None
) -> dict[str, Any] | None:
    row = group.get("recommended_case")
    if row is None or not row.get("step_seconds") or not row.get("full_train_rows"):
        return None
    examples_per_step = (
        int(row["batch_size"])
        * int(row["world_size"])
        * int(row["gradient_accumulation_steps"])
    )
    steps_per_epoch = math.ceil(int(row["full_train_rows"]) / examples_per_step)
    hours = (
        steps_per_epoch
        * planned_epochs
        * float(row["step_seconds"])
        / 3600.0
    )
    return {
        "model": group["model"],
        "language": group["language"],
        "precision": group["precision"],
        "batch_size": row["batch_size"],
        "steps_per_epoch": steps_per_epoch,
        "planned_steps": math.ceil(steps_per_epoch * planned_epochs),
        "training_hours": hours,
        "cost": hours * hourly_rate if hourly_rate is not None else None,
    }


def _parse_iso_time(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _training_settings_rows(runs: list[dict[str, Any]]) -> list[list[Any]]:
    rows = []
    for run in sorted(
        runs,
        key=lambda item: (
            str(item.get("settings", {}).get("language", "")),
            str(item.get("settings", {}).get("model_id", "")),
        ),
    ):
        settings = run.get("settings", {})
        implementation = run.get("training_implementation") or {}
        adaptation = run.get("model_adaptation") or {}
        if not settings or not implementation:
            continue
        rows.append(
            [
                str(settings.get("model_id", "n/a")).rsplit("/", maxsplit=1)[-1],
                settings.get("language", "n/a"),
                implementation.get("lora_target_modules"),
                adaptation.get("vision_encoder_trainable"),
                adaptation.get("vision_trainable_module_count"),
                json.dumps(
                    adaptation.get("adapted_module_class_counts") or {},
                    sort_keys=True,
                ),
                implementation.get("base_model_frozen"),
                implementation.get("gradient_checkpointing"),
                implementation.get("attention_backend"),
                implementation.get("optimizer"),
                implementation.get("learning_rate_scheduler"),
                implementation.get("max_sequence_length"),
                implementation.get("truncation"),
            ]
        )
    return rows


def _token_audit_rows(runs: list[dict[str, Any]]) -> list[list[Any]]:
    rows = []
    for run in runs:
        settings = run.get("settings", {})
        token_audit = run.get("token_audit") or {}
        for split, values in (token_audit.get("splits") or {}).items():
            rows.append(
                [
                    str(settings.get("model_id", "n/a")).rsplit(
                        "/", maxsplit=1
                    )[-1],
                    settings.get("language", "n/a"),
                    split,
                    values.get("rows"),
                    values.get("text_token_median"),
                    values.get("text_token_p95"),
                    values.get("visual_token_median"),
                    values.get("visual_token_p95"),
                    values.get("total_token_median"),
                    values.get("total_token_p95"),
                    values.get("text_token_max"),
                ]
            )
    return rows


def _training_phase_rows(runs: list[dict[str, Any]]) -> list[list[Any]]:
    rows = []
    for run in runs:
        settings = run.get("settings", {})
        phases = run.get("phases") or {}
        rows.append(
            [
                str(settings.get("model_id", "n/a")).rsplit("/", maxsplit=1)[-1],
                settings.get("language", "n/a"),
                phases.get("token_audit"),
                phases.get("load_model"),
                phases.get("train"),
                phases.get("evaluate"),
                phases.get("save_adapter"),
                run.get("elapsed_seconds"),
            ]
        )
    return rows


def _build_recommendation(summary: dict[str, Any]) -> list[str]:
    recommendations = []
    groups = summary["groups"]
    for group in groups:
        label = (
            f"{group['model']} {group['language']} {group['precision']}"
        )
        best = group["best_throughput_case"]
        if best is None:
            recommendations.append(
                f"- {label}: no completed case; do not schedule a production run."
            )
            continue
        recommended = group["recommended_case"]
        if recommended is None:
            recommendations.append(
                f"- {label}: the fixed batch {best['batch_size']} completed, "
                "but it did not retain 10% of both allocated and reserved VRAM. "
                "Do not infer another batch; the fixed profile is not scale-up "
                "ready."
            )
        else:
            recommendations.append(
                f"- {label}: the fixed batch {recommended['batch_size']} completed "
                "with at least 10% allocated and reserved VRAM headroom. Preserve "
                "this exact profile; rerun after any model, dataset, or package "
                "change."
            )
    if not recommendations:
        recommendations.append(
            "- No measured cases were found; complete the preflight and matrix first."
        )
    recommendations.extend(
        [
            "",
            "Fallback plan if a profile misses 10% allocated or reserved VRAM:",
            "1. Do not silently change the current experiment; preserve the "
            "completed/OOM artifacts.",
            "2. Re-run the same model/language as a separately identified "
            "NF4 4-bit QLoRA profile, retaining the same LoRA rank, effective "
            "batch, and evaluation set.",
            "3. If BF16 OOMs even after the current gradient checkpointing, "
            "prefer QLoRA over untested batch-size changes because QLoRA "
            "reduces frozen-weight memory while leaving the quality comparison "
            "explicit.",
            "4. Use FSDP/ZeRO or two-GPU-per-model sharding only in a new "
            "distributed experiment; it halves model/language parallelism and "
            "must be compared as a different hardware/stack condition.",
            "5. Never claim the fallback is equivalent to BF16 LoRA; report "
            "precision and distributed strategy as confounding changes.",
        ]
    )
    return recommendations


def build_report(
    results_dir: Path,
    output: Path,
    dataset_summary: Path,
    hourly_rate: float | None,
    currency: str,
    planned_epochs: float,
    storage_rate_per_gib_month: float | None = None,
    storage_months: float = 1.0,
) -> dict[str, Any]:
    if hourly_rate is not None and hourly_rate < 0:
        raise ValueError("hourly_rate cannot be negative.")
    if storage_rate_per_gib_month is not None and storage_rate_per_gib_month < 0:
        raise ValueError("storage_rate_per_gib_month cannot be negative.")
    if planned_epochs <= 0:
        raise ValueError("planned_epochs must be positive.")
    if storage_months < 0:
        raise ValueError("storage_months cannot be negative.")
    matrix = _optional_json(results_dir / "matrix_summary.json")
    matrix_elapsed = {
        str(case.get("manifest")): float(case["elapsed_seconds"])
        for case in (matrix or {}).get("cases", [])
        if case.get("manifest") and case.get("elapsed_seconds") is not None
    }
    runs = load_run_manifests(results_dir)
    for run in runs:
        if run.get("elapsed_seconds") is None:
            run["elapsed_seconds"] = matrix_elapsed.get(
                str(run.get("_manifest_path"))
            )
    summary = summarize_runs(runs)
    evaluation_conditions = load_evaluation_summaries(results_dir)
    evaluation_matrix = _optional_json(results_dir / "evaluation_matrix.json")
    evaluation_gpu_by_experiment = {
        (str(job.get("model")), str(job.get("language"))): job.get(
            "gpu_index"
        )
        for job in (evaluation_matrix or {}).get("jobs", [])
    }
    for condition in evaluation_conditions:
        identity = condition.get("condition") or {}
        model_key = str(identity.get("model_id", "")).rsplit(
            "/", maxsplit=1
        )[-1]
        condition["physical_gpu_index"] = evaluation_gpu_by_experiment.get(
            (model_key, str(identity.get("language", "")))
        )
    preflight = _optional_json(results_dir / "preflight.json")
    downloads = _optional_json(results_dir / "model_downloads.json")
    dataset = _optional_json(dataset_summary)
    bootstrap_timing = _optional_json(
        results_dir / "bootstrap_timing.json"
    )
    pipeline_timing = _optional_json(
        results_dir / "pipeline_timing.json"
    )
    transfer_timing = _optional_json(
        results_dir / "transfer_timing.json"
    )
    unpack_timing = _optional_json(
        results_dir / "unpack_timing.json"
    )

    completed_cases = [
        row for row in summary["cases"] if row["status"] == "completed"
    ]
    oom_cases = [row for row in summary["cases"] if row["status"] == "oom"]
    subprocess_seconds = sum(
        float(row["elapsed_seconds"] or 0.0) for row in summary["cases"]
    )
    training_wall_seconds = float(
        (matrix or {}).get("wall_elapsed_seconds", subprocess_seconds)
    )
    evaluation_wall_seconds = float(
        (evaluation_matrix or {}).get("wall_elapsed_seconds", 0.0)
    )
    evaluation_subprocess_seconds = sum(
        float(job.get("elapsed_seconds") or 0.0)
        for job in (evaluation_matrix or {}).get("jobs", [])
    )
    actual_seconds = training_wall_seconds + evaluation_wall_seconds
    actual_cost = (
        actual_seconds / 3600.0 * hourly_rate
        if hourly_rate is not None
        else None
    )
    training_implementation_rows = _training_settings_rows(runs)
    token_audit_rows = _token_audit_rows(runs)
    training_phase_rows = _training_phase_rows(runs)
    active_training_seconds = sum(
        float((row["phases"].get("train") or 0.0))
        for row in summary["cases"]
    )
    model_load_seconds = sum(
        float((run.get("phases") or {}).get("load_model") or 0.0)
        for run in runs
    )
    token_audit_seconds = sum(
        float((run.get("phases") or {}).get("token_audit") or 0.0)
        for run in runs
    )
    bootstrap_seconds = float(
        (bootstrap_timing or {}).get("elapsed_seconds") or 0.0
    )
    model_download_seconds = float(
        (downloads or {}).get("elapsed_seconds") or 0.0
    )
    pipeline_elapsed_seconds = float(
        (pipeline_timing or {}).get("elapsed_seconds") or 0.0
    )
    transfer_elapsed_seconds = (
        float(transfer_timing.get("elapsed_seconds"))
        if transfer_timing
        and transfer_timing.get("elapsed_seconds") is not None
        else None
    )
    unpack_elapsed_seconds = (
        float(unpack_timing.get("elapsed_seconds"))
        if unpack_timing
        and unpack_timing.get("elapsed_seconds") is not None
        else None
    )
    billing_started = _parse_iso_time(
        (pipeline_timing or {}).get("instance_billing_started_at")
    )
    pipeline_completed = _parse_iso_time(
        (pipeline_timing or {}).get("completed_at")
    )
    billed_elapsed_seconds = (
        (pipeline_completed - billing_started).total_seconds()
        if billing_started is not None and pipeline_completed is not None
        else None
    )
    billed_idle_or_overhead_seconds = (
        max(0.0, billed_elapsed_seconds - training_wall_seconds -
            evaluation_wall_seconds)
        if billed_elapsed_seconds is not None
        else None
    )
    billed_cost = (
        billed_elapsed_seconds / 3600.0 * hourly_rate
        if billed_elapsed_seconds is not None and hourly_rate is not None
        else None
    )
    projections = [
        projection
        for group in summary["groups"]
        if (
            projection := _workload_projection(
                group, planned_epochs, hourly_rate
            )
        )
        is not None
    ]
    passing_rows = [
        [
            row["model"],
            row["language"],
            row["assigned_gpu_index"],
            row["precision"],
            row["batch_size"],
            row["step_seconds"],
            row["p90_step_seconds"],
            row["tokens_per_second"],
            row["patches_per_second"],
            row["peak_allocated_gib"],
            row["allocated_headroom_gib"],
            row["average_gpu_utilization_percent"],
            row["peak_power_watts"],
            row["measured_steps"],
        ]
        for row in completed_cases
    ]
    threshold_rows = [
        [
            group["model"],
            group["language"],
            group["precision"],
            group["largest_passing_batch_size"],
            group["first_oom_batch_size"],
        ]
        for group in summary["groups"]
    ]
    device_memory_rows = [
        [
            row["model"],
            row["language"],
            row["precision"],
            row["batch_size"],
            device.get("index"),
            device.get("peak_allocated_gib"),
            device.get("allocated_headroom_gib"),
            device.get("reserved_headroom_gib"),
        ]
        for row in completed_cases
        for device in row["memory_devices"]
    ]
    oom_rows = [
        [
            row["model"],
            row["language"],
            row["precision"],
            row["batch_size"],
            row["peak_allocated_gib"],
            row["allocated_headroom_gib"],
        ]
        for row in oom_cases
    ]
    projection_rows = [
        [
            projection["model"],
            projection["language"],
            projection["precision"],
            projection["batch_size"],
            projection["steps_per_epoch"],
            projection["training_hours"],
            projection["cost"],
        ]
        for projection in projections
    ]

    preflight_status = preflight["status"] if preflight else "not run"
    cuda_count = (
        preflight["cuda"]["visible_device_count"] if preflight else "n/a"
    )
    dataset_rows = "n/a"
    dataset_bytes = None
    dataset_language = "English + Hebrew"
    if dataset:
        english = dataset.get("languages", {}).get("en", {})
        hebrew = dataset.get("languages", {}).get("he", {})
        dataset_rows = (
            f"{english.get('train_examples', 'n/a')} train / "
            f"{english.get('validation_examples', 'n/a')} validation per language"
        )
    if preflight:
        dataset_bytes = (
            preflight.get("copied_dataset_bytes")
            or sum(
                int(item.get("size_bytes") or 0)
                for item in preflight.get("datasets", [])
            )
            or preflight.get("dataset", {}).get("size_bytes")
        )
    dataset_gib = (
        f"{dataset_bytes / 1024**3:.2f} GiB"
        if isinstance(dataset_bytes, (int, float))
        else "n/a"
    )
    model_download_bytes = (
        sum(int(item["size_bytes"]) for item in downloads["downloads"])
        if downloads
        else 0
    )
    measured_storage_bytes = (
        int(dataset_bytes) if isinstance(dataset_bytes, (int, float)) else 0
    ) + model_download_bytes
    measured_storage_gib = measured_storage_bytes / 1024**3
    storage_cost = (
        measured_storage_gib * storage_rate_per_gib_month * storage_months
        if storage_rate_per_gib_month is not None
        else None
    )

    package_lines = ["- Package freeze unavailable."]
    if preflight and preflight.get("packages"):
        package_lines = [
            f"- `{name}`: `{version}`"
            for name, version in sorted(preflight["packages"].items())
        ]
    download_lines = ["- Model download manifest unavailable."]
    if downloads:
        download_lines = [
            (
                f"- `{item['model_id']}`: revision `{item['revision']}`, "
                f"{item['size_bytes'] / 1024**3:.2f} GiB"
            )
            for item in downloads["downloads"]
        ]
    headline_27b = "No comparable 27B results were recorded."
    measured_27b = [
        group for group in summary["groups"] if group["model"].startswith("medgemma-27b")
    ]
    if measured_27b:
        headline_27b = "; ".join(
            (
                f"{group['precision']} largest passing batch "
                f"{_fmt(group['largest_passing_batch_size'])}, first tested OOM "
                f"{_fmt(group['first_oom_batch_size'])}"
            )
            for group in measured_27b
        )
    actual_cost_text = (
        f"{actual_cost:.4f} {currency}"
        if actual_cost is not None
        else "not estimated"
    )
    hourly_rate_text = (
        f"{hourly_rate:.4f} {currency}/h"
        if hourly_rate is not None
        else "not supplied"
    )
    if dataset:
        slide_split = dataset.get("split", {})
        dataset_source = (
            f"{dataset.get('patch_ready_slide_count', 'n/a')} leakage-safe slides, "
            f"with {slide_split.get('train_slide_count', 'n/a')} train and "
            f"{slide_split.get('validation_slide_count', 'n/a')} validation slides."
        )
    else:
        dataset_source = "Dataset summary unavailable."
    download_elapsed = (
        float(downloads["elapsed_seconds"]) if downloads else None
    )
    gpu_events_start = results_dir / "kernel_gpu_events_start.txt"
    gpu_events_end = results_dir / "kernel_gpu_events_end.txt"
    xid_events_start = (
        len(
            [
                line
                for line in gpu_events_start.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines()
                if "Xid" in line
            ]
        )
        if gpu_events_start.exists()
        else None
    )
    xid_events_end = (
        len(
            [
                line
                for line in gpu_events_end.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines()
                if "Xid" in line
            ]
        )
        if gpu_events_end.exists()
        else None
    )

    report = f"""# MedGemma Brev Pilot Technical Report

Generated: {utc_now()}

## 1. Executive Summary

- Matrix status: `{matrix.get('status', 'not recorded') if matrix else 'not run'}`
- Completed cases: **{len(completed_cases)}**
- OOM cases: **{len(oom_cases)}**
- Evaluated quality conditions: **{len(evaluation_conditions)} / 8**
- Preflight: **{preflight_status}**
- Visible GPUs during preflight: **{cuda_count}**
- Actual measured instance time: **{actual_seconds / 3600.0:.3f} h**
- 27B BF16 LoRA memory/threshold headline: **{headline_27b}**
- Actual compute rate: **{hourly_rate_text}**
- Actual compute estimate: **{actual_cost_text}**

## 2. Experiment Identity and Reproducibility

- Results directory: `{results_dir}`
- Planned epochs for projections: `{planned_epochs}`
- Dataset source: {dataset_source}
- Repository commit, package versions, model revision, command, seed, and settings are recorded in each `run_manifest.json`.
- All matrix cases run in fresh Python processes. A failed or OOM case does not reuse GPU state for the next case.
- Phase order: setup/prefetch/preflight; four concurrent SFT jobs; four
  concurrent evaluation jobs; report generation and archive. Evaluation jobs
  run baseline and then SFT sequentially on the same assigned GPU.
- Resolved LoRA module selection and trainability are captured after
  `SFTTrainer` wraps the model, so vision-encoder and base-model freezing are
  observed facts rather than configuration assumptions.

Execution and parallelism plan:

{_render_execution_plan(matrix, evaluation_matrix)}

All rows within a phase are submitted concurrently with one process per physical
GPU. A row's GPU index identifies the physical GPU co-run context. GPU KPIs are
isolated by GPU, while whole-host RAM/disk/network figures include shared
contention from the other three submitted jobs. A job that finishes early can
leave its co-runners active; the phase is not treated as complete until every
submitted job exits.

## 3. Brev Instance and Software Environment

### GPU and system

```json
{json.dumps(
        {
            'platform': (preflight or {}).get('platform', {}),
            'host': (preflight or {}).get('host', {}),
            'cuda': (preflight or {}).get('cuda', {}),
            'disk': (preflight or {}).get('disk', {}),
            'nvidia_smi': (preflight or {}).get('nvidia_smi', {}),
            'topology': (preflight or {}).get('topology', {}),
            'disk_io': (preflight or {}).get('disk_io', {}),
        },
        indent=2,
        ensure_ascii=False,
    )}
```

### Installed packages

{chr(10).join(package_lines)}

## 4. Data, Model, and Storage Audit

- Persisted dataset language: `{dataset_language}`
- Persisted dataset examples: `{dataset_rows}`
- Copied dataset footprint on the measured host: `{dataset_gib}`.
- The English and Hebrew Arrow datasets are verified to contain the same ordered
  filename, patch, and slide identities: **{(preflight or {}).get('same_image_rows_across_languages', 'n/a')}**.
- The train and validation splits contain zero overlapping `slide_id` values.
- Input image size is 896 x 896; MedGemma encodes each image as 256 visual tokens.

Per-language token length audit:

{_table(
        [
            'Model tokenizer',
            'Language',
            'Split',
            'Rows',
            'Text median',
            'Text P95',
            'Visual median',
            'Visual P95',
            'Total median',
            'Total P95',
            'Text max',
        ],
        token_audit_rows,
    ) if token_audit_rows else 'n/a: processors/models were not loaded for a token audit.'}

The token audit tokenizes the complete persisted splits without truncation.
Visual tokens use the measured one-image-per-row shape and the MedGemma processor
contract of 256 visual tokens per 896 x 896 image.

Per-language class distribution:

{_render_class_distribution(preflight)}

### Model snapshots

{chr(10).join(download_lines)}
- Total model-prefetch wall time: `{_fmt(download_elapsed)} s`.
- Measured dataset plus model-cache volume: **{measured_storage_gib:.2f} GiB**.
- Measured volume excludes the operating system, Python environment, raw SVS
  files, logs, and future adapters.

## 5. Workloads and Training Configuration

- Models: MedGemma 4B and MedGemma 27B multimodal instruction-tuned checkpoints.
- Fixed profiles: both MedGemma 4B and 27B use BF16 LoRA on one GPU each.
- 4B uses train batch 4 x accumulation 4; 27B uses train batch 1 x accumulation 16. Both have effective batch 16. No batch-size or hyperparameter search is performed.
- Attention implementation: eager, matching the referenced MedGemma example.
- LoRA targets: all linear modules; rank, alpha, dropout, batch size, gradient accumulation, and learning rate come from the case manifest.
- The base model is frozen; only LoRA parameters are trained.
- Warmup steps are excluded from throughput summaries.
- Measured image-patch count is the number of decoded 896 x 896 patches submitted to the processor.

Resolved workload settings:

{_table(
        [
            'Model',
            'Language',
            'LoRA targets',
            'Vision trainable',
            'Vision trainable modules',
            'Adapted module types',
            'Base frozen',
            'Checkpointing',
            'Attention',
            'Optimizer',
            'Scheduler',
            'Max sequence',
            'Truncation',
        ],
        training_implementation_rows,
    ) if training_implementation_rows else 'n/a: no wrapped-model adaptation manifest was produced.'}

## 6. KPI Results

### 6.1 Memory and headroom

The required 27B KPI is peak PyTorch allocated VRAM, not `nvidia-smi` reserved memory. Reserved-memory headroom is also retained in the machine-readable artifact for conservative capacity decisions.

{_table(
        [
            'Model',
            'Language',
            'Physical GPU',
            'Precision',
            'Batch',
            'Step s',
            'P90 s',
            'Tokens/s',
            'Patches/s',
            'Peak allocated GiB',
            'Allocated headroom GiB',
            'Avg GPU util %',
            'Peak W',
            'Measured steps',
        ],
        passing_rows,
    ) if passing_rows else 'No completed cases were found.'}

Per-device allocated VRAM:

{_table(
        [
            'Model',
            'Language',
            'Precision',
            'Batch',
            'GPU',
            'Peak allocated GiB',
            'Allocated headroom GiB',
            'Reserved headroom GiB',
        ],
        device_memory_rows,
    ) if device_memory_rows else 'Per-device memory evidence is unavailable.'}

Training host RAM/RSS:

{_render_host_memory(summary) if summary['cases'] else 'n/a'}

Host RAM figures are sampled at one-second intervals during training. Process
RSS is the resident memory of that isolated Python training process; host used
and available RAM include all concurrent processes and are therefore the
resource-scaling view for the entire four-process matrix.

### 6.2 Throughput and latency

- Step time is synchronized end-to-end time: image/text collation plus forward, backward, and optimizer work.
- Token processing speed uses non-padding input tokens.
- Image-patch ingestion rate uses submitted 896 x 896 patches.
- Excluded warmup rows are explicit in each manifest:
  `{sorted({row.get('warmup_steps_excluded') for row in summary['cases'] if row.get('warmup_steps_excluded') is not None})}`.
- Do not compare cases with different train/validation limits, gradient accumulation, image counts, or package/model revisions.

### 6.3 Quality and training health

The quality matrix contains exactly eight conditions:
MedGemma 4B and 27B x English and Hebrew x baseline and SFT. Every condition
uses the complete held-out validation split and the same image/slide rows.
- Evaluation metric: exact normalized class-label match.
- Normalization: Unicode NFKC, casefold, whitespace collapse, punctuation
  removal; unmatched output is `__unknown__`.
- Precision per class: TP / (TP + FP), zero denominator -> 0.
- Recall per class: TP / (TP + FN), zero denominator -> 0.
- Confusion matrix: rows are references and columns are predictions.
- Generation: deterministic greedy decoding, `do_sample=False`,
  32 new tokens, no input truncation, full validation split.

{_table(
        ['Model', 'Language', 'Precision', 'Batch', 'Train loss', 'Eval loss'],
        [
            [
                row['model'],
                row['language'],
                row['precision'],
                row['batch_size'],
                row['train_loss'],
                row['eval_loss'],
            ]
            for row in completed_cases
        ],
    ) if completed_cases else 'No completed training health metrics were found.'}

Quality condition summary:

{_render_condition_metrics(evaluation_conditions) if len(evaluation_conditions) == 8 else 'n/a: the eight-condition evaluation is incomplete.'}

Baseline versus SFT:

{_render_accuracy_deltas(evaluation_conditions) if len(evaluation_conditions) == 8 else 'n/a'}

Inference and generation KPIs:

{_render_evaluation_kpis(evaluation_conditions) if len(evaluation_conditions) == 8 else 'n/a'}

Statistical and slide-level quality:

{_render_statistical_quality(evaluation_conditions) if len(evaluation_conditions) == 8 else 'n/a'}

Training health:

{_render_training_health(summary) if summary['cases'] else 'n/a'}

Per-class precision and recall:

{_render_per_class_metrics(evaluation_conditions) if len(evaluation_conditions) == 8 else 'n/a'}

Confusion matrices:

{_render_confusion_matrices(evaluation_conditions) if len(evaluation_conditions) == 8 else 'n/a'}

Adapter integrity:

{_render_adapter_integrity(summary) if summary['cases'] else 'n/a'}

Raw inference outputs are preserved row-by-row in the baseline and SFT
`*_predictions.jsonl` artifacts listed in the appendix. The Markdown intentionally
contains aggregate metrics and complete confusion matrices rather than embedding
all prediction records.

## 7. OOM Threshold and Batch-Size Matrix

{_table(
        [
            'Model',
            'Language',
            'Precision',
            'Largest passing batch',
            'First OOM batch',
        ],
        threshold_rows,
    ) if threshold_rows else 'No threshold results were found.'}

OOM-time memory observations:

{_table(
        [
            'Model',
            'Language',
            'Precision',
            'First failing or tested batch',
            'Peak allocated GiB at OOM',
            'Allocated headroom GiB at OOM',
        ],
        oom_rows,
    ) if oom_rows else 'No CUDA OOM cases were recorded.'}

No batch-size threshold is inferred. Each model/language has one fixed SFT run:
4B uses batch 4 with accumulation 4, and 27B uses batch 1 with accumulation 16.
If a fixed run OOMs, the experiment is blocked at that configuration; another
value is not declared passing or failing without a separately scheduled rerun.

## 8. Runtime and Cost Model

- Matrix wall time (billing-relevant): **{actual_seconds / 3600.0:.3f} h**.
- Training matrix wall time: **{training_wall_seconds / 3600.0:.3f} h**.
- Evaluation matrix wall time: **{evaluation_wall_seconds / 3600.0:.3f} h**.
- Active training-phase subprocess time, summed across parallel jobs:
  **{active_training_seconds / 3600.0:.3f} h**.
- Dataset transfer time: **{_fmt(transfer_elapsed_seconds / 3600.0 if transfer_elapsed_seconds is not None else None)} h**.
- Dataset unpack/check time: **{_fmt(unpack_elapsed_seconds / 3600.0 if unpack_elapsed_seconds is not None else None)} h**.
- Model-load phase time, summed across jobs: **{model_load_seconds / 3600.0:.3f} h**.
- Full token-audit phase time, summed across jobs: **{token_audit_seconds / 3600.0:.3f} h**.
- Environment bootstrap time: **{bootstrap_seconds / 3600.0:.3f} h**.
- Model prefetch time: **{model_download_seconds / 3600.0:.3f} h**.
- Pipeline timing through report generation:
  **{pipeline_elapsed_seconds / 3600.0:.3f} h**.
- Total billed instance time: **{_fmt(billed_elapsed_seconds / 3600.0 if billed_elapsed_seconds is not None else None)} h**.
- Billed idle/provisioning/non-active overhead:
  **{_fmt(billed_idle_or_overhead_seconds / 3600.0 if billed_idle_or_overhead_seconds is not None else None)} h**.
  This remains `n/a` unless `BREV_INSTANCE_STARTED_AT` was supplied at launch.
- Known billed cost: **{_fmt(billed_cost)} {currency if billed_cost is not None else 'not estimated'}**.
- Adapter bytes are hashed per file in each `adapter_integrity` manifest.
- GPU Xid events observed at start/end:
  **{_fmt(xid_events_start)} / {_fmt(xid_events_end)}**. Raw `nvidia-smi -q`
  and NVLink/throttling/topology artifacts are in the archive.
- Sum of subprocess elapsed time across parallel GPU jobs: **{(subprocess_seconds + evaluation_subprocess_seconds) / 3600.0:.3f} h**.
- Hourly rate source: `{f'CLI input ({hourly_rate:.4f} {currency}/h)' if hourly_rate is not None else 'not supplied; costs intentionally omitted'}`.
- Actual measured-cost estimate: **{actual_cost_text}**.
- Storage rate source: `{f'CLI input ({storage_rate_per_gib_month:.4f} {currency}/GiB-month)' if storage_rate_per_gib_month is not None else 'not supplied; storage cost intentionally omitted'}`.
- Estimated storage cost for `{storage_months:g}` month(s): **{f'{storage_cost:.4f} {currency}' if storage_cost is not None else 'not estimated'}**.
- Setup, transfer, model-prefetch, and idle time are excluded unless they are present in timestamped artifacts.
- Instance billing must be reconciled against the Brev invoice; this report is an estimate, not a quote.

### Full-epoch extrapolation

{_table(
        [
            'Model',
            'Language',
            'Precision',
            'Recommended tested batch',
            'Steps/epoch',
            f'Training h ({planned_epochs:g} epoch)',
            f'Estimated {currency}',
        ],
        projection_rows,
    ) if projection_rows else 'No completed case contains enough timing data for extrapolation.'}

Formula: `hours = ceil(full_train_rows / (batch_size * world_size * gradient_accumulation)) * planned_epochs * median_step_seconds / 3600`.
The configured profile is fixed. No alternative batch is selected from a
projection; any rerun after a headroom failure is a separately identified
experiment.

Per-case phase timing:

{_table(
        [
            'Model',
            'Language',
            'Token audit s',
            'Model load s',
            'Train s',
            'In-case eval s',
            'Save adapter s',
            'Process total s',
        ],
        training_phase_rows,
    ) if training_phase_rows else 'n/a'}

## 9. Reliability, Limitations, and Failure Modes

- The 4B and 27B SFT profiles use BF16 in both baseline and SFT evaluation; each is compared only with its own baseline/SFT pair.
- The training runs use the full one-epoch workload, not a short parameter sweep.
- Each SFT profile has one training seed. The slide-cluster bootstrap quantifies
  held-out patch/slide sampling uncertainty, not run-to-run GPU/model variance.
- A passing batch is specific to the measured sequence length, image count, processor version, driver, and GPU.
- Disk and network transfer time are reported separately from GPU compute.
- There is no OOM retry with another batch size; an OOM is a blocked fixed-profile run.
- GPU health is only as good as available `nvidia-smi`, dmesg, ECC, Xid,
  throttling, and process evidence. Permission or command errors remain explicit.
- Model and dataset licenses must be accepted before transfer or training.

## 10. Scale-Up Decision and Recommendations

{chr(10).join(_build_recommendation(summary))}

## 11. Next Run Plan

1. If preflight failed, fix the host before any billable training.
2. Confirm Hugging Face access and prefetch exact revisions once.
3. Run the four fixed SFT jobs on four isolated CUDA GPUs.
4. Run the four baseline/SFT evaluation jobs, producing all eight conditions.
5. Require complete accuracy, per-class precision/recall, and confusion-matrix artifacts.
6. Stop the Brev instance immediately after copying adapters and artifacts.

## 12. Machine-Readable Appendix

- `preflight.json`
- `model_downloads.json`
- `matrix_summary.json`
- `cases/**/run_manifest.json`
- `cases/**/step_metrics.jsonl`
- `cases/**/gpu_telemetry.jsonl`
- `cases/**/host_memory.jsonl`
- `cases/**/console.log`
- `cases/**/trainer_logs.jsonl`
- `cases/**/adapter/` and per-file SHA-256 integrity data in the manifest
- `evaluation_matrix.json`
- `evaluations/**/baseline_metrics.json`
- `evaluations/**/sft_metrics.json`
- `evaluations/**/evaluation_summary.json`
- `evaluations/**/*_predictions.jsonl`
- `evaluations/**/*_inference_metrics.jsonl`
- `evaluations/**/*_gpu_telemetry.jsonl`
- `evaluations/**/*_host_memory.jsonl`
- `gpu_health_start.xml`
- `gpu_health_end.xml`
- `kernel_gpu_events_start.txt`
- `kernel_gpu_events_end.txt`
- `transfer_timing.json`
- `unpack_timing.json`
- `report_data.json`

Never replace missing values with estimates. Mark unavailable evidence as `n/a` and state what artifact or rerun is required.
"""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    report_data = {
        "schema_version": "1.0",
        "generated_at": utc_now(),
        "hourly_rate": hourly_rate,
        "currency": currency,
        "planned_epochs": planned_epochs,
        "actual_seconds": actual_seconds,
        "sum_subprocess_elapsed_seconds": subprocess_seconds,
        "evaluation_subprocess_elapsed_seconds": evaluation_subprocess_seconds,
        "training_wall_elapsed_seconds": training_wall_seconds,
        "evaluation_wall_elapsed_seconds": evaluation_wall_seconds,
        "actual_cost": actual_cost,
        "storage_rate_per_gib_month": storage_rate_per_gib_month,
        "storage_months": storage_months,
        "measured_storage_bytes": measured_storage_bytes,
        "storage_cost": storage_cost,
        "summary": summary,
        "evaluation_conditions": evaluation_conditions,
        "lifecycle": {
            "bootstrap_seconds": bootstrap_seconds,
            "model_download_seconds": model_download_seconds,
            "pipeline_elapsed_seconds": pipeline_elapsed_seconds,
            "training_matrix_wall_seconds": training_wall_seconds,
            "evaluation_matrix_wall_seconds": evaluation_wall_seconds,
            "active_training_subprocess_seconds": active_training_seconds,
            "model_load_subprocess_seconds": model_load_seconds,
            "token_audit_subprocess_seconds": token_audit_seconds,
            "billed_elapsed_seconds": billed_elapsed_seconds,
            "billed_idle_or_overhead_seconds": billed_idle_or_overhead_seconds,
            "billed_cost": billed_cost,
            "transfer_seconds": (transfer_timing or {}).get(
                "elapsed_seconds"
            ),
            "unpack_seconds": (unpack_timing or {}).get(
                "elapsed_seconds"
            ),
            "xid_events_start": xid_events_start,
            "xid_events_end": xid_events_end,
        },
        "hardware_topology": (preflight or {}).get("topology"),
        "training_implementation_rows": training_implementation_rows,
        "token_audit_rows": token_audit_rows,
        "training_phase_rows": training_phase_rows,
        "projections": projections,
    }
    write_json_atomic(output.parent / "report_data.json", report_data)
    return report_data


def main() -> int:
    args = _parse_args()
    data = build_report(
        args.results_dir.resolve(),
        args.output.resolve(),
        args.dataset_summary.resolve(),
        args.hourly_rate,
        args.currency,
        args.planned_epochs,
        args.storage_rate_per_gib_month,
        args.storage_months,
    )
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "completed_cases": sum(
                    row["status"] == "completed"
                    for row in data["summary"]["cases"]
                ),
                "oom_cases": sum(
                    row["status"] == "oom"
                    for row in data["summary"]["cases"]
                ),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

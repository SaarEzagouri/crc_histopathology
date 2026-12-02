"""Run one isolated MedGemma LoRA or QLoRA supervised fine-tuning case."""

from __future__ import annotations

import argparse
import json
import hashlib
import math
import os
try:
    import resource
except ImportError:
    resource = None
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from crc_histopathology.training.utils import (
    git_metadata,
    is_cuda_oom,
    package_version,
    platform_metadata,
    utc_now,
    write_json_atomic,
)

GIB = 1024**3
MAX_REPORTED_MODULES = 500


class NvidiaSmiSampler:
    """Sample GPU state during training without adding a Python dependency."""

    FIELDS = (
        "index",
        "utilization.gpu",
        "utilization.memory",
        "memory.used",
        "power.draw",
        "temperature.gpu",
    )

    def __init__(self, output_path: Path, interval_seconds: float = 0.5) -> None:
        self.output_path = output_path
        self.interval_seconds = interval_seconds
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._samples: list[dict[str, Any]] = []
        self.errors: list[str] = []

    def start(self) -> None:
        self.output_path.unlink(missing_ok=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=self.interval_seconds * 4)
        if self._thread.is_alive():
            self.errors.append("nvidia-smi sampler thread did not stop in time.")

    def _sample(self) -> None:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        gpu_selector = (
            (f"--id={visible}",)
            if visible and all(part.strip().isdigit() for part in visible.split(","))
            else ()
        )
        completed = subprocess.run(
            (
                "nvidia-smi",
                *gpu_selector,
                f"--query-gpu={','.join(self.FIELDS)}",
                "--format=csv,noheader,nounits",
            ),
            check=True,
            capture_output=True,
            text=True,
        )
        with self.output_path.open("a", encoding="utf-8") as handle:
            for line in completed.stdout.splitlines():
                values = [value.strip() for value in line.split(",")]
                if len(values) != len(self.FIELDS):
                    raise ValueError(f"Unexpected nvidia-smi output: {line!r}")
                sample = {
                    "sampled_at": utc_now(),
                    "gpu_index": int(values[0]),
                    "gpu_utilization_percent": float(values[1]),
                    "memory_controller_utilization_percent": float(values[2]),
                    "used_memory_mib": float(values[3]),
                    "power_watts": float(values[4]),
                    "temperature_c": float(values[5]),
                }
                self._samples.append(sample)
                handle.write(json.dumps(sample) + "\n")

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._sample()
            except (FileNotFoundError, subprocess.CalledProcessError, ValueError) as error:
                self.errors.append(f"{type(error).__name__}: {error}")
                return
            self._stop_event.wait(self.interval_seconds)

    def summary(self) -> dict[str, Any]:
        devices = []
        for index in sorted({int(row["gpu_index"]) for row in self._samples}):
            rows = [
                row for row in self._samples if int(row["gpu_index"]) == index
            ]
            devices.append(
                {
                    "index": index,
                    "sample_count": len(rows),
                    "average_gpu_utilization_percent": statistics.mean(
                        float(row["gpu_utilization_percent"]) for row in rows
                    ),
                    "peak_gpu_utilization_percent": max(
                        float(row["gpu_utilization_percent"]) for row in rows
                    ),
                    "average_memory_controller_utilization_percent": (
                        statistics.mean(
                            float(row["memory_controller_utilization_percent"])
                            for row in rows
                        )
                    ),
                    "peak_used_memory_mib": max(
                        float(row["used_memory_mib"]) for row in rows
                    ),
                    "average_power_watts": statistics.mean(
                        float(row["power_watts"]) for row in rows
                    ),
                    "peak_power_watts": max(
                        float(row["power_watts"]) for row in rows
                    ),
                    "peak_temperature_c": max(
                        float(row["temperature_c"]) for row in rows
                    ),
                }
            )
        return {
            "interval_seconds": self.interval_seconds,
            "devices": devices,
            "errors": self.errors,
        }


class HostMemorySampler:
    """Sample process RSS and whole-host RAM/swap without external packages."""

    def __init__(self, output_path: Path, interval_seconds: float = 1.0) -> None:
        self.output_path = output_path
        self.interval_seconds = interval_seconds
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._samples: list[dict[str, Any]] = []
        self.errors: list[str] = []

    @staticmethod
    def _parse_meminfo(path: Path = Path("/proc/meminfo")) -> dict[str, int]:
        values: dict[str, int] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 2:
                continue
            key = parts[0].rstrip(":")
            if parts[1].isdigit():
                values[key] = int(parts[1]) * 1024
        return values

    @staticmethod
    def _parse_status(path: Path = Path("/proc/self/status")) -> dict[str, int]:
        values: dict[str, int] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            key, separator, raw = line.partition(":")
            parts = raw.split()
            if separator and len(parts) >= 2 and parts[1] == "kB":
                try:
                    values[key] = int(parts[0]) * 1024
                except ValueError:
                    continue
        return values

    def start(self) -> None:
        self.output_path.unlink(missing_ok=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=self.interval_seconds * 4)
        if self._thread.is_alive():
            self.errors.append("host memory sampler thread did not stop in time.")

    def _sample(self) -> None:
        meminfo = self._parse_meminfo()
        status = self._parse_status()
        total = int(meminfo.get("MemTotal", 0))
        available = int(meminfo.get("MemAvailable", 0))
        swap_total = int(meminfo.get("SwapTotal", 0))
        swap_free = int(meminfo.get("SwapFree", 0))
        sample = {
            "sampled_at": utc_now(),
            "process_rss_bytes": int(status.get("VmRSS", 0)),
            "process_peak_rss_bytes": int(
                status.get(
                    "VmHWM",
                    (
                        resource.getrusage(
                            resource.RUSAGE_SELF
                        ).ru_maxrss
                        * 1024
                        if resource is not None
                        else 0
                    ),
                )
            ),
            "process_swap_bytes": int(status.get("VmSwap", 0)),
            "host_total_bytes": total,
            "host_available_bytes": available,
            "host_used_bytes": max(0, total - available),
            "swap_total_bytes": swap_total,
            "swap_used_bytes": max(0, swap_total - swap_free),
        }
        self._samples.append(sample)
        with self.output_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(sample) + "\n")

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._sample()
            except (FileNotFoundError, OSError, ValueError) as error:
                self.errors.append(f"{type(error).__name__}: {error}")
                return
            self._stop_event.wait(self.interval_seconds)

    def summary(self) -> dict[str, Any]:
        if not self._samples:
            return {
                "interval_seconds": self.interval_seconds,
                "sample_count": 0,
                "peak_process_rss_gib": None,
                "peak_process_high_water_rss_gib": None,
                "peak_host_used_gib": None,
                "minimum_host_available_gib": None,
                "peak_swap_used_gib": None,
                "errors": self.errors,
            }
        host_total = max(
            int(sample["host_total_bytes"]) for sample in self._samples
        )
        return {
            "interval_seconds": self.interval_seconds,
            "sample_count": len(self._samples),
            "host_total_gib": host_total / GIB,
            "peak_process_rss_gib": max(
                int(sample["process_rss_bytes"]) for sample in self._samples
            )
            / GIB,
            "peak_process_high_water_rss_gib": max(
                int(sample["process_peak_rss_bytes"])
                for sample in self._samples
            )
            / GIB,
            "peak_host_used_gib": max(
                int(sample["host_used_bytes"]) for sample in self._samples
            )
            / GIB,
            "minimum_host_available_gib": min(
                int(sample["host_available_bytes"])
                for sample in self._samples
            )
            / GIB,
            "peak_process_swap_gib": max(
                int(sample["process_swap_bytes"]) for sample in self._samples
            )
            / GIB,
            "peak_swap_used_gib": max(
                int(sample["swap_used_bytes"]) for sample in self._samples
            )
            / GIB,
            "errors": self.errors,
        }


@dataclass(frozen=True)
class TrainSettings:
    model_id: str
    precision: str
    dataset_path: Path
    output_dir: Path
    per_device_train_batch_size: int
    per_device_eval_batch_size: int
    gradient_accumulation_steps: int
    max_steps: int
    num_train_epochs: float
    train_limit: int
    eval_limit: int
    warmup_steps: int
    learning_rate: float
    max_grad_norm: float
    lora_rank: int
    lora_alpha: int
    lora_dropout: float
    seed: int
    dataloader_num_workers: int
    save_adapter: bool

    def serializable(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["dataset_path"] = str(self.dataset_path)
        payload["output_dir"] = str(self.output_dir)
        return payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one isolated MedGemma LoRA/QLoRA SFT benchmark case."
    )
    parser.add_argument("--repository-root", type=Path, default=Path.cwd())
    parser.add_argument("--model-id", required=True)
    parser.add_argument(
        "--precision",
        choices=("bf16", "qlora4bit"),
        required=True,
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=8,
        help="Stop after this many optimizer steps. Set to -1 to train by epoch.",
    )
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument(
        "--train-limit",
        type=int,
        default=0,
        help="Training row limit after deterministic shuffle; 0 means all rows.",
    )
    parser.add_argument(
        "--eval-limit",
        type=int,
        default=0,
        help="Validation row limit after deterministic shuffle; 0 skips evaluation.",
    )
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-grad-norm", type=float, default=0.3)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataloader-num-workers", type=int, default=0)
    parser.add_argument(
        "--save-adapter",
        action="store_true",
        help="Save the trained LoRA adapter and processor after training.",
    )
    return parser.parse_args()


def _resolve(root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _gpu_memory(torch: Any) -> list[dict[str, Any]]:
    rows = []
    for index in range(torch.cuda.device_count()):
        rows.append(
            {
                "index": index,
                "name": torch.cuda.get_device_name(index),
                "total_bytes": torch.cuda.get_device_properties(index).total_memory,
                "allocated_bytes": torch.cuda.memory_allocated(index),
                "reserved_bytes": torch.cuda.memory_reserved(index),
                "max_allocated_bytes": torch.cuda.max_memory_allocated(index),
                "max_reserved_bytes": torch.cuda.max_memory_reserved(index),
            }
        )
    return rows


def _memory_summary(torch: Any) -> dict[str, Any]:
    rows = _gpu_memory(torch)
    for row in rows:
        row["peak_allocated_gib"] = row["max_allocated_bytes"] / GIB
        row["peak_reserved_gib"] = row["max_reserved_bytes"] / GIB
        row["allocated_headroom_gib"] = (
            row["total_bytes"] - row["max_allocated_bytes"]
        ) / GIB
        row["reserved_headroom_gib"] = (
            row["total_bytes"] - row["max_reserved_bytes"]
        ) / GIB
    return {
        "devices": rows,
        "total_peak_allocated_gib": sum(
            row["peak_allocated_gib"] for row in rows
        ),
        "minimum_allocated_headroom_gib": (
            min(row["allocated_headroom_gib"] for row in rows) if rows else None
        ),
        "minimum_reserved_headroom_gib": (
            min(row["reserved_headroom_gib"] for row in rows) if rows else None
        ),
    }


def _initial_manifest(settings: TrainSettings, root: Path) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "created_at": utc_now(),
        "status": "running",
        "settings": settings.serializable(),
        "git": git_metadata(root),
        "platform": platform_metadata(),
        "packages": {
            distribution: package_version(distribution)
            for distribution in (
                "accelerate",
                "bitsandbytes",
                "datasets",
                "peft",
                "torch",
                "transformers",
                "trl",
            )
        },
        "phases": {},
    }


def _image_token_ids(processor: Any) -> set[int]:
    token_ids: set[int] = set()
    special_tokens = processor.tokenizer.special_tokens_map
    for key in ("boi_token", "eoi_token"):
        if key in special_tokens:
            token_ids.add(
                processor.tokenizer.convert_tokens_to_ids(special_tokens[key])
            )
    model_image_token_id = getattr(processor, "image_token_id", None)
    if isinstance(model_image_token_id, int):
        token_ids.add(model_image_token_id)
    # Google MedGemma's multimodal SFT example masks this placeholder explicitly.
    token_ids.add(262144)
    return token_ids


def _percentile(values: list[int], percentile: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(
        len(ordered) - 1,
        max(0, math.ceil(percentile * len(ordered)) - 1),
    )
    return int(ordered[index])


def _token_length_audit(
    dataset: Any,
    processor: Any,
) -> dict[str, Any]:
    by_split: dict[str, Any] = {}
    text_lengths: list[int] = []
    visual_counts: list[int] = []
    total_lengths: list[int] = []
    for split_name in ("train", "validation"):
        if split_name not in dataset:
            continue
        split = dataset[split_name]
        split_text_lengths = []
        split_visual_counts = []
        split_total_lengths = []
        for messages in split["messages"]:
            rendered = processor.apply_chat_template(
                messages,
                add_generation_prompt=False,
                tokenize=False,
            ).strip()
            token_ids = processor.tokenizer(
                rendered,
                add_special_tokens=True,
                truncation=False,
            )["input_ids"]
            split_text_lengths.append(len(token_ids))
            split_visual_counts.append(
                256 * len(
                    [
                        content
                        for message in messages
                        for content in message["content"]
                        if content["type"] == "image"
                    ]
                )
            )
            split_total_lengths.append(
                split_text_lengths[-1] + split_visual_counts[-1]
            )
        text_lengths.extend(split_text_lengths)
        visual_counts.extend(split_visual_counts)
        total_lengths.extend(split_total_lengths)
        by_split[split_name] = {
            "rows": len(split_text_lengths),
            "text_token_median": (
                statistics.median(split_text_lengths)
                if split_text_lengths
                else None
            ),
            "text_token_p95": _percentile(split_text_lengths, 0.95),
            "text_token_min": (
                min(split_text_lengths) if split_text_lengths else None
            ),
            "text_token_max": (
                max(split_text_lengths) if split_text_lengths else None
            ),
            "visual_token_median": (
                statistics.median(split_visual_counts)
                if split_visual_counts
                else None
            ),
            "visual_token_p95": _percentile(split_visual_counts, 0.95),
            "total_token_median": (
                statistics.median(split_total_lengths)
                if split_total_lengths
                else None
            ),
            "total_token_p95": _percentile(split_total_lengths, 0.95),
        }
    model_max_length = processor.tokenizer.model_max_length
    max_length_is_finite = isinstance(model_max_length, int) and model_max_length < (
        10**12
    )
    rows_over_model_limit = (
        sum(length > model_max_length for length in total_lengths)
        if max_length_is_finite
        else 0
    )
    return {
        "splits": by_split,
        "all_rows_text_token_median": (
            statistics.median(text_lengths) if text_lengths else None
        ),
        "all_rows_text_token_p95": _percentile(text_lengths, 0.95),
        "all_rows_visual_token_median": (
            statistics.median(visual_counts) if visual_counts else None
        ),
        "all_rows_visual_token_p95": _percentile(visual_counts, 0.95),
        "all_rows_total_token_median": (
            statistics.median(total_lengths) if total_lengths else None
        ),
        "all_rows_total_token_p95": _percentile(total_lengths, 0.95),
        "tokenizer_model_max_length": model_max_length,
        "rows_over_tokenizer_model_max_length": rows_over_model_limit,
        "truncation_policy": {
            "tokenizer_audit": "truncation=False",
            "training_collator": "truncation=False; no explicit max_length",
            "padding": True,
        },
    }


def _module_adaptation_summary(model: Any) -> dict[str, Any]:
    modules: list[dict[str, Any]] = []
    trainable = 0
    frozen = 0
    module_types: Counter[str] = Counter()
    for name, module in model.named_modules():
        if not name:
            continue
        module_trainable = any(
            parameter.requires_grad for parameter in module.parameters(recurse=False)
        )
        if module_trainable:
            trainable += 1
        elif not any(
            parameter.requires_grad for parameter in module.parameters(recurse=False)
        ):
            frozen += 1
        if (
            module_trainable
            and (
                "vision" in name.lower()
                or "visual" in name.lower()
                or "lora_" in name.lower()
            )
        ):
            module_types[type(module).__name__] += 1
            modules.append(
                {
                    "name": name,
                    "class": type(module).__name__,
                    "trainable_parameter_names": [
                        parameter_name
                        for parameter_name, parameter in module.named_parameters(
                            recurse=False
                        )
                        if parameter.requires_grad
                    ],
                }
            )
    return {
        "adapted_module_sample_count": len(modules),
        "adapted_module_sample_truncated": len(modules) > MAX_REPORTED_MODULES,
        "adapted_modules": modules[:MAX_REPORTED_MODULES],
        "trainable_leaf_module_count": trainable,
        "frozen_leaf_module_count": frozen,
        "vision_encoder_trainable": any(
            (
                "vision" in str(item["name"]).lower()
                or "visual" in str(item["name"]).lower()
            )
            for item in modules
        ),
        "vision_encoder_policy": (
            "No explicit vision-tower adaptation rule. trainable if selected by "
            "PEFT target_modules=all-linear and requires_grad after adapter wrap."
        ),
        "adapted_module_class_counts": dict(sorted(module_types.items())),
        "vision_trainable_module_count": sum(
            1
            for item in modules
            if (
                "vision" in str(item["name"]).lower()
                or "visual" in str(item["name"]).lower()
            )
        ),
    }


def _directory_integrity(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False}
    files = []
    for item in sorted(path.rglob("*")):
        if not item.is_file():
            continue
        digest = hashlib.sha256()
        with item.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        files.append(
            {
                "path": str(item.relative_to(path)),
                "size_bytes": item.stat().st_size,
                "sha256": digest.hexdigest(),
            }
        )
    return {
        "exists": True,
        "file_count": len(files),
        "size_bytes": sum(int(item["size_bytes"]) for item in files),
        "files": files,
    }


def _build_data_collator(processor: Any) -> type:
    class MedGemmaCollator:
        def __init__(self) -> None:
            self.token_ids_to_mask = _image_token_ids(processor)
            self.calls = 0
            self.example_count = 0
            self.non_padding_tokens = 0
            self.image_patch_count = 0
            self.processing_seconds = 0.0

        def __call__(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
            started = time.perf_counter()
            texts: list[str] = []
            images: list[list[Any]] = []
            for example in examples:
                image = example["image"]
                if image.mode != "RGB":
                    image = image.convert("RGB")
                images.append([image])
                texts.append(
                    processor.apply_chat_template(
                        example["messages"],
                        add_generation_prompt=False,
                        tokenize=False,
                    ).strip()
                )
            batch = processor(
                text=texts,
                images=images,
                return_tensors="pt",
                padding=True,
                truncation=False,
            )
            labels = batch["input_ids"].clone()
            labels[labels == processor.tokenizer.pad_token_id] = -100
            for token_id in self.token_ids_to_mask:
                labels[labels == token_id] = -100
            batch["labels"] = labels

            self.calls += 1
            self.example_count += len(examples)
            self.non_padding_tokens += int(batch["attention_mask"].sum().item())
            self.image_patch_count += sum(len(group) for group in images)
            self.processing_seconds += time.perf_counter() - started
            return batch

        def snapshot(self) -> dict[str, int | float]:
            return {
                "calls": self.calls,
                "examples": self.example_count,
                "non_padding_tokens": self.non_padding_tokens,
                "image_patches": self.image_patch_count,
                "processing_seconds": self.processing_seconds,
            }

    return MedGemmaCollator


def _delta(
    current: dict[str, int | float],
    previous: dict[str, int | float],
) -> dict[str, int | float]:
    return {key: current[key] - previous[key] for key in current}


def _build_callback(
    torch: Any,
    metrics_path: Path,
    trainer_log_path: Path,
    collator: Any,
    warmup: int,
):
    from transformers import TrainerCallback

    class StepMetricsCallback(TrainerCallback):
        def __init__(self) -> None:
            self._started: float | None = None
            self._before: dict[str, int | float] = collator.snapshot()
            self._last_emitted_global_step = 0
            self._pending_compute_seconds = 0.0
            self._pending_collator_seconds = 0.0
            self._pending_tokens = 0
            self._pending_images = 0
            self.rows: list[dict[str, Any]] = []

        def on_step_begin(self, args, state, control, **_kwargs):
            torch.cuda.synchronize()
            self._started = time.perf_counter()
            return control

        def on_step_end(self, args, state, control, **_kwargs):
            torch.cuda.synchronize()
            if self._started is None:
                raise RuntimeError("Callback step end observed before step begin.")
            current = collator.snapshot()
            counters = _delta(current, self._before)
            self._pending_compute_seconds += time.perf_counter() - self._started
            self._pending_collator_seconds += float(
                counters["processing_seconds"]
            )
            self._pending_tokens += int(counters["non_padding_tokens"])
            self._pending_images += int(counters["image_patches"])
            self._started = None
            self._before = current
            if state.global_step == self._last_emitted_global_step:
                return control

            end_to_end_seconds = (
                self._pending_compute_seconds + self._pending_collator_seconds
            )
            row = {
                "global_step": state.global_step,
                "measured": state.global_step > warmup,
                "compute_step_seconds": self._pending_compute_seconds,
                "collator_seconds": self._pending_collator_seconds,
                "step_seconds": end_to_end_seconds,
                "non_padding_tokens": self._pending_tokens,
                "image_patches": self._pending_images,
                "token_processing_per_second": (
                    self._pending_tokens / end_to_end_seconds
                    if end_to_end_seconds > 0
                    else 0.0
                ),
                "image_patches_per_second": (
                    self._pending_images / end_to_end_seconds
                    if end_to_end_seconds > 0
                    else 0.0
                ),
                "allocated_bytes": torch.cuda.memory_allocated(),
                "reserved_bytes": torch.cuda.memory_reserved(),
            }
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            self.rows.append(row)
            self._last_emitted_global_step = state.global_step
            self._pending_compute_seconds = 0.0
            self._pending_collator_seconds = 0.0
            self._pending_tokens = 0
            self._pending_images = 0
            return control

        def on_log(self, args, state, control, logs=None, **_kwargs):
            if logs:
                row = {
                    "global_step": state.global_step,
                    "logged_at": utc_now(),
                    **logs,
                }
                with trainer_log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row) + "\n")
            return control

    return StepMetricsCallback


def _bounded_split(
    split: Any, limit: int, seed: int, use_seed: bool = True
) -> Any:
    if limit > 0:
        if len(split) < limit:
            raise ValueError(
                f"Requested {limit} rows from a split containing only {len(split)}."
            )
        split = split.shuffle(seed=seed) if use_seed else split
        return split.select(range(limit))
    return split.shuffle(seed=seed) if use_seed else split


def summarize_step_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    measured = [row for row in rows if row["measured"]]
    if not measured:
        measured = rows
    if not measured:
        return {
            "measured_step_count": 0,
            "median_step_seconds": None,
            "p90_step_seconds": None,
            "median_tokens_per_second": None,
            "median_image_patches_per_second": None,
        }

    sorted_steps = sorted(float(row["step_seconds"]) for row in measured)
    p90_index = min(
        len(sorted_steps) - 1,
        max(0, math.ceil(0.9 * len(sorted_steps)) - 1),
    )
    return {
        "measured_step_count": len(measured),
        "median_step_seconds": statistics.median(
            float(row["step_seconds"]) for row in measured
        ),
        "p90_step_seconds": sorted_steps[p90_index],
        "median_tokens_per_second": statistics.median(
            float(row["token_processing_per_second"]) for row in measured
        ),
        "median_image_patches_per_second": statistics.median(
            float(row["image_patches_per_second"]) for row in measured
        ),
        "median_collator_seconds": statistics.median(
            float(row["collator_seconds"]) for row in measured
        ),
        "measured_non_padding_tokens": sum(
            int(row["non_padding_tokens"]) for row in measured
        ),
        "measured_image_patches": sum(
            int(row["image_patches"]) for row in measured
        ),
    }


def summarize_training_health(
    log_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    losses = [
        float(row["loss"])
        for row in log_rows
        if isinstance(row.get("loss"), (int, float))
        and math.isfinite(float(row["loss"]))
    ]
    learning_rates = [
        float(row["learning_rate"])
        for row in log_rows
        if isinstance(row.get("learning_rate"), (int, float))
        and math.isfinite(float(row["learning_rate"]))
    ]
    gradient_norms = [
        float(row["grad_norm"])
        for row in log_rows
        if isinstance(row.get("grad_norm"), (int, float))
        and math.isfinite(float(row["grad_norm"]))
    ]
    skipped_rows = sum(
        1
        for row in log_rows
        if bool(row.get("skipped")) or bool(row.get("is_skipped"))
    )
    non_finite_loss_rows = sum(
        1
        for row in log_rows
        if isinstance(row.get("loss"), (int, float))
        and not math.isfinite(float(row["loss"]))
    )
    return {
        "log_row_count": len(log_rows),
        "first_loss": losses[0] if losses else None,
        "last_loss": losses[-1] if losses else None,
        "min_loss": min(losses) if losses else None,
        "max_loss": max(losses) if losses else None,
        "loss_change_first_to_last": (
            losses[-1] - losses[0] if losses else None
        ),
        "learning_rate_first": learning_rates[0] if learning_rates else None,
        "learning_rate_last": learning_rates[-1] if learning_rates else None,
        "peak_gradient_norm": max(gradient_norms) if gradient_norms else None,
        "median_gradient_norm": (
            statistics.median(gradient_norms) if gradient_norms else None
        ),
        "skipped_step_rows": skipped_rows,
        "non_finite_loss_rows": non_finite_loss_rows,
    }


def _validate_settings(settings: TrainSettings) -> None:
    if settings.precision not in {"bf16", "qlora4bit"}:
        raise ValueError(f"Unsupported precision: {settings.precision}")
    if settings.per_device_train_batch_size < 1:
        raise ValueError("Training batch size must be at least 1.")
    if settings.per_device_eval_batch_size < 1:
        raise ValueError("Evaluation batch size must be at least 1.")
    if settings.gradient_accumulation_steps < 1:
        raise ValueError("Gradient accumulation must be at least 1.")
    if settings.lora_rank < 1 or settings.lora_alpha < 1:
        raise ValueError("LoRA rank and alpha must be positive.")
    if settings.max_steps == 0:
        raise ValueError("max_steps must be positive or -1 for epoch training.")
    if settings.max_steps == -1 and settings.num_train_epochs <= 0:
        raise ValueError("A positive epoch count is required for epoch training.")


def _train(settings: TrainSettings, repository_root: Path) -> int:
    _validate_settings(settings)
    root = repository_root.resolve()
    settings = TrainSettings(
        **{
            **asdict(settings),
            "dataset_path": _resolve(root, settings.dataset_path),
            "output_dir": _resolve(root, settings.output_dir),
        }
    )
    output_dir = settings.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "run_manifest.json"
    metrics_path = output_dir / "step_metrics.jsonl"
    trainer_log_path = output_dir / "trainer_logs.jsonl"
    metrics_path.unlink(missing_ok=True)
    trainer_log_path.unlink(missing_ok=True)
    manifest = _initial_manifest(settings, root)
    write_json_atomic(manifest_path, manifest)
    process_started = time.perf_counter()
    phase = "imports"
    model = None
    trainer = None

    try:
        import torch
        from datasets import load_from_disk
        from peft import LoraConfig
        from transformers import (
            AutoModelForImageTextToText,
            AutoProcessor,
            BitsAndBytesConfig,
        )
        from trl import SFTConfig, SFTTrainer

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable for MedGemma training.")
        if any(
            torch.cuda.get_device_capability(index)[0] < 8
            for index in range(torch.cuda.device_count())
        ):
            raise RuntimeError("All visible GPUs must support BF16.")
        manifest["cuda"] = {
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "devices": [
                {
                    "index": index,
                    "name": torch.cuda.get_device_name(index),
                    "capability": list(
                        torch.cuda.get_device_capability(index)
                    ),
                    "total_memory_bytes": torch.cuda.get_device_properties(
                        index
                    ).total_memory,
                }
                for index in range(torch.cuda.device_count())
            ],
        }

        phase = "load_dataset"
        phase_started = time.perf_counter()
        dataset = load_from_disk(settings.dataset_path)
        if "train" not in dataset or "validation" not in dataset:
            raise ValueError("Dataset must contain train and validation splits.")
        train_dataset = _bounded_split(
            dataset["train"], settings.train_limit, settings.seed
        )
        eval_dataset = _bounded_split(
            dataset["validation"],
            settings.eval_limit,
            settings.seed,
        )
        manifest["dataset"] = {
            "path": str(settings.dataset_path),
            "train_examples": len(train_dataset),
            "validation_examples": len(eval_dataset),
            "source_train_examples": len(dataset["train"]),
            "source_validation_examples": len(dataset["validation"]),
        }
        manifest["phases"][phase] = time.perf_counter() - phase_started

        phase = "load_model"
        phase_started = time.perf_counter()
        model_kwargs: dict[str, Any] = {
            "attn_implementation": "eager",
            "torch_dtype": torch.bfloat16,
            "device_map": "auto",
            "low_cpu_mem_usage": True,
        }
        if settings.precision == "qlora4bit":
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_storage=torch.bfloat16,
            )
        model = AutoModelForImageTextToText.from_pretrained(
            settings.model_id,
            **model_kwargs,
        )
        processor = AutoProcessor.from_pretrained(settings.model_id)
        processor.tokenizer.padding_side = "right"
        model.config.use_cache = False
        manifest["token_audit_started_at"] = utc_now()
        token_audit_started = time.perf_counter()
        manifest["token_audit"] = _token_length_audit(dataset, processor)
        manifest["phases"]["token_audit"] = time.perf_counter() - token_audit_started
        manifest["phases"][phase] = time.perf_counter() - phase_started
        manifest["model_memory_after_load"] = _memory_summary(torch)
        for index in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(index)

        collator_type = _build_data_collator(processor)
        collator = collator_type()
        callback_type = _build_callback(
            torch,
            metrics_path,
            trainer_log_path,
            collator,
            settings.warmup_steps,
        )
        peft_config = LoraConfig(
            lora_alpha=settings.lora_alpha,
            lora_dropout=settings.lora_dropout,
            r=settings.lora_rank,
            bias="none",
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        )
        training_args = SFTConfig(
            output_dir=str(output_dir),
            max_steps=settings.max_steps,
            num_train_epochs=settings.num_train_epochs,
            per_device_train_batch_size=(
                settings.per_device_train_batch_size
            ),
            per_device_eval_batch_size=settings.per_device_eval_batch_size,
            gradient_accumulation_steps=(
                settings.gradient_accumulation_steps
            ),
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            optim="adamw_torch_fused",
            learning_rate=settings.learning_rate,
            max_grad_norm=settings.max_grad_norm,
            warmup_steps=settings.warmup_steps,
            lr_scheduler_type="linear",
            bf16=True,
            logging_steps=1,
            save_strategy="no",
            eval_strategy="no",
            report_to="none",
            seed=settings.seed,
            data_seed=settings.seed,
            dataloader_num_workers=settings.dataloader_num_workers,
            remove_unused_columns=False,
            label_names=["labels"],
            dataset_kwargs={"skip_prepare_dataset": True},
        )
        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset if settings.eval_limit > 0 else None,
            peft_config=peft_config,
            processing_class=processor,
            data_collator=collator,
            callbacks=[callback_type()],
        )
        model = trainer.model
        manifest["model_adaptation"] = _module_adaptation_summary(model)
        manifest["training_implementation"] = {
            "attention_backend": "eager",
            "gradient_checkpointing": True,
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
            "optimizer": "adamw_torch_fused",
            "learning_rate_scheduler": "linear",
            "lora_target_modules": "all-linear",
            "lora_rank": settings.lora_rank,
            "lora_alpha": settings.lora_alpha,
            "lora_dropout": settings.lora_dropout,
            "base_model_frozen": not any(
                parameter.requires_grad
                for name, parameter in model.named_parameters()
                if "lora_" not in name
            ),
            "vision_encoder_frozen": not manifest["model_adaptation"][
                "vision_encoder_trainable"
            ],
            "max_sequence_length": manifest["token_audit"][
                "tokenizer_model_max_length"
            ],
            "truncation": False,
            "warmup_optimizer_steps_excluded": settings.warmup_steps,
        }

        phase = "train"
        phase_started = time.perf_counter()
        telemetry = NvidiaSmiSampler(output_dir / "gpu_telemetry.jsonl")
        host_memory = HostMemorySampler(output_dir / "host_memory.jsonl")
        telemetry.start()
        host_memory.start()
        try:
            train_result = trainer.train()
        finally:
            telemetry.stop()
            host_memory.stop()
            manifest["gpu_telemetry"] = telemetry.summary()
            manifest["host_memory_training"] = host_memory.summary()
        manifest["phases"][phase] = time.perf_counter() - phase_started
        manifest["train_result"] = {
            key: (
                float(value)
                if isinstance(value, (int, float)) and not isinstance(value, bool)
                else value
            )
            for key, value in train_result.metrics.items()
        }
        step_rows = []
        if metrics_path.exists():
            step_rows = [
                json.loads(line)
                for line in metrics_path.read_text(encoding="utf-8").splitlines()
                if line
            ]
        manifest["throughput"] = summarize_step_metrics(step_rows)
        trainer_log_rows = []
        if trainer_log_path.exists():
            trainer_log_rows = [
                json.loads(line)
                for line in trainer_log_path.read_text(
                    encoding="utf-8"
                ).splitlines()
                if line
            ]
        manifest["training_health"] = summarize_training_health(
            trainer_log_rows
        )
        manifest["memory_peak"] = _memory_summary(torch)
        manifest["trainable_parameters"] = {
            "all": int(trainer.model.get_nb_trainable_parameters()[1])
            if hasattr(trainer.model, "get_nb_trainable_parameters")
            else sum(parameter.numel() for parameter in trainer.model.parameters()),
            "trainable": sum(
                parameter.numel()
                for parameter in trainer.model.parameters()
                if parameter.requires_grad
            ),
        }

        if settings.eval_limit > 0:
            phase = "evaluate"
            phase_started = time.perf_counter()
            manifest["evaluation"] = trainer.evaluate()
            manifest["phases"][phase] = time.perf_counter() - phase_started

        if settings.save_adapter:
            phase = "save_adapter"
            phase_started = time.perf_counter()
            trainer.save_model(str(output_dir / "adapter"))
            processor.save_pretrained(str(output_dir / "adapter"))
            manifest["phases"][phase] = time.perf_counter() - phase_started
            manifest["adapter_integrity"] = _directory_integrity(
                output_dir / "adapter"
            )

        manifest["status"] = "completed"
        manifest["finished_at"] = utc_now()
        manifest["elapsed_seconds"] = time.perf_counter() - process_started
        manifest["world_size"] = trainer.args.world_size
        write_json_atomic(manifest_path, manifest)
        print(
            json.dumps(
                {
                    "status": "completed",
                    "manifest": str(manifest_path),
                    "throughput": manifest["throughput"],
                    "memory_peak": manifest["memory_peak"],
                },
                indent=2,
            )
        )
        return 0
    except RuntimeError as error:
        if not is_cuda_oom(error):
            manifest["status"] = "failed"
            manifest["failure"] = {
                "phase": phase,
                "type": type(error).__name__,
                "message": str(error),
            }
            manifest["elapsed_seconds"] = time.perf_counter() - process_started
            write_json_atomic(manifest_path, manifest)
            raise
        manifest["status"] = "oom"
        manifest["oom"] = {
            "phase": phase,
            "type": type(error).__name__,
            "message": str(error),
        }
        manifest["elapsed_seconds"] = time.perf_counter() - process_started
        try:
            import torch

            manifest["memory_at_oom"] = _memory_summary(torch)
        except (ImportError, RuntimeError) as memory_error:
            manifest["memory_at_oom_error"] = (
                f"{type(memory_error).__name__}: {memory_error}"
            )
        write_json_atomic(manifest_path, manifest)
        print(
            f"CUDA OOM during {phase}; details: {manifest_path}",
            file=sys.stderr,
        )
        return 86
    except (ImportError, OSError, ValueError) as error:
        manifest["status"] = "failed"
        manifest["failure"] = {
            "phase": phase,
            "type": type(error).__name__,
            "message": str(error),
        }
        manifest["elapsed_seconds"] = time.perf_counter() - process_started
        write_json_atomic(manifest_path, manifest)
        raise


def main() -> int:
    args = _parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    settings = TrainSettings(
        model_id=args.model_id,
        precision=args.precision,
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_steps=args.max_steps,
        num_train_epochs=args.num_train_epochs,
        train_limit=args.train_limit,
        eval_limit=args.eval_limit,
        warmup_steps=args.warmup_steps,
        learning_rate=args.learning_rate,
        max_grad_norm=args.max_grad_norm,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        seed=args.seed,
        dataloader_num_workers=args.dataloader_num_workers,
        save_adapter=args.save_adapter,
    )
    return _train(settings, args.repository_root)


if __name__ == "__main__":
    raise SystemExit(main())

"""Evaluate MedGemma before and after SFT on the full held-out split."""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import statistics
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from crc_histopathology.training.utils import (
    git_metadata,
    platform_metadata,
    utc_now,
    write_json_atomic,
)
from crc_histopathology.training.train_sft import (
    HostMemorySampler,
    NvidiaSmiSampler,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare baseline and SFT generation on all validation rows."
    )
    parser.add_argument("--repository-root", type=Path, default=Path.cwd())
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--language", choices=("en", "he"), required=True)
    parser.add_argument(
        "--precision",
        choices=("bf16", "qlora4bit"),
        required=True,
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--adapter",
        type=Path,
        required=True,
        help="Directory containing the trained PEFT adapter.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--bootstrap-replicates", type=int, default=200)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    return parser.parse_args()


def _resolve(root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _normalize(value: str) -> str:
    text = unicodedata.normalize("NFKC", value).casefold()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE)
    return text.strip(" \t\r\n-")


def classification_metrics(
    references: list[str],
    predictions: list[str],
    slide_ids: list[str] | None = None,
) -> dict[str, Any]:
    if len(references) != len(predictions):
        raise ValueError("Reference and prediction lengths differ.")
    class_labels = sorted(set(references))
    unknown = "__unknown__"
    matrix_labels = class_labels + [unknown]
    indexes = {label: index for index, label in enumerate(matrix_labels)}
    normalized_to_label = {_normalize(label): label for label in class_labels}
    matched: list[str] = []
    correct = 0
    matrix = [[0 for _ in matrix_labels] for _ in matrix_labels]
    for reference, prediction in zip(references, predictions, strict=True):
        predicted_label = normalized_to_label.get(_normalize(prediction), unknown)
        matched.append(predicted_label)
        if predicted_label == reference:
            correct += 1
        matrix[indexes[reference]][indexes[predicted_label]] += 1

    per_class: dict[str, dict[str, float | int]] = {}
    for index, label in enumerate(class_labels):
        true_positive = matrix[index][index]
        false_negative = sum(matrix[index]) - true_positive
        false_positive = (
            sum(matrix[row][index] for row in range(len(matrix_labels)))
            - true_positive
        )
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        per_class[label] = {
            "support": sum(matrix[index]),
            "predicted_count": true_positive + false_positive,
            "true_positive": true_positive,
            "precision": precision,
            "recall": recall,
        }
    metrics = {
        "row_count": len(references),
        "accuracy": correct / len(references) if references else 0.0,
        "per_class_precision": {
            label: values["precision"] for label, values in per_class.items()
        },
        "per_class_recall": {
            label: values["recall"] for label, values in per_class.items()
        },
        "per_class": per_class,
        "confusion_matrix": {
            "labels": matrix_labels,
            "rows_are_reference": True,
            "columns_are_prediction": True,
            "values": matrix,
        },
        "unknown_prediction_count": matched.count(unknown),
    }
    if slide_ids is not None:
        if len(slide_ids) != len(references):
            raise ValueError("Slide ID and reference lengths differ.")
        metrics["slide_level"] = _slide_level_metrics(
            references,
            matched,
            slide_ids,
            class_labels,
        )
    return metrics


def classification_f_scores(
    per_class: dict[str, dict[str, float | int]],
) -> tuple[float | None, float]:
    f1_values = []
    weighted_sum = 0.0
    support = 0
    for values in per_class.values():
        precision = float(values["precision"])
        recall = float(values["recall"])
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )
        values["f1"] = f1
        f1_values.append(f1)
        weighted_sum += f1 * int(values["support"])
        support += int(values["support"])
    macro_f1 = statistics.mean(f1_values) if f1_values else None
    weighted_f1 = weighted_sum / support if support else 0.0
    return macro_f1, weighted_f1


def _slide_level_metrics(
    references: list[str],
    predictions: list[str],
    slide_ids: list[str],
    class_labels: list[str],
) -> dict[str, Any]:
    references_by_slide: dict[str, list[str]] = defaultdict(list)
    predictions_by_slide: dict[str, list[str]] = defaultdict(list)
    for reference, prediction, slide_id in zip(
        references, predictions, slide_ids, strict=True
    ):
        references_by_slide[slide_id].append(reference)
        predictions_by_slide[slide_id].append(prediction)
    slide_references = []
    slide_predictions = []
    patch_counts = []
    mixed_reference_slides = 0
    for slide_id in sorted(references_by_slide):
        reference_counts = Counter(references_by_slide[slide_id])
        if len(reference_counts) > 1:
            mixed_reference_slides += 1
        reference = reference_counts.most_common(1)[0][0]
        prediction = Counter(predictions_by_slide[slide_id]).most_common(1)[0][0]
        slide_references.append(reference)
        slide_predictions.append(prediction)
        patch_counts.append(len(references_by_slide[slide_id]))
    metric = classification_metrics(slide_references, slide_predictions)
    slide_macro_f1, slide_weighted_f1 = classification_f_scores(metric["per_class"])
    metric.update(
        {
            "slide_count": len(slide_references),
            "mixed_reference_slide_count": mixed_reference_slides,
            "patches_per_slide_median": (
                statistics.median(patch_counts) if patch_counts else None
            ),
            "aggregation": (
                "majority vote of patches; exact Counter most-common tie is "
                "resolved by first encounter in persisted dataset order"
            ),
            "class_labels": class_labels,
            "macro_f1": slide_macro_f1,
            "weighted_f1": slide_weighted_f1,
        }
    )
    return metric


def _bootstrap_confidence_interval(
    references: list[str],
    predictions: list[str],
    slide_ids: list[str],
    seed: int,
    replicates: int,
) -> dict[str, Any]:
    if not slide_ids or replicates < 1:
        return {
            "method": "n/a",
            "replicates": replicates,
            "seed": seed,
        }
    by_slide: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for reference, prediction, slide_id in zip(
        references, predictions, slide_ids, strict=True
    ):
        by_slide[slide_id].append((reference, prediction))
    slide_values = list(by_slide.items())
    generator = random.Random(seed)
    accuracy_values: list[float] = []
    for _ in range(replicates):
        sampled = [
            generator.choice(slide_values) for _ in range(len(slide_values))
        ]
        sampled_references = []
        sampled_predictions = []
        for _, pairs in sampled:
            sampled_references.extend(pair[0] for pair in pairs)
            sampled_predictions.extend(pair[1] for pair in pairs)
        correct = sum(
            _normalize(reference) == _normalize(prediction)
            for reference, prediction in zip(
                sampled_references, sampled_predictions, strict=True
            )
        )
        accuracy_values.append(correct / len(sampled_references))
    accuracy_values.sort()

    def percentile(value: float) -> float:
        index = min(
            len(accuracy_values) - 1,
            max(0, math.ceil(value * len(accuracy_values)) - 1),
        )
        return accuracy_values[index]

    return {
        "method": "slide-cluster bootstrap of patch-level accuracy",
        "replicates": replicates,
        "seed": seed,
        "confidence_level": 0.95,
        "accuracy_lower": percentile(0.025),
        "accuracy_upper": percentile(0.975),
    }


def _load_model(model_id: str, precision: str, adapter: Path | None):
    import torch
    from peft import PeftModel
    from transformers import (
        AutoModelForImageTextToText,
        AutoProcessor,
        BitsAndBytesConfig,
    )

    kwargs: dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "device_map": "auto",
        "attn_implementation": "eager",
        "low_cpu_mem_usage": True,
    }
    if precision == "qlora4bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_storage=torch.bfloat16,
        )
    model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    processor = AutoProcessor.from_pretrained(
        adapter if adapter is not None else model_id
    )
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    processor.tokenizer.padding_side = "left"
    return torch, model, processor


def _memory_summary(torch: Any) -> dict[str, Any]:
    devices = []
    for index in range(torch.cuda.device_count()):
        total = torch.cuda.get_device_properties(index).total_memory
        allocated = torch.cuda.max_memory_allocated(index)
        reserved = torch.cuda.max_memory_reserved(index)
        devices.append(
            {
                "index": index,
                "peak_allocated_gib": allocated / 1024**3,
                "peak_reserved_gib": reserved / 1024**3,
                "allocated_headroom_gib": (total - allocated) / 1024**3,
                "reserved_headroom_gib": (total - reserved) / 1024**3,
            }
        )
    return {"devices": devices}


def _evaluate_phase(
    *,
    phase: str,
    model_id: str,
    language: str,
    precision: str,
    adapter: Path | None,
    dataset_path: Path,
    output_dir: Path,
    batch_size: int,
    max_new_tokens: int,
    bootstrap_seed: int = 42,
    bootstrap_replicates: int = 200,
) -> dict[str, Any]:
    from datasets import load_from_disk

    torch, model, processor = _load_model(model_id, precision, adapter)
    dataset = load_from_disk(dataset_path)
    validation = dataset["validation"]
    if not len(validation):
        raise ValueError("The validation split is empty.")
    predictions_path = output_dir / f"{phase}_predictions.jsonl"
    predictions_path.unlink(missing_ok=True)
    predictions: list[str] = []
    references = list(validation["label"])
    slide_ids = list(validation["slide_id"])
    timing_path = output_dir / f"{phase}_inference_metrics.jsonl"
    timing_path.unlink(missing_ok=True)
    telemetry = NvidiaSmiSampler(
        output_dir / f"{phase}_gpu_telemetry.jsonl"
    )
    host_memory = HostMemorySampler(
        output_dir / f"{phase}_host_memory.jsonl"
    )
    for index in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(index)
    telemetry.start()
    host_memory.start()

    try:
        for start in range(0, len(validation), batch_size):
            stop = min(start + batch_size, len(validation))
            rows = [validation[index] for index in range(start, stop)]
            batch_started = time.perf_counter()
            collator_started = time.perf_counter()
            texts = [
                processor.apply_chat_template(
                    [row["messages"][0]],
                    add_generation_prompt=True,
                    tokenize=False,
                ).strip()
                for row in rows
            ]
            images = []
            for row in rows:
                image = row["image"]
                images.append(
                    [image.convert("RGB") if image.mode != "RGB" else image]
                )
            inputs = processor(
                text=texts,
                images=images,
                return_tensors="pt",
                padding=True,
                truncation=False,
            )
            collator_seconds = time.perf_counter() - collator_started
            inputs = inputs.to(model.device, dtype=torch.bfloat16)
            input_length = int(inputs["input_ids"].shape[-1])
            torch.cuda.synchronize()
            generation_started = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
            torch.cuda.synchronize()
            generation_seconds = time.perf_counter() - generation_started
            generated = processor.batch_decode(
                output[:, input_length:],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )
            batch_seconds = time.perf_counter() - batch_started
            generated_token_count = int(
                (output[:, input_length:] != processor.tokenizer.pad_token_id)
                .sum()
                .item()
            )
            input_token_count = int(inputs["attention_mask"].sum().item())
            timing = {
                "batch_start": start,
                "batch_size": len(rows),
                "batch_seconds": batch_seconds,
                "collator_seconds": collator_seconds,
                "generation_seconds": generation_seconds,
                "seconds_per_sample": batch_seconds / len(rows),
                "input_non_padding_tokens": input_token_count,
                "generated_tokens": generated_token_count,
                "generated_tokens_per_second": (
                    generated_token_count / generation_seconds
                    if generation_seconds > 0
                    else 0.0
                ),
                "allocated_bytes": torch.cuda.memory_allocated(),
                "reserved_bytes": torch.cuda.memory_reserved(),
            }
            with timing_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(timing) + "\n")
            with predictions_path.open("a", encoding="utf-8") as handle:
                for row, text in zip(rows, generated, strict=True):
                    prediction = text.strip()
                    predictions.append(prediction)
                    handle.write(
                        json.dumps(
                            {
                                "filename": row["filename"],
                                "patch_filename": row["patch_filename"],
                                "slide_id": row["slide_id"],
                                "reference": row["label"],
                                "prediction": prediction,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
    finally:
        telemetry.stop()
        host_memory.stop()

    metrics = classification_metrics(references, predictions, slide_ids)
    macro_f1, weighted_f1 = classification_f_scores(metrics["per_class"])
    timing_rows = [
        json.loads(line)
        for line in timing_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    batch_seconds = [float(row["batch_seconds"]) for row in timing_rows]
    generated_tokens_per_second = [
        float(row["generated_tokens_per_second"]) for row in timing_rows
    ]
    seconds_per_sample = [
        float(row["seconds_per_sample"]) for row in timing_rows
    ]
    metrics["macro_f1"] = macro_f1
    metrics["micro_f1"] = metrics["accuracy"]
    metrics["weighted_f1"] = weighted_f1
    metrics["balanced_accuracy"] = (
        statistics.mean(metrics["per_class_recall"].values())
        if metrics["per_class_recall"]
        else None
    )
    metrics["accuracy_bootstrap_95ci"] = _bootstrap_confidence_interval(
        references,
        predictions,
        slide_ids,
        bootstrap_seed,
        bootstrap_replicates,
    )
    metrics["inference"] = {
        "batch_count": len(timing_rows),
        "sample_count": len(predictions),
        "median_batch_seconds": (
            statistics.median(batch_seconds) if batch_seconds else None
        ),
        "p90_batch_seconds": (
            sorted(batch_seconds)[
                min(
                    len(batch_seconds) - 1,
                    math.ceil(0.9 * len(batch_seconds)) - 1,
                )
            ]
            if batch_seconds
            else None
        ),
        "median_seconds_per_sample": (
            statistics.median(seconds_per_sample)
            if seconds_per_sample
            else None
        ),
        "median_generated_tokens_per_second": (
            statistics.median(generated_tokens_per_second)
            if generated_tokens_per_second
            else None
        ),
        "generated_tokens": sum(
            int(row["generated_tokens"]) for row in timing_rows
        ),
        "input_non_padding_tokens": sum(
            int(row["input_non_padding_tokens"]) for row in timing_rows
        ),
        "timing_path": str(timing_path),
        "memory": _memory_summary(torch),
        "gpu_telemetry": telemetry.summary(),
        "host_memory": host_memory.summary(),
    }
    metrics.update(
        {
            "condition": {
                "model_id": model_id,
                "language": language,
                "sft": phase == "sft",
                "precision": precision,
            },
            "predictions_path": str(predictions_path),
            "full_validation_split": True,
            "evaluation_protocol": {
                "metric": "exact normalized label match",
                "normalization": (
                    "Unicode NFKC, casefold, whitespace collapse, then remove "
                    "punctuation; unmatched output maps to __unknown__"
                ),
                "accuracy_definition": (
                    "correct normalized label matches / validation rows"
                ),
                "precision_definition": (
                    "TP / (TP + FP) per reference label; zero denominator => 0"
                ),
                "recall_definition": (
                    "TP / (TP + FN) per reference label; zero denominator => 0"
                ),
                "confusion_matrix_orientation": (
                    "rows=reference labels; columns=predicted labels"
                ),
                "generation_batch_size": batch_size,
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
                "truncation": False,
            },
        }
    )
    del processor
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    write_json_atomic(output_dir / f"{phase}_metrics.json", metrics)
    return metrics


def evaluate(
    *,
    repository_root: Path,
    model_id: str,
    language: str,
    precision: str,
    dataset: Path,
    adapter: Path,
    output_dir: Path,
    batch_size: int,
    max_new_tokens: int,
    bootstrap_replicates: int = 200,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    root = repository_root.resolve()
    dataset_path = _resolve(root, dataset)
    adapter_path = _resolve(root, adapter)
    output_path = _resolve(root, output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if not adapter_path.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_path}")
    baseline = _evaluate_phase(
        phase="baseline",
        model_id=model_id,
        language=language,
        precision=precision,
        adapter=None,
        dataset_path=dataset_path,
        output_dir=output_path,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        bootstrap_replicates=bootstrap_replicates,
        bootstrap_seed=bootstrap_seed,
    )
    sft = _evaluate_phase(
        phase="sft",
        model_id=model_id,
        language=language,
        precision=precision,
        adapter=adapter_path,
        dataset_path=dataset_path,
        output_dir=output_path,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        bootstrap_replicates=bootstrap_replicates,
        bootstrap_seed=bootstrap_seed,
    )
    summary = {
        "schema_version": "1.0",
        "created_at": utc_now(),
        "git": git_metadata(root),
        "platform": platform_metadata(),
        "model_id": model_id,
        "language": language,
        "precision": precision,
        "dataset_path": str(dataset_path),
        "adapter_path": str(adapter_path),
        "batch_size": batch_size,
        "max_new_tokens": max_new_tokens,
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed": bootstrap_seed,
        "validation_rows": baseline["row_count"],
        "evaluation_metric_names": [
            "accuracy",
            "per_class_precision",
            "per_class_recall",
            "confusion_matrix",
            "macro_f1",
            "micro_f1",
            "weighted_f1",
            "balanced_accuracy",
            "slide_level",
            "accuracy_bootstrap_95ci",
        ],
        "conditions": [baseline, sft],
        "delta": {
            "accuracy": float(sft["accuracy"]) - float(baseline["accuracy"]),
            "unknown_prediction_count": (
                int(sft["unknown_prediction_count"])
                - int(baseline["unknown_prediction_count"])
            ),
        },
    }
    write_json_atomic(output_path / "evaluation_summary.json", summary)
    return summary


def main() -> int:
    args = _parse_args()
    summary = evaluate(
        repository_root=args.repository_root,
        model_id=args.model_id,
        language=args.language,
        precision=args.precision,
        dataset=args.dataset,
        adapter=args.adapter,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        bootstrap_replicates=args.bootstrap_replicates,
        bootstrap_seed=args.bootstrap_seed,
    )
    print(
        json.dumps(
            {
                "output": str(_resolve(args.repository_root, args.output_dir)),
                "baseline_accuracy": summary["conditions"][0]["accuracy"],
                "sft_accuracy": summary["conditions"][1]["accuracy"],
                "accuracy_delta": summary["delta"]["accuracy"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

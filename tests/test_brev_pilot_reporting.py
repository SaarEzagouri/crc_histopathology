from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from crc_histopathology.training.report import build_report, summarize_runs


def _run(
    *,
    precision: str,
    batch_size: int,
    status: str = "completed",
) -> dict[str, object]:
    output_dir = (
        f"/remote/crc/reports/brev_pilot/cases/medgemma-27b-it/"
        f"{precision}/batch-{batch_size}"
    )
    payload: dict[str, object] = {
        "schema_version": "1.0",
        "status": status,
        "settings": {
            "model_id": "google/medgemma-27b-it",
            "precision": precision,
            "output_dir": output_dir,
            "dataset_path": (
                "/remote/crc/data/preprocessed/medgemma_sft/english/dataset"
            ),
            "language": "en",
            "per_device_train_batch_size": batch_size,
            "gradient_accumulation_steps": 1,
        },
        "elapsed_seconds": 30.0,
        "world_size": 1,
        "dataset": {
            "source_train_examples": 17849,
            "train_examples": 1024,
        },
    }
    if status == "completed":
        payload.update(
            {
                "throughput": {
                    "median_step_seconds": 2.0 + batch_size * 0.1,
                    "p90_step_seconds": 2.5 + batch_size * 0.1,
                    "median_tokens_per_second": 300.0 * batch_size,
                    "median_image_patches_per_second": 0.5 * batch_size,
                    "measured_step_count": 6,
                },
                "memory_peak": {
                    "total_peak_allocated_gib": (
                        70.0 if precision == "bf16" else 24.0
                    ),
                    "minimum_allocated_headroom_gib": (
                        26.0 if precision == "bf16" else 72.0
                    ),
                    "minimum_reserved_headroom_gib": (
                        20.0 if precision == "bf16" else 68.0
                    ),
                    "devices": [
                        {
                            "index": 0,
                            "total_bytes": 96 * 1024**3,
                        }
                    ],
                },
                "train_result": {"train_loss": 1.75},
                "evaluation": {"eval_loss": 1.8},
                "gpu_telemetry": {
                    "devices": [
                        {
                            "index": 0,
                            "average_gpu_utilization_percent": 92.5,
                            "peak_power_watts": 450.0,
                        }
                    ],
                    "errors": [],
                },
                "phases": {
                    "token_audit": 0.5,
                    "load_model": 10.0,
                    "train": 15.0,
                    "save_adapter": 1.0,
                },
                "training_implementation": {
                    "lora_target_modules": "all-linear",
                    "base_model_frozen": True,
                    "gradient_checkpointing": True,
                    "attention_backend": "eager",
                    "optimizer": "adamw_torch_fused",
                    "learning_rate_scheduler": "linear",
                    "max_sequence_length": 262144,
                    "truncation": False,
                },
                "model_adaptation": {
                    "vision_encoder_trainable": True,
                    "vision_trainable_module_count": 96,
                    "adapted_module_class_counts": {
                        "Linear": 320
                    },
                },
                "token_audit": {
                    "splits": {
                        "train": {
                            "rows": 17849,
                            "text_token_median": 37,
                            "text_token_p95": 45,
                            "visual_token_median": 256,
                            "visual_token_p95": 256,
                            "total_token_median": 293,
                            "total_token_p95": 301,
                            "text_token_max": 61,
                        }
                    }
                },
            }
        )
    return payload


class BrevPilotReportingTests(unittest.TestCase):
    def test_hardware_profiles_keep_effective_batch_at_sixteen(self) -> None:
        config = json.loads(
            (
                Path(__file__).parents[1]
                / "experiments"
                / "medgemma_brev"
                / "pilot_config.json"
            ).read_text(encoding="utf-8")
        )
        profiles = {
            str(model["key"]): model for model in config["models"]
        }
        self.assertEqual(
            profiles["medgemma-4b-it"]["batch_size"]
            * profiles["medgemma-4b-it"]["gradient_accumulation_steps"],
            16,
        )
        self.assertEqual(
            profiles["medgemma-27b-it"]["batch_size"]
            * profiles["medgemma-27b-it"]["gradient_accumulation_steps"],
            16,
        )
        self.assertEqual(
            profiles["medgemma-27b-it"]["training_precision"], "bf16"
        )
    def test_summary_selects_largest_passing_and_first_oom_batch(self) -> None:
        summary = summarize_runs(
            [
                _run(precision="bf16", batch_size=1),
                _run(precision="bf16", batch_size=2),
                _run(precision="bf16", batch_size=4, status="oom"),
                _run(precision="qlora4bit", batch_size=1),
                _run(precision="qlora4bit", batch_size=2, status="oom"),
            ]
        )
        by_precision = {
            group["precision"]: group for group in summary["groups"]
        }
        self.assertEqual(
            by_precision["bf16"]["largest_passing_batch_size"], 2
        )
        self.assertEqual(by_precision["bf16"]["first_oom_batch_size"], 4)
        self.assertEqual(
            by_precision["qlora4bit"]["largest_passing_batch_size"], 1
        )
        self.assertEqual(
            by_precision["bf16"]["best_throughput_case"]["batch_size"], 2
        )

    def test_report_contains_required_sections_and_cost_calculation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            results = root / "results"
            manifests = [
                _run(precision="bf16", batch_size=1),
                _run(precision="bf16", batch_size=2, status="oom"),
                _run(precision="qlora4bit", batch_size=1),
            ]
            for index, manifest in enumerate(manifests):
                path = results / "cases" / f"case-{index}" / "run_manifest.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(manifest), encoding="utf-8")

            dataset_summary = root / "build_summary.json"
            dataset_summary.write_text(
                json.dumps(
                    {
                        "languages": {
                            "en": {
                                "train_examples": 17849,
                                "validation_examples": 4775,
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            (results / "preflight.json").write_text(
                json.dumps(
                    {
                        "status": "passed",
                        "cuda": {"visible_device_count": 1},
                        "dataset": {"path": "english/dataset", "size_bytes": 2 * 1024**3},
                    }
                ),
                encoding="utf-8",
            )
            (results / "model_downloads.json").write_text(
                json.dumps(
                    {
                        "elapsed_seconds": 120.0,
                        "downloads": [
                            {
                                "model_id": "google/medgemma-27b-it",
                                "revision": "abc123",
                                "size_bytes": 3 * 1024**3,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            output = results / "technical_report.md"
            report_data = build_report(
                results,
                output,
                dataset_summary,
                hourly_rate=4.0,
                currency="USD",
                planned_epochs=1.0,
                storage_rate_per_gib_month=2.0,
                storage_months=2.0,
            )

            report = output.read_text(encoding="utf-8")
            self.assertIn("## 6. KPI Results", report)
            self.assertIn("### 6.1 Memory and headroom", report)
            self.assertIn("## 7. OOM Threshold and Batch-Size Matrix", report)
            self.assertIn("Peak allocated GiB", report)
            self.assertIn("Tokens/s", report)
            self.assertIn("Avg GPU util %", report)
            self.assertIn("Resolved workload settings", report)
            self.assertIn("Per-language token length audit", report)
            self.assertIn("Active training-phase subprocess time", report)
            self.assertIn("Fallback plan if a profile misses 10%", report)
            self.assertAlmostEqual(report_data["actual_cost"], 0.1)
            self.assertAlmostEqual(report_data["storage_cost"], 20.0)
            self.assertTrue(report_data["projections"])
            self.assertTrue((results / "report_data.json").exists())

    def test_report_without_any_cases_uses_na_instead_of_guessing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            dataset_summary = root / "build_summary.json"
            dataset_summary.write_text("{}", encoding="utf-8")
            output = root / "technical_report.md"
            build_report(
                root,
                output,
                dataset_summary,
                hourly_rate=None,
                currency="USD",
                planned_epochs=1.0,
            )
            report = output.read_text(encoding="utf-8")
            self.assertIn("not estimated", report)
            self.assertIn("No completed cases were found.", report)
            self.assertIn("`n/a`", report)


if __name__ == "__main__":
    unittest.main()

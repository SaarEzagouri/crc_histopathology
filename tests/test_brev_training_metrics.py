from __future__ import annotations

import unittest
from pathlib import Path

from crc_histopathology.training.train_sft import summarize_step_metrics
from crc_histopathology.training.train_sft import summarize_training_health
from crc_histopathology.training.train_sft import HostMemorySampler


class BrevTrainingMetricTests(unittest.TestCase):
    def test_host_memory_parser_and_summary_fields(self) -> None:
        sampler = HostMemorySampler(Path("/tmp/unused"))
        sampler._samples = [
            {
                "process_rss_bytes": 8 * 1024**3,
                "process_peak_rss_bytes": 9 * 1024**3,
                "process_swap_bytes": 0,
                "host_total_bytes": 1024 * 1024**3,
                "host_available_bytes": 900 * 1024**3,
                "host_used_bytes": 124 * 1024**3,
                "swap_total_bytes": 32 * 1024**3,
                "swap_used_bytes": 0,
            }
        ]
        summary = sampler.summary()
        self.assertEqual(summary["host_total_gib"], 1024.0)
        self.assertEqual(summary["peak_process_rss_gib"], 8.0)
        self.assertEqual(summary["peak_process_high_water_rss_gib"], 9.0)
        self.assertEqual(summary["peak_host_used_gib"], 124.0)

    def test_training_health_summarizes_logs_and_nonfinite_loss(self) -> None:
        summary = summarize_training_health(
            [
                {
                    "loss": 2.0,
                    "learning_rate": 1e-5,
                    "grad_norm": 0.5,
                },
                {
                    "loss": 1.2,
                    "learning_rate": 2e-5,
                    "grad_norm": 0.8,
                    "skipped": True,
                },
                {"loss": float("nan"), "learning_rate": 1e-5},
            ]
        )
        self.assertEqual(summary["log_row_count"], 3)
        self.assertEqual(summary["first_loss"], 2.0)
        self.assertEqual(summary["last_loss"], 1.2)
        self.assertEqual(summary["skipped_step_rows"], 1)
        self.assertEqual(summary["non_finite_loss_rows"], 1)

    def test_summary_excludes_warmup_rows(self) -> None:
        summary = summarize_step_metrics(
            [
                {
                    "measured": False,
                    "step_seconds": 100.0,
                    "collator_seconds": 50.0,
                    "token_processing_per_second": 1.0,
                    "image_patches_per_second": 0.01,
                    "non_padding_tokens": 100,
                    "image_patches": 1,
                },
                {
                    "measured": True,
                    "step_seconds": 2.0,
                    "collator_seconds": 0.2,
                    "token_processing_per_second": 500.0,
                    "image_patches_per_second": 2.0,
                    "non_padding_tokens": 1000,
                    "image_patches": 4,
                },
                {
                    "measured": True,
                    "step_seconds": 4.0,
                    "collator_seconds": 0.4,
                    "token_processing_per_second": 300.0,
                    "image_patches_per_second": 1.0,
                    "non_padding_tokens": 1200,
                    "image_patches": 4,
                },
            ]
        )
        self.assertEqual(summary["measured_step_count"], 2)
        self.assertEqual(summary["median_step_seconds"], 3.0)
        self.assertEqual(summary["median_tokens_per_second"], 400.0)
        self.assertEqual(summary["measured_non_padding_tokens"], 2200)
        self.assertEqual(summary["measured_image_patches"], 8)


if __name__ == "__main__":
    unittest.main()

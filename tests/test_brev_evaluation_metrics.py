from __future__ import annotations

import unittest

from crc_histopathology.training.evaluate_sft import (
    classification_f_scores,
    classification_metrics,
)


class BrevEvaluationMetricTests(unittest.TestCase):
    def test_accuracy_per_class_precision_recall_and_confusion_matrix(self) -> None:
        metrics = classification_metrics(
            ["colon", "colon", "lung", "lung"],
            ["colon", "lung", "lung", "not a listed label"],
        )
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["per_class_precision"]["colon"], 1.0)
        self.assertEqual(metrics["per_class_recall"]["colon"], 0.5)
        self.assertEqual(metrics["per_class_precision"]["lung"], 0.5)
        self.assertEqual(metrics["per_class_recall"]["lung"], 0.5)
        self.assertEqual(metrics["unknown_prediction_count"], 1)
        self.assertEqual(
            metrics["confusion_matrix"]["labels"],
            ["colon", "lung", "__unknown__"],
        )
        self.assertEqual(
            metrics["confusion_matrix"]["values"],
            [[1, 1, 0], [0, 1, 1], [0, 0, 0]],
        )

    def test_slide_majority_and_extended_quality_metrics(self) -> None:
        metrics = classification_metrics(
            ["colon", "colon", "lung", "lung", "lung"],
            ["colon", "lung", "lung", "not a label", "lung"],
            ["slide-a", "slide-a", "slide-b", "slide-b", "slide-b"],
        )
        self.assertIn("slide_level", metrics)
        self.assertEqual(metrics["slide_level"]["slide_count"], 2)
        self.assertEqual(metrics["slide_level"]["accuracy"], 1.0)
        macro_f1, weighted_f1 = classification_f_scores(metrics["per_class"])
        self.assertGreater(macro_f1 or 0.0, 0.0)
        self.assertGreater(weighted_f1, 0.0)


if __name__ == "__main__":
    unittest.main()

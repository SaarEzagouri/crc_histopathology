from __future__ import annotations

import csv
import json
import os
import tempfile
import unittest
from pathlib import Path

from datasets import Image as DatasetImage
from datasets import load_from_disk
from PIL import Image

from crc_histopathology.preprocessing.medgemma_sft import (
    build_datasets,
    translate_body_part,
)


class MedGemmaSftDatasetTests(unittest.TestCase):
    def test_body_part_is_translated_to_both_target_languages(self) -> None:
        self.assertEqual(translate_body_part("ריאות", "en"), "lungs")
        self.assertEqual(translate_body_part("kidney", "he"), "כליה")

    def test_build_creates_conversation_examples_and_unmatched_audit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            preprocess_dir = root / "data" / "preprocessed" / "medgemma_full"
            patches_dir = preprocess_dir / "slides" / "slide-1" / "patches"
            patches_dir.mkdir(parents=True)
            for filename in ("patch_0000.png", "patch_0001.png"):
                Image.new("RGB", (8, 8), (100, 20, 200)).save(
                    patches_dir / filename
                )

            labels_path = root / "labels.csv"
            with labels_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=("comment_blocks", "Pathology_Body_part"),
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "comment_blocks": "matched.svs",
                        "Pathology_Body_part": "ריאות",
                    }
                )

            manifest_path = preprocess_dir / "manifest.jsonl"
            manifest_path.write_text(
                json.dumps(
                    {
                        "id": "slide-1",
                        "source_path": r"D:\slides\matched.svs",
                        "images": [
                            "slides/slide-1/patches/patch_0000.png",
                            "slides/slide-1/patches/patch_0001.png",
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            summary_path = preprocess_dir / "summary.json"
            summary_path.write_text(
                json.dumps(
                    {
                        "selected_sources": [
                            r"D:\slides\matched.svs",
                            r"D:\slides\missing.svs",
                        ]
                    }
                ),
                encoding="utf-8",
            )

            output_dir = root / "output"
            summary = build_datasets(
                repository_root=root,
                labels_csv=labels_path,
                patch_manifest=manifest_path,
                run_summary=summary_path,
                output_dir=output_dir,
            )

            self.assertEqual(summary["selected_source_count"], 2)
            self.assertEqual(summary["exact_label_match_count"], 1)
            self.assertEqual(summary["unmatched_source_count"], 1)
            self.assertEqual(summary["patch_example_count_per_language"], 2)

            previous_cwd = Path.cwd()
            os.chdir(root)
            try:
                english = load_from_disk(output_dir / "english" / "dataset")
                example = english["train"][0]
                self.assertEqual(set(english), {"train"})
                self.assertIsInstance(
                    english["train"].features["image"], DatasetImage
                )
                self.assertEqual(len(english["train"]), 2)
                self.assertEqual(example["image"].size, (8, 8))
            finally:
                os.chdir(previous_cwd)
            self.assertEqual(example["label"], "lungs")
            self.assertEqual(
                example["messages"][0]["content"][0],
                {"type": "image", "text": None},
            )
            self.assertEqual(
                example["messages"][1]["content"][0]["text"],
                "lungs",
            )
            self.assertFalse((output_dir / "english" / "dataset.jsonl").exists())
            self.assertFalse((output_dir / "english" / "train.jsonl").exists())

            with (output_dir / "unmatched_slide_filenames.csv").open(
                encoding="utf-8-sig", newline=""
            ) as handle:
                unmatched = list(csv.DictReader(handle))
            self.assertEqual(unmatched[0]["filename"], "missing.svs")

    def test_unknown_body_part_fails_instead_of_being_guessed(self) -> None:
        with self.assertRaisesRegex(ValueError, "No en translation"):
            translate_body_part("unmapped body part", "en")


if __name__ == "__main__":
    unittest.main()

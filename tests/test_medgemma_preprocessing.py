from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from crc_histopathology.preprocessing.medgemma import (
    MEDGEMMA_IMAGE_SIZE,
    PreprocessConfig,
    _make_contact_sheet,
    _patch_qc,
    sample_coordinate_indices,
    select_pilot_slides,
    should_reject_empty_patch,
    stable_slide_id,
    valid_coordinate_indices,
)


class MedGemmaPreprocessingTests(unittest.TestCase):
    def test_pilot_selection_is_balanced_and_deterministic(self) -> None:
        roots = [Path(r"D:\one"), Path(r"D:\two"), Path(r"D:\three")]
        by_root = {
            roots[0]: [roots[0] / f"slide-{index}.svs" for index in range(5)],
            roots[1]: [roots[1] / f"slide-{index}.svs" for index in range(5)],
            roots[2]: [roots[2] / f"slide-{index}.svs" for index in range(5)],
        }

        first = select_pilot_slides(by_root, 5, 123)
        second = select_pilot_slides(by_root, 5, 123)

        self.assertEqual(first, second)
        self.assertEqual(len(first), 5)
        for root in roots:
            self.assertTrue(any(root in path.parents for path in first))

    def test_coordinate_sampling_is_reproducible_and_ordered(self) -> None:
        coordinates = np.column_stack((np.arange(1_000), np.arange(1_000) * 2))

        first = sample_coordinate_indices(
            coordinates, maximum=125, seed=456, slide_id="slide"
        )
        second = sample_coordinate_indices(
            coordinates, maximum=125, seed=456, slide_id="slide"
        )

        self.assertTrue(np.array_equal(first, second))
        self.assertEqual(len(first), 125)
        self.assertTrue(np.all(first[:-1] < first[1:]))

    def test_invalid_edge_coordinates_are_filtered(self) -> None:
        coordinates = np.array(
            [
                [0, 0],
                [100, 100],
                [1_001, 0],
                [500, 1_001],
                [-1, 10],
            ]
        )
        attrs = {
            "patch_size_level0": 200,
            "level0_width": 1_200,
            "level0_height": 1_200,
        }

        valid = valid_coordinate_indices(coordinates, attrs)

        self.assertTrue(np.array_equal(valid, np.array([0, 1])))

    def test_empty_patch_validation_is_conservative(self) -> None:
        blank = Image.new("RGB", (100, 100), (250, 250, 250))
        blank_qc = _patch_qc(blank)

        tissue_edge = np.full((100, 100, 3), 255, dtype=np.uint8)
        tissue_edge[:, 0:2, :] = (170, 95, 150)
        tissue = Image.fromarray(tissue_edge)
        tissue_qc = _patch_qc(tissue)

        self.assertTrue(should_reject_empty_patch(blank_qc))
        self.assertFalse(should_reject_empty_patch(tissue_qc))

    def test_stable_slide_id_is_path_dependent(self) -> None:
        first = stable_slide_id(Path(r"D:\one\same.svs"))
        second = stable_slide_id(Path(r"D:\two\same.svs"))

        self.assertTrue(first.startswith("same_"))
        self.assertNotEqual(first, second)

    def test_medgemma_configuration_rejects_nonstandard_dimensions(self) -> None:
        config = PreprocessConfig(output_dir=Path("output"), patch_size=896)
        config.validate()

        with self.assertRaisesRegex(ValueError, "896"):
            PreprocessConfig(output_dir=Path("output"), patch_size=224).validate()

        with self.assertRaisesRegex(ValueError, "10x"):
            PreprocessConfig(
                output_dir=Path("output"), target_magnification=20
            ).validate()

    def test_contact_sheet_is_portable_jpeg(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            patches: list[Path] = []
            for index in range(3):
                path = root / f"patch_{index}.jpg"
                image = Image.new(
                    "RGB",
                    (MEDGEMMA_IMAGE_SIZE, MEDGEMMA_IMAGE_SIZE),
                    (index * 40, 100, 180),
                )
                image.save(path, quality=90)
                patches.append(path)

            destination = root / "contact_sheet.jpg"
            count = _make_contact_sheet(patches, destination)

            self.assertEqual(count, 3)
            self.assertTrue(destination.is_file())
            with Image.open(destination) as sheet:
                self.assertEqual(sheet.mode, "RGB")
                self.assertNotIn("icc_profile", sheet.info)

    def test_manifest_shape_can_be_json_serialized(self) -> None:
        payload = {
            "id": "slide",
            "images": ["slides/slide/patches/patch_0000.png"],
            "text": None,
            "image_size": MEDGEMMA_IMAGE_SIZE,
            "sft_ready": False,
        }
        encoded = json.dumps(payload)
        self.assertEqual(json.loads(encoded), payload)


if __name__ == "__main__":
    unittest.main()

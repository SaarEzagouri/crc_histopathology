"""Build English and Hebrew MedGemma SFT datasets from preprocessed patches."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path, PureWindowsPath
from typing import Any

from datasets import Dataset, DatasetDict
from datasets import Image as DatasetImage

DEFAULT_REPOSITORY_ROOT = Path.cwd()
DEFAULT_LABELS_CSV = Path(r"data\labels\labels_data.csv")
DEFAULT_PATCH_MANIFEST = Path(
    r"data\preprocessed\medgemma_full\manifest.jsonl"
)
DEFAULT_RUN_SUMMARY = Path(r"data\preprocessed\medgemma_full\summary.json")
DEFAULT_OUTPUT_DIR = Path(r"data\preprocessed\medgemma_sft")

PROMPTS = {
    "en": (
        "What pathology body part is shown in this histopathology image? "
        "Respond with the body part only."
    ),
    "he": (
        "איזה איבר או אזור בגוף מופיע בתמונת ההיסטופתולוגיה? "
        "השב בשם איבר הגוף בלבד."
    ),
}

BODY_PART_TRANSLATIONS: dict[str, dict[str, str]] = {
    "Ascending colon": {
        "en": "ascending colon",
        "he": "מעי גס עולה",
    },
    "Ascending colon, proximal": {
        "en": "proximal ascending colon",
        "he": "מעי גס עולה פרוקסימלי",
    },
    "bladder": {"en": "bladder", "he": "שלפוחית השתן"},
    "bladder tumor": {
        "en": "bladder tumor",
        "he": "גידול בשלפוחית השתן",
    },
    "Cecum": {"en": "cecum", "he": "מעי עיוור"},
    "Descending colon": {
        "en": "descending colon",
        "he": "מעי גס יורד",
    },
    "Esophagus Middle third": {
        "en": "middle third of the esophagus",
        "he": "שליש אמצעי של הוושט",
    },
    "kidney": {"en": "kidney", "he": "כליה"},
    "kidney and ureter": {
        "en": "kidney and ureter",
        "he": "כליה ושופכן",
    },
    "kidney tumor biopsies": {
        "en": "kidney tumor biopsy",
        "he": "ביופסיית גידול בכליה",
    },
    "LLL": {
        "en": "left lower lobe of the lung",
        "he": "אונה תחתונה שמאלית של הריאה",
    },
    "Lobe": {"en": "lobe", "he": "אונה"},
    "LUL": {
        "en": "left upper lobe of the lung",
        "he": "אונה עליונה שמאלית של הריאה",
    },
    "Pancreas": {"en": "pancreas", "he": "לבלב"},
    "Pancreas Body": {
        "en": "body of the pancreas",
        "he": "גוף הלבלב",
    },
    "Pancreas Head": {
        "en": "head of the pancreas",
        "he": "ראש הלבלב",
    },
    "Pancreas Tail": {
        "en": "tail of the pancreas",
        "he": "זנב הלבלב",
    },
    "prostate and seminal vesicles": {
        "en": "prostate and seminal vesicles",
        "he": "ערמונית ושלפוחיות הזרע",
    },
    "Rectum": {"en": "rectum", "he": "רקטום"},
    "RUL": {
        "en": "right upper lobe of the lung",
        "he": "אונה עליונה ימנית של הריאה",
    },
    "segment": {"en": "anatomical segment", "he": "מקטע אנטומי"},
    "Sigmoid colon": {"en": "sigmoid colon", "he": "מעי גס סיגמואידי"},
    "Stomach": {"en": "stomach", "he": "קיבה"},
    "Stomach Body": {"en": "body of the stomach", "he": "גוף הקיבה"},
    "Stomach Cardia": {"en": "gastric cardia", "he": "קרדיה של הקיבה"},
    "uterus": {"en": "uterus", "he": "רחם"},
    "Wedge": {"en": "wedge resection", "he": "כריתה טריזית"},
    "אגן": {"en": "pelvis", "he": "אגן"},
    "אחר": {"en": "other", "he": "אחר"},
    "אמה": {"en": "forearm", "he": "אמה"},
    "אף וסינוסים": {"en": "nose and paranasal sinuses", "he": "אף וסינוסים"},
    "בטן": {"en": "abdomen", "he": "בטן"},
    "ביופסיה מכבד": {"en": "liver biopsy", "he": "ביופסיה מכבד"},
    "ביופסיה מכליה": {"en": "kidney biopsy", "he": "ביופסיה מכליה"},
    "ביופסיה מעור": {"en": "skin biopsy", "he": "ביופסיה מעור"},
    "ביופסיה מערמונית": {"en": "prostate biopsy", "he": "ביופסיה מערמונית"},
    "ביופסיה מריאות": {"en": "lung biopsy", "he": "ביופסיה מריאות"},
    "ביופסיית בית שחי ימין": {
        "en": "right axillary biopsy",
        "he": "ביופסיית בית שחי ימין",
    },
    "ביופסיית בית שחי שמאל": {
        "en": "left axillary biopsy",
        "he": "ביופסיית בית שחי שמאל",
    },
    "ביופסיית שד ימין": {
        "en": "right breast biopsy",
        "he": "ביופסיית שד ימין",
    },
    "ביופסיית שד שמאל": {
        "en": "left breast biopsy",
        "he": "ביופסיית שד שמאל",
    },
    "בלוטת תירואיד": {"en": "thyroid gland", "he": "בלוטת תירואיד"},
    "בסיס לשון – אורופרינקס": {
        "en": "base of tongue and oropharynx",
        "he": "בסיס לשון – אורופרינקס",
    },
    "גידול תוך גולגולתי": {
        "en": "intracranial tumor",
        "he": "גידול תוך גולגולתי",
    },
    "גרידה מרחם": {"en": "uterine curettage", "he": "גרידה מרחם"},
    "דיסקציה צווארית – יש לפרט תחנות בהערות": {
        "en": "cervical lymph node dissection",
        "he": "דיסקציה צווארית",
    },
    "ושט": {"en": "esophagus", "he": "ושט"},
    "זרוע": {"en": "arm", "he": "זרוע"},
    "חוליה": {"en": "vertebra", "he": "חוליה"},
    "חזה": {"en": "chest", "he": "חזה"},
    "כבד": {"en": "liver", "he": "כבד"},
    "כיס השתן": {"en": "urinary bladder", "he": "כיס השתן"},
    "מוח": {"en": "brain", "he": "מוח"},
    "מח": {"en": "brain", "he": "מח"},
    "מח - ביופסיה": {"en": "brain biopsy", "he": "מח - ביופסיה"},
    "מח עצם": {"en": "bone marrow", "he": "מח עצם"},
    "מח, ביופסיה סטיריאוטקטית": {
        "en": "stereotactic brain biopsy",
        "he": "מח, ביופסיה סטיריאוטקטית",
    },
    "מנדיבולה": {"en": "mandible", "he": "מנדיבולה"},
    "מעי גס": {"en": "colon", "he": "מעי גס"},
    "מעי גס ימני": {"en": "right colon", "he": "מעי גס ימני"},
    "מעי גס שמאלי": {"en": "left colon", "he": "מעי גס שמאלי"},
    "מקסילה": {"en": "maxilla", "he": "מקסילה"},
    "נוזל פריטוניאלי": {
        "en": "peritoneal fluid",
        "he": "נוזל פריטוניאלי",
    },
    "נזופרינקס": {"en": "nasopharynx", "he": "נזופרינקס"},
    "סיגמואיד": {"en": "sigmoid colon", "he": "סיגמואיד"},
    "צואר": {"en": "neck", "he": "צואר"},
    "קיבה": {"en": "stomach", "he": "קיבה"},
    "קיבה שלמה": {"en": "whole stomach", "he": "קיבה שלמה"},
    "קשר לימפה": {"en": "lymph node", "he": "קשר לימפה"},
    "קשר לימפה תחנה 4L": {
        "en": "station 4L lymph node",
        "he": "קשר לימפה תחנה 4L",
    },
    "קשר לימפה תחנה 4R": {
        "en": "station 4R lymph node",
        "he": "קשר לימפה תחנה 4R",
    },
    "קשר לימפה תחנה 7": {
        "en": "station 7 lymph node",
        "he": "קשר לימפה תחנה 7",
    },
    "קשרי לימפה - מפשעה": {
        "en": "inguinal lymph nodes",
        "he": "קשרי לימפה - מפשעה",
    },
    "קשריות לימפה - בית שחי ימין": {
        "en": "right axillary lymph nodes",
        "he": "קשריות לימפה - בית שחי ימין",
    },
    "ריאות": {"en": "lungs", "he": "ריאות"},
    "רקטום": {"en": "rectum", "he": "רקטום"},
    "רקטוסיגמואיד": {"en": "rectosigmoid", "he": "רקטוסיגמואיד"},
    "שד ימין": {"en": "right breast", "he": "שד ימין"},
    "שד שמאל": {"en": "left breast", "he": "שד שמאל"},
    "שלפוחית שתן": {"en": "urinary bladder", "he": "שלפוחית שתן"},
    "תת עור": {"en": "subcutaneous tissue", "he": "תת עור"},
}


def _source_filename(source_path: object) -> str:
    text = str(source_path)
    if "\\" in text:
        return PureWindowsPath(text).name
    return Path(text).name


def _resolve_from_root(root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on {path}:{line_number}") from error
            if not isinstance(value, dict):
                raise ValueError(f"Expected an object on {path}:{line_number}")
            records.append(value)
    return records


def load_label_index(path: Path) -> dict[str, dict[str, str]]:
    """Load a unique comment_blocks index and require the SFT label column."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"comment_blocks", "Pathology_Body_part"}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(
                f"{path} is missing required columns: {', '.join(sorted(missing))}"
            )

        labels: dict[str, dict[str, str]] = {}
        for line_number, row in enumerate(reader, start=2):
            filename = (row.get("comment_blocks") or "").strip()
            if not filename:
                continue
            if filename in labels:
                raise ValueError(
                    f"Duplicate comment_blocks value {filename!r} on line "
                    f"{line_number} of {path}"
                )
            labels[filename] = row
    return labels


def load_patch_manifest(path: Path) -> list[dict[str, Any]]:
    """Load and validate slide records from MedGemma patch preprocessing."""
    records = _read_jsonl(path)
    seen_sources: set[str] = set()
    seen_ids: set[str] = set()
    for index, record in enumerate(records, start=1):
        required = {"id", "source_path", "images"}
        missing = required.difference(record)
        if missing:
            raise ValueError(
                f"Manifest record {index} in {path} is missing: "
                f"{', '.join(sorted(missing))}"
            )
        slide_id = str(record["id"])
        source_filename = _source_filename(record["source_path"])
        images = record["images"]
        if not isinstance(images, list) or not images:
            raise ValueError(
                f"Manifest record {slide_id!r} must contain at least one image."
            )
        if not all(isinstance(image, str) for image in images):
            raise ValueError(f"Manifest record {slide_id!r} has a non-string image.")
        if source_filename in seen_sources:
            raise ValueError(f"Duplicate manifest source filename: {source_filename}")
        if slide_id in seen_ids:
            raise ValueError(f"Duplicate manifest slide ID: {slide_id}")
        seen_sources.add(source_filename)
        seen_ids.add(slide_id)
    return records


def load_selected_sources(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    selected = payload.get("selected_sources")
    if not isinstance(selected, list) or not all(
        isinstance(source, str) for source in selected
    ):
        raise ValueError(f"{path} must contain a string list named selected_sources.")
    if not selected:
        raise ValueError(f"{path} contains no selected_sources.")
    filenames = [_source_filename(source) for source in selected]
    if len(set(filenames)) != len(filenames):
        raise ValueError(f"{path} contains duplicate selected source filenames.")
    return selected


def translate_body_part(raw_label: str, language: str) -> str:
    normalized = raw_label.strip()
    translation = BODY_PART_TRANSLATIONS.get(normalized)
    if translation is None:
        raise ValueError(
            f"No {language} translation is configured for body part "
            f"{raw_label!r}."
        )
    try:
        return translation[language]
    except KeyError as error:
        raise ValueError(f"Unsupported output language: {language!r}") from error


def _split_slide_ids(
    slide_ids: Sequence[str], validation_fraction: float, seed: int
) -> tuple[set[str], set[str]]:
    if not 0.0 <= validation_fraction < 1.0:
        raise ValueError("validation_fraction must be at least 0 and less than 1.")
    if len(slide_ids) < 2 or validation_fraction == 0.0:
        return set(slide_ids), set()

    validation_count = round(len(slide_ids) * validation_fraction)
    validation_count = max(1, min(len(slide_ids) - 1, validation_count))
    shuffled = list(slide_ids)
    random.Random(seed).shuffle(shuffled)
    validation_ids = set(shuffled[:validation_count])
    return set(slide_ids).difference(validation_ids), validation_ids


def _example(
    *,
    image_path: str,
    filename: str,
    patch_filename: str,
    slide_id: str,
    label: str,
    language: str,
) -> dict[str, Any]:
    return {
        "image": image_path,
        "filename": filename,
        "patch_filename": patch_filename,
        "slide_id": slide_id,
        "label": label,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": PROMPTS[language]},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": label}],
            },
        ],
    }


def _write_csv(
    path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, object]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _save_dataset_dict(
    path: Path,
    train_examples: list[dict[str, object]],
    validation_examples: list[dict[str, object]],
    repository_root: Path,
) -> DatasetDict:
    """Persist a memory-mapped Hugging Face DatasetDict with typed images."""
    train_dataset = Dataset.from_list(train_examples).cast_column(
        "image", DatasetImage()
    )
    splits = {"train": train_dataset}
    if validation_examples:
        splits["validation"] = Dataset.from_list(validation_examples).cast_column(
            "image", DatasetImage()
        )
    dataset = DatasetDict(splits)
    if path.exists():
        shutil.rmtree(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    previous_cwd = Path.cwd()
    os.chdir(repository_root)
    try:
        dataset.save_to_disk(path)
    finally:
        os.chdir(previous_cwd)
    return dataset


def _relative_image_path(
    repository_root: Path,
    preprocess_dir: Path,
    manifest_image_path: str,
) -> tuple[str, str]:
    full_path = (preprocess_dir / manifest_image_path).resolve()
    if not full_path.is_relative_to(preprocess_dir):
        raise ValueError(f"Image path escapes preprocessing directory: {manifest_image_path}")
    if not full_path.is_file():
        raise FileNotFoundError(f"Manifest image does not exist: {full_path}")
    try:
        relative = full_path.relative_to(repository_root)
    except ValueError as error:
        raise ValueError(
            f"Image path is outside the repository root: {full_path}"
        ) from error
    return relative.as_posix(), full_path.name


def _write_readme(
    path: Path,
    *,
    selected_count: int,
    matched_count: int,
    unmatched_count: int,
    patch_ready_count: int,
    patch_count: int,
    validation_slide_count: int,
    validation_example_counts: Mapping[str, int],
) -> None:
    expected_slides = (
        f"{selected_count} selected sources were reported by `summary.json`, but "
        f"only {matched_count} had an exact `comment_blocks` label match. "
        f"The remaining {unmatched_count} are listed in "
        "`unmatched_slide_filenames.csv` and were not assigned guessed labels."
    )
    content = f"""# MedGemma English and Hebrew SFT datasets

## Result

{expected_slides}
Of the exact matches, {patch_ready_count} slides have usable patch images in
`manifest.jsonl`; together they provide {patch_count:,} image-label examples
per language.

The source data contains four failed WSI preprocessing entries. Labeled failed
sources remain in `matched_selected_labels.csv` with `has_patches=false`, but
they are excluded from the SFT datasets because no image example exists.

## Files

- `matched_selected_labels.csv`: all exact filename joins from the 280-source
  selection, including completed and failed WSIs
- `unmatched_slide_filenames.csv`: selected source filenames absent from
  `labels_data.csv`; these were never guessed
- `translation_map.csv`: the auditable original, English, and Hebrew mapping
- `build_summary.json`: source counts, output counts, input SHA-256 hashes,
  prompt strings, and the validation split parameters
- `english/labels.csv`: completed, labeled slides with columns `filename` and
  `Pathology_Body_part` in English
- `hebrew/labels.csv`: the same slides and columns, with Hebrew labels
- `english/dataset/` and `hebrew/dataset/`: Hugging Face `DatasetDict` folders
  persisted with Arrow storage
- `train` and `validation` splits in each `DatasetDict`: deterministic slide-level
  splits, so patches from one slide cannot occur in both splits

The `DatasetDict` rows follow the multimodal conversational structure used in
[Google's MedGemma fine-tuning notebook](https://colab.research.google.com/github/google-health/medgemma/blob/main/notebooks/fine_tune_with_hugging_face.ipynb):
each row has a top-level `image` path and `label`, plus user/assistant
`messages`. The user message contains an image placeholder and a text prompt;
the assistant message contains the translated body-part text.

The current validation split contains {validation_slide_count} whole slides
({validation_example_counts.get("en", 0):,} patch examples in each language).
The saved image columns use Hugging Face's `Image` feature. Arrow keeps the
examples memory-mapped, while image files remain at their repository-relative
paths and are decoded only when rows are accessed. Load the dataset from the
repository root.

## Loading with Hugging Face Datasets

```python
from datasets import load_from_disk

data = load_from_disk(
    "data/preprocessed/medgemma_sft/english/dataset"
)
```

Use the equivalent `hebrew/dataset` path for the Hebrew model target. The MedGemma
notebook's custom collator can then convert `image` to RGB, call
`processor.apply_chat_template(example["messages"], ...)`, and pass the
processed text and images to `processor(...)`.

## Rebuilding

Run from the repository root:

```powershell
uv run crc-build-medgemma-sft
```

The build fails on duplicate slide labels, unknown translations, escaping or
missing image paths, and malformed manifests. Translation decisions are all
kept in `translation_map.csv` for review.
"""
    path.write_text(content, encoding="utf-8")


def build_datasets(
    *,
    repository_root: Path,
    labels_csv: Path,
    patch_manifest: Path,
    run_summary: Path,
    output_dir: Path,
    validation_fraction: float = 0.2,
    seed: int = 42,
) -> dict[str, Any]:
    """Build audited English and Hebrew MedGemma SFT datasets."""
    repository_root = repository_root.resolve()
    labels_path = _resolve_from_root(repository_root, labels_csv)
    manifest_path = _resolve_from_root(repository_root, patch_manifest)
    summary_path = _resolve_from_root(repository_root, run_summary)
    output_path = _resolve_from_root(repository_root, output_dir)
    preprocess_dir = manifest_path.parent.resolve()

    labels = load_label_index(labels_path)
    manifest_records = load_patch_manifest(manifest_path)
    selected_sources = load_selected_sources(summary_path)
    patch_records = {
        _source_filename(record["source_path"]): record
        for record in manifest_records
    }

    output_path.mkdir(parents=True, exist_ok=True)
    matched_rows: list[dict[str, object]] = []
    unmatched_rows: list[dict[str, object]] = []
    ready_records: list[tuple[dict[str, Any], dict[str, str]]] = []
    raw_labels: set[str] = set()

    for source_path in selected_sources:
        filename = _source_filename(source_path)
        label_row = labels.get(filename)
        if label_row is None:
            unmatched_rows.append(
                {
                    "filename": filename,
                    "source_path": source_path,
                    "reason": "No exact comment_blocks match in labels_data.csv",
                }
            )
            continue

        raw_label = (label_row.get("Pathology_Body_part") or "").strip()
        if not raw_label:
            raise ValueError(
                f"Label row for {filename!r} has an empty Pathology_Body_part."
            )
        english = translate_body_part(raw_label, "en")
        hebrew = translate_body_part(raw_label, "he")
        raw_labels.add(raw_label)
        patch_record = patch_records.get(filename)
        matched_rows.append(
            {
                "filename": filename,
                "source_path": source_path,
                "Pathology_Body_part_original": raw_label,
                "Pathology_Body_part_english": english,
                "Pathology_Body_part_hebrew": hebrew,
                "slide_id": "" if patch_record is None else patch_record["id"],
                "has_patches": patch_record is not None,
                "patch_count": (
                    0 if patch_record is None else len(patch_record["images"])
                ),
            }
        )
        if patch_record is not None:
            ready_records.append((patch_record, label_row))

    if not ready_records:
        raise ValueError("No selected slides have both exact labels and patch images.")

    translation_rows = [
        {
            "Pathology_Body_part_original": raw,
            "Pathology_Body_part_english": translate_body_part(raw, "en"),
            "Pathology_Body_part_hebrew": translate_body_part(raw, "he"),
        }
        for raw in sorted(raw_labels)
    ]
    _write_csv(
        output_path / "matched_selected_labels.csv",
        (
            "filename",
            "source_path",
            "Pathology_Body_part_original",
            "Pathology_Body_part_english",
            "Pathology_Body_part_hebrew",
            "slide_id",
            "has_patches",
            "patch_count",
        ),
        matched_rows,
    )
    _write_csv(
        output_path / "unmatched_slide_filenames.csv",
        ("filename", "source_path", "reason"),
        unmatched_rows,
    )
    _write_csv(
        output_path / "translation_map.csv",
        (
            "Pathology_Body_part_original",
            "Pathology_Body_part_english",
            "Pathology_Body_part_hebrew",
        ),
        translation_rows,
    )

    ordered_slide_ids = [str(record["id"]) for record, _ in ready_records]
    train_ids, validation_ids = _split_slide_ids(
        ordered_slide_ids, validation_fraction, seed
    )
    summary_languages: dict[str, dict[str, int]] = {}
    validation_example_counts: dict[str, int] = {}

    for language, directory_name in (("en", "english"), ("he", "hebrew")):
        label_rows: list[dict[str, object]] = []
        train_examples: list[dict[str, object]] = []
        validation_examples: list[dict[str, object]] = []

        for patch_record, label_row in ready_records:
            filename = _source_filename(patch_record["source_path"])
            raw_label = (label_row.get("Pathology_Body_part") or "").strip()
            label = translate_body_part(raw_label, language)
            slide_id = str(patch_record["id"])
            label_rows.append(
                {
                    "filename": filename,
                    "Pathology_Body_part": label,
                }
            )
            for manifest_image_path in patch_record["images"]:
                image_path, patch_filename = _relative_image_path(
                    repository_root, preprocess_dir, manifest_image_path
                )
                example = _example(
                    image_path=image_path,
                    filename=filename,
                    patch_filename=patch_filename,
                    slide_id=slide_id,
                    label=label,
                    language=language,
                )
                if slide_id in validation_ids:
                    validation_examples.append(example)
                else:
                    train_examples.append(example)

        language_dir = output_path / directory_name
        _write_csv(
            language_dir / "labels.csv",
            ("filename", "Pathology_Body_part"),
            label_rows,
        )
        _save_dataset_dict(
            language_dir / "dataset",
            train_examples,
            validation_examples,
            repository_root,
        )
        for legacy_filename in (
            "dataset.jsonl",
            "train.jsonl",
            "validation.jsonl",
        ):
            (language_dir / legacy_filename).unlink(missing_ok=True)
        example_count = len(train_examples) + len(validation_examples)
        summary_languages[language] = {
            "labels": len(label_rows),
            "examples": example_count,
            "train_examples": len(train_examples),
            "validation_examples": len(validation_examples),
        }
        validation_example_counts[language] = len(validation_examples)

    input_paths = (labels_path, manifest_path, summary_path)
    summary: dict[str, Any] = {
        "schema_version": "2.0",
        "selected_source_count": len(selected_sources),
        "exact_label_match_count": len(matched_rows),
        "unmatched_source_count": len(unmatched_rows),
        "patch_ready_slide_count": len(ready_records),
        "patch_example_count_per_language": sum(
            len(record["images"]) for record, _ in ready_records
        ),
        "translation_count": len(translation_rows),
        "split": {
            "strategy": "slide_grouped_random",
            "seed": seed,
            "validation_fraction": validation_fraction,
            "train_slide_count": len(train_ids),
            "validation_slide_count": len(validation_ids),
        },
        "prompts": PROMPTS,
        "languages": summary_languages,
        "inputs": {
            path.name: {
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for path in input_paths
        },
        "repository_relative_image_paths": True,
        "messages_schema": "user-image-and-text_then_assistant-text",
        "dataset_format": "huggingface_dataset_dict",
        "dataset_storage": "arrow",
    }
    (output_path / "build_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _write_readme(
        output_path / "README.md",
        selected_count=len(selected_sources),
        matched_count=len(matched_rows),
        unmatched_count=len(unmatched_rows),
        patch_ready_count=len(ready_records),
        patch_count=summary["patch_example_count_per_language"],
        validation_slide_count=len(validation_ids),
        validation_example_counts=validation_example_counts,
    )
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build English and Hebrew MedGemma SFT image-label datasets."
    )
    parser.add_argument(
        "--repository-root",
        type=Path,
        default=DEFAULT_REPOSITORY_ROOT,
        help="Repository root used to resolve inputs and image paths.",
    )
    parser.add_argument("--labels-csv", type=Path, default=DEFAULT_LABELS_CSV)
    parser.add_argument(
        "--patch-manifest", type=Path, default=DEFAULT_PATCH_MANIFEST
    )
    parser.add_argument("--run-summary", type=Path, default=DEFAULT_RUN_SUMMARY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.2,
        help="Fraction of whole slides assigned to validation.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    summary = build_datasets(
        repository_root=args.repository_root,
        labels_csv=args.labels_csv,
        patch_manifest=args.patch_manifest,
        run_summary=args.run_summary,
        output_dir=args.output_dir,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    print(
        "Built English and Hebrew MedGemma SFT datasets: "
        f"{summary['patch_ready_slide_count']} slides, "
        f"{summary['patch_example_count_per_language']:,} examples per language, "
        f"{summary['unmatched_source_count']} unmatched selected sources."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

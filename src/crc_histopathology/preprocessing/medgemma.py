"""Build MedGemma-ready patch datasets from TRIDENT WSI preprocessing."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import openslide
from PIL import Image, ImageDraw

DEFAULT_SOURCE_ROOTS = (
    Path(r"D:\06.11.25"),
    Path(r"D:\12.11.25"),
    Path(r"D:\2026-02-04"),
)
SUPPORTED_WSI_SUFFIXES = {".svs", ".tif", ".tiff"}
MEDGEMMA_MODELS = ("google/medgemma-4b-it", "google/medgemma-27b-it")
MEDGEMMA_IMAGE_SIZE = 896
MEDGEMMA_IMAGE_TOKENS = 256
OFFICIAL_WSI_TARGET_MAGNIFICATION = 10.0
OFFICIAL_WSI_MAX_PATCHES = 125
PNG_COMPRESSION_LEVEL = 6
EMPTY_PATCH_MIN_NEAR_WHITE = 0.99
EMPTY_PATCH_MAX_STRONG_STAINED = 0.001
EMPTY_PATCH_MAX_DARK = 0.001
SCHEMA_VERSION = "1.3"


@dataclass(frozen=True)
class PreprocessConfig:
    output_dir: Path
    target_magnification: float = OFFICIAL_WSI_TARGET_MAGNIFICATION
    patch_size: int = MEDGEMMA_IMAGE_SIZE
    minimum_tissue_proportion: float = 0.5
    max_patches_per_slide: int = OFFICIAL_WSI_MAX_PATCHES
    segmenter: str = "otsu"
    device: str = "cpu"
    remove_artifacts: bool = False
    remove_penmarks: bool = False
    remove_holes: bool = False
    seed: int = 20251201
    overwrite: bool = False
    models: tuple[str, ...] = MEDGEMMA_MODELS

    def validate(self) -> None:
        if self.target_magnification != OFFICIAL_WSI_TARGET_MAGNIFICATION:
            raise ValueError(
                "MedGemma WSI preparation requires 10x patches to match the "
                "official whole-slide preprocessing reference."
            )
        if self.patch_size != MEDGEMMA_IMAGE_SIZE:
            raise ValueError(
                f"MedGemma image inputs must be {MEDGEMMA_IMAGE_SIZE} x "
                f"{MEDGEMMA_IMAGE_SIZE} before processor normalization."
            )
        if not 0.0 <= self.minimum_tissue_proportion <= 1.0:
            raise ValueError("minimum_tissue_proportion must be between 0 and 1.")
        if self.max_patches_per_slide < 1:
            raise ValueError("max_patches_per_slide must be positive.")
        if self.max_patches_per_slide > OFFICIAL_WSI_MAX_PATCHES:
            raise ValueError(
                f"max_patches_per_slide cannot exceed {OFFICIAL_WSI_MAX_PATCHES}, "
                "the reference MedGemma WSI cap."
            )
        if self.segmenter != "otsu" and self.device == "cpu":
            raise ValueError(
                f"The {self.segmenter!r} segmenter requires accelerator execution; "
                "select --segmenter otsu for CPU-only preprocessing."
            )


def discover_wsis(source_roots: Iterable[Path]) -> dict[Path, list[Path]]:
    """Discover supported WSIs below each source root without copying them."""
    discovered: dict[Path, list[Path]] = {}
    for raw_root in source_roots:
        root = raw_root.resolve()
        if not root.exists():
            raise FileNotFoundError(f"WSI source directory does not exist: {root}")
        if not root.is_dir():
            raise ValueError(f"WSI source is not a directory: {root}")
        discovered[root] = sorted(
            (
                path.resolve()
                for path in root.rglob("*")
                if path.is_file() and path.suffix.lower() in SUPPORTED_WSI_SUFFIXES
            ),
            key=lambda path: str(path).lower(),
        )
        if not discovered[root]:
            raise ValueError(f"No supported WSI files were found below: {root}")
    return discovered


def select_pilot_slides(
    by_root: dict[Path, list[Path]],
    limit: int | None,
    seed: int,
) -> list[Path]:
    """Select a deterministic, source-balanced subset of WSIs."""
    roots = list(by_root)
    if not roots:
        return []
    if limit is not None and limit < 1:
        raise ValueError("Pilot limit must be positive or None for the full dataset.")

    root_candidates: list[list[Path]] = []
    for root in roots:
        candidates = list(by_root[root])
        root_seed = int.from_bytes(
            hashlib.sha256(f"{seed}:{root}".encode("utf-8")).digest()[:8],
            "little",
        )
        random.Random(root_seed).shuffle(candidates)
        root_candidates.append(candidates)

    if limit is None:
        return sorted(
            (path for candidates in root_candidates for path in candidates),
            key=lambda path: str(path).lower(),
        )

    selected: list[Path] = []
    positions = [0] * len(root_candidates)
    while len(selected) < limit:
        progressed = False
        for index, candidates in enumerate(root_candidates):
            if positions[index] >= len(candidates):
                continue
            selected.append(candidates[positions[index]])
            positions[index] += 1
            progressed = True
            if len(selected) == limit:
                break
        if not progressed:
            break
    return selected


def stable_slide_id(slide_path: Path) -> str:
    resolved = slide_path.resolve()
    digest = hashlib.sha256(str(resolved).casefold().encode("utf-8")).hexdigest()[:10]
    return f"{resolved.stem}_{digest}"


def sample_coordinate_indices(
    coordinates: np.ndarray,
    *,
    maximum: int,
    seed: int,
    slide_id: str,
) -> np.ndarray:
    """Sample tissue coordinates reproducibly while retaining spatial read order."""
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError(f"Expected an N x 2 coordinate array, got {coordinates.shape}.")
    count = int(coordinates.shape[0])
    if count <= maximum:
        return np.arange(count, dtype=np.int64)
    sampling_seed = int.from_bytes(
        hashlib.sha256(f"{seed}:{slide_id}".encode("utf-8")).digest()[:8],
        "little",
    )
    chosen = np.random.default_rng(sampling_seed).choice(
        count, size=maximum, replace=False
    )
    chosen.sort()
    return chosen.astype(np.int64)


def valid_coordinate_indices(
    coordinates: np.ndarray,
    attrs: dict[str, Any],
) -> np.ndarray:
    """Return TRIDENT coordinates whose full level-0 patch fits the slide."""
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError(f"Expected an N x 2 coordinate array, got {coordinates.shape}.")
    patch_size_level0 = float(attrs["patch_size_level0"])
    level0_width = int(attrs["level0_width"])
    level0_height = int(attrs["level0_height"])
    valid = (
        (coordinates[:, 0] >= 0)
        & (coordinates[:, 1] >= 0)
        & (coordinates[:, 0] + patch_size_level0 <= level0_width)
        & (coordinates[:, 1] + patch_size_level0 <= level0_height)
    )
    return np.flatnonzero(valid).astype(np.int64)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temp_path.replace(path)


def _read_trident_coordinates(coords_path: Path) -> tuple[dict[str, Any], np.ndarray]:
    try:
        import h5py
    except ImportError as error:
        raise RuntimeError(
            "h5py is required. Install the 'medgemma' extra or run this "
            "pipeline in the TRIDENT environment."
        ) from error

    with h5py.File(coords_path, "r") as handle:
        if "coords" not in handle:
            raise ValueError(f"TRIDENT coordinate file has no 'coords' dataset: {coords_path}")
        coordinates = np.asarray(handle["coords"][:], dtype=np.int64)
        attrs = {
            key: value.item() if hasattr(value, "item") else str(value)
            for key, value in dict(handle["coords"].attrs).items()
        }
    return attrs, coordinates


def _run_trident(
    slide_path: Path,
    slide_dir: Path,
    config: PreprocessConfig,
) -> tuple[Path, dict[str, Any], np.ndarray, Path, Path]:
    try:
        from trident import load_wsi
        from trident.segmentation_models import segmentation_model_factory
    except ImportError as error:
        raise RuntimeError(
            "TRIDENT is required. Install the 'medgemma' optional dependency."
        ) from error

    trident_dir = slide_dir / "trident"
    trident_dir.mkdir(parents=True, exist_ok=True)
    segmentation_dir = trident_dir / "segmentation"
    coords_dir = trident_dir / (
        f"{config.target_magnification:g}x_{config.patch_size}px_0px_overlap"
    )
    coords_path = coords_dir / "patches" / f"{slide_path.stem}_patches.h5"
    visualization_path = coords_dir / "visualization" / f"{slide_path.stem}.jpg"
    contour_path = segmentation_dir / "contours" / f"{slide_path.stem}.jpg"

    segmentation_model = segmentation_model_factory(
        model_name=config.segmenter,
        confidence_thresh=0.5,
    )
    if getattr(segmentation_model, "detects_artifacts", False):
        segmentation_model.remove_artifacts = config.remove_artifacts

    with load_wsi(
        slide_path=str(slide_path),
        reader_type="openslide",
        lazy_init=False,
    ) as slide:
        slide.segment_tissue(
            segmentation_model=segmentation_model,
            target_mag=segmentation_model.target_mag,
            job_dir=str(segmentation_dir),
            device=config.device,
            holes_are_tissue=not config.remove_holes,
            batch_size=getattr(segmentation_model, "batch_size", 16),
            num_workers=0,
        )

        if config.remove_penmarks or (
            config.remove_artifacts
            and not getattr(segmentation_model, "detects_artifacts", False)
        ):
            artifact_model = segmentation_model_factory(
                "grandqc_artifact",
                remove_penmarks_only=not config.remove_artifacts,
            )
            slide.segment_tissue(
                segmentation_model=artifact_model,
                target_mag=artifact_model.target_mag,
                job_dir=str(segmentation_dir),
                device=config.device,
                holes_are_tissue=False,
                batch_size=getattr(artifact_model, "batch_size", 16),
                num_workers=0,
            )

        created_coords_path = Path(
            slide.extract_tissue_coords(
                target_mag=config.target_magnification,
                patch_size=config.patch_size,
                save_coords=str(coords_dir),
                overlap=0,
                min_tissue_proportion=config.minimum_tissue_proportion,
            )
        )
        created_visualization_path = Path(
            slide.visualize_coords(
                coords_path=str(created_coords_path),
                save_patch_viz=str(coords_dir / "visualization"),
            )
        )

    attrs, coordinates = _read_trident_coordinates(created_coords_path)
    return (
        created_coords_path,
        attrs,
        coordinates,
        created_visualization_path,
        contour_path,
    )


def _patch_qc(image: Image.Image) -> dict[str, float]:
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    minimum_channel = np.min(rgb, axis=2)
    maximum_channel = np.max(rgb, axis=2)
    chroma = maximum_channel - minimum_channel
    stained = (minimum_channel < 235) & (chroma >= 10)
    strong_stained = (minimum_channel < 225) & (chroma >= 15)
    dark = maximum_channel < 220
    return {
        "near_white_fraction": float(np.mean(minimum_channel >= 235)),
        "stained_fraction": float(np.mean(stained)),
        "strong_stained_fraction": float(np.mean(strong_stained)),
        "dark_fraction": float(np.mean(dark)),
        "mean_red": float(np.mean(rgb[:, :, 0])),
        "mean_green": float(np.mean(rgb[:, :, 1])),
        "mean_blue": float(np.mean(rgb[:, :, 2])),
    }


def should_reject_empty_patch(qc: dict[str, Any]) -> bool:
    """Conservatively identify near-uniform glass without tissue signal."""
    return (
        float(qc["near_white_fraction"]) >= EMPTY_PATCH_MIN_NEAR_WHITE
        and float(qc["strong_stained_fraction"])
        <= EMPTY_PATCH_MAX_STRONG_STAINED
        and float(qc["dark_fraction"]) <= EMPTY_PATCH_MAX_DARK
    )


def validate_slide_patches(
    slide_dir: Path,
    record: dict[str, Any],
) -> dict[str, Any]:
    """Move conservatively rejected patches aside and preserve their audit data."""
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = list(record.get("rejected_patches", []))
    rejected_dir = slide_dir / "rejected_patches"
    rejected_dir.mkdir(parents=True, exist_ok=True)

    for patch in record["patches"]:
        source_path = slide_dir / patch["path"]
        if not source_path.is_file():
            raise FileNotFoundError(f"Patch record points to a missing file: {source_path}")
        with Image.open(source_path) as source:
            qc = _patch_qc(source.convert("RGB"))
        patch_record = {**patch, **qc}
        if should_reject_empty_patch(qc):
            destination_path = rejected_dir / source_path.name
            source_path.replace(destination_path)
            rejected.append(
                {
                    **patch_record,
                    "path": destination_path.relative_to(slide_dir).as_posix(),
                    "rejection_reason": "near_uniform_white_without_stained_tissue",
                }
            )
        else:
            accepted.append(patch_record)

    record["patches"] = accepted
    record["rejected_patches"] = rejected
    record["patch_validation"] = {
        "criteria": {
            "near_white_fraction_minimum": EMPTY_PATCH_MIN_NEAR_WHITE,
            "strong_stained_fraction_maximum": EMPTY_PATCH_MAX_STRONG_STAINED,
            "dark_fraction_maximum": EMPTY_PATCH_MAX_DARK,
        },
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "rejection_reason": "near_uniform_white_without_stained_tissue",
    }
    record["schema_version"] = SCHEMA_VERSION

    accepted_paths = [slide_dir / patch["path"] for patch in accepted]
    rejected_paths = [slide_dir / patch["path"] for patch in rejected]
    _make_contact_sheet(
        accepted_paths,
        slide_dir / "contact_sheet.jpg",
    )
    if rejected_paths:
        _make_contact_sheet(
            rejected_paths,
            slide_dir / "rejected_contact_sheet.jpg",
        )
    return record


def _extract_medgemma_patches(
    slide_path: Path,
    coordinates: np.ndarray,
    attrs: dict[str, Any],
    selected_indices: np.ndarray,
    patches_dir: Path,
    *,
    patch_size: int,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    patches_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("*.jpg", "*.png"):
        for stale_patch in patches_dir.glob(f"patch_{suffix}"):
            stale_patch.unlink()

    patch_size_level0 = float(attrs["patch_size_level0"])
    target_magnification = float(attrs["target_magnification"])
    level0_magnification = float(attrs["level0_magnification"])
    desired_downsample = level0_magnification / target_magnification

    patches: list[dict[str, Any]] = []
    white_fractions: list[float] = []
    with openslide.OpenSlide(slide_path) as slide:
        level = slide.get_best_level_for_downsample(desired_downsample)
        level_downsample = float(slide.level_downsamples[level])
        read_width = max(1, int(round(patch_size_level0 / level_downsample)))
        read_height = read_width

        for output_index, coordinate_index in enumerate(selected_indices):
            x, y = (int(value) for value in coordinates[coordinate_index])
            if x < 0 or y < 0:
                raise ValueError(f"Negative TRIDENT coordinate: ({x}, {y})")
            if x + patch_size_level0 > slide.dimensions[0] + 1:
                raise ValueError(f"Patch x-coordinate exceeds slide bounds: ({x}, {y})")
            if y + patch_size_level0 > slide.dimensions[1] + 1:
                raise ValueError(f"Patch y-coordinate exceeds slide bounds: ({x}, {y})")

            region = slide.read_region((x, y), level, (read_width, read_height))
            clean_rgb = Image.fromarray(
                np.asarray(region.convert("RGB"), dtype=np.uint8)
            )
            if clean_rgb.size != (patch_size, patch_size):
                clean_rgb = clean_rgb.resize(
                    (patch_size, patch_size), Image.Resampling.LANCZOS
                )

            patch_path = patches_dir / (
                f"patch_{output_index:04d}_x{x}_y{y}.png"
            )
            clean_rgb.save(
                patch_path,
                format="PNG",
                compress_level=PNG_COMPRESSION_LEVEL,
                optimize=True,
                icc_profile=None,
            )
            qc = _patch_qc(clean_rgb)
            white_fractions.append(qc["near_white_fraction"])
            patches.append(
                {
                    "index": output_index,
                    "coordinate_index": int(coordinate_index),
                    "x_level0": x,
                    "y_level0": y,
                    "path": patch_path.name,
                    "width": patch_size,
                    "height": patch_size,
                    **qc,
                }
            )

    qc_summary = {
        "read_level": level,
        "read_level_downsample": level_downsample,
        "read_width": read_width,
        "read_height": read_height,
        "near_white_fraction_min": min(white_fractions, default=0.0),
        "near_white_fraction_median": float(np.median(white_fractions))
        if white_fractions
        else 0.0,
        "near_white_fraction_max": max(white_fractions, default=0.0),
    }
    return patches, qc_summary


def _make_contact_sheet(
    patch_paths: Sequence[Path],
    destination: Path,
    *,
    columns: int = 5,
    thumbnail_size: int = 224,
) -> int:
    if not patch_paths:
        return 0
    selected = list(patch_paths[:20])
    rows = math.ceil(len(selected) / columns)
    label_height = 24
    sheet = Image.new(
        "RGB",
        (columns * thumbnail_size, rows * (thumbnail_size + label_height)),
        "white",
    )
    draw = ImageDraw.Draw(sheet)
    for index, patch_path in enumerate(selected):
        with Image.open(patch_path) as source:
            thumbnail = source.convert("RGB").resize(
                (thumbnail_size, thumbnail_size), Image.Resampling.LANCZOS
            )
        column = index % columns
        row = index // columns
        x = column * thumbnail_size
        y = row * (thumbnail_size + label_height)
        sheet.paste(thumbnail, (x, y))
        draw.text(
            (x + 5, y + thumbnail_size + 5),
            patch_path.stem[:30],
            fill="black",
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(destination, format="JPEG", quality=92, optimize=True, icc_profile=None)
    return len(selected)


def _record_is_complete(
    record_path: Path,
    slide_dir: Path,
    config: PreprocessConfig,
) -> dict[str, Any] | None:
    if not record_path.is_file():
        return None
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if record.get("schema_version") != SCHEMA_VERSION:
        return None
    if record.get("configuration") != _configuration_dict(config):
        return None
    if not record.get("patches"):
        return None
    if not all((slide_dir / patch["path"]).is_file() for patch in record["patches"]):
        return None
    return record


def _configuration_dict(config: PreprocessConfig) -> dict[str, Any]:
    return {
        "target_magnification": config.target_magnification,
        "patch_size": config.patch_size,
        "overlap": 0,
        "minimum_tissue_proportion": config.minimum_tissue_proportion,
        "maximum_patches_per_slide": config.max_patches_per_slide,
        "segmenter": config.segmenter,
        "device": config.device,
        "remove_artifacts": config.remove_artifacts,
        "remove_penmarks": config.remove_penmarks,
        "remove_holes": config.remove_holes,
        "image_format": "png",
        "png_compression_level": PNG_COMPRESSION_LEVEL,
        "empty_patch_validation": {
            "near_white_fraction_minimum": EMPTY_PATCH_MIN_NEAR_WHITE,
            "strong_stained_fraction_maximum": EMPTY_PATCH_MAX_STRONG_STAINED,
            "dark_fraction_maximum": EMPTY_PATCH_MAX_DARK,
        },
        "sampling_seed": config.seed,
        "processor_normalized_image_size": MEDGEMMA_IMAGE_SIZE,
        "tokens_per_image": MEDGEMMA_IMAGE_TOKENS,
        "models": list(config.models),
    }


def preprocess_slide(
    slide_path: Path,
    config: PreprocessConfig,
) -> dict[str, Any]:
    """Preprocess one WSI with TRIDENT and persist MedGemma-ready patches."""
    config.validate()
    slide_path = slide_path.resolve()
    slide_id = stable_slide_id(slide_path)
    slide_dir = config.output_dir / "slides" / slide_id
    slide_dir.mkdir(parents=True, exist_ok=True)
    record_path = slide_dir / "record.json"

    if not config.overwrite:
        complete_record = _record_is_complete(record_path, slide_dir, config)
        if complete_record is not None:
            return complete_record

    coords_path, attrs, coordinates, visualization_path, contour_path = _run_trident(
        slide_path, slide_dir, config
    )
    usable_coordinate_indices = valid_coordinate_indices(coordinates, attrs)
    usable_coordinates = coordinates[usable_coordinate_indices]
    sampled_positions = sample_coordinate_indices(
        usable_coordinates,
        maximum=config.max_patches_per_slide,
        seed=config.seed,
        slide_id=slide_id,
    )
    selected_indices = usable_coordinate_indices[sampled_positions]
    selected_coordinates = coordinates[selected_indices]
    if not len(selected_coordinates):
        raise RuntimeError(
            f"TRIDENT found no patches at the configured tissue threshold: {slide_path}"
        )

    patches_dir = slide_dir / "patches"
    patches, extraction_qc = _extract_medgemma_patches(
        slide_path,
        coordinates,
        attrs,
        selected_indices,
        patches_dir,
        patch_size=config.patch_size,
    )
    contact_sheet_path = slide_dir / "contact_sheet.jpg"
    patch_paths = [patches_dir / patch["path"] for patch in patches]
    _make_contact_sheet(patch_paths, contact_sheet_path)

    with openslide.OpenSlide(slide_path) as slide:
        properties = slide.properties
        record = {
            "schema_version": SCHEMA_VERSION,
            "slide_id": slide_id,
            "source_path": str(slide_path),
            "source_quickhash_1": properties.get("openslide.quickhash-1"),
            "source_dimensions_level0": list(slide.dimensions),
            "source_mpp": [
                _optional_float(properties.get("openslide.mpp-x")),
                _optional_float(properties.get("openslide.mpp-y")),
            ],
            "source_objective_power": _optional_float(
                properties.get("openslide.objective-power")
            ),
            "configuration": _configuration_dict(config),
            "trident": {
                "coordinates": coords_path.relative_to(slide_dir).as_posix(),
                "all_coordinate_count": int(coordinates.shape[0]),
                "invalid_coordinate_count": int(
                    coordinates.shape[0] - len(usable_coordinate_indices)
                ),
                "selected_coordinate_count": int(len(selected_coordinates)),
                "coordinate_visualization": visualization_path.relative_to(
                    slide_dir
                ).as_posix(),
                "tissue_contour_visualization": contour_path.relative_to(
                    slide_dir
                ).as_posix(),
            },
            "patches": [
                {
                    **patch,
                    "path": (patches_dir / patch["path"])
                    .relative_to(slide_dir)
                    .as_posix(),
                }
                for patch in patches
            ],
            "extraction_qc": extraction_qc,
            "contact_sheet": contact_sheet_path.relative_to(slide_dir).as_posix(),
            "associated_text": None,
            "sft_ready": False,
            "preprocessed_at_utc": datetime.now(UTC).isoformat(),
        }
    record = validate_slide_patches(slide_dir, record)
    _write_json(record_path, record)
    return record


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _manifest_payload(record: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    slide_id = record["slide_id"]
    slide_dir = output_dir / "slides" / slide_id
    images = [
        (slide_dir / patch["path"]).relative_to(output_dir).as_posix()
        for patch in record["patches"]
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "id": slide_id,
        "source_path": record["source_path"],
        "images": images,
        "text": record["associated_text"],
        "models": record["configuration"]["models"],
        "image_size": record["configuration"]["patch_size"],
        "target_magnification": record["configuration"]["target_magnification"],
        "tokens_per_image": record["configuration"]["tokens_per_image"],
        "maximum_visual_tokens": (
            len(images) * record["configuration"]["tokens_per_image"]
        ),
        "slide_record": (slide_dir / "record.json")
        .relative_to(output_dir)
        .as_posix(),
        "sft_ready": False,
    }


def _write_dataset_manifests(
    output_dir: Path,
    records: Sequence[dict[str, Any]],
) -> tuple[Path, Path]:
    manifest_path = output_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(
                json.dumps(
                    _manifest_payload(record, output_dir),
                    ensure_ascii=False,
                )
                + "\n"
            )

    rejected_manifest_path = output_dir / "rejected_patches.jsonl"
    with rejected_manifest_path.open("w", encoding="utf-8") as stream:
        for record in records:
            slide_dir = output_dir / "slides" / record["slide_id"]
            for patch in record.get("rejected_patches", []):
                stream.write(
                    json.dumps(
                        {
                            "slide_id": record["slide_id"],
                            "source_path": record["source_path"],
                            "image": (slide_dir / patch["path"])
                            .relative_to(output_dir)
                            .as_posix(),
                            "reason": patch["rejection_reason"],
                            "qc": {
                                key: patch[key]
                                for key in (
                                    "near_white_fraction",
                                    "stained_fraction",
                                    "strong_stained_fraction",
                                    "dark_fraction",
                                    "mean_red",
                                    "mean_green",
                                    "mean_blue",
                                )
                            },
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    rejected_paths = [
        output_dir
        / "slides"
        / record["slide_id"]
        / patch["path"]
        for record in records
        for patch in record.get("rejected_patches", [])
    ]
    if rejected_paths:
        _make_contact_sheet(
            rejected_paths,
            output_dir / "rejected_patches_contact_sheet.jpg",
            columns=4,
            thumbnail_size=256,
        )
    return manifest_path, rejected_manifest_path


def validate_existing_output(
    output_dir: Path,
    config: PreprocessConfig,
) -> dict[str, int]:
    """Audit completed slide records in place after a prior interrupted run."""
    output_dir = output_dir.resolve()
    slide_dirs = sorted((output_dir / "slides").glob("*"))
    records: list[dict[str, Any]] = []
    for slide_dir in slide_dirs:
        record_path = slide_dir / "record.json"
        if not slide_dir.is_dir() or not record_path.is_file():
            continue
        record = json.loads(record_path.read_text(encoding="utf-8"))
        record["configuration"] = _configuration_dict(config)
        record = validate_slide_patches(slide_dir, record)
        _write_json(record_path, record)
        records.append(record)

    records.sort(key=lambda record: record["source_path"].casefold())
    manifest_path, rejected_manifest_path = _write_dataset_manifests(
        output_dir, records
    )
    accepted = sum(len(record["patches"]) for record in records)
    rejected = sum(len(record.get("rejected_patches", [])) for record in records)
    result = {
        "slides": len(records),
        "accepted_patches": accepted,
        "rejected_patches": rejected,
    }
    _write_json(
        output_dir / "validation_summary.json",
        {
            **result,
            "schema_version": SCHEMA_VERSION,
            "validated_at_utc": datetime.now(UTC).isoformat(),
            "criteria": {
                "near_white_fraction_minimum": EMPTY_PATCH_MIN_NEAR_WHITE,
                "strong_stained_fraction_maximum": EMPTY_PATCH_MAX_STRONG_STAINED,
                "dark_fraction_maximum": EMPTY_PATCH_MAX_DARK,
            },
            "manifest": manifest_path.relative_to(output_dir).as_posix(),
            "rejected_manifest": rejected_manifest_path.relative_to(
                output_dir
            ).as_posix(),
            "rejected_contact_sheet": (
                "rejected_patches_contact_sheet.jpg"
                if sum(len(record.get("rejected_patches", [])) for record in records)
                else None
            ),
        },
    )
    return result


def _preprocess_worker(
    slide_path: Path,
    config: PreprocessConfig,
) -> tuple[Path, dict[str, Any] | None, dict[str, str] | None]:
    try:
        return slide_path, preprocess_slide(slide_path, config), None
    except Exception as error:
        return (
            slide_path,
            None,
            {
                "source_path": str(slide_path),
                "error_type": type(error).__name__,
                "message": str(error),
            },
        )


def run_preprocessing(
    source_roots: Sequence[Path],
    output_dir: Path,
    *,
    limit: int | None,
    config: PreprocessConfig,
    workers: int = 1,
) -> dict[str, Any]:
    """Run a pilot or complete MedGemma preprocessing dataset build."""
    config.validate()
    if workers < 1:
        raise ValueError("workers must be at least 1.")
    by_root = discover_wsis(source_roots)
    selected = select_pilot_slides(by_root, limit, config.seed)
    if not selected:
        raise RuntimeError("No WSI files were selected for preprocessing.")

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    if workers == 1:
        for index, slide_path in enumerate(selected, start=1):
            print(f"[{index}/{len(selected)}] Preprocessing {slide_path}", flush=True)
            result_path, record, failure = _preprocess_worker(slide_path, config)
            if record is not None:
                records.append(record)
            elif failure is not None:
                failures.append(failure)
                print(
                    f"  ERROR {result_path}: {failure['error_type']}: "
                    f"{failure['message']}",
                    flush=True,
                )
    else:
        print(
            f"Processing {len(selected)} slides with {workers} workers.",
            flush=True,
        )
        completed = 0
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(_preprocess_worker, slide_path, config): slide_path
                for slide_path in selected
            }
            for future in as_completed(futures):
                completed += 1
                result_path, record, failure = future.result()
                if record is not None:
                    records.append(record)
                    print(
                        f"[{completed}/{len(selected)}] Completed {result_path}",
                        flush=True,
                    )
                elif failure is not None:
                    failures.append(failure)
                    print(
                        f"[{completed}/{len(selected)}] ERROR {result_path}: "
                        f"{failure['error_type']}: {failure['message']}",
                        flush=True,
                    )
    records.sort(key=lambda record: record["source_path"].casefold())

    manifest_path, rejected_manifest_path = _write_dataset_manifests(
        output_dir, records
    )

    summary = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "output_dir": str(output_dir),
        "source_roots": [str(Path(root).resolve()) for root in source_roots],
        "discovered_counts": {
            str(root): len(paths) for root, paths in by_root.items()
        },
        "selected_count": len(selected),
        "completed_count": len(records),
        "failed_count": len(failures),
        "selected_sources": [str(path) for path in selected],
        "completed_slide_ids": [record["slide_id"] for record in records],
        "accepted_patch_total": sum(
            len(record["patches"]) for record in records
        ),
        "rejected_patch_total": sum(
            len(record.get("rejected_patches", [])) for record in records
        ),
        "all_coordinate_total": sum(
            int(record["trident"]["all_coordinate_count"]) for record in records
        ),
        "patch_storage_bytes": sum(
            (output_dir / image).stat().st_size
            for record in records
            for image in _manifest_payload(record, output_dir)["images"]
        ),
        "near_white_fraction": {
            "minimum": min(
                (
                    patch["near_white_fraction"]
                    for record in records
                    for patch in record["patches"]
                ),
                default=0.0,
            ),
            "median": float(
                np.median(
                    [
                        patch["near_white_fraction"]
                        for record in records
                        for patch in record["patches"]
                    ]
                )
            )
            if records
            else 0.0,
            "maximum": max(
                (
                    patch["near_white_fraction"]
                    for record in records
                    for patch in record["patches"]
                ),
                default=0.0,
            ),
        },
        "configuration": _configuration_dict(config),
        "failures": failures,
        "manifest": manifest_path.relative_to(output_dir).as_posix(),
        "rejected_manifest": rejected_manifest_path.relative_to(
            output_dir
        ).as_posix(),
    }
    _write_json(output_dir / "summary.json", summary)
    (output_dir / "README.md").write_text(
        _pilot_readme(summary),
        encoding="utf-8",
    )
    if failures:
        raise RuntimeError(
            f"{len(failures)} of {len(selected)} selected slides failed; "
            "see summary.json for details."
        )
    return summary


def _pilot_readme(summary: dict[str, Any]) -> str:
    configuration = summary["configuration"]
    storage_mib = summary["patch_storage_bytes"] / 1024 / 1024
    failures = summary.get("failures", [])
    failure_lines = (
        "\n".join(
            f"- `{failure['source_path']}`: {failure['error_type']}: "
            f"{failure['message'].splitlines()[0]}"
            for failure in failures
        )
        if failures
        else "- None"
    )
    return f"""# MedGemma WSI preprocessing report

- Slides completed: {summary["completed_count"]} / {summary["selected_count"]}
- Patches saved: {summary["accepted_patch_total"]}
- Patches quarantined for review: {summary["rejected_patch_total"]}
- Local patch storage: {storage_mib:.1f} MiB
- TRIDENT segmenter: `{configuration["segmenter"]}`
- Target magnification: {configuration["target_magnification"]:g}x
- Patch size: {configuration["patch_size"]} x {configuration["patch_size"]}
- Minimum tissue overlap: {configuration["minimum_tissue_proportion"]:.2f}
- Maximum patches per slide: {configuration["maximum_patches_per_slide"]}
- Visual tokens at 125 patches: {MEDGEMMA_IMAGE_TOKENS * 125:,}

The raw SVS files remain on the connected disk. Model-input patches use
lossless RGB PNG with the embedded ICC profile removed; QC contact sheets remain
JPEG. `manifest.jsonl` contains one
record per slide with selected image paths, reserved associated text, model
IDs, and token estimates. Per-slide `record.json` files contain TRIDENT
coordinates and patch-level QC; contact sheets provide visual QC.
Rejected near-uniform white patches are preserved under `rejected_patches`,
listed in `rejected_patches.jsonl`, and shown in both per-slide and dataset-level
rejection contact sheets.

## Source failures

{failure_lines}

The failed sources require replacement/correction or externally verified MPP
metadata. They were not processed by guessing physical scale.

The image processor still performs MedGemma's final resize/pixel normalization.
No stain normalization or model-feature extraction is baked into this dataset.
"""


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Preprocess external WSIs with TRIDENT into 10x, 896px patches "
            "for MedGemma 4B/27B supervised fine-tuning."
        )
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        action="append",
        dest="source_roots",
        help="External WSI root. Repeat to add roots; defaults to the three D: folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(r"data\preprocessed\medgemma_pilot"),
        help="Local destination for manifests and selected PNG patches.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of slides to preprocess; use 0 to process the full collection.",
    )
    parser.add_argument("--seed", type=int, default=20251201)
    parser.add_argument(
        "--min-tissue-proportion",
        type=float,
        default=0.5,
        help="Minimum TRIDENT tissue overlap required to keep a coordinate.",
    )
    parser.add_argument(
        "--max-patches-per-slide",
        type=int,
        default=OFFICIAL_WSI_MAX_PATCHES,
        help=f"Maximum patches per slide (official reference cap: {OFFICIAL_WSI_MAX_PATCHES}).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Independent WSI worker processes; use 2-3 on a 16-core workstation.",
    )
    parser.add_argument(
        "--segmenter",
        choices=("otsu", "hest", "grandqc", "tissueqc"),
        default="otsu",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="cpu for Otsu; use a CUDA device such as cuda:0 for model segmenters.",
    )
    parser.add_argument("--remove-artifacts", action="store_true")
    parser.add_argument("--remove-penmarks", action="store_true")
    parser.add_argument("--remove-holes", action="store_true")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute completed slide outputs.",
    )
    parser.add_argument(
        "--validate-existing-only",
        action="store_true",
        help="Audit and quarantine completed patch outputs without running TRIDENT.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_arguments(argv)
    roots = tuple(args.source_roots or DEFAULT_SOURCE_ROOTS)
    config = PreprocessConfig(
        output_dir=args.output_dir.resolve(),
        minimum_tissue_proportion=args.min_tissue_proportion,
        max_patches_per_slide=args.max_patches_per_slide,
        segmenter=args.segmenter,
        device=args.device,
        remove_artifacts=args.remove_artifacts,
        remove_penmarks=args.remove_penmarks,
        remove_holes=args.remove_holes,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    if args.validate_existing_only:
        validation = validate_existing_output(config.output_dir, config)
        print(
            f"Validated {validation['slides']} slides: "
            f"{validation['accepted_patches']} accepted, "
            f"{validation['rejected_patches']} quarantined."
        )
        return 0

    limit = None if args.limit == 0 else args.limit
    summary = run_preprocessing(
        roots,
        config.output_dir,
        limit=limit,
        config=config,
        workers=args.workers,
    )
    print(
        f"Completed {summary['completed_count']}/{summary['selected_count']} slides; "
        f"saved {summary['accepted_patch_total']} patches to {config.output_dir}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

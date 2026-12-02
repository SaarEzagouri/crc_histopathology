## SVS exploratory-data-analysis reports

Install the locked dependencies and run the inspector with:

```powershell
uv sync
uv run python src\data\inspect_svs.py data\202438218-1-1-1_1039275.svs
```

The command creates `reports\svs_eda\<slide-name>\` containing:

- `report.html`: visual, browser-readable report
- `summary.json`: machine-readable metadata and metrics
- `summary.md`: concise human-readable summary
- `slide_thumbnail.png`, `pyramid.png`, and `rgb_channel_histograms.png`
- non-label associated images (macro and thumbnail)

The associated slide label is omitted by default because it can contain patient or
case identifiers. Use `--include-label` only when authorized. Raw scanner metadata
can also contain operator or institution identifiers, so review reports before
sharing them.

To inspect every supported slide under a directory:

```powershell
uv run python src\data\inspect_svs.py data --recursive
```

To add five random, low-resolution previews from an external collection without
copying its original WSI files:

```powershell
uv run python src\data\inspect_svs.py data\202438218-1-1-1_1039275.svs `
  --sample-from "D:\06.11.25" --sample-count 5
```

External previews are stored under `external_samples` in the slide report. The
random seed and basic non-label metadata are recorded in `summary.json`; pass
`--sample-seed <number>` to reproduce the same selection.

To browse every WSI in a collection without storing thumbnails or copying files:

```powershell
uv run python src\data\serve_svs_gallery.py "D:\06.11.25" --open-browser
```

The local gallery reads each associated thumbnail only when its card approaches
the viewport. Preview JPEGs are generated in memory and are sent with
`Cache-Control: no-store`; no report or image files are created.

Thumbnail color and tissue-like fractions are approximate EDA indicators, not
production segmentation masks. Validate their thresholds on a representative set
of slides before incorporating them into a tiling pipeline.

## MedGemma whole-slide preprocessing

The MedGemma 4B and 27B multimodal models normalize each supplied image to
896 x 896 pixels (256 visual tokens). For a whole-slide image, Google's WSI
reference extracts non-overlapping tissue patches at approximately 10x and
submits multiple patches in one prompt. TRIDENT performs the tissue segmentation
and coordinate generation; the pipeline then deterministically samples at most
125 coordinates per slide and stores lossless RGB PNG patches plus SFT-ready
manifests.

Install the isolated optional dependencies and run the five-slide pilot:

```powershell
uv sync --extra medgemma
uv run crc-preprocess-medgemma `
  --output-dir data\preprocessed\medgemma_pilot `
  --limit 5 `
  --segmenter otsu
```

The default source roots are `D:\06.11.25`, `D:\12.11.25`, and
`D:\2026-02-04`. Slides are read in place and never copied. Pilot selection is
deterministically balanced across the roots, and completed slide records are
resumed automatically. The output contains:

- `manifest.jsonl`: one SFT example record per slide, with image paths and a
  reserved `text` field for the future associated text
- `summary.json`: run settings, source selection, counts, and failures
- `slides\<slide-id>\patches\`: 896 x 896 lossless RGB PNGs without embedded
  scanner ICC profiles
- `slides\<slide-id>\record.json`: per-slide metadata, coordinates, and QC
- TRIDENT contours, coordinates, and patch-grid visualizations
- `rejected_patches.jsonl` and dataset/per-slide contact sheets: auditable
  near-uniform background patches quarantined after extraction, with each PNG
  preserved for review

Use `--limit 0` only after the pilot has been reviewed to process the complete
collection. `--segmenter otsu` is the CPU-only pilot baseline; HEST, GrandQC, or
TissueQC require accelerator/model setup and are preferable when artifact
removal is needed. The processor should remain responsible for final resize and
pixel normalization; do not pre-apply an extra model-specific normalization.
For large runs, pass `--workers 2` or `--workers 3`; completed slide records are
still resumable and are written to unique per-slide directories.
To audit only completed outputs without decoding the WSIs again, run
`crc-preprocess-medgemma --output-dir <run> --validate-existing-only` using the
same settings.

## MedGemma body-part fine-tuning datasets

`crc-build-medgemma-sft` joins the exact WSI filenames in the preprocessing
selection with `data\labels\labels_data.csv`, translates
`Pathology_Body_part` into English and Hebrew, and saves patch-level
image/message/label rows as Hugging Face `DatasetDict` objects with
memory-mapped Arrow storage. The rows use the conversation format in Google's
MedGemma fine-tuning notebook. Train/validation examples are split by whole
slide rather than by individual patch to prevent data leakage:

```powershell
uv run crc-build-medgemma-sft
```

The builder writes audit files, language-specific label CSVs, and English and
Hebrew persisted `DatasetDict` folders under
`data\preprocessed\medgemma_sft`. It fails on unknown translations or missing
images and records unmatched source filenames instead of guessing labels.
See `data\preprocessed\medgemma_sft\README.md` after generation for the
current counts, schema, and Hugging Face loading example.

## MedGemma Brev pilot

The fixed four-experiment Brev run is under `experiments\medgemma_brev`.
It trains MedGemma 4B and 27B on English and Hebrew with one model/language
profile, then evaluates all eight baseline/SFT conditions over the complete
held-out split. Follow `experiments\medgemma_brev\README.md` for archive
creation, Brev transfer/unpack, CUDA setup, gated model prefetch, four-GPU
execution, and technical-report generation.

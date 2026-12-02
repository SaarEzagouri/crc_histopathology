# SVS EDA: 202438218-1-1-1_1039275.svs

Generated: `2026-11-30T08:58:35.532025+00:00`

## Acquisition and scale

- Vendor: `aperio`
- Objective power: `40.0`
- Level-0 dimensions: `31872 x 35639` px
- File size: `341.8 MiB`
- MPP (x, y): `0.2525 µm, 0.2525 µm`
- Approximate physical image extent: `8.048 x 8.999` mm

## Stored pyramid

| Level | Dimensions | Downsample | Effective MPP | Tile size | Tiles |
|---:|---:|---:|---:|---:|---:|
| 0 | 31872 x 35639 | 1.0000x | 0.2525 µm | 240 x 240 | 19,817 |
| 1 | 7968 x 8909 | 4.0002x | 1.0100 µm | 240 x 240 | 1,292 |
| 2 | 1992 x 2227 | 16.0016x | 4.0404 µm | 240 x 240 | 90 |

## Thumbnail-derived image statistics

- Overview sample: `1431 x 1600`
- Near-white fraction: `50.08%`
- Near-black fraction: `0.00%`
- Tissue-like candidate fraction: `39.50%`

| Channel | Mean | Std dev | P05 | Median | P95 |
|---|---:|---:|---:|---:|---:|
| Red | 220.9 | 31.5 | 159.0 | 237.0 | 243.0 |
| Green | 206.2 | 47.8 | 113.0 | 235.0 | 244.0 |
| Blue | 221.8 | 27.4 | 167.0 | 238.0 | 244.0 |

## Associated images

- `label`: 669 x 640 (metadata only)
- `macro`: 1600 x 625 (exported)
- `thumbnail`: 686 x 768 (exported)

## Random external-drive samples

- Candidate pool: `125` WSI files
- Random seed: `2322834387762848930`
- Stored previews: `5` low-resolution PNGs
- Original WSI files and associated labels were not copied.

| Sample | Source | Dimensions | MPP | Tissue-like | Preview |
|---:|---|---:|---:|---:|---|
| 1 | `201612556-1-1-4_1039956.svs` | 91632 x 31105 | 0.5035 µm | 14.9% | [PNG](external_samples/01_201612556-1-1-4_1039956.png) |
| 2 | `202121950-1-1-1_1039971.svs` | 57768 x 30109 | 0.5035 µm | 12.1% | [PNG](external_samples/02_202121950-1-1-1_1039971.png) |
| 3 | `202524246-1-1-1_1039085.svs` | 101592 x 44639 | 0.2525 µm | 12.2% | [PNG](external_samples/03_202524246-1-1-1_1039085.png) |
| 4 | `202127352-1-1-1_1039967.svs` | 91632 x 34132 | 0.5035 µm | 18.6% | [PNG](external_samples/04_202127352-1-1-1_1039967.png) |
| 5 | `202523498-1-1-4_1039060.svs` | 155376 x 79735 | 0.2525 µm | 13.3% | [PNG](external_samples/05_202523498-1-1-4_1039060.png) |

## Pipeline notes

- Scanner-reported original width (32512) differs from OpenSlide level-0 width (31872), indicating cropped/tiled bounds.
- Scanner-reported original height (35739) differs from OpenSlide level-0 height (35639), indicating cropped/tiled bounds.
- An embedded ICC color profile is present. Generated PNG previews omit it for portability; decide whether pipeline preprocessing should apply this profile or normalize colors consistently downstream.
- Select pyramid levels by requested physical resolution using the measured MPP, not by a hard-coded level index.
- Validate the tissue mask on a representative batch before using it to create training tiles; thumbnail-derived masks are only EDA estimates.
- Preserve foreground/background, magnification, stain-color, and artifact slices in the train/validation/test split design.
- The raw metadata below may contain scanner, operator, acquisition, or institution identifiers. Review reports before sharing them.

## Reports and previews

- [HTML report](report.html)
- [JSON summary](summary.json)
- ![Slide overview](slide_thumbnail.png)
- ![Pyramid](pyramid.png)
- ![Channel histograms](rgb_channel_histograms.png)

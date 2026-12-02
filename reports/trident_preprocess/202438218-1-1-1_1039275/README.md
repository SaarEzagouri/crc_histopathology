# Single-slide TRIDENT preprocessing trial

## Input

- Slide: `data\202438218-1-1-1_1039275.svs`
- Level-0 dimensions: 31,872 x 35,639 pixels
- Scanner magnification / MPP: 40x / 0.2525 microns per pixel
- The original file behind the external sample preview was not available at
  its recorded path, so this trial used the bundled repository WSI.

## TRIDENT configuration

- TRIDENT 0.3.2 at commit
  `27f724762550092f4812fb788d0d671f979ac481`
- CPU-only Otsu segmentation at 1.25x
- Patch extraction at 20x
- 256 x 256 output pixels
- Zero overlap
- Minimum tissue proportion: 0.50
- No GPU feature encoder or stain-normalization step
- 48 patch images dumped for QC rather than all accepted tiles

This corresponds to a 512 x 512 level-0 pixel region per patch because the
source is 40x and the requested patch magnification is 20x.

## Result

TRIDENT accepted **1,422 patches**. All coordinate extents are within the
level-0 slide bounds, and every sampled output is exactly 256 x 256 pixels.
The HDF5 file stores level-0 `(x, y)` coordinates with the magnification and
patch metadata needed to reproduce extraction.

- [Coordinate overlay](20x_256px_0px_overlap/visualization/202438218-1-1-1_1039275.jpg)
- [Representative 12-tile contact sheet](representative_tiles.png)
- [Tissue-contour QC image](contours/202438218-1-1-1_1039275.jpg)
- [Patch coordinates](20x_256px_0px_overlap/patches/202438218-1-1-1_1039275_patches.h5)
- [Machine-readable trial summary](trial_summary.json)
- [Individual dumped tiles](20x_256px_0px_overlap/patch_images/202438218-1-1-1_1039275/)

![Representative tissue tiles](representative_tiles.png)

## What the output shows

The overlay removes almost all white slide area and lays a regular,
non-overlapping 256 px grid over tissue. Individual tiles at 20x show cells,
nuclei, glands/stroma, and occasional internal white spaces at a scale suitable
for patch encoders.

White-background pixels in the 12-tile representative sample ranged from
0% to 10.9%, with a median below 0.01%. That is consistent with the 50%
minimum-tissue filter and is much more useful for model input than tiling the
entire rectangular WSI.

## QC limitations

- Otsu is a fast CPU baseline, not a tissue/artifact model. In this slide it
  correctly follows the major tissue section but also treats the blue pen mark
  and some edge debris as tissue. A GrandQC/TissueQC artifact-removal or HEST
  pass would be preferable for production if GPU/model access is available.
- The slide's embedded ICC profile is copied into TRIDENT's dumped PNGs. The
  48 sample tiles occupy about 80 MB and need a larger Pillow PNG chunk limit
  to read programmatically. The contact sheet deliberately omits the profile.
  For training, retain coordinates and extract on demand; dumping all patches
  is usually unnecessary and can create significant duplicate storage.
- No stain normalization was performed. Raw color is therefore preserved for
  this QC run; stain normalization should be selected and fitted only after
  measuring cohort-level color variation.

## Upstream processing stages

The two stage-only commands used were equivalent to:

```powershell
python run_batch_of_slides.py --task seg `
  --wsi_dir C:\Projects\crc_histopathology\data `
  --job_dir C:\Projects\crc_histopathology\reports\trident_preprocess\202438218-1-1-1_1039275 `
  --segmenter otsu --gpus -1 --max_workers 0

python run_batch_of_slides.py --task coords `
  --wsi_dir C:\Projects\crc_histopathology\data `
  --job_dir C:\Projects\crc_histopathology\reports\trident_preprocess\202438218-1-1-1_1039275 `
  --mag 20 --patch_size 256 --overlap 0 --min_tissue_proportion 0.5 `
  --dump_patches --dump_patches_max 48 --dump_patches_format png --max_workers 0
```

No source slide was changed.

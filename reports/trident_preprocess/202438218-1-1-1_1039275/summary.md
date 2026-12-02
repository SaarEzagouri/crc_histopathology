# TRIDENT job summary

This file is updated once per run and summarizes what TRIDENT has done in this `job_dir`.

- Per-slide machine-readable state lives in `wsi_states/*.json`.
- Per-run manifests live in `runs/*.json`.

## Run 2026-11-30T15:10:02+0200 (trident 0.3.2) — run_id=82b09c1ad3d5
- Tool: `run_batch_of_slides`
- Status: **completed**
- Finished: `2026-11-30T15:10:04+0200`
- Slides with state: 1
- Args: `{"batch_size": 64, "cache_batch_size": 32, "clear_dead_locks": false, "coords_dir": null, "custom_list_of_wsis": null, "custom_mpp_keys": null, "dead_lock_max_age_hours": 24.0, "device": "cpu", "dump_patches": false, "dump_patches_format": "png", "dump_patches_jpeg_quality": 90, "dump_patches_max": 0, "feat_batch_size": null, "gpu": 0, "job_dir": "C:\\Projects\\crc_histopathology\\reports\\trident_preprocess\\202438218-1-1-1_1039275", "mag": 20.0, "max_workers": 0, "min_tissue_proportion": 0.0, "overlap": 0, "patch_encoder": "conch_v15", "patch_encoder_ckpt_path": null, "patch_encoder_img_size": null, "patch_size": 512, "reader_type": null, "remove_artifacts": false, "remove_holes": false, "remove_penmarks": false, "search_nested": false, "seg_batch_size": null, "seg_conf_thresh": 0.5, "segmenter": "otsu", "skip_errors": false, "slide_encoder": null, "task": "seg", "wsi_cache": null, "wsi_dir": "C:\\Projects\\crc_histopathology\\data", "wsi_ext": null}`
- segmentation: completed: 1

## Run 2026-11-30T15:10:59+0200 (trident 0.3.2) — run_id=480b1326a082
- Tool: `run_batch_of_slides`
- Status: **completed**
- Finished: `2026-11-30T15:11:07+0200`
- Slides with state: 1
- Args: `{"batch_size": 64, "cache_batch_size": 32, "clear_dead_locks": false, "coords_dir": null, "custom_list_of_wsis": null, "custom_mpp_keys": null, "dead_lock_max_age_hours": 24.0, "device": "cuda:0", "dump_patches": true, "dump_patches_format": "png", "dump_patches_jpeg_quality": 90, "dump_patches_max": 48, "feat_batch_size": null, "gpu": 0, "job_dir": "C:\\Projects\\crc_histopathology\\reports\\trident_preprocess\\202438218-1-1-1_1039275", "mag": 20.0, "max_workers": 0, "min_tissue_proportion": 0.5, "overlap": 0, "patch_encoder": "conch_v15", "patch_encoder_ckpt_path": null, "patch_encoder_img_size": null, "patch_size": 256, "reader_type": null, "remove_artifacts": false, "remove_holes": false, "remove_penmarks": false, "search_nested": false, "seg_batch_size": null, "seg_conf_thresh": 0.5, "segmenter": "hest", "skip_errors": false, "slide_encoder": null, "task": "coords", "wsi_cache": null, "wsi_dir": "C:\\Projects\\crc_histopathology\\data", "wsi_ext": null}`
- segmentation: completed: 1
- Coords:
  - 20x_256px_0px_overlap: completed: 1

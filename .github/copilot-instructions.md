# Repository goal

This repository prepares and executes a fixed supervised fine-tuning (SFT)
evaluation of multimodal MedGemma 4B and 27B on the CRC histopathology body-part
datasets generated here. The quality matrix has exactly eight conditions:
MedGemma 4B/27B x English/Hebrew x baseline/SFT. The fixed SFT profiles use BF16
LoRA for both model sizes. The target is NVIDIA Brev instance
`hadassah-rtxpro-bench` in organization `nv-evaluations-2`, with four 96 GB
NVIDIA RTX PRO Server 6000 GPUs, 96 CPUs, and 1 TiB RAM. The user-provided
compute rate is USD 29/hour.

Do not connect to Brev or start paid GPU work unless the user explicitly asks.
Prepare, validate, and summarize the experiment from local artifacts first.

## Brev preparation invariants

- Read `experiments/medgemma_brev/README.md` before running or explaining the
  pilot.
- Install the pilot environment with `scripts/brev/bootstrap.sh` and install
  the exact resolved packages from `requirements/brev-pilot.txt`.
- Accept gated access to both `google/medgemma-4b-it` and
  `google/medgemma-27b-it`; never expose or commit `HF_TOKEN`.
- Prefetch both model snapshots before starting measured training.
- Copy only the selected persisted language dataset under
  `data/preprocessed/medgemma_sft/`; image bytes are stored in the Arrow data.
  Do not copy raw SVS files, the 39 GB `medgemma_full` preprocessing output, or
  labels unless the user explicitly schedules a preprocessing/audit run.
- Run `crc-medgemma-preflight` and require a passed result before the matrix.
- Do not sweep batch sizes or hyperparameters. Use only the fixed model profiles
  in `experiments/medgemma_brev/pilot_config.json`.
- Run at most one training or evaluation process per physical GPU. Assign GPUs
  with `CUDA_VISIBLE_DEVICES`; four fixed SFT/evaluation streams are allowed in
  parallel on the four-GPU instance.
- Every SFT and evaluation job must use a fresh process. Do not continue from
  an OOMed process.
- Preserve `run_manifest.json`, `step_metrics.jsonl`, `console.log`, and the
  command for every completed, OOM, and failed case.
- On pipeline exit, archive `reports/brev_pilot/` and create a checksum plus
  completion marker. A Brev instance may be stopped automatically only after
  the local collector copies, SHA-256-verifies, and extracts the archive into
  `reports/brev_results/<timestamp>/`.
- Use WSL for local Brev operations and VS Code Remote-SSH only for setup,
  monitoring, and inspection. Launch unattended execution with
  `start_detached_wsl.sh` to invoke
  `start_detached.sh` in tmux. The local machine may disconnect after launch.
- The detached remote process must create a checksum-verified archive before it
  uses `BREV_API_KEY` with the Brev CLI to stop its own instance.
- Never email reports by default and never store `BREV_API_KEY`, Hugging Face
  tokens, or other credentials in the repository. Supply them only through the
  current process environment or a short-lived permission-restricted file.

## Source-of-truth experiment artifacts

Treat these as authoritative:

1. `data/preprocessed/medgemma_sft/build_summary.json` for dataset counts and
   slide-level split.
2. `reports/brev_pilot/preflight.json` for host, CUDA, package, disk, and data
   validation.
3. `reports/brev_pilot/model_downloads.json` for exact model revisions.
4. `reports/brev_pilot/matrix_summary.json` for case scheduling and thresholds.
5. `reports/brev_pilot/cases/**/run_manifest.json` for settings, phases, memory,
   throughput, losses, and failures.
6. `reports/brev_pilot/cases/**/step_metrics.jsonl` for per-step synchronized
   timing and counters.
7. `reports/brev_pilot/cases/**/gpu_telemetry.jsonl` for sampled utilization,
   device memory, power, and temperature during the training window.
8. `reports/brev_pilot/requirements-frozen.txt` for the exact installed stack.
9. `reports/brev_pilot/evaluation_matrix.json` and
   `reports/brev_pilot/evaluations/**/evaluation_summary.json` for all eight
   baseline/SFT quality conditions.
10. `reports/brev_pilot/bootstrap_timing.json`,
    `model_downloads.json`, and `pipeline_timing.json` for setup, model
    prefetch, active pipeline, and optional known instance-billing timing.
11. `reports/brev_pilot/transfer_timing.json`,
    `unpack_timing.json`, `gpu_health_start.xml`, and
    `gpu_health_end.xml` for transfer/I/O and GPU-health evidence.

Do not infer a missing value from hardware specifications, package defaults, a
website, or another model run.

## Required technical report structure

Generate `reports/brev_pilot/technical_report.md` with exactly these top-level
numbered sections, in this order:

1. `# MedGemma Brev Pilot Technical Report`
2. `## 1. Executive Summary`
3. `## 2. Experiment Identity and Reproducibility`
4. `## 3. Brev Instance and Software Environment`
5. `## 4. Data, Model, and Storage Audit`
6. `## 5. Workloads and Training Configuration`
7. `## 6. KPI Results`
8. `## 7. OOM Threshold and Batch-Size Matrix`
9. `## 8. Runtime and Cost Model`
10. `## 9. Reliability, Limitations, and Failure Modes`
11. `## 10. Scale-Up Decision and Recommendations`
12. `## 11. Next Run Plan`
13. `## 12. Machine-Readable Appendix`

Section 6 must contain exactly these required KPI subsections:

- `### 6.1 Memory and headroom`
- `### 6.2 Throughput and latency`
- `### 6.3 Quality and training health`

Report generation must use
`crc_histopathology.training.report:build_report`. If adding columns, keep all
of the required columns and append rather than replacing them.

## KPI definitions and summary rules

Use these definitions without substitution:

- **Peak VRAM allocation (GiB):** maximum
  `torch.cuda.max_memory_allocated` across the measured case. Report per-device
  values when multiple GPUs are visible and a summed aggregate for convenience.
- **Hardware topology:** capture `nvidia-smi topo -m`, NVLink status, `lscpu`,
  NUMA topology, and current process CPU affinity. Missing commands must be
  reported explicitly, not replaced by hardware guesses.
- **Host RAM:** distinguish total RAM capacity from peak process RSS/HWM,
  peak whole-host RAM used, minimum host RAM available, and peak swap. Sample
  training and baseline/SFT inference separately.
- **Allocated headroom (GiB):** GPU total VRAM minus peak allocated VRAM. Also
  report reserved headroom from `max_memory_reserved` in machine-readable data.
- **OOM batch threshold:** largest tested batch that completed and first tested
  batch that produced CUDA OOM. Never imply that an untested integer passed or
  failed.
- **Step time:** synchronized end-to-end time for image/text collation plus
  forward, backward, and optimizer work. Exclude warmup rows from the reported
  median and P90; state the number of measured rows.
- **Token processing speed:** non-padding input tokens divided by end-to-end
  step time.
- **Image-patch ingestion rate:** submitted 896 x 896 patches divided by
  end-to-end step time. These patches represent 256 visual tokens each.
- **GPU utilization and power:** averages and peaks sampled by `nvidia-smi`
  during the training window only. Keep sampling errors explicit and do not
  substitute nominal GPU specifications.
- **Quality metrics:** retain final training loss and validation loss. Do not call
  a benchmark with a subset or no full held-out generation pass a quality
  evaluation.
- **Required evaluation metrics:** accuracy, per-class precision, per-class
  recall, and a full confusion matrix for each of the eight conditions.
- **Additional quality evidence:** macro/weighted F1, balanced accuracy,
  slide-majority accuracy, class distributions, and slide-cluster bootstrap
  confidence intervals. Single-seed uncertainty remains an explicit limitation.
- **Inference KPIs:** per-batch and per-sample latency, P90, generated
  tokens/sec, peak allocated/reserved VRAM, and GPU telemetry for baseline and
  SFT separately.
- **Training health:** learning rate, gradient norm, loss trend, skipped logs,
  and NaN/Inf loss counts.
- **Artifact integrity:** adapter byte count, per-file SHA-256, and file count.
- **Sequence audit:** report per-language median/P95 text, visual, and total
  token lengths by split, explicit model max length, and the truncation policy.
- **Training implementation audit:** report resolved adapted/frozen module facts,
  vision-encoder adaptation, target modules, gradient checkpointing, attention
  backend, optimizer, scheduler, and excluded warmup optimizer steps.
- **Runtime:** sum actual measured subprocess elapsed time for the completed,
  failed, and OOM cases. Keep model prefetch, dataset transfer, idle time, and
  GPU setup separate when those timestamps exist.
- **Lifecycle timing:** distinguish bootstrap, model download, model load,
  token audit, active training, evaluation, report/archive pipeline, and any
  known billed idle/provisioning/overhead interval.
- **Cost:** `hours * explicit_hourly_rate`. If the user did not provide the
  actual Brev rate, write `not estimated`; never invent or source a generic
  rate into the result.
- **Storage cost:** `(dataset_bytes + model_cache_bytes) / 2^30 *
  explicit_GiB_month_rate * explicit_months`. Exclude or list unmeasured OS,
  Python-environment, log, adapter, and raw-data bytes. If no storage rate is
  supplied, write `not estimated`.

For full-workload extrapolation use:

```text
steps_per_epoch =
  ceil(full_train_rows /
       (batch_size * world_size * gradient_accumulation_steps))

estimated_hours =
  steps_per_epoch * planned_epochs * median_step_seconds / 3600
```

Clearly label extrapolation and list every excluded phase, especially
checkpoint save, model download, adapter merge, final evaluation, and idle time.

## Mandatory comparison and recommendation rules

- Lead the summary with the 27B baseline-versus-SFT BF16 LoRA comparison.
- Compare only runs with the same model revision, dataset, image count,
  sequence-length distribution, gradient accumulation, package stack, and GPU.
- State that a 4B result cannot be used to infer a 27B OOM threshold.
- No untested batch or lower/higher batch is recommended. If the fixed batch
  OOMs, mark that model/language/phase blocked and require an explicitly
  scheduled rerun.
- If a completed profile misses 10% allocated or reserved headroom, do not
  silently change it. Recommend a separately named QLoRA rerun first; reserve
  FSDP/ZeRO or two-GPU sharding for a distinct distributed experiment.
- Separate:
  - measured facts;
  - deterministic calculations;
  - projections/assumptions;
  - recommendations.
- State unresolved limitations and the exact artifact or rerun required.
- Mark missing evidence as `n/a`; never replace it with an invented estimate.

## Required final summary after an experiment

When asked to summarize results, respond with this order:

1. Readiness: preflight status, visible GPU(s), BF16 support, exact package and
   model revisions.
2. Dataset/storage: row counts, slide counts, zero-overlap validation, language,
   and copied GiB.
3. 27B memory KPI: table by language with BF16 peak allocated GiB, allocated
   and reserved headroom, fixed batch, accumulation, and completion status.
4. 4B memory comparison using the same columns.
5. Throughput table with median and P90 step time, tokens/s, patches/s, and
   measured step count.
6. Runtime/cost: actual measured hours, full-epoch extrapolation, rate source,
   estimated currency cost, and exclusions.
7. Eight-condition quality: baseline/SFT accuracy, per-class precision/recall,
   confusion matrices, and the exact SFT efficiency delta.
8. Decision: fixed profile readiness, reasons, headroom, risks, and next exact
   command.
9. Artifacts: link the Markdown report and machine-readable evidence.

Do not use success language for a run that did not pass preflight or lacks a
complete comparable 27B result. Say precisely which result is blocked and why.

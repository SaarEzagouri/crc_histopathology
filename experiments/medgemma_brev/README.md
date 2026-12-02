# MedGemma Brev pilot

## Fixed experiment design

The target host is `hadassah-rtxpro-bench` in `nv-evaluations-2`: four NVIDIA
RTX PRO Server 6000 GPUs with 96 GB each, 96 CPUs, and 1 TiB RAM. The known
compute rate is **USD 29/hour**, supplied by the user on 2026-12-02.

There are exactly eight quality-evaluation conditions:

| Model | Dataset language | SFT state |
| --- | --- | --- |
| MedGemma 4B | English | baseline |
| MedGemma 4B | English | SFT |
| MedGemma 4B | Hebrew | baseline |
| MedGemma 4B | Hebrew | SFT |
| MedGemma 27B | English | baseline |
| MedGemma 27B | English | SFT |
| MedGemma 27B | Hebrew | baseline |
| MedGemma 27B | Hebrew | SFT |

The English and Hebrew datasets use the same 896 x 896 image rows and differ in
the prompt/answer language. Required metrics are:

- accuracy;
- per-class precision and recall;
- one full confusion matrix for each of the eight conditions.

The evaluation uses all 4,775 held-out patches in each language. A smaller
validation subset is not labeled as the quality evaluation.

There is no batch-size or hyperparameter search. The four SFT jobs use fixed
BF16 LoRA settings selected for one 96 GB GPU per model:

| Model | Training batch | Gradient accumulation | Effective batch | Evaluation batch |
| --- | ---: | ---: | ---: | ---: |
| MedGemma 4B | 4 | 4 | 16 | 8 |
| MedGemma 27B | 1 | 16 | 16 | 4 |

LoRA rank is 16, alpha is 16, dropout is 0.05, learning rate is `2e-4`, and the
run is one epoch. Both profiles use BF16, all-linear LoRA, fused AdamW, eager
attention, and non-reentrant gradient checkpointing. Two data-loader workers
per job use the abundant CPU capacity without oversubscribing the four-process
run. The 27B BF16 weights
occupy roughly 54 GB before activations, leaving about 42 GB for activations,
LoRA state, workspace, and runtime caches on a 96 GB GPU. Batch 1 is therefore
the conservative fixed choice. The 16-step accumulation keeps the effective
batch comparable to 4B without increasing peak 27B activation memory.

4-bit QLoRA is retained as an available code path, but it is not the default
fixed experiment because 27B BF16 LoRA is expected to fit one 96 GB GPU and
avoids quantization as an extra quality confound. Baseline and SFT generation
are both BF16, so the measured SFT delta reflects adapter training rather than
different inference precision.

## Data already prepared

`data/preprocessed/medgemma_sft/build_summary.json` records 22,624 examples per
language: 17,849 train and 4,775 validation examples. There are 190 train slides
and 47 validation slides, with zero slide overlap. Both language datasets have
the same ordered `filename`, `patch_filename`, and `slide_id` rows; preflight
verifies this independently.

Image bytes are embedded in the Arrow files. Do not copy the original SVS files,
`labels/`, or `data/preprocessed/medgemma_full/` (about 39 GB). Those are needed
only for preprocessing or audit work, not SFT or evaluation.

## Package the transfer in WSL

Open the repository in WSL and create three compressed archives plus SHA-256
checksums:

```bash
cd /mnt/c/Projects/crc_histopathology
chmod +x scripts/brev/*.sh
scripts/brev/package_transfer.sh \
  /mnt/c/Projects/crc_histopathology \
  /mnt/c/Projects/crc_histopathology/brev-transfer
```

The folder contains:

- `crc-medgemma-code.tar.gz`
- `medgemma-sft-english.tar.gz`
- `medgemma-sft-hebrew.tar.gz`
- `SHA256SUMS`
- `package_timing.json`

The two data archives may not become dramatically smaller because PNG image
bytes are already compressed, but each remains checksum-protected and easy to
resume/verify as a single Brev transfer.

## Copy archives to Brev

Do this only after the instance is intentionally started. From WSL:

```bash
cd /mnt/c/Projects/crc_histopathology
scripts/brev/copy_to_brev_wsl.sh \
  hadassah-rtxpro-bench \
  /mnt/c/Projects/crc_histopathology/brev-transfer \
  /home/ubuntu/crc_histopathology
```

This records archive transfer duration and bytes under
`/home/ubuntu/crc_histopathology/reports/brev_pilot/transfer_timing.json`.

## Verify and unpack on Brev

On the SSH session:

```bash
mkdir -p /home/ubuntu/brev-transfer
mkdir -p /home/ubuntu/crc_histopathology

cd /home/ubuntu/brev-transfer
sha256sum --check SHA256SUMS

tar -xzf crc-medgemma-code.tar.gz \
  -C /home/ubuntu/crc_histopathology
chmod +x /home/ubuntu/crc_histopathology/scripts/brev/*.sh

/home/ubuntu/crc_histopathology/scripts/brev/unpack_transfer.sh \
  /home/ubuntu/brev-transfer \
  /home/ubuntu/crc_histopathology
```

`unpack_transfer.sh` verifies the archive checksums again, extracts English and
Hebrew Arrow folders into
`data/preprocessed/medgemma_sft/{english,hebrew}`, and prints their sizes. Do
not extract individual PNG files: the processor reads image bytes through the
saved Hugging Face `Image` column.

Keep the archives until preflight passes. Then, if disk cleanup is needed:

```bash
rm \
  /home/ubuntu/brev-transfer/crc-medgemma-code.tar.gz \
  /home/ubuntu/brev-transfer/medgemma-sft-english.tar.gz \
  /home/ubuntu/brev-transfer/medgemma-sft-hebrew.tar.gz \
  /home/ubuntu/brev-transfer/SHA256SUMS
```

## Bootstrap and gated model prefetch

```bash
cd /home/ubuntu/crc_histopathology
scripts/brev/bootstrap.sh

read -rsp "Hugging Face token: " HF_TOKEN; echo
export HF_TOKEN
scripts/brev/prefetch_models.sh
```

Accept gated access to both `google/medgemma-4b-it` and
`google/medgemma-27b-it` first. The token remains only in the shell environment;
it is never written to a manifest, command log, or repository file.

Bootstrap installs the exact packages in `requirements/brev-pilot.txt`, checks
that CUDA and BF16 work, and saves the resolved environment to
`reports/brev_pilot/requirements-frozen.txt`.

## Preflight and no-cost command preview

```bash
.venv/bin/crc-medgemma-preflight \
  --dataset data/preprocessed/medgemma_sft/english/dataset \
  --dataset data/preprocessed/medgemma_sft/hebrew/dataset \
  --output reports/brev_pilot/preflight.json

.venv/bin/crc-medgemma-pilot --dry-run --max-workers 4
.venv/bin/crc-medgemma-evaluate-matrix --dry-run --max-workers 4
```

Preflight fails unless:

- all four expected GPUs are visible;
- BF16 support and CUDA are usable;
- English and Hebrew image/slide rows are identical;
- both train/validation splits decode sampled images as 896 x 896;
- the split has zero slide overlap;
- all required packages and free disk are present.

## Run the four SFT jobs and eight evaluation conditions

The fixed run can use the GPUs in parallel because each subprocess is assigned
one physical GPU with `CUDA_VISIBLE_DEVICES`, and `device_map="auto"` then sees
only that GPU. This is the efficient mode for this host:

- GPU 0 and GPU 1: MedGemma 4B English/Hebrew BF16 LoRA;
- GPU 2 and GPU 3: MedGemma 27B English/Hebrew BF16 LoRA.

The exact assignment can reorder, but at no point is more than one training or
evaluation subprocess assigned to a GPU. `nvidia-smi` telemetry is sampled only
for the assigned GPU during the training window.

Run the complete workflow directly from the remote shell:

```bash
cd /home/ubuntu/crc_histopathology
export BREV_HOURLY_RATE=29
# Optional: exact Brev billing/provisioning start in UTC if available:
# export BREV_INSTANCE_STARTED_AT='2026-12-02T10:00:00Z'
# Supply this only if Brev provides an actual persistent-storage rate:
unset BREV_STORAGE_RATE_GIB_MONTH
scripts/brev/run_pilot.sh
```

`run_pilot.sh`:

1. reruns preflight for both languages;
2. starts the four fixed SFT jobs in four fresh processes;
3. saves one LoRA adapter for each model/language;
4. starts four evaluation jobs, each evaluating baseline then SFT;
5. generates accuracy, per-class precision/recall, and full confusion matrices
   for all 4,775 rows in all eight conditions;
6. generates the technical Markdown and machine-readable report.

If a fixed 27B job OOMs, stop. The workflow does not try another batch or hidden
hyperparameter value. That result is recorded as blocked because changing it
would require a new approved experiment.

## Detached execution, automatic stop, and later collection

Email delivery is intentionally not part of the experiment. A large result
archive is unsuitable for email and would require another credential service.
Instead, the detached mode runs completely on Brev and leaves the
verified archive on the stopped instance disk.

### One-time Brev API-key requirement

The remote process needs a Brev API key to issue
`brev stop hadassah-rtxpro-bench` after completion. Create an organization-scoped
key in Brev and set it only in the current WSL shell:

```bash
read -rsp "Brev API key: " BREV_API_KEY; echo
export BREV_API_KEY
```

The key must begin with `bak-` and be scoped to `nv-evaluations-2`.

`read -s` hides the key and keeps it out of shell history.
The launcher copies it through a short-lived mode-600 file, removes the local
and remote key files, and places the key only in the detached tmux session
environment. Do not commit the key, save it in `pilot_config.json`, or add it
to `.bashrc`, `.profile`, or another shell startup file.

### Launch and disconnect

From the repository in a WSL terminal:

```bash
cd /mnt/c/Projects/crc_histopathology
scripts/brev/start_detached_wsl.sh \
  hadassah-rtxpro-bench \
  /home/ubuntu/crc_histopathology \
  crc-medgemma-pilot

unset BREV_API_KEY
```

`start_detached_wsl.sh` returns after starting a tmux session named
`crc-medgemma-pilot`. You may close the terminal, sleep the local machine, or
disconnect your computer after the launch command succeeds.
The detached run sets Hugging Face/Transformers offline mode, so it uses the
exact snapshots prefetched before launch and does not require `HF_TOKEN`.

For VS Code Remote-SSH, connect to `hadassah-rtxpro-bench` only for setup and
monitoring. Closing the Remote-SSH window does not terminate the tmux session.
To reconnect to it:

```bash
brev shell hadassah-rtxpro-bench
tmux attach -t crc-medgemma-pilot
```

Detach again without stopping the run with `Ctrl-b`, then `d`.

Alternatively, open the same remote repository from the WSL Brev setup:

```bash
brev open hadassah-rtxpro-bench code \
  --dir /home/ubuntu/crc_histopathology
```

The detached pipeline remains independent of the editor process. Remote-SSH is
only an inspection interface; do not start a second pipeline from the attached
terminal.

Inside the instance, `run_remote_and_stop.sh`:

1. runs the four fixed SFT jobs and all eight evaluations;
2. writes `technical_report.md` and machine-readable evidence;
3. archives `reports/brev_pilot/` to `/home/ubuntu/brev-results.tar.gz`;
4. writes and verifies the archive SHA-256 and unique run ID;
5. writes `stop_request.txt`;
6. uses the runtime-only `BREV_API_KEY` to request:

   ```bash
   brev stop hadassah-rtxpro-bench
   ```

The instance is not stopped when the archive marker is missing or when archive
creation fails. The remote wrapper records a stop failure on disk and exits if
the Brev API rejects the stop request.

### Fetch results later

After the estimated run window, start the stopped instance from Brev, copy the
verified archive, then stop it again:

```bash
cd /mnt/c/Projects/crc_histopathology
brev start hadassah-rtxpro-bench

scripts/brev/fetch_results_wsl.sh \
  hadassah-rtxpro-bench \
  /home/ubuntu/brev-results.tar.gz \
  reports/brev_results/manual-fetch

brev stop hadassah-rtxpro-bench
```

This brief local fetch session can be performed whenever convenient. It does
not need to remain connected during the 20–27 hour training run.

If instance disk is not retained while stopped, use durable private object
storage instead; do not rely on email for the full result archive.

## Manual copy fallback

Archive the measured artifacts:

```bash
cd /home/ubuntu/crc_histopathology
tar -czf /home/ubuntu/brev-results.tar.gz \
  reports/brev_pilot
sha256sum /home/ubuntu/brev-results.tar.gz
```

Copy to the local machine:

```bash
cd /mnt/c/Projects/crc_histopathology
brev copy \
  "hadassah-rtxpro-bench:/home/ubuntu/brev-results.tar.gz" \
  "/mnt/c/Projects/crc_histopathology/brev-results.tar.gz"

sha256sum /mnt/c/Projects/crc_histopathology/brev-results.tar.gz
```

Compare the hash printed on Brev with the local hash before extraction. Keep:

- preflight, exact package/model revisions, and transfer checksums;
- four SFT manifests, step metrics, GPU telemetry, logs, and adapters;
- `evaluation_matrix.json`;
- baseline/SFT metrics, predictions, and confusion matrices;
- `technical_report.md` and `report_data.json`.

With the manual fallback, stop after hash verification:

```bash
brev stop hadassah-rtxpro-bench
```

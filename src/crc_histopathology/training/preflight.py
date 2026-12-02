"""Validate the Brev host, CUDA stack, and persisted SFT dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from crc_histopathology.training.utils import (
    directory_size,
    package_version,
    platform_metadata,
    utc_now,
    write_json_atomic,
)

REQUIRED_DISTRIBUTIONS = (
    "accelerate",
    "bitsandbytes",
    "datasets",
    "hf-transfer",
    "huggingface-hub",
    "numpy",
    "peft",
    "pillow",
    "safetensors",
    "torch",
    "torchvision",
    "transformers",
    "trl",
)
EXPECTED_GPU_COUNT = 4
EXPECTED_GPU_MEMORY_GIB = 96.0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preflight a MedGemma Brev pilot without loading a model."
    )
    parser.add_argument(
        "--repository-root",
        type=Path,
        default=Path.cwd(),
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        action="append",
        dest="datasets",
        help="Dataset to validate. Repeat for English and Hebrew.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/brev_pilot/preflight.json"),
    )
    parser.add_argument(
        "--image-samples",
        type=int,
        default=24,
        help="Number of evenly distributed image rows to decode per split.",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow a CPU-only check. Intended for offline command validation only.",
    )
    return parser.parse_args()


def _resolve(root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _nvidia_smi() -> dict[str, Any]:
    fields = (
        "index",
        "name",
        "memory.total",
        "memory.free",
        "driver_version",
    )
    completed = subprocess.run(
        (
            "nvidia-smi",
            f"--query-gpu={','.join(fields)}",
            "--format=csv,noheader,nounits",
        ),
        check=True,
        capture_output=True,
        text=True,
    )
    rows: list[dict[str, str]] = []
    for line in completed.stdout.splitlines():
        values = [part.strip() for part in line.split(",")]
        if len(values) != len(fields):
            raise ValueError(f"Unexpected nvidia-smi output: {line!r}")
        rows.append(dict(zip(fields, values, strict=True)))
    return {"gpus": rows, "raw": completed.stdout.strip()}


def _optional_command(
    command: tuple[str, ...],
) -> tuple[str | None, str | None]:
    try:
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as error:
        return None, f"{command[0]} not installed: {error}"
    except subprocess.CalledProcessError as error:
        output = (error.stdout or "") + (error.stderr or "")
        return None, f"exit {error.returncode}: {output.strip()}"
    return completed.stdout.strip(), None


def _hardware_topology() -> dict[str, Any]:
    results: dict[str, Any] = {
        "capture_errors": {},
    }
    commands = {
        "gpu_topology_matrix": ("nvidia-smi", "topo", "-m"),
        "gpu_nvlink_status": ("nvidia-smi", "nvlink", "-s"),
        "cpu_topology": ("lscpu", "-J"),
        "numa_hardware": ("numactl", "--hardware"),
        "process_numa": ("numactl", "--show"),
        "gpu_health_summary": ("nvidia-smi", "-q"),
        "gpu_compute_processes": (
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,gpu_uuid,used_gpu_memory",
            "--format=csv,noheader",
        ),
        "gpu_ecc_clock_throttling": (
            "nvidia-smi",
            "--query-gpu=index,ecc.errors.corrected.volatile.total,"
            "ecc.errors.uncorrected.volatile.total,"
            "clocks_throttle_reasons.hw_slowdown,"
            "clocks_throttle_reasons.hw_thermal_slowdown,"
            "clocks_throttle_reasons.sw_power_cap,"
            "clocks.current.graphics,clocks.current.memory",
            "--format=csv,noheader",
        ),
    }
    for name, command in commands.items():
        output, error = _optional_command(command)
        results[name] = output
        if error:
            results["capture_errors"][name] = error
    results["current_process_cpu_affinity"] = sorted(
        os.sched_getaffinity(0)
    )
    try:
        dmesg = subprocess.run(
            ("dmesg", "--color=never"),
            check=True,
            capture_output=True,
            text=True,
        )
        results["kernel_xid_events"] = [
            line
            for line in dmesg.stdout.splitlines()
            if "Xid" in line or "NVRM" in line
        ]
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        results["capture_errors"]["kernel_xid_events"] = (
            f"{type(error).__name__}: {error}"
        )
    return results


def _disk_io_probe(root: Path) -> dict[str, Any]:
    probe_dir = root / "reports" / "brev_pilot"
    probe_dir.mkdir(parents=True, exist_ok=True)
    probe_path = probe_dir / ".io_probe.tmp"
    block = b"\0" * (4 * 1024 * 1024)
    write_bytes = 64 * 1024 * 1024
    try:
        started = time.perf_counter()
        with probe_path.open("wb") as handle:
            for _ in range(write_bytes // len(block)):
                handle.write(block)
            handle.flush()
            os.fsync(handle.fileno())
        write_seconds = time.perf_counter() - started

        started = time.perf_counter()
        bytes_read = 0
        with probe_path.open("rb") as handle:
            while chunk := handle.read(len(block)):
                bytes_read += len(chunk)
        read_seconds = time.perf_counter() - started
        return {
            "probe_bytes": write_bytes,
            "write_seconds": write_seconds,
            "write_mib_per_second": (
                write_bytes / 1024**2 / write_seconds
                if write_seconds > 0
                else None
            ),
            "read_seconds": read_seconds,
            "read_mib_per_second": (
                bytes_read / 1024**2 / read_seconds
                if read_seconds > 0
                else None
            ),
        }
    finally:
        probe_path.unlink(missing_ok=True)


def _package_state() -> dict[str, str | None]:
    return {
        distribution: package_version(distribution)
        for distribution in REQUIRED_DISTRIBUTIONS
    }


def _dataset_state(
    root: Path, dataset_path: Path, image_samples: int
) -> dict[str, Any]:
    from datasets import load_from_disk

    dataset = load_from_disk(dataset_path)
    required_splits = {"train", "validation"}
    missing_splits = required_splits.difference(dataset)
    if missing_splits:
        raise ValueError(
            f"Dataset is missing splits: {', '.join(sorted(missing_splits))}"
        )

    required_columns = {"image", "messages", "slide_id", "label"}
    decoded: dict[str, int] = {}
    slide_counts: dict[str, int] = {}
    identity = hashlib.sha256()
    class_counts: dict[str, dict[str, int]] = {}
    slide_counts_by_class: dict[str, dict[str, int]] = {}
    for split_name in sorted(dataset):
        split = dataset[split_name]
        missing_columns = required_columns.difference(split.column_names)
        if missing_columns:
            raise ValueError(
                f"{split_name} is missing columns: "
                f"{', '.join(sorted(missing_columns))}"
            )
        row_count = len(split)
        sample_count = min(max(image_samples, 0), row_count)
        if sample_count:
            indices = sorted(
                {
                    round(position * (row_count - 1) / (sample_count - 1))
                    if sample_count > 1
                    else 0
                    for position in range(sample_count)
                }
            )
            for index in indices:
                image = split[int(index)]["image"]
                if image.mode != "RGB" or image.size != (896, 896):
                    image = image.convert("RGB")
                    if image.size != (896, 896):
                        raise ValueError(
                            f"Unexpected image size in {split_name}[{index}]: "
                            f"{image.size}"
                        )
            decoded[split_name] = len(indices)
        else:
            decoded[split_name] = 0
        slide_counts[split_name] = len(set(split["slide_id"]))
        class_counts[split_name] = dict(
            sorted(Counter(split["label"]).items())
        )
        slide_to_label: dict[str, str] = {}
        for slide_id, label in zip(
            split["slide_id"], split["label"], strict=True
        ):
            previous = slide_to_label.setdefault(slide_id, label)
            if previous != label:
                raise ValueError(
                    f"Slide {slide_id!r} has multiple labels in {split_name}."
                )
        slide_counts_by_class[split_name] = dict(
            sorted(Counter(slide_to_label.values()).items())
        )
        for row in zip(
            split["filename"],
            split["patch_filename"],
            split["slide_id"],
            strict=True,
        ):
            identity.update(
                (
                    f"{split_name}\0{row[0]}\0{row[1]}\0{row[2]}\n"
                ).encode("utf-8")
            )

    train_slides = set(dataset["train"]["slide_id"])
    validation_slides = set(dataset["validation"]["slide_id"])
    overlap = train_slides.intersection(validation_slides)
    if overlap:
        raise ValueError(
            f"Train/validation leakage detected for {len(overlap)} slide IDs."
        )

    return {
        "path": str(dataset_path),
        "size_bytes": directory_size(dataset_path),
        "splits": {name: len(rows) for name, rows in dataset.items()},
        "unique_slides": slide_counts,
        "decoded_image_samples": decoded,
        "train_validation_slide_overlap": 0,
        "schema": str(dataset["train"].features),
        "image_identity_sha256": identity.hexdigest(),
        "class_counts": class_counts,
        "slide_counts_by_class": slide_counts_by_class,
    }


def _host_memory_bytes() -> int | None:
    page_size = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 0
    page_count = os.sysconf("SC_PHYS_PAGES") if hasattr(os, "sysconf") else 0
    value = int(page_size) * int(page_count)
    return value or None


def run_preflight(
    repository_root: Path,
    dataset: Path,
    output: Path,
    image_samples: int,
    allow_cpu: bool,
) -> dict[str, Any]:
    root = repository_root.resolve()
    dataset_path = _resolve(root, dataset)
    output_path = _resolve(root, output)
    packages = _package_state()
    missing_packages = [
        name for name, version in packages.items() if version is None
    ]
    if missing_packages:
        raise RuntimeError(
            "Missing pilot packages: " + ", ".join(sorted(missing_packages))
        )

    import torch

    cuda_available = torch.cuda.is_available()
    if not cuda_available and not allow_cpu:
        raise RuntimeError(
            "CUDA is unavailable. Refusing to report the host as pilot-ready."
        )
    bf16_supported = False
    if cuda_available:
        bf16_supported = all(
            torch.cuda.get_device_capability(index)[0] >= 8
            for index in range(torch.cuda.device_count())
        )
        if not bf16_supported:
            raise RuntimeError(
                "At least one visible GPU lacks BF16-capable compute capability 8.0."
            )
        if torch.cuda.device_count() != EXPECTED_GPU_COUNT:
            raise RuntimeError(
                f"Expected {EXPECTED_GPU_COUNT} GPUs, visible count is "
                f"{torch.cuda.device_count()}."
            )
        for index in range(torch.cuda.device_count()):
            memory_gib = (
                torch.cuda.get_device_properties(index).total_memory / 1024**3
            )
            if memory_gib < EXPECTED_GPU_MEMORY_GIB - 1.0:
                raise RuntimeError(
                    f"GPU {index} has {memory_gib:.2f} GiB, expected approximately "
                    f"{EXPECTED_GPU_MEMORY_GIB:.0f} GiB."
                )

    disk = shutil.disk_usage(root)
    state: dict[str, Any] = {
        "schema_version": "1.0",
        "created_at": utc_now(),
        "status": "passed",
        "repository_root": str(root),
        "platform": platform_metadata(),
        "host": {
            "logical_cpu_count": os.cpu_count(),
            "total_memory_bytes": _host_memory_bytes(),
            "initial_memory": _read_initial_host_memory(),
        },
        "packages": packages,
        "cuda": {
            "available": cuda_available,
            "torch_cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "bf16_supported_on_all_visible_devices": bf16_supported,
            "visible_device_count": torch.cuda.device_count(),
            "torch_devices": [
                {
                    "index": index,
                    "name": torch.cuda.get_device_name(index),
                    "capability": torch.cuda.get_device_capability(index),
                    "total_memory_bytes": torch.cuda.get_device_properties(
                        index
                    ).total_memory,
                }
                for index in range(torch.cuda.device_count())
            ],
        },
        "disk": {
            "total_bytes": disk.total,
            "used_bytes": disk.used,
            "free_bytes": disk.free,
        },
        "dataset": _dataset_state(root, dataset_path, image_samples),
        "topology": _hardware_topology(),
        "disk_io": _disk_io_probe(root),
    }
    if cuda_available:
        state["nvidia_smi"] = _nvidia_smi()
    write_json_atomic(output_path, state)
    return state


def _read_initial_host_memory() -> dict[str, float | int]:
    from crc_histopathology.training.train_sft import HostMemorySampler

    meminfo = HostMemorySampler._parse_meminfo()
    status = HostMemorySampler._parse_status()
    total = int(meminfo.get("MemTotal", 0))
    available = int(meminfo.get("MemAvailable", 0))
    swap_total = int(meminfo.get("SwapTotal", 0))
    swap_free = int(meminfo.get("SwapFree", 0))
    return {
        "host_total_gib": total / 1024**3,
        "host_available_gib": available / 1024**3,
        "host_used_gib": max(0, total - available) / 1024**3,
        "swap_total_gib": swap_total / 1024**3,
        "swap_used_gib": max(0, swap_total - swap_free) / 1024**3,
        "preflight_process_rss_gib": int(status.get("VmRSS", 0)) / 1024**3,
    }


def main() -> int:
    args = _parse_args()
    dataset_paths = args.datasets or [
        Path("data/preprocessed/medgemma_sft/english/dataset"),
        Path("data/preprocessed/medgemma_sft/hebrew/dataset"),
    ]
    try:
        states = [
            run_preflight(
                args.repository_root,
                dataset,
                args.output,
                args.image_samples,
                args.allow_cpu,
            )
            for dataset in dataset_paths
        ]
        identity_hashes = {
            state["dataset"]["image_identity_sha256"] for state in states
        }
        if len(identity_hashes) != 1:
            raise RuntimeError(
                "English and Hebrew datasets do not contain identical ordered "
                "image/slide rows."
            )
        state = dict(states[0])
        state["dataset"] = states[0]["dataset"]
        state["datasets"] = [item["dataset"] for item in states]
        state["dataset_language_count"] = len(states)
        state["copied_dataset_bytes"] = sum(
            int(item["dataset"]["size_bytes"]) for item in states
        )
        state["same_image_rows_across_languages"] = True
        write_json_atomic(_resolve(args.repository_root, args.output), state)
    except (
        FileNotFoundError,
        RuntimeError,
        subprocess.CalledProcessError,
        ValueError,
    ) as error:
        write_json_atomic(
            _resolve(args.repository_root, args.output),
            {
                "schema_version": "1.0",
                "created_at": utc_now(),
                "status": "failed",
                "platform": platform_metadata(),
                "failure": {
                    "type": type(error).__name__,
                    "message": str(error),
                },
            },
        )
        print(f"Preflight failed: {error}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "status": state["status"],
                "datasets": {
                    Path(item["path"]).parent.name: item["splits"]
                    for item in state["datasets"]
                },
                "visible_gpus": state["cuda"]["visible_device_count"],
                "output": str(_resolve(args.repository_root, args.output)),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

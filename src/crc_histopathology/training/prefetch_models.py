"""Download both gated MedGemma checkpoints before a Brev GPU pilot."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

from crc_histopathology.training.utils import (
    read_json,
    utc_now,
    write_json_atomic,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prefetch MedGemma model snapshots and record exact revisions."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/medgemma_brev/pilot_config.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/brev_pilot/model_downloads.json"),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        help="Override HF_HOME/hub cache location for the downloads.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    config = read_json(args.config.resolve())
    from huggingface_hub import snapshot_download

    cache_dir = args.cache_dir.resolve() if args.cache_dir else None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "HF_TOKEN is required. Store it only in the Brev shell environment."
        )

    downloads: list[dict[str, Any]] = []
    prefetch_started = time.perf_counter()
    prefetch_started_at = utc_now()
    for model in config["models"]:
        download_started = time.perf_counter()
        snapshot_path = snapshot_download(
            repo_id=model["id"],
            cache_dir=cache_dir,
            token=token,
        )
        snapshot = Path(snapshot_path)
        resolved_revision = snapshot.name
        downloads.append(
            {
                "key": model["key"],
                "model_id": model["id"],
                "snapshot_path": str(snapshot),
                "revision": resolved_revision,
                "elapsed_seconds": time.perf_counter() - download_started,
                "size_bytes": sum(
                    item.stat().st_size
                    for item in snapshot.rglob("*")
                    if item.is_file()
                ),
            }
        )
        print(f"Ready: {model['id']} at revision {resolved_revision}")

    payload = {
        "schema_version": "1.0",
        "created_at": utc_now(),
        "started_at": prefetch_started_at,
        "completed_at": utc_now(),
        "cache_dir": str(cache_dir) if cache_dir else "default Hugging Face cache",
        "downloads": downloads,
        "elapsed_seconds": time.perf_counter() - prefetch_started,
    }
    output = args.output.resolve()
    write_json_atomic(output, payload)
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

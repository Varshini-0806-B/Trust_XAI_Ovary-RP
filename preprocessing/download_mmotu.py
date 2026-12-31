"""Download the official MMOTU dataset from the authors' Google Drive folder.

Official source repository:
    https://github.com/cv516Buaa/MMOTU_DS2Net
Official Google Drive folder referenced in README:
    https://drive.google.com/drive/folders/1c5n0fVKrM9-SZE1kacTXPt1pt844iAs1?usp=sharing

This script downloads files directly into dataset/raw/MMOTU/ while preserving
the original folder layout (OTU_2d and OTU_3d), supporting safe resume without
deleting or overwriting existing complete files.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import tempfile
import threading
import time
from typing import Any

import gdown

from utils.io_utils import get_project_root, save_json
from utils.logging_utils import setup_logger

OFFICIAL_GDRIVE_FOLDER_URL = (
    "https://drive.google.com/drive/folders/1c5n0fVKrM9-SZE1kacTXPt1pt844iAs1?usp=sharing"
)
_THREAD_LOCAL = threading.local()


def _get_thread_cookies_file(cookies_dir: Path) -> str:
    """Return a thread-specific cookies file path to avoid concurrent write races."""
    if not hasattr(_THREAD_LOCAL, "cookies_file"):
        tid = threading.get_ident()
        _THREAD_LOCAL.cookies_file = str(cookies_dir / f"cookies_{tid}.txt")
    return _THREAD_LOCAL.cookies_file


def fetch_drive_manifest(
    output_dir: Path,
    folder_url: str = OFFICIAL_GDRIVE_FOLDER_URL,
    use_cached_manifest: bool = True,
) -> list[dict[str, str]]:
    """Retrieve file IDs and relative paths from the official Google Drive folder."""
    manifest_path = output_dir / "drive_manifest.json"
    if use_cached_manifest and manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, list) and data:
            return data

    items = gdown.download_folder(
        url=folder_url,
        output=str(output_dir),
        skip_download=True,
        quiet=True,
    )
    if not items:
        raise RuntimeError(
            "Could not retrieve file list from official Google Drive folder. "
            "Check network access or whether Google Drive requires manual access."
        )

    manifest: list[dict[str, str]] = []
    for item in items:
        manifest.append(
            {
                "id": str(item.id),
                "path": str(item.path).replace("\\", "/"),
            }
        )

    save_json(manifest, manifest_path)
    return manifest


def download_single_file(
    file_id: str,
    rel_path: str,
    output_dir: Path,
    cookies_dir: Path,
    max_retries: int = 3,
) -> tuple[str, str]:
    """Download one file by Google Drive ID if not already present."""
    dest_path = output_dir / rel_path
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    if dest_path.exists() and dest_path.stat().st_size > 0:
        return rel_path, "skipped"

    last_err: Exception | None = None
    cookies_path = _get_thread_cookies_file(cookies_dir)
    for attempt in range(1, max_retries + 1):
        try:
            downloaded = gdown.download(
                id=file_id,
                output=str(dest_path),
                quiet=True,
                use_cookies=True,
                cookies_file=cookies_path,
            )
            if downloaded and dest_path.exists() and dest_path.stat().st_size > 0:
                return rel_path, "downloaded"
        except Exception as exc:  # noqa: BLE001
            last_err = exc
        time.sleep(0.5 * attempt)

    return rel_path, f"failed: {last_err}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download official MMOTU dataset.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=get_project_root() / "dataset" / "raw" / "MMOTU",
        help="Destination directory inside dataset/raw/",
    )
    parser.add_argument("--workers", type=int, default=8, help="Parallel download threads.")
    parser.add_argument(
        "--subset",
        type=str,
        default="all",
        choices=["all", "OTU_2d", "OTU_3d"],
        help="Optional subset filter.",
    )
    parser.add_argument(
        "--refresh-manifest",
        action="store_true",
        help="Re-query Google Drive folder listing instead of reusing drive_manifest.json.",
    )
    args = parser.parse_args()

    logger = setup_logger("download_mmotu", log_dir=get_project_root() / "logs")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Fetching official MMOTU file manifest into %s", args.output_dir)
    manifest = fetch_drive_manifest(
        output_dir=args.output_dir,
        use_cached_manifest=not args.refresh_manifest,
    )
    if args.subset != "all":
        manifest = [m for m in manifest if m["path"].startswith(f"{args.subset}/")]

    logger.info("Total files queued (%s): %d", args.subset, len(manifest))

    stats: dict[str, int] = {"downloaded": 0, "skipped": 0, "failed": 0}
    failed_items: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp_cookies:
        cookies_dir = Path(tmp_cookies)
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(download_single_file, item["id"], item["path"], args.output_dir, cookies_dir): item
                for item in manifest
            }
            for idx, future in enumerate(as_completed(futures), start=1):
                rel_path, status = future.result()
                if status == "downloaded":
                    stats["downloaded"] += 1
                elif status == "skipped":
                    stats["skipped"] += 1
                else:
                    stats["failed"] += 1
                    failed_items.append({"path": rel_path, "id": futures[future]["id"], "error": status})

                if idx % 250 == 0 or idx == len(manifest):
                    logger.info(
                        "Progress %d/%d | downloaded=%d skipped=%d failed=%d",
                        idx,
                        len(manifest),
                        stats["downloaded"],
                        stats["skipped"],
                        stats["failed"],
                    )

    if failed_items:
        save_json(failed_items, args.output_dir / "download_failures.json")
        logger.warning("Completed with %d failures. See download_failures.json.", len(failed_items))
    else:
        fail_file = args.output_dir / "download_failures.json"
        if fail_file.exists():
            fail_file.unlink()
        logger.info("Download completed cleanly with 0 failures.")


if __name__ == "__main__":
    main()

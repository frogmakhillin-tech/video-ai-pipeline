import hashlib
import io
import json
import time
from pathlib import Path
from typing import Iterable

import requests
from PIL import Image
from tqdm import tqdm

from src.config import CollectorConfig
from .models import ImageCandidate
from .openverse import search_openverse
from .wikimedia import search_wikimedia


def _load_existing_hashes(meta_path: Path) -> tuple[set[str], int]:
    hashes: set[str] = set()
    max_idx = 0
    if not meta_path.exists():
        return hashes, max_idx
    with meta_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "sha256" in rec:
                    hashes.add(rec["sha256"])
                max_idx += 1
            except json.JSONDecodeError:
                continue
    return hashes, max_idx


def collect_and_download(config: CollectorConfig) -> dict:
    """Collect image candidates from configured open sources and save as a training dataset."""
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "metadata.jsonl"

    seen_hashes, start_idx = _load_existing_hashes(meta_path)
    per_source_limit = max(1, config.max_images // max(1, len(config.sources)))

    candidates: list[ImageCandidate] = []
    if "wikimedia" in config.sources:
        try:
            candidates.extend(
                search_wikimedia(
                    query=config.query,
                    limit=per_source_limit,
                    min_width=config.min_width,
                    min_height=config.min_height,
                    user_agent=config.user_agent,
                    timeout=config.request_timeout,
                )
            )
        except requests.RequestException as exc:
            print(f"[warn] Wikimedia search failed: {exc}")

    if "openverse" in config.sources:
        try:
            candidates.extend(
                search_openverse(
                    query=config.query,
                    limit=config.max_images - len(candidates) if len(candidates) < config.max_images else per_source_limit,
                    min_width=config.min_width,
                    min_height=config.min_height,
                    user_agent=config.user_agent,
                    timeout=config.request_timeout,
                )
            )
        except requests.RequestException as exc:
            print(f"[warn] Openverse search failed: {exc}")

    saved_count = 0
    skipped_count = 0
    headers = {"User-Agent": config.user_agent}

    with meta_path.open("a", encoding="utf-8") as meta_file:
        for cand in tqdm(candidates[: config.max_images], desc="Downloading images"):
            try:
                resp = requests.get(cand.url, headers=headers, timeout=config.request_timeout)
                resp.raise_for_status()
                raw_bytes = resp.content

                digest = hashlib.sha256(raw_bytes).hexdigest()
                if digest in seen_hashes:
                    skipped_count += 1
                    continue

                with Image.open(io.BytesIO(raw_bytes)) as img:
                    if img.width < config.min_width or img.height < config.min_height:
                        skipped_count += 1
                        continue
                    rgb_img = img.convert("RGB")
                    idx = start_idx + saved_count + 1
                    file_name = f"img_{idx:05d}.jpg"
                    rgb_img.save(out_dir / file_name, format="JPEG", quality=95)

                seen_hashes.add(digest)
                record = {
                    "file_name": file_name,
                    "text": cand.caption,
                    "source": cand.source,
                    "license": cand.license_name,
                    "url": cand.url,
                    "author": cand.author,
                    "sha256": digest,
                }
                meta_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                saved_count += 1
                time.sleep(0.15)  # polite rate limit
            except Exception:
                skipped_count += 1
                continue

    return {
        "query": config.query,
        "candidates_found": len(candidates),
        "saved": saved_count,
        "skipped": skipped_count,
        "output_dir": str(out_dir),
        "metadata_path": str(meta_path),
    }

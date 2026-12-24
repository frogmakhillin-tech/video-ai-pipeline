import io
import json
from pathlib import Path
from unittest.mock import patch, MagicMock

from PIL import Image

from src.config import CollectorConfig
from src.collector.downloader import collect_and_download
from src.collector.wikimedia import _clean_html


def _make_jpeg_bytes(width: int = 640, height: int = 640) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), color=(30, 120, 200))
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_clean_html():
    assert _clean_html("<p>Mountain <b>waterfall</b> &amp; forest</p>") == "Mountain waterfall & forest"
    assert _clean_html("") == ""


def test_collect_and_download_deduplicates_and_writes_metadata(tmp_path: Path):
    jpeg_bytes = _make_jpeg_bytes(600, 600)

    mock_wiki_response = MagicMock()
    mock_wiki_response.raise_for_status = MagicMock()
    mock_wiki_response.json.return_value = {
        "query": {
            "pages": {
                "1": {
                    "title": "File:Waterfall_1.jpg",
                    "imageinfo": [
                        {
                            "url": "https://example.org/img1.jpg",
                            "width": 600,
                            "height": 600,
                            "mime": "image/jpeg",
                            "extmetadata": {
                                "LicenseShortName": {"value": "CC0"},
                                "ImageDescription": {"value": "<p>Scenic waterfall</p>"},
                            },
                        }
                    ],
                },
                "2": {
                    "title": "File:Waterfall_dup.jpg",
                    "imageinfo": [
                        {
                            "url": "https://example.org/img2.jpg",
                            "width": 600,
                            "height": 600,
                            "mime": "image/jpeg",
                            "extmetadata": {"LicenseShortName": {"value": "CC0"}},
                        }
                    ],
                },
            }
        }
    }

    mock_img_response = MagicMock()
    mock_img_response.raise_for_status = MagicMock()
    mock_img_response.content = jpeg_bytes

    def fake_get(url, *args, **kwargs):
        if "commons.wikimedia.org" in url:
            return mock_wiki_response
        return mock_img_response

    cfg = CollectorConfig(
        query="waterfall",
        max_images=10,
        output_dir=tmp_path / "dataset",
        sources=("wikimedia",),
    )

    with patch("requests.get", side_effect=fake_get):
        stats = collect_and_download(cfg)

    assert stats["saved"] == 1
    assert stats["skipped"] == 1  # second image has identical bytes -> deduplicated

    meta_file = cfg.output_dir / "metadata.jsonl"
    assert meta_file.exists()
    lines = meta_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["file_name"] == "img_00001.jpg"
    assert record["text"] == "Scenic waterfall"
    assert record["license"] == "CC0"

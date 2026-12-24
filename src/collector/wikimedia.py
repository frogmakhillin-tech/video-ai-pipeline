import html
import re
from typing import Iterator
import requests

from .models import ImageCandidate

WIKIMEDIA_API_URL = "https://commons.wikimedia.org/w/api.php"
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _clean_html(text: str) -> str:
    if not text:
        return ""
    unescaped = html.unescape(text)
    cleaned = _HTML_TAG_RE.sub(" ", unescaped)
    return " ".join(cleaned.split()).strip()


def search_wikimedia(
    query: str,
    limit: int = 50,
    min_width: int = 512,
    min_height: int = 512,
    user_agent: str = "VideoAIPipeline/1.0",
    timeout: int = 20,
) -> Iterator[ImageCandidate]:
    """Search Wikimedia Commons for openly licensed images."""
    collected = 0
    gsroffset = 0
    headers = {"User-Agent": user_agent}

    while collected < limit:
        batch_size = min(50, limit - collected)
        params = {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrnamespace": 6,  # File: namespace
            "gsrsearch": f"filetype:bitmap {query}",
            "gsrlimit": batch_size,
            "gsroffset": gsroffset,
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata",
        }

        resp = requests.get(WIKIMEDIA_API_URL, params=params, headers=headers, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()

        pages = data.get("query", {}).get("pages", {})
        if not pages:
            break

        for page in pages.values():
            imageinfo_list = page.get("imageinfo", [])
            if not imageinfo_list:
                continue
            info = imageinfo_list[0]
            mime = info.get("mime", "")
            if mime not in ("image/jpeg", "image/png", "image/webp"):
                continue

            width = int(info.get("width", 0))
            height = int(info.get("height", 0))
            if width < min_width or height < min_height:
                continue

            url = info.get("url")
            if not url:
                continue

            extmeta = info.get("extmetadata", {})
            license_short = _clean_html(extmeta.get("LicenseShortName", {}).get("value", "unknown"))
            desc = _clean_html(extmeta.get("ImageDescription", {}).get("value", ""))
            author = _clean_html(extmeta.get("Artist", {}).get("value", ""))
            raw_title = page.get("title", "").replace("File:", "")
            title = re.sub(r"\.[a-zA-Z0-9]+$", "", raw_title).replace("_", " ").strip()

            caption = desc if desc and len(desc) <= 240 else title
            if not caption:
                caption = query

            yield ImageCandidate(
                url=url,
                title=title or query,
                caption=caption,
                source="wikimedia",
                license_name=license_short,
                width=width,
                height=height,
                author=author,
            )
            collected += 1
            if collected >= limit:
                break

        cont = data.get("continue", {})
        if "gsroffset" not in cont:
            break
        gsroffset = cont["gsroffset"]

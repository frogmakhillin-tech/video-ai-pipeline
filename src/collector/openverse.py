from typing import Iterator
import requests

from .models import ImageCandidate

OPENVERSE_API_URL = "https://api.openverse.org/v1/images/"


def search_openverse(
    query: str,
    limit: int = 50,
    min_width: int = 512,
    min_height: int = 512,
    licenses: str = "cc0,pdm,by,by-sa",
    user_agent: str = "VideoAIPipeline/1.0",
    timeout: int = 20,
) -> Iterator[ImageCandidate]:
    """Search Openverse for openly licensed images without requiring an API key."""
    collected = 0
    page = 1
    headers = {"User-Agent": user_agent}

    while collected < limit:
        page_size = min(20, limit - collected)
        params = {
            "q": query,
            "license": licenses,
            "page_size": page_size,
            "page": page,
            "mature": "false",
        }

        resp = requests.get(OPENVERSE_API_URL, params=params, headers=headers, timeout=timeout)
        if resp.status_code == 429:
            break
        resp.raise_for_status()
        data = resp.json()

        results = data.get("results", [])
        if not results:
            break

        for item in results:
            width = int(item.get("width") or 0)
            height = int(item.get("height") or 0)
            if width < min_width or height < min_height:
                continue

            url = item.get("url")
            if not url:
                continue

            title = (item.get("title") or "").strip()
            tags = [t.get("name", "") for t in item.get("tags", []) if isinstance(t, dict)]
            caption = title if title else ", ".join(tags[:6])
            if not caption:
                caption = query

            yield ImageCandidate(
                url=url,
                title=title or query,
                caption=caption[:240],
                source="openverse",
                license_name=str(item.get("license", "unknown")).upper(),
                width=width,
                height=height,
                author=(item.get("creator") or "").strip(),
            )
            collected += 1
            if collected >= limit:
                break

        if not data.get("next"):
            break
        page += 1

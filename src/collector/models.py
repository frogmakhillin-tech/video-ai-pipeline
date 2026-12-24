from dataclasses import dataclass


@dataclass
class ImageCandidate:
    """Represents a candidate image discovered from an open-source API."""
    url: str
    title: str
    caption: str
    source: str
    license_name: str
    width: int
    height: int
    author: str = ""

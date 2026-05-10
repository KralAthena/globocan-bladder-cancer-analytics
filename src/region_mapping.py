from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

try:
    import country_converter as coco
except ModuleNotFoundError:  # pragma: no cover
    coco = None

try:
    import pycountry
except ModuleNotFoundError:  # pragma: no cover
    pycountry = None

from src.utils import normalize_text

COUNTRY_ALIASES = {
    "UAE": "United Arab Emirates",
    "UK": "United Kingdom",
    "USA": "United States",
    "South Korea": "Korea, Republic of",
    "North Korea": "Korea, Democratic People's Republic of",
    "Russia": "Russian Federation",
    "Iran": "Iran, Islamic Republic of",
}


def normalize_country_name(country_name: str | None) -> str | None:
    clean = normalize_text(country_name)
    if not clean or clean.lower() in {"nan", "none", "null"}:
        return None
    return COUNTRY_ALIASES.get(clean, clean)


@lru_cache(maxsize=512)
def country_to_iso3(country_name: str | None) -> str | None:
    normalized = normalize_country_name(country_name)
    if not normalized or pycountry is None:
        return None
    try:
        return pycountry.countries.lookup(normalized).alpha_3
    except LookupError:
        return None


@dataclass(frozen=True)
class RegionMapper:
    fallback_region: str = "Unknown"

    def map_country_to_region(self, country_name: str) -> str:
        clean = normalize_country_name(country_name)
        if not clean:
            return self.fallback_region
        if coco is None:
            return self.fallback_region
        continent = coco.convert(names=clean, to="continent", not_found=None)
        continent_str = str(continent).strip()
        if not continent_str or continent_str.lower() in {"none", "not found"}:
            return self.fallback_region
        return continent_str

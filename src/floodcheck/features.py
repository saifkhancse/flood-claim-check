"""Named water features in a claim sentence, checked against OpenStreetMap waterways.

The claim tuple only keeps place, hazard and scenario, so a draft that says a town floods
from a river that does not run there still gets a "supported" verdict when the town is
exposed. This module catches that: every river, stream or canal named in the sentence is
looked up in the OSM waterway lines and labelled

  near     a line with that name passes within NEAR_M of the place footprint
  far      the name exists (in the area or elsewhere in Ireland) but not near the place
  unknown  no waterway with that name anywhere in Ireland

OSM data is ODbL. It is fetched into data/raw/waterways (git-ignored) and never shipped.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import geopandas as gpd
import requests
from shapely.geometry import LineString

from . import geo

DIR = geo.RAW / "waterways"
OVERPASS = "https://overpass-api.de/api/interpreter"
HEADERS = {"User-Agent": "flood-claim-check/0.1 (research prototype)"}
KINDS = "river|stream|canal"
NEAR_M = 2000  # a named river further than this from the place footprint is "far"
FETCH_BUFFER_M = 5000

_GENERIC = re.compile(r"\b(river|stream|canal|abhainn|an|the)\b")
_BRACKET = re.compile(r"\(.*?\)")
_STOP = r"(?!(?:The|A|An|This|That|Its|Local|Main|Nearby|Tidal|Upper|Lower|River|Stream|Canal)\b)"
_WORD = _STOP + r"[A-Z][a-z'\u2019]+(?:-[A-Z]?[a-z']+)?"
MENTION = re.compile(
    rf"\b(?:River|Abhainn)\s+(?:{_WORD})(?:\s+{_WORD})?"  # River Lee, River Glashaboy
    rf"|\b(?:{_WORD})(?:\s+{_WORD})?\s+(?:River|Stream|Canal)\b"  # Bandon River, Grand Canal
)


def key(name: str) -> str:
    """'River Lee (North Channel)', 'Lee River' and 'Lee' all map to 'lee'."""
    s = geo.norm(_BRACKET.sub(" ", name))
    return " ".join(_GENERIC.sub(" ", s).split())


def mentions(sentence: str) -> list[str]:
    out = []
    for m in MENTION.finditer(sentence or ""):
        text = m.group(0)
        k = key(text)
        if k and text not in out:
            out.append(text)
    return out


def _overpass(query: str, path: Path, retries: int = 4) -> Path:
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        r = requests.post(OVERPASS, data={"data": query}, headers=HEADERS, timeout=600)
        if r.status_code == 200:
            tmp = path.with_suffix(".part")
            tmp.write_bytes(r.content)
            json.loads(tmp.read_text(encoding="utf-8"))  # refuse to cache an error page
            tmp.replace(path)
            return path
        time.sleep(30 * (attempt + 1))
    raise RuntimeError(f"overpass failed with {r.status_code}")


def fetch(area: str) -> Path:
    g = gpd.GeoSeries([geo.area_geom(area, FETCH_BUFFER_M)], crs=geo.CRS).to_crs(4326)
    w, s, e, n = (round(v, 4) for v in g.total_bounds)
    q = (f'[out:json][timeout:300];way["waterway"~"^({KINDS})$"]["name"]'
         f"({s},{w},{n},{e});out tags geom;")
    return _overpass(q, DIR / f"osm_{area}.json")


def fetch_national() -> Path:
    q = ('[out:json][timeout:600];area["ISO3166-1"="IE"][admin_level=2]->.ie;'
         f'way["waterway"~"^({KINDS})$"]["name"](area.ie);out tags;')
    return _overpass(q, DIR / "osm_ie_names.json")


def _names(tags: dict) -> set[str]:
    raw = [tags.get(t, "") for t in ("name", "name:en", "name:ga", "alt_name", "official_name")]
    out = set()
    for r in raw:
        for part in r.split(";"):
            k = key(part)
            if k:
                out.add(k)
    return out


@lru_cache(maxsize=4)
def lines(area: str) -> gpd.GeoDataFrame:
    data = json.loads(fetch(area).read_text(encoding="utf-8"))
    rows = []
    for el in data["elements"]:
        pts = [(p["lon"], p["lat"]) for p in el.get("geometry", [])]
        if len(pts) < 2:
            continue
        for k in _names(el.get("tags", {})):
            rows.append({"key": k, "name": el["tags"].get("name"), "osm_id": el["id"],
                         "geometry": LineString(pts)})
    gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs=4326).to_crs(geo.CRS)
    return gdf[gdf.intersects(geo.area_geom(area, FETCH_BUFFER_M))].reset_index(drop=True)


@lru_cache(maxsize=1)
def national_keys() -> frozenset[str]:
    data = json.loads(fetch_national().read_text(encoding="utf-8"))
    return frozenset(k for el in data["elements"] for k in _names(el.get("tags", {})))


@dataclass
class FeatureCheck:
    mention: str
    key: str
    label: str  # near | far | unknown
    distance_m: float | None = None
    osm_name: str | None = None

    def to_dict(self) -> dict:
        return {"mention": self.mention, "key": self.key, "label": self.label,
                "distance_m": None if self.distance_m is None else round(self.distance_m),
                "osm_name": self.osm_name}


def check_feature(mention: str, place: geo.Place, area: str) -> FeatureCheck:
    k = key(mention)
    shape = place.footprint if place.footprint is not None else place.point
    found = lines(area)
    found = found[found.key == k]
    if shape is not None and len(found):
        d = found.distance(shape)
        i = d.idxmin()
        label = "near" if d[i] <= NEAR_M else "far"
        return FeatureCheck(mention, k, label, float(d[i]), found.loc[i, "name"])
    if k in national_keys():
        return FeatureCheck(mention, k, "far")
    return FeatureCheck(mention, k, "unknown")


def check_sentence(sentence: str, place_query: str, area: str) -> list[FeatureCheck]:
    names = mentions(sentence)
    if not names:
        return []
    place = geo.geocode(place_query, area)
    if place.status != "found":
        return []
    return [check_feature(n, place, area) for n in names]


def main(argv: list[str] | None = None) -> int:
    for area in geo.AREAS:
        print(area, len(lines(area)), "named waterway lines")
    print("national names", len(national_keys()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

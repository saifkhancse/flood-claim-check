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
import warnings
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
# Optional second source: EPA WFD river water bodies, cycle 3 (CC BY 4.0). The download link
# is emailed after a form at gis.epa.ie/GetData/Download; unzip it into data/raw/waterways/epa.
EPA_SHP = DIR / "epa" / "WFD_RiverWaterbodies_08042026" / "WFD_RiverWaterbodiesActive_Cycle3.shp"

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


def epa_key(name: str) -> str:
    """EPA water body names carry a segment code and sometimes a qualifier:
    "SILVER (KILCORMAC)_050" -> "silver"."""
    return key(re.sub(r"_\d+$", "", str(name or "")))


@lru_cache(maxsize=1)
def _epa_all() -> gpd.GeoDataFrame | None:
    if not EPA_SHP.exists():
        return None
    with warnings.catch_warnings():  # the file stores measured lines; the M values are not used
        warnings.simplefilter("ignore", UserWarning)
        gdf = gpd.read_file(EPA_SHP, columns=["EU_CD", "NAME"]).to_crs(geo.CRS)
    gdf["key"] = gdf.NAME.map(epa_key)
    return gdf[gdf.key != ""].reset_index(drop=True)


@lru_cache(maxsize=4)
def epa_lines(area: str) -> gpd.GeoDataFrame | None:
    gdf = _epa_all()
    if gdf is None:
        return None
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
    epa_label: str | None = None  # same rule on the EPA water bodies; None when not downloaded
    epa_distance_m: float | None = None
    epa_name: str | None = None

    def to_dict(self) -> dict:
        r = lambda d: None if d is None else round(d)  # noqa: E731
        return {"mention": self.mention, "key": self.key, "label": self.label,
                "distance_m": r(self.distance_m), "osm_name": self.osm_name,
                "epa_label": self.epa_label, "epa_distance_m": r(self.epa_distance_m),
                "epa_name": self.epa_name}


def _nearest_named(gdf: gpd.GeoDataFrame, k: str, shape, name_col: str):
    found = gdf[gdf.key == k]
    if shape is None or not len(found):
        return None
    d = found.distance(shape)
    i = d.idxmin()
    return ("near" if d[i] <= NEAR_M else "far"), float(d[i]), found.loc[i, name_col]


def _epa(k: str, shape, area: str) -> tuple[str | None, float | None, str | None]:
    local = epa_lines(area)
    if local is None:
        return None, None, None
    hit = _nearest_named(local, k, shape, "NAME")
    if hit:
        return hit
    return ("far" if k in set(_epa_all().key) else "unknown"), None, None


def check_feature(mention: str, place: geo.Place, area: str) -> FeatureCheck:
    k = key(mention)
    shape = place.footprint if place.footprint is not None else place.point
    epa = _epa(k, shape, area)
    hit = _nearest_named(lines(area), k, shape, "name")
    if hit:
        return FeatureCheck(mention, k, *hit, *epa)
    return FeatureCheck(mention, k, "far" if k in national_keys() else "unknown", None, None, *epa)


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
        epa = epa_lines(area)
        print(area, len(lines(area)), "named OSM waterway lines,",
              "EPA not downloaded" if epa is None else f"{len(epa)} EPA river water bodies")
    print("national names", len(national_keys()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

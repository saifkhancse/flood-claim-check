"""Study areas, flood layers and the gazetteer.

Everything is held in the Irish Grid (EPSG:29903), the native CRS of the OPW layers,
so the large flood polygons are never reprojected. Boundaries and gazetteer points are
reprojected into it once. Clipped copies per study area are cached in data/interim/.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyogrio
from shapely.geometry import Point

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
CRS = "EPSG:29903"
AREA_BUFFER_M = 2000  # flood polygons and places kept this far beyond the council boundary

AREAS = {
    "cork": {"council": "CORK COUNTY COUNCIL", "label": "Cork County"},
    "dublin": {"council": "DUBLIN CITY COUNCIL", "label": "Dublin City"},
}

# Extra councils for training a drafter against the checker (see reward.py). Split by council
# so training never touches the study areas: train councils share no border with Cork County,
# Dublin City or Limerick; dev councils pick training settings; limerick is a sealed external test.
RL_AREAS = {
    **{k: {"council": c, "label": l, "split": "train"} for k, c, l in [
        ("galway_county", "GALWAY COUNTY COUNCIL", "Galway County"),
        ("mayo", "MAYO COUNTY COUNCIL", "Mayo"),
        ("donegal", "DONEGAL COUNTY COUNCIL", "Donegal"),
        ("sligo", "SLIGO COUNTY COUNCIL", "Sligo"),
        ("wexford", "WEXFORD COUNTY COUNCIL", "Wexford"),
        ("louth", "LOUTH COUNTY COUNCIL", "Louth"),
        ("wicklow", "WICKLOW COUNTY COUNCIL", "Wicklow"),
        ("kilkenny", "KILKENNY COUNTY COUNCIL", "Kilkenny"),
        ("westmeath", "WESTMEATH COUNTY COUNCIL", "Westmeath"),
        ("offaly", "OFFALY COUNTY COUNCIL", "Offaly"),
    ]},
    "meath": {"council": "MEATH COUNTY COUNCIL", "label": "Meath", "split": "dev"},
    "kildare": {"council": "KILDARE COUNTY COUNCIL", "label": "Kildare", "split": "dev"},
    "limerick": {"council": "LIMERICK CITY AND COUNTY COUNCIL", "label": "Limerick City and County",
                 "split": "test"},
}
ALL_AREAS = {**AREAS, **RL_AREAS}

HAZARDS = {"river": "f", "coastal": "c"}
SCENARIOS = {"current": "c", "mrfs": "m", "hefs": "h"}
# OPW probability bands. River medium is 1% AEP, coastal medium is 0.5% AEP.
BANDS = {
    "river": {"high": "0010", "medium": "0100", "low": "1000"},
    "coastal": {"high": "0010", "medium": "0200", "low": "1000"},
}
BAND_AEP = {"high": "10%", "medium": {"river": "1%", "coastal": "0.5%"}, "low": "0.1%"}


def layer_key(hazard: str, scenario: str, band: str) -> str:
    return f"{HAZARDS[hazard]}_{SCENARIOS[scenario]}_{BANDS[hazard][band]}"


def layer_path(hazard: str, scenario: str, band: str) -> Path:
    stem = f"esds_floodmap_ext_{HAZARDS[hazard]}_{SCENARIOS[scenario]}"
    return RAW / "flood_layers" / stem / f"{stem}_{BANDS[hazard][band]}.shp"


def all_layers():
    for hazard in HAZARDS:
        for scenario in SCENARIOS:
            for band in BANDS[hazard]:
                yield hazard, scenario, band


# ---------------------------------------------------------------- study areas
@lru_cache(maxsize=None)
def study_area(area: str) -> gpd.GeoDataFrame:
    """Council boundary for one study area, dissolved to a single (multi)polygon."""
    cache = INTERIM / area / "boundary.gpkg"
    if cache.exists():
        return gpd.read_file(cache)
    council = ALL_AREAS[area]["council"]
    la = gpd.read_file(RAW / "boundaries" / "local_authorities_2024.geojson",
                       columns=["ENG_NAME_VALUE"],
                       where=f"ENG_NAME_VALUE = '{council}'")
    if la.empty:
        raise ValueError(f"no boundary for {council}")
    out = gpd.GeoDataFrame({"area": [area], "council": [council]},
                           geometry=[la.to_crs(CRS).geometry.union_all()], crs=CRS)
    cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_file(cache, driver="GPKG")
    return out


@lru_cache(maxsize=None)
def area_geom(area: str, buffer_m: float = 0):
    """Exact boundary, or (buffer_m > 0) a simplified boundary grown by buffer_m.

    The buffered version is only used to decide what to keep, so simplifying it by
    50 m first costs nothing in accuracy and makes clipping orders of magnitude faster.
    """
    g = study_area(area).geometry.iloc[0]
    if not buffer_m:
        return g
    return g.simplify(50).buffer(buffer_m).simplify(50)


def _keep(gdf: gpd.GeoDataFrame, geom) -> gpd.GeoDataFrame:
    idx = gdf.sindex.query(geom, predicate="intersects")
    return gdf.iloc[sorted(idx)]


# ---------------------------------------------------------------- flood layers
def _clip_to_area(path: Path, area: str) -> gpd.GeoDataFrame:
    clip = area_geom(area, AREA_BUFFER_M)
    gdf = pyogrio.read_dataframe(path, bbox=tuple(clip.bounds),
                                 columns=["UUID", "PROJ_NAME", "PROJ_TYPE"])
    gdf = gdf.set_crs(CRS, allow_override=True)
    gdf = _keep(gdf, clip).copy()
    gdf["geometry"] = gdf.geometry.make_valid()
    return gdf.reset_index(drop=True)


def build_area_cache(area: str, force: bool = False) -> Path:
    """Clip all 18 flood extents and the AFA coverage to one study area."""
    out = INTERIM / area / "flood.gpkg"
    if out.exists() and not force:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    for hazard, scenario, band in all_layers():
        gdf = _clip_to_area(layer_path(hazard, scenario, band), area)
        gdf.to_file(out, layer=layer_key(hazard, scenario, band), driver="GPKG")
    afa_path = next((RAW / "flood_layers").glob("cfram_area_for_further_assessment_boundaries/*.shp"))
    afa = pyogrio.read_dataframe(afa_path, columns=["NAME", "EU_APSFR", "RBD", "UOM"])
    afa = afa.set_crs(CRS, allow_override=True)
    afa = _keep(afa, area_geom(area, AREA_BUFFER_M)).reset_index(drop=True)
    afa.to_file(out, layer="afa", driver="GPKG")
    return out


@lru_cache(maxsize=None)
def flood_layer(area: str, hazard: str, scenario: str, band: str) -> gpd.GeoDataFrame:
    path = build_area_cache(area)
    gdf = gpd.read_file(path, layer=layer_key(hazard, scenario, band))
    gdf.sindex  # build once
    return gdf


@lru_cache(maxsize=None)
def afa_coverage(area: str) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(build_area_cache(area), layer="afa")
    gdf.sindex
    return gdf


# ---------------------------------------------------------------- gazetteer
GEONAMES_COLS = ("geonameid name asciiname alternatenames lat lon fclass fcode cc cc2 "
                 "a1 a2 a3 a4 population elevation dem tz modified").split()
# Feature codes that a planning text can sensibly name as a place.
PLACE_CODES = {"PPLC", "PPLA", "PPLA2", "PPLA3", "PPL", "PPLX", "PPLL", "PPLF", "PPLS",
               "LCTY", "AREA", "PRT", "HBR", "ISL", "PT", "CAPE", "PRK", "INDS", "BCH",
               "QUAY", "DCKY"}
# Rank used to break ties between same-name candidates (lower is preferred).
CODE_RANK = {"PPLC": 0, "PPLA": 1, "PPLA2": 2, "PPLA3": 3, "PPL": 4, "PPLX": 5, "LCTY": 6,
             "AREA": 7, "PRT": 8, "HBR": 8}
# Footprint radius by feature class when no polygon is available (metres).
RADIUS = {"PPLC": 3000, "PPLA": 2000, "PPLA2": 1500, "PPLA3": 1200, "PPL": 600,
          "PPLX": 500, "PPLL": 300, "LCTY": 400, "AREA": 500}
DEFAULT_RADIUS = 250


def norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    s = s.replace("&", " and ").replace("'", "")
    s = re.sub(r"\b(co|county|city|town|village|the)\b\.?", " ", s)
    s = re.sub(r"\bst\b\.?", "saint", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


@lru_cache(maxsize=1)
def _geonames() -> pd.DataFrame:
    df = pd.read_csv(RAW / "gazetteer" / "IE" / "IE.txt", sep="\t", names=GEONAMES_COLS,
                     dtype=str, keep_default_na=False, quoting=3, encoding="utf-8")
    return df[df.fcode.isin(PLACE_CODES)].copy()


@lru_cache(maxsize=1)
def national_names() -> frozenset[str]:
    """Every normalised place name in Ireland, to tell 'outside the area' from 'unknown'."""
    out = set()
    for row in _geonames().itertuples():
        for n in {row.name, row.asciiname, *filter(None, row.alternatenames.split(","))}:
            out.add(norm(n))
    out.discard("")
    return frozenset(out)


@lru_cache(maxsize=None)
def gazetteer(area: str) -> gpd.GeoDataFrame:
    cache = INTERIM / area / "gazetteer.gpkg"
    if cache.exists():
        return gpd.read_file(cache)
    df = _geonames()
    df["population"] = pd.to_numeric(df.population, errors="coerce").fillna(0).astype(int)
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.lon.astype(float), df.lat.astype(float)),
                           crs="EPSG:4326").to_crs(CRS)
    gdf = gdf.iloc[sorted(gdf.sindex.query(area_geom(area), predicate="contains"))].copy()
    gdf = gdf[["geonameid", "name", "asciiname", "alternatenames", "fclass", "fcode",
               "population", "geometry"]].reset_index(drop=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(cache, driver="GPKG")
    return gdf


ALT_COLS = "altid geonameid lang name preferred short colloquial historic from to".split()


@lru_cache(maxsize=1)
def language_names(langs: tuple[str, ...] = ("ga", "en")) -> dict[str, list[str]]:
    """geonameid -> alternate names tagged with one of the given languages."""
    df = pd.read_csv(RAW / "gazetteer" / "IE_alternatenames" / "IE.txt", sep="\t", names=ALT_COLS,
                     dtype=str, keep_default_na=False, quoting=3, encoding="utf-8")
    df = df[df.lang.isin(langs) & (df.historic != "1")]
    return df.groupby("geonameid").name.apply(lambda s: sorted(set(s))).to_dict()


_QUALIFIER = re.compile(
    r"\s*(,\s*(co\.?|county)\s+[a-z' -]+|,\s*(ireland|eire|cork|dublin)|\([^)]*\))\s*$", re.I)


def strip_qualifiers(query: str) -> str:
    """'Carrigaline, Co. Cork' -> 'Carrigaline'; 'Ringsend (Dublin 4)' -> 'Ringsend'."""
    prev = None
    q = query.strip()
    while prev != q:
        prev, q = q, _QUALIFIER.sub("", q).strip()
    return q or query


@lru_cache(maxsize=None)
def name_index(area: str) -> dict[str, list[int]]:
    """Normalised name (primary, ascii and alternates) -> gazetteer row ids."""
    idx: dict[str, set[int]] = {}
    for i, row in gazetteer(area).iterrows():
        names = {row["name"], row["asciiname"], *filter(None, row["alternatenames"].split(","))}
        for n in names:
            k = norm(n)
            if k:
                idx.setdefault(k, set()).add(i)
    return {k: sorted(v) for k, v in idx.items()}


@lru_cache(maxsize=None)
def urban_areas(area: str) -> gpd.GeoDataFrame:
    """CSO 2022 urban area polygons inside the study area (used as place footprints)."""
    cache = INTERIM / area / "urban_areas.gpkg"
    if cache.exists():
        return gpd.read_file(cache)
    ua = gpd.read_file(RAW / "boundaries" / "cso_urban_areas_2022.geojson",
                       columns=["URBAN_AREA_CODE", "URBAN_AREA_NAME", "COUNTY"]).to_crs(CRS)
    ua = _keep(ua, area_geom(area)).copy()
    ua["key"] = ua.URBAN_AREA_NAME.map(norm)
    ua = ua.reset_index(drop=True)
    ua.to_file(cache, driver="GPKG")
    return ua


# ---------------------------------------------------------------- geocoding
@dataclass
class Place:
    query: str
    status: str  # found | not_found | outside_area | ambiguous
    name: str | None = None
    geonameid: str | None = None
    fcode: str | None = None
    point: Point | None = None
    footprint: object = None  # shapely geometry in CRS
    footprint_kind: str | None = None  # urban_area | buffer
    candidates: int = 0


AMBIGUITY_M = 3000  # same-name candidates further apart than this make a place ambiguous


def geocode(query: str, area: str, mode: str = "footprint") -> Place:
    """Resolve a place name inside one study area.

    mode="point" keeps the gazetteer point; mode="footprint" uses the CSO urban area
    polygon when the name matches one (except the single huge Dublin urban area),
    otherwise a buffer whose radius depends on the feature class.
    """
    key = norm(strip_qualifiers(query))
    gaz = gazetteer(area)
    ids = name_index(area).get(key, [])
    if not ids:
        return Place(query, "outside_area" if key in national_names() else "not_found")
    cand = gaz.loc[ids].copy()
    cand["rank"] = cand.fcode.map(CODE_RANK).fillna(9)
    cand = cand.sort_values(["rank", "population"], ascending=[True, False])
    top = cand.iloc[0]
    same_rank = cand[cand["rank"] == top["rank"]]
    if len(same_rank) > 1 and same_rank.distance(top.geometry).max() > AMBIGUITY_M:
        # a clearly bigger place (10x population) wins, otherwise give up
        pops = same_rank.population.sort_values(ascending=False).tolist()
        if not (pops[0] > 0 and pops[0] >= 10 * max(pops[1], 1)):
            return Place(query, "ambiguous", candidates=len(cand))
    place = Place(query, "found", top["name"], top["geonameid"], top["fcode"], top.geometry,
                  candidates=len(cand))
    if mode == "point":
        place.footprint, place.footprint_kind = top.geometry, "point"
        return place
    ua = urban_areas(area)
    keys = {key, norm(top["name"]), norm(top["asciiname"])}  # match on the resolved place
    hit = ua[ua.key.isin(keys) & (ua.area < 5e7) & ua.contains(top.geometry)]
    if len(hit):
        place.footprint = hit.geometry.iloc[0].intersection(area_geom(area, AREA_BUFFER_M))
        place.footprint_kind = "urban_area"
    else:
        place.footprint = top.geometry.buffer(RADIUS.get(top["fcode"], DEFAULT_RADIUS))
        place.footprint_kind = "buffer"
    return place

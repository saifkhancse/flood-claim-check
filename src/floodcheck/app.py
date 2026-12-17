"""Local map pages for checking a claim by hand and browsing checked drafts.

    python -m floodcheck.app check "Bandon" --area cork --hazard river --scenario current --band medium \
        --sentence "The Bandon River floods the town centre."
    python -m floodcheck.app explore --eval main

Each command writes a self-contained HTML page under outputs/app/ and prints its path; open
it in a browser. The flood extents are drawn from your own download of the OPW maps
(floodcheck.download), so the pages stay on your machine: the OPW licence (CC BY-NC-ND)
does not allow passing derived copies on.
"""
from __future__ import annotations

import argparse
import html
import json
from collections import Counter, defaultdict
from pathlib import Path

from . import geo
from .checker import UNMAPPED_HAZARDS, Claim, check
from .features import check_sentence

OUT = geo.ROOT / "outputs" / "app"
VIEW_M = 2500
SIMPLIFY_M = 5
COLOURS = {("river", "high"): "#08306b", ("river", "medium"): "#2171b5", ("river", "low"): "#9ecae1",
           ("coastal", "high"): "#00441b", ("coastal", "medium"): "#238b45", ("coastal", "low"): "#a1d99b"}
VERDICT_COLOURS = {"supported": "#1a9850", "contradicted": "#d73027", "unverifiable": "#878787"}
ATTRIBUTION = "Flood extents © OPW (CFRAM), boundaries © Tailte Éireann, waterways © OpenStreetMap contributors"


def _to_wgs(gdf):
    return gdf.to_crs(4326)


def _add_layer(m, gdf, name: str, colour: str, show: bool = True, opacity: float = 0.5):
    import folium
    if gdf is None or gdf.empty:
        return
    g = gdf[["geometry"]].copy()
    g["geometry"] = g.geometry.simplify(SIMPLIFY_M)
    folium.GeoJson(_to_wgs(g).to_json(), name=name, show=show,
                   style_function=lambda _, c=colour, o=opacity: {"color": c, "weight": 0, "fillColor": c,
                                                                    "fillOpacity": o}).add_to(m)


def check_page(claim: Claim, area: str, sentence: str = "") -> Path:
    import folium
    import geopandas as gpd
    from shapely.geometry import box

    v = check(claim, area)
    place = geo.geocode(claim.place, area)
    feats = check_sentence(sentence, claim.place, area) if sentence else []
    if place.status == "found":
        view = box(*place.footprint.buffer(VIEW_M).bounds)
        centre = gpd.GeoSeries([place.point], crs=geo.CRS).to_crs(4326).iloc[0]
        m = folium.Map(location=[centre.y, centre.x], zoom_start=14, tiles="OpenStreetMap",
                       attr=ATTRIBUTION)
        afa = geo.afa_coverage(area)
        afa = afa[afa.intersects(view)].clip(view)
        if len(afa):
            folium.GeoJson(_to_wgs(afa[["geometry"]]).to_json(), name="detailed map coverage",
                           style_function=lambda _: {"color": "#555", "weight": 2, "dashArray": "6 4",
                                                     "fillOpacity": 0}).add_to(m)
        if claim.hazard not in UNMAPPED_HAZARDS:
            for h, s, b in claim.layers():
                layer = geo.flood_layer(area, h, s, b)
                layer = layer.iloc[sorted(layer.sindex.query(view, predicate="intersects"))].clip(view)
                _add_layer(m, layer, f"{h} {s} {b}", COLOURS[(h, b)], show=(b != "low"))
        fp = gpd.GeoDataFrame(geometry=[place.footprint], crs=geo.CRS)
        folium.GeoJson(_to_wgs(fp).to_json(), name=f"{place.name} footprint",
                       style_function=lambda _: {"color": "#d7301f", "weight": 3, "fillOpacity": 0}).add_to(m)
        folium.Marker([centre.y, centre.x], tooltip=place.name,
                      icon=folium.Icon(color={"supported": "green", "contradicted": "red"}.get(v.label, "gray"))).add_to(m)
        folium.LayerControl(collapsed=False).add_to(m)
    else:
        m = folium.Map(location=[53.4, -7.9], zoom_start=7, attr=ATTRIBUTION)
    rows = [("claim", f"{claim.place}: {claim.relation}, hazard {claim.hazard}, scenario {claim.scenario}, band {claim.band}"),
            ("verdict", f"<b style='color:{VERDICT_COLOURS[v.label]}'>{v.label}</b>"),
            ("reason", v.reason), ("located as", f"{v.place_name or '-'} ({v.footprint_kind or v.place_status})"),
            ("map coverage", f"{v.coverage:.0%} of the footprint"),
            ("exposed layers", ", ".join(v.exposed_layers) or "none"),
            ("nearest extent", "-" if v.nearest_extent_m is None else f"{v.nearest_extent_m:.0f} m")]
    if sentence:
        rows.insert(0, ("sentence", html.escape(sentence)))
    for f in feats:
        rows.append((f"named river: {html.escape(f.mention)}",
                     f"{f.label} (OSM {'-' if f.distance_m is None else f'{f.distance_m:.0f} m'})"
                     + (f", EPA {f.epa_label}" if f.epa_label else "")))
    panel = "<table style='font:13px sans-serif'>" + "".join(
        f"<tr><td style='padding:2px 8px;color:#555'>{k}</td><td>{val}</td></tr>" for k, val in rows) + "</table>"
    m.get_root().html.add_child(folium.Element(
        "<div style='position:fixed;bottom:12px;left:12px;z-index:9999;background:white;padding:8px;"
        f"border:1px solid #999;max-width:520px'>{panel}</div>"))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"check-{geo.norm(claim.place).replace(' ', '_')}.html"
    m.save(path)
    return path


def explore_page(name: str) -> Path:
    """Every target place of an eval on one map, coloured by its share of contradicted
    claims, with the claims and verdicts in the popup."""
    import folium
    import geopandas as gpd

    from .report import EVAL
    claims = [json.loads(line) for line in (EVAL / name / "claims.jsonl").open(encoding="utf-8")]
    by_place = defaultdict(list)
    for c in claims:
        if c.get("status") == "ok":
            by_place[(c["area"], c["target"])].append(c)
    m = folium.Map(location=[52.6, -7.6], zoom_start=7, attr=ATTRIBUTION)
    groups = {a: folium.FeatureGroup(name=geo.AREAS[a]["label"]).add_to(m) for a in geo.AREAS}
    for (area, target), cs in sorted(by_place.items()):
        place = geo.geocode(target, area)
        if place.status != "found":
            continue
        pt = gpd.GeoSeries([place.point], crs=geo.CRS).to_crs(4326).iloc[0]
        n = Counter(c["verdict"] for c in cs)
        share = n["contradicted"] / len(cs)
        colour = "#d73027" if share >= 0.3 else "#fc8d59" if share >= 0.1 else "#1a9850"
        lines = "".join(
            f"<li><span style='color:{VERDICT_COLOURS[c['verdict']]}'>{c['verdict']}</span> "
            f"[{c['condition']}, {c['draft_model']}] {html.escape(c['sentence'][:160])}</li>" for c in cs[:40])
        popup = (f"<b>{html.escape(target)}</b><br>{len(cs)} claims: {n['supported']} supported, "
                 f"{n['contradicted']} contradicted, {n['unverifiable']} unverifiable<ul style='padding-left:16px'>"
                 f"{lines}</ul>")
        folium.CircleMarker([pt.y, pt.x], radius=5 + min(len(cs), 60) ** 0.5, color=colour, fill=True,
                            fill_opacity=0.8, tooltip=f"{target}: {share:.0%} contradicted",
                            popup=folium.Popup(popup, max_width=520)).add_to(groups[area])
    folium.LayerControl(collapsed=False).add_to(m)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"explore-{name}.html"
    m.save(path)
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="one claim on a map")
    c.add_argument("place")
    c.add_argument("--area", choices=sorted(geo.AREAS), required=True)
    c.add_argument("--relation", default="at_risk")
    c.add_argument("--hazard", default="any")
    c.add_argument("--scenario", default="any")
    c.add_argument("--band", default="any")
    c.add_argument("--sentence", default="", help="optional sentence, for the named-river check")
    e = sub.add_parser("explore", help="all checked claims of an eval on one map")
    e.add_argument("--eval", default="main")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        path = check_page(Claim(a.place, a.relation, a.hazard, a.scenario, a.band), a.area, a.sentence)
    else:
        path = explore_page(a.eval)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

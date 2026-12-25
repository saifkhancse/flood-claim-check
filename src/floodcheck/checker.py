"""Geometric checker: test one place claim against the OPW flood extents.

A claim is a tuple (place, hazard, relation, scenario, band). Unspecified parts are
"any", which widens the evidence used: a claim that a place is at risk is supported if
ANY matching layer touches it, and contradicted only if none does while the place lies
inside mapped (AFA) coverage. Outside coverage the checker never guesses: the verdict is
unverifiable, because "not on the map" is not the same as "safe". The same holds inside
coverage when the layer a claim needs was never published for that town (some assessment
areas have a present-day extent but no high-end future one): see missing_layers().
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import lru_cache

from . import geo

RELATIONS = ("at_risk", "not_at_risk")
# Hazards a plan may name that the OPW CFRAM extents do not map. Claims about them are
# always unverifiable here; "any" covers river and coastal only.
UNMAPPED_HAZARDS = ("pluvial", "groundwater")
MIN_OVERLAP_M2 = 500.0  # polygon footprints: overlaps smaller than this are slivers
MIN_COVERAGE = 0.5  # share of a footprint inside AFA coverage needed to call it mapped


@dataclass
class Claim:
    place: str
    relation: str = "at_risk"
    hazard: str = "any"  # river | coastal | pluvial | groundwater | any
    scenario: str = "any"  # current | mrfs | hefs | any
    band: str = "any"  # high | medium | low | any

    def __post_init__(self):
        if self.relation not in RELATIONS:
            raise ValueError(f"relation {self.relation!r}")
        if self.hazard not in (*geo.HAZARDS, *UNMAPPED_HAZARDS, "any"):
            raise ValueError(f"hazard {self.hazard!r}")
        if self.scenario not in (*geo.SCENARIOS, "any"):
            raise ValueError(f"scenario {self.scenario!r}")
        if self.band not in ("high", "medium", "low", "any"):
            raise ValueError(f"band {self.band!r}")

    def layers(self):
        hazards = geo.HAZARDS if self.hazard == "any" else [self.hazard]
        scenarios = geo.SCENARIOS if self.scenario == "any" else [self.scenario]
        bands = ("high", "medium", "low") if self.band == "any" else [self.band]
        return [(h, s, b) for h in hazards for s in scenarios for b in bands]


@dataclass
class Verdict:
    label: str  # supported | contradicted | unverifiable
    reason: str
    place_status: str
    place_name: str | None = None
    fcode: str | None = None
    footprint_kind: str | None = None
    coverage: float = 0.0
    afa: list[str] = field(default_factory=list)
    exposed_layers: list[str] = field(default_factory=list)
    max_overlap_m2: float = 0.0
    max_overlap_frac: float = 0.0
    nearest_extent_m: float | None = None

    def to_dict(self):
        return asdict(self)


def _coverage(fp, area: str) -> tuple[float, list[str]]:
    afa = geo.afa_coverage(area)
    hit = afa.iloc[sorted(afa.sindex.query(fp, predicate="intersects"))]
    if hit.empty:
        return 0.0, []
    names = sorted(hit.NAME.astype(str).unique())
    if fp.geom_type == "Point":
        return (1.0 if hit.contains(fp).any() else 0.0), names
    inside = hit.geometry.union_all().intersection(fp).area
    return float(inside / fp.area), names


SCENARIO_ORDER = tuple(geo.SCENARIOS)  # mildest first
BAND_ORDER = ("high", "medium", "low")


def _milder_or_same(a, b) -> bool:
    """Layer a floods no more land than layer b: same hazard, no worse scenario, no rarer band."""
    return (a[0] == b[0] and SCENARIO_ORDER.index(a[1]) <= SCENARIO_ORDER.index(b[1])
            and BAND_ORDER.index(a[2]) <= BAND_ORDER.index(b[2]))


@lru_cache(maxsize=None)
def missing_layers(area: str) -> dict[int, tuple[frozenset, frozenset]]:
    """Per assessment area (row of afa_coverage): (layers not published there, layers present).
    A layer counts as missing when it has no polygon in the area although a milder one does,
    since more severe floods cannot leave the whole town dry. Only areas with a gap are listed."""
    afa = geo.afa_coverage(area)
    keys = [(h, s, b) for h in geo.HAZARDS for s in geo.SCENARIOS for b in BAND_ORDER]
    out = {}
    for i, g in enumerate(afa.geometry):
        present = frozenset(k for k in keys if len(
            geo.flood_layer(area, *k).sindex.query(g, predicate="intersects")))
        missing = frozenset(k for k in keys if k not in present
                            and any(_milder_or_same(p, k) for p in present))
        if missing:
            out[i] = (missing, present)
    return out


def unknown_layers(fp, area: str) -> set[tuple[str, str, str]]:
    """Layers that say nothing about this footprint: missing in an assessment area it meets,
    and not settled by a more severe layer that is present there and leaves the place dry."""
    gaps = missing_layers(area)
    if not gaps:
        return set()
    out = set()
    for i in geo.afa_coverage(area).sindex.query(fp, predicate="intersects"):
        missing, present = gaps.get(int(i), (frozenset(), frozenset()))
        for m in missing - out:
            harsher = [p for p in present if _milder_or_same(m, p)]
            if not any(not _overlap(fp, geo.flood_layer(area, *p))[2] for p in harsher):
                out.add(m)
    return out


def _overlap(fp, layer) -> tuple[float, float, bool]:
    idx = layer.sindex.query(fp, predicate="intersects")
    if len(idx) == 0:
        return 0.0, 0.0, False
    if fp.geom_type == "Point":
        return 0.0, 0.0, True
    ov = layer.geometry.iloc[idx].intersection(fp).area.sum()
    return float(ov), float(ov / fp.area), ov >= MIN_OVERLAP_M2


def _nearest(fp, layers) -> float | None:
    best = None
    for layer in layers:
        if layer.empty:
            continue
        _, dist = layer.sindex.nearest(fp, return_distance=True, return_all=False)
        d = float(dist[0])
        best = d if best is None else min(best, d)
    return best


def check(claim: Claim, area: str, mode: str = "footprint") -> Verdict:
    if claim.hazard in UNMAPPED_HAZARDS:
        return Verdict("unverifiable", "hazard_not_mapped", "not_checked")
    place = geo.geocode(claim.place, area, mode=mode)
    if place.status != "found":
        return Verdict("unverifiable", f"place_{place.status}", place.status)
    fp = place.footprint
    cov, afa_names = _coverage(fp, area)
    v = Verdict("unverifiable", "", "found", place.name, place.fcode, place.footprint_kind,
                round(cov, 3), afa_names)
    layers = []
    for h, s, b in claim.layers():
        layer = geo.flood_layer(area, h, s, b)
        layers.append(layer)
        m2, frac, exposed = _overlap(fp, layer)
        v.max_overlap_m2 = max(v.max_overlap_m2, round(m2, 1))
        v.max_overlap_frac = max(v.max_overlap_frac, round(frac, 4))
        if exposed:
            v.exposed_layers.append(geo.layer_key(h, s, b))
    exposed = bool(v.exposed_layers)
    covered = cov >= MIN_COVERAGE
    if not exposed:
        v.nearest_extent_m = None if (n := _nearest(fp, layers)) is None else round(n, 1)
        if covered and unknown_layers(fp, area) & set(claim.layers()):
            v.reason = "scenario_not_mapped"
            return v
    if claim.relation == "at_risk":
        if exposed:
            v.label, v.reason = "supported", "footprint meets a matching flood extent"
        elif covered:
            v.label, v.reason = "contradicted", "mapped area, no matching flood extent"
        else:
            v.reason = "no_coverage"
    else:
        if exposed:
            v.label, v.reason = "contradicted", "footprint meets a matching flood extent"
        elif covered:
            v.label, v.reason = "supported", "mapped area, no matching flood extent"
        else:
            v.reason = "no_coverage"
    return v

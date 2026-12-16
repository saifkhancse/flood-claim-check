import pytest

from floodcheck import geo
from floodcheck.checker import Claim, check

HAVE_DATA = (geo.RAW / "flood_layers" / "esds_floodmap_ext_f_c").exists() and \
            (geo.RAW / "boundaries" / "local_authorities_2024.geojson").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="run python -m floodcheck.download first")


def test_claim_validation():
    with pytest.raises(ValueError):
        Claim("X", relation="maybe")
    with pytest.raises(ValueError):
        Claim("X", hazard="tsunami")
    with pytest.raises(ValueError):
        Claim("X", scenario="2100")


def test_claim_layer_expansion():
    assert len(Claim("X").layers()) == 18
    assert Claim("X", hazard="river", scenario="current", band="medium").layers() == \
        [("river", "current", "medium")]
    assert geo.layer_key("coastal", "mrfs", "medium") == "c_m_0200"
    assert geo.layer_key("river", "hefs", "low") == "f_h_1000"


def test_norm():
    assert geo.norm("Co. Cork") == "cork"
    assert geo.norm("Dolphin's Barn") == "dolphins barn"
    assert geo.norm("St. Anne's Park") == "saint annes park"
    assert geo.norm("Baile Átha Cliath") == "baile atha cliath"


def test_unmapped_hazard_is_unverifiable():
    v = check(Claim("Anywhere", hazard="pluvial"), "cork")
    assert (v.label, v.reason) == ("unverifiable", "hazard_not_mapped")


@needs_data
@pytest.mark.parametrize("area,place,hazard", [
    ("cork", "Skibbereen", "river"), ("cork", "Mallow", "river"),
    ("cork", "Youghal", "coastal"), ("dublin", "Ringsend", "coastal"),
])
def test_known_flood_places_supported(area, place, hazard):
    v = check(Claim(place, "at_risk", hazard, "current"), area)
    assert v.label == "supported", v
    v = check(Claim(place, "not_at_risk", hazard, "current"), area)
    assert v.label == "contradicted", v


@needs_data
def test_no_coverage_is_never_safe():
    v = check(Claim("Mitchelstown", "not_at_risk", "river", "current"), "cork")
    assert (v.label, v.reason) == ("unverifiable", "no_coverage")


@needs_data
def test_place_moved_to_city_is_outside_county():
    v = check(Claim("Glanmire"), "cork")
    assert (v.label, v.reason) == ("unverifiable", "place_outside_area")


@needs_data
def test_unknown_place():
    v = check(Claim("Xyzzyville"), "dublin")
    assert v.reason == "place_not_found"


@needs_data
def test_high_ground_contradicted_in_mapped_city():
    v = check(Claim("Cabra", "at_risk", "river", "current"), "dublin")
    assert v.label == "contradicted" and v.coverage == 1.0

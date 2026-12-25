import pytest

from floodcheck import bench, geo
from test_checker import needs_data  # noqa: E402


def test_qualifiers_stripped():
    assert geo.strip_qualifiers("Carrigaline, Co. Cork") == "Carrigaline"
    assert geo.strip_qualifiers("Cobh, County Cork, Ireland") == "Cobh"
    assert geo.strip_qualifiers("Ringsend (Dublin 4)") == "Ringsend"
    assert geo.strip_qualifiers("Passage West") == "Passage West"


@pytest.fixture(scope="module")
def cork_items():
    return bench.build("cork")


@needs_data
def test_deterministic(cork_items):
    again = bench.build("cork")
    assert [i.text for i in again] == [i.text for i in cork_items]


@needs_data
def test_perturbation_labels(cork_items):
    by_id = {i.id: i for i in cork_items}
    flip = {"supported": "contradicted", "contradicted": "supported"}
    kinds = set()
    for it in cork_items:
        kinds.add(it.kind)
        if it.source and it.source not in by_id:
            continue  # its base item was dropped because the maps cannot settle it
        if it.kind in ("relation", "scenario", "hazard", "place"):
            assert it.gold == flip[by_id[it.source].gold], it
        elif it.kind == "alias":
            assert it.gold == by_id[it.source].gold
            assert it.geonameid == by_id[it.source].geonameid
        elif it.kind == "uncovered":
            assert it.gold == "unverifiable"
    assert {"base", "relation", "place", "alias"} <= kinds


@needs_data
def test_perturbations_change_the_tuple(cork_items):
    by_id = {i.id: i for i in cork_items}
    for it in cork_items:
        if it.source not in by_id:
            continue
        src = by_id[it.source]
        changed = {"relation": it.relation != src.relation, "scenario": it.scenario != src.scenario,
                   "hazard": it.hazard != src.hazard, "place": it.geonameid != src.geonameid,
                   "alias": it.place != src.place}[it.kind]
        assert changed, it


@needs_data
def test_no_item_rests_on_a_missing_layer(cork_items):
    """Bandon has no future river extents, so no future river item may be about it."""
    assert not [i for i in cork_items if i.place == "Bandon" and i.hazard == "river"
                and i.scenario in ("mrfs", "hefs")]
    assert any(i.place != "Bandon" and i.scenario == "hefs" for i in cork_items)

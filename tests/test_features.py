import pytest

from floodcheck import features as F

needs_osm = pytest.mark.skipif(
    not (F.DIR / "osm_cork.json").exists() or not (F.DIR / "osm_ie_names.json").exists(),
    reason="OSM waterways not downloaded (python -m floodcheck.features)")


def test_key_drops_generic_words_and_brackets():
    assert F.key("River Lee (North Channel)") == "lee"
    assert F.key("Lee River") == F.key("River Lee") == F.key("Lee") == "lee"
    assert F.key("Abhainn na Life") == "na life"


def test_mentions_both_word_orders():
    assert F.mentions("Bandon floods from the Bandon River and River Bridewell.") == [
        "Bandon River", "River Bridewell"]


def test_mentions_skip_articles_and_lowercase_rivers():
    assert F.mentions("The River Dee and River Deerpark threaten Mallow.") == [
        "River Dee", "River Deerpark"]
    assert F.mentions("The Tolka River floods.") == ["Tolka River"]
    assert F.mentions("Flooding along the river in Clonakilty.") == []


@needs_osm
@pytest.mark.parametrize("sentence, place, area, expect", [
    ("Bantry floods from the River Bandon.", "Bantry", "cork", ["far"]),
    ("Bantry floods from the Mealagh River.", "Bantry", "cork", ["near"]),
    ("Bandon floods from the Bandon River.", "Bandon", "cork", ["near"]),
    ("Mallow is at risk from the River Deerpark.", "Mallow", "cork", ["unknown"]),
    ("The River Dodder puts Ballsbridge at risk.", "Ballsbridge", "dublin", ["near"]),
])
def test_check_sentence(sentence, place, area, expect):
    assert [c.label for c in F.check_sentence(sentence, place, area)] == expect


def test_epa_key_drops_segment_code_and_qualifier():
    assert F.epa_key("SILVER (KILCORMAC)_050") == "silver"
    assert F.epa_key("BALLYBOY STREAM_010") == "ballyboy"
    assert F.epa_key("TOLKA_060") == "tolka"


@pytest.mark.skipif(not F.EPA_SHP.exists(), reason="EPA water bodies not downloaded")
@needs_osm
def test_epa_agrees_on_known_cases():
    far = F.check_sentence("Flooding from the River Bandon affects Bantry.", "Bantry", "cork")[0]
    near = F.check_sentence("The Bandon River floods Bandon.", "Bandon", "cork")[0]
    assert (far.epa_label, near.epa_label) == ("far", "near")
    assert near.epa_name.startswith("BANDON")

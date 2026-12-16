import io
import json
import zipfile

import pytest

from floodcheck import download


def test_sources_flatten_and_have_licences():
    src = download.load_sources()
    assert {"river_current", "coastal_hefs", "afa_boundaries", "geonames_ie",
            "cork_county_cap", "dublin_city_cap"} <= set(src)
    for name, meta in src.items():
        assert meta["url"].startswith("https://"), name
        assert meta["licence"], name
        assert not meta["group"].startswith("_")


def test_duplicate_names_rejected(tmp_path):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"a": {"x": {"url": "https://a", "licence": "l"}},
                             "b": {"x": {"url": "https://b", "licence": "l"}}}))
    with pytest.raises(ValueError):
        download.load_sources(p)


def _zip(*names):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for n in names:
            z.writestr(n, "x")
    buf.seek(0)
    return zipfile.ZipFile(buf)


@pytest.mark.parametrize("bad", ["../evil.txt", "/abs.txt", "a/../../b.txt", "C:/x.txt"])
def test_unsafe_zip_members_rejected(bad):
    with pytest.raises(ValueError):
        download.safe_members(_zip("ok.txt", bad))


def test_safe_zip_members_pass():
    assert download.safe_members(_zip("a/b.shp", "c.txt")) == ["a/b.shp", "c.txt"]

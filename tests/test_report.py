import json
import math

from floodcheck import evaluate as E
from floodcheck import report as R


def test_summary_and_json_from_synthetic_scores():
    items = [{"id": f"i{k}", "gold": "supported", "area": "cork" if k < 2 else "dublin", "kind": "base"}
             for k in range(4)]
    b = E.bench_eval(items, {"checker": {i["id"]: "supported" for i in items}, "s0": {}})
    d = E.draft_eval([{"condition": "c0", "cited": [], "shown": [], "claims": []}])
    text = R.summary(b, d)
    assert "| checker | 4 | 0 | 1.000" in text and "consistency check" in text
    assert "| s0 | 4 | 4 |" in text and "citation_precision | n/a" in text
    dumped = json.dumps(R._jsonable(d))  # NaN would make invalid JSON
    assert "NaN" not in dumped and math.isnan(d["c0"]["grounded"][0])

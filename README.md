# flood-claim-check

Checking what language models say about places against the official flood maps.

When a language model drafts local flood adaptation actions from a council climate action plan,
it makes claims about places: *Bandon is exposed to river flooding*, *Ringsend faces coastal
flooding under future sea levels*. This project asks how often those claims agree with the
national flood maps, and whether an external map-based checker catches errors that the model
cannot catch in its own output. The study areas are Cork County and Dublin City.

Work in progress.

## What is here so far

| Module | Does |
|---|---|
| `floodcheck.download` | Fetches every input listed in `config/sources.json`, with resume, retries and a sha256 manifest |
| `floodcheck.geo` | Study area boundaries, flood extents clipped per area, GeoNames gazetteer, geocoding to a point or a footprint |
| `floodcheck.checker` | Tests one claim `(place, relation, hazard, scenario, band)` against the flood extents and returns supported, contradicted or unverifiable, with the evidence |
| `floodcheck.bench` | Builds a benchmark of claim sentences with exact labels from the maps: true claims plus controlled perturbations (relation, place, scenario and hazard swaps, Irish and county-qualified name variants, unmapped places) |
| `floodcheck.plans` | Splits each council climate action plan into page-anchored passages and retrieves them with BM25 |
| `floodcheck.draft` | Builds the model requests: drafting under three conditions (C0 no plan text, C1 plan passages with page citations, C2 passages plus a flood map lookup), claim extraction, and self-verification baselines with and without plan passages. Prompts are frozen in `prompts/` and hashed into every request |
| `floodcheck.kaggle_job` | Packs a request file into a self-contained Kaggle GPU job (vLLM, open-weight model, two T4s): drafts sampled with three fixed seeds, extraction and self-checks greedy |
| `floodcheck.parse` | Reads outputs back: JSON recovery with every repair logged, field normalisation, a check that each extracted sentence really occurs in the draft, map verdicts per claim, page citations |
| `floodcheck.features` | Checks every river, stream or canal named in a claim sentence against OpenStreetMap waterways: near the place (within 2 km), far from it, or not a waterway anywhere in Ireland. Catches drafts that blame the right town on the wrong river, which the claim tuple alone cannot see. When the EPA river water bodies are downloaded, the same rule runs on them too and the scores report how often the two sources agree |
| `floodcheck.evaluate` | Scoring: accuracy, macro-F1 and per-label precision and recall against map gold labels, exact McNemar tests between systems on the same items, Cork to Dublin transfer gap, and per-condition rates for drafted claims (map verdicts, grounding, wrong or invented rivers, citation precision). Bootstrap intervals resample items, or whole drafts for claim rates |

### About the benchmark
Gold labels come from the same flood extents the checker reads, so the benchmark does not measure
whether the maps are right. It measures two other things: whether a language model can tell a true
place claim from a close perturbation *without* the maps, and whether the checker still finds the
right place when it is written differently (Irish names, "Co. Cork" qualifiers). The independent test
of the checker is on claims drafted by models, labelled blind from rendered map cards.

### Verdict rules
- **Supported / contradicted** only where the evidence allows it. A place outside mapped coverage
  (OPW Areas for Further Assessment) is *unverifiable*, never "safe".
- Unspecified parts of a claim widen the evidence: "X is at risk of flooding" is supported if any
  river or coastal extent, in any scenario and probability band, meets the place.
- Surface water (pluvial) and groundwater claims are unverifiable here, because these maps do not
  cover them.
- Places that are not in the study area (for example towns moved into Cork City in 2019) are
  reported as outside the area, not as unknown.
- A named water feature is checked separately from the place verdict, so a claim can be supported
  on the maps and still name a river that does not run there.

## Setup

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt -e .      # Windows; use .venv/bin on Linux/macOS
python -m floodcheck.download                           # about 560 MB into data/raw (not committed)
python -m floodcheck.bench                              # outputs/bench/{cork,dublin}.jsonl
python -m floodcheck.features                          # OSM waterways into data/raw/waterways
# optional: EPA WFD river water bodies (cycle 3). Request the link at gis.epa.ie/GetData/Download,
# then unzip it into data/raw/waterways/epa/
pytest
```

```python
from floodcheck.checker import Claim, check
check(Claim("Skibbereen", "at_risk", "river", "current"), "cork").label   # 'supported'
```

## Data and licences

Nothing under `data/` is committed. Every file is fetched from its publisher by `floodcheck.download`, or by `floodcheck.features` for waterways.

| Data | Publisher | Licence |
|---|---|---|
| CFRAM flood extents (river, coastal; current, mid-range and high-end future scenarios) | OPW, floodinfo.ie | CC BY-NC-ND 4.0, used unmodified for non-commercial research and never redistributed |
| Areas for Further Assessment | OPW, floodinfo.ie | CC BY 4.0 |
| Local authority boundaries 2024, CSO urban areas 2022 | Tailte Éireann, CSO | CC BY 4.0 |
| Place names | GeoNames | CC BY 4.0 |
| Named waterways | OpenStreetMap contributors, via Overpass | ODbL 1.0 |
| River water bodies (optional) | Environmental Protection Agency, WFD cycle 3 | CC BY 4.0 |
| Climate action plans 2024-2029 | Cork County Council, Dublin City Council | public documents |

Flood map data © Office of Public Works. Boundary data © Tailte Éireann. Waterways © OpenStreetMap contributors. River water bodies © Environmental Protection Agency.

## Licence

Code: MIT.

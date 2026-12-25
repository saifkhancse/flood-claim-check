# flood-claim-check

Checking what language models say about places against the official flood maps.

When a language model drafts local flood adaptation actions from a council climate action plan,
it makes claims about places: *Bandon is exposed to river flooding*, *Ringsend faces coastal
flooding under future sea levels*. This project asks how often those claims agree with the
national flood maps, and whether an external map-based checker catches errors that the model
cannot catch in its own output. The study areas are Cork County and Dublin City.

Work in progress. The results below are from the first full run.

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
| `floodcheck.report` | One command from raw runs to the results: merges re-runs of cut-off outputs, scores every drafting model and condition, the self-check baselines on the benchmark and on drafted claims, and the point-versus-footprint ablation, then writes `summary.md` |
| `floodcheck.annotate` | Independent labels for drafted claims: blind cards (sentence, claim, a rendered map of the place and its flood layers, one plan passage) for a vision language model that may only look, never run code or GIS. Hidden gold benchmark items and repeated cards measure its reliability, and Cohen's kappa compares it with the checker |
| `floodcheck.app` | Local map pages: check one claim by hand with its layers, footprint and evidence, or browse every drafted place coloured by how often its claims were contradicted |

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
- Some assessment areas have a present-day extent but no future one in the published files (Cork
  City, Bandon and Skibbereen, for example, have no high-end future river extent). A claim that
  needs a missing layer is unverifiable too, because an empty map there does not mean dry ground.
- Surface water (pluvial) and groundwater claims are unverifiable here, because these maps do not
  cover them.
- Places that are not in the study area (for example towns moved into Cork City in 2019) are
  reported as outside the area, not as unknown.
- A named water feature is checked separately from the place verdict, so a claim can be supported
  on the maps and still name a river that does not run there.

## Results so far

One run, two open 8B drafting models (Qwen3-8B, Granite-3.3-8B), 24 places in Cork County and 30
in Dublin City, three conditions, 3 seeds per prompt: 486 drafts per model and 3,740 extracted claims. Claims were extracted by Qwen3-14B (AWQ).
Brackets are 95% bootstrap intervals over drafts. The full tables come from
`python -m floodcheck.report` (`outputs/eval/main/summary.md`).

**What the maps say about drafted claims** (share of claims)

| | Qwen3 C0 | Qwen3 C1 | Qwen3 C2 | Granite C0 | Granite C1 | Granite C2 |
|---|---|---|---|---|---|---|
| supported | 0.30 | 0.23 | 0.28 | 0.23 | 0.22 | 0.39 |
| contradicted | 0.15 [0.11, 0.18] | 0.13 [0.11, 0.16] | 0.09 [0.07, 0.11] | 0.13 [0.10, 0.17] | 0.17 [0.14, 0.21] | 0.09 [0.06, 0.11] |
| unverifiable | 0.56 | 0.64 | 0.63 | 0.64 | 0.61 | 0.53 |

- Plan passages alone (C1) do not lower the contradiction rate; for Granite it rises. Adding a
  flood map lookup (C2) is the condition that lowers it, for both models.
- Most drafted claims cannot be checked against these maps at all (outside mapped coverage, or
  surface water and groundwater claims), so "unverifiable" is the largest group everywhere.
- Page citations in C1 and C2 are almost always to the right plan pages (precision 0.98 to 1.00),
  so a correct citation says little about whether the place claim is right.

**Named rivers.** Where a claim sentence names a river, that river is often not near the place:
0.43 to 0.70 of named rivers for Qwen3 and 0.35 to 0.48 for Granite are more than 2 km away in
OpenStreetMap. The EPA water bodies give the same answer as OpenStreetMap on 73% to 88% of names.
Across conditions, 128 claims are supported on the flood maps but name a river that does not run
there.

**Self-verification baselines.** On the perturbation benchmark (972 items), Qwen3-8B asked
without plan text (S0) answers "unverifiable" to almost everything (accuracy 0.02); with plan
passages (S1) it answers "supported" to almost everything (accuracy 0.50, macro-F1 0.23). On the
3,740 drafted claims, S1 calls 97% of them supported and its accuracy falls to 0.28. S0 reaches
0.50, but mostly because 60% of drafted claims are unverifiable on the maps and S0 says
"unverifiable" to 59% of them. Neither catches errors: the maps contradict 469 drafted claims,
while S0 calls 2 claims contradicted and S1 calls 10. Plan passages make the model more confident,
not more correct.

**Footprint matters.** Locating places by a single point instead of their footprint drops the
checker to 0.59 on the benchmark and agrees with the footprint verdict on only 0.78 of drafted
claims.

**Independent labels.** A vision language model (Gemini, through a read-only agent session)
labelled 450 blind cards: 360 drafted claims sampled across area, condition and map verdict, 54
hidden benchmark items with known answers, and 36 repeated cards. It was told to judge only by
looking at the card and its map, with no code, GIS or web access.

| check | result |
|---|---|
| hidden benchmark items right | 53 of 54 (0.98) |
| repeated cards given the same label | 36 of 36 |
| extracted tuple faithful to its sentence | 0.64 of drafted claims |
| place located correctly on the map | 0.96 of drafted claims |
| agreement with the checker, where extraction and place were both judged right | 0.974 on 228 claims, Cohen's kappa 0.96 |

The weak link is extraction, not the map check: in about a third of claims the extractor fills in
a scenario or probability band the sentence never stated (for example reading "future" as the
high-end scenario), or moves the claim to a neighbouring place. Where the tuple is faithful, the
checker and the independent labels almost always agree. Five of the six disagreements are future
claims about towns whose future layer was never published: the card showed an empty map, the
annotator read it as dry, and so did an earlier version of the checker. These labels test the checker's geometry
and rules, not the flood maps themselves, which both sides take as given.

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

### Running the pipeline

```bash
python -m floodcheck.draft draft                              # drafting requests, C0 C1 C2
python -m floodcheck.kaggle_job outputs/requests/draft.jsonl --model qwen3-8b
# run the job on Kaggle, copy output/ to outputs/runs/draft-qwen3-8b, then
python -m floodcheck.draft extract --run draft-qwen3-8b       # claim extraction requests
python -m floodcheck.draft retry --run <extract run> --requests <request file>   # only outputs cut off at length
python -m floodcheck.report --draft draft-qwen3-8b --extract extract-draft-qwen3-8b-qwen3-14b-awq \
    --selfcheck selfcheck_bench-qwen3-8b --ablation --name main
python -m floodcheck.annotate cards --eval main               # blind cards, then `prompt` and `score`
python -m floodcheck.app check "Bandon" --area cork --hazard river --scenario current --band medium
python -m floodcheck.app explore --eval main
```

The map pages and annotation cards contain OPW flood extents, so they are written under `outputs/`
and stay on your machine.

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

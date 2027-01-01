<div align="center">

# flood-claim-check

**A language model says a town floods. Does the official flood map agree?**

![Python](https://img.shields.io/badge/python-3.10%2B-257de0)
![Code licence](https://img.shields.io/badge/code-MIT-257de0)
![Study area](https://img.shields.io/badge/study%20area-Ireland-257de0)
![Models](https://img.shields.io/badge/models-open%20weights-257de0)

[Full report (PDF)](docs/REPORT.pdf) · [How it works](#how-it-works) · [What makes it different](#what-makes-it-different) · [Results](#results) · [Quick start](#quick-start) · [Data and licences](#data-and-licences)

</div>

---

Open language models can draft flood adaptation actions from a council climate plan in seconds. The
drafts read well and cite the right pages. They also make claims about real places, and some of those
claims are wrong.

`flood-claim-check` pulls each place claim out of a draft and tests it against the national flood
extent maps. Every claim comes back as **supported**, **contradicted** or **unverifiable**, with the
map evidence behind it.

## Why it matters

A flood plan is about real streets and real money. If a draft puts a sea wall in an inland town then the
time spent on it is wasted. If it calls a flood-prone town safe then people there stay at risk. A
planner can check one sentence by hand. Nobody wants to check hundreds. This project does that first
pass and shows its evidence, so a person can spend time on the claims that need a closer look.

## How it works

<p align="center"><img src="docs/figures/pipeline.png" width="100%" alt="Workflow in five parts. Data: two council climate plans with 1,040 passages, 18 national flood layers, place names, town outlines and mapped areas. Drafting: two 8B models write 972 drafts under three prompt set-ups. Claim reading: a 14B model takes 3,740 claims out, each with place, relation, hazard, time and chance. Map check: hazard, place, footprint, layers and measure, all fixed rules. Verdict: supported, contradicted or unverifiable with the evidence, followed by the evaluation."></p>

Language models work in two of these steps only. One writes the draft and one reads the claims out of
it. The map check is fixed rules over public data, so every verdict can be traced back to a layer and
an area.

### What a claim is

<p align="center"><img src="docs/figures/claim.png" width="100%" alt="One sentence is split into place, relation, hazard, time frame and probability. Those parts select layers from two grids of nine, one for river and one for coastal flooding. A claim with less detail is tested on more layers, from 1 up to 18."></p>

A claim has five parts and those parts pick the map layers. The checker never looks at a river map to
judge a claim about the sea.

## One claim, start to finish

An 8B model was given the council plan **and** the map facts for Mallow, a town in north Cork. It wrote:

> Raise and reinforce sea defences along the coastal section of Mallow's eastern boundary to mitigate
> the risk of coastal flooding under high-end future scenarios [p. 35].

<p align="center"><img src="docs/figures/mallow.png" width="100%" alt="Two claims about Mallow traced through the checker. The coastal claim meets no area in three layers, the nearest coastal extent is 21.5 km away and it is contradicted. The river claim meets 1.29 square kilometres of the town, 14 percent, and it is supported."></p>

Claim A is that sentence. It has a page reference and it sounds like a plan. There is no coast, and the
nearest mapped coastal flood extent is 21.5 km away.

Claim B comes from another draft about the same town. Mallow does flood from its river, so the map
backs that one. The checker does not mark a town as safe or unsafe. It answers one exact claim.

## Inside the checker

<p align="center"><img src="docs/figures/checker.png" width="100%" alt="The checker in six steps: hazard, place, footprint, layers, measure and decide. The decision table gives supported or contradicted when a layer is met or when the place is mapped and dry, and unverifiable when a layer was never published or less than half of the place is mapped. Four small maps show an example of each answer for an at risk claim."></p>

The checker is geometry, not another model. It works with the footprint of a place, keeps river and
coastal flooding apart, and keeps present-day, mid-range and high-end future maps apart. Where the
maps say nothing, it says so instead of guessing.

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

## What makes it different

There are simpler ways to check a draft. Three of them and this one were run on the same Mallow sentence.

<p align="center"><img src="docs/figures/approaches.png" width="100%" alt="The Mallow sea defence sentence goes through four checks. The page check finds the citation correct. The model checking itself answers unverifiable without the plan and supported with it. The one point map check says contradicted but also rejects the real river risk. The whole town check says contradicted with the distance to the nearest extent."></p>

**It checks the place, not only the page.** A draft can cite the right page and still blame the wrong
town. The page check passes this sentence, and the model that reads the plan passes it too.

| Question about a drafted claim | Page check | Ask the model | Map, one point | Map, whole town |
|---|:-:|:-:|:-:|:-:|
| Is the cited page one the model was given? | tested |   |   |   |
| Does the place exist in this council? |   | opinion | tested | tested |
| Is it river or coastal flooding? |   | opinion | tested | tested |
| Is it a present-day or a future map? |   | opinion | tested | tested |
| Is this place mapped at all? |   | opinion | tested | tested |
| Does water reach the edge of the town? |   | opinion |   | tested |
| How much of the town is under it? |   |   |   | tested |

Tested means compared with the page or the map. Opinion means only the model's word. An empty cell is not looked at.

**It looks at the whole town.** A simple map check treats a town as one dot. The centre of Mallow is
79 m from the river flood extent, so the dot stays dry while 14% of the town
lies inside it.

<p align="center"><img src="docs/figures/footprint.png" width="100%" alt="The claim that Mallow is at risk of river flooding today, tested in two ways. A point in the town centre is 79 metres from the flood extent, so the claim is contradicted and a real risk is missed. The whole town outline has 1.29 square kilometres in the flood extent, 14 percent of the town, so the claim is supported. Accuracy on 972 sentences is 0.59 with a point and 1.00 with the outline."></p>

**It says when it does not know.** No map means no verdict. An empty layer counts as dry only
when at least half of the place was mapped and that layer was published.

**It keeps different floods apart.** A river flood today and a coastal flood in a warmer future are
two different claims with two different maps.

**The verdict is not an opinion.** A model helps to pull claims out of the text. The verdict itself
comes from geometry, so the same claim always gets the same answer.

## Results

Five questions, each with its own test material.

<p align="center"><img src="docs/figures/evaluation.png" width="100%" alt="Five questions, what each was tested on, and the result. Claims against the map are 13 to 17 percent with plan passages and about 9 percent with map facts. The model flags 10 of 469 contradicted claims. Accuracy is 0.59 with a point and 1.00 with the town outline. A person agrees on 37 of 40 claims. Drafts with nothing to check fall from 91 to 14 percent after training."></p>

### What the drafts get wrong

Two open 8B models, 24 places in Cork County and 30 in Dublin City, 972 drafts, 3,740 claims.

<p align="center"><img src="docs/figures/verdicts.png" width="820" alt="Share of drafted claims backed by the map, contradicted by the map, or not checkable, for two models under three prompt conditions. Contradicted claims fall to 9 and 8 percent when map facts are in the prompt."></p>

- **Reading the plan does not fix the geography.** Contradicted claims stay at 13% to 17% with plan
  passages in the prompt. Adding map facts brings them down to about 9%, not to zero.
- **A correct citation says little about the place.** Page citations are right 98% to 100% of the time.
- **Models do not catch their own errors.** The maps contradict 469 claims. Asked to check them, the
  model flags 2 without the plan and 10 with it.
- **Places need shapes, not points.** Using one point per place drops the checker from 1.00 to 0.59 on
  the 972-item benchmark. The 1.00 is a consistency check, because the labels come from the same maps.
- **The right town, the wrong river.** In 128 claims the flood map agrees, but the named
  river is not confirmed near the place. In 103 it is more than 2 km away, and in 25 it could not be found.

**Is the checker itself right?** A person labelled 40 claims from the text and the map and agreed with
the map check on 37. The weaker part is the step that pulls claims out of the text: 23 of 40 exact,
10 vaguer than the sentence, 7 wrong. Those counts use the strict
reading, which drops any value the sentence has no words for. The draft numbers above use the loose reading,
which can add more detail than the text states. The person also built the project, so read this as a
check and not as a gold standard.

### Can the map teach a model?

A 4B model was trained with the checker as its reward, then tested on councils it never trained on.

<p align="center"><img src="docs/figures/training_loop.png" width="100%" alt="The training loop of 150 steps. A prompt goes to a 4B writer, which gives 8 drafts with a claim list, the map checker tests every claim, the reward pays or charges for it, and the GRPO update sends new weights back to the writer. Below, the councils are kept apart: 426 training prompts, 140 development prompts and 120 test prompts."></p>

<p align="center"><img src="docs/figures/test.png" width="820" alt="Results on Cork and Dublin. Left: drafts with nothing to check fall from 91 percent to between 10 and 19 percent after training. Right: the share of right claims is not different from a blind guess before or after training."></p>

**It learned to write claims that can be checked.** On Cork and Dublin, drafts with nothing to check
fall from 91% to 14% over three training seeds. Claims about places that do not exist fall from 29% to 1%.

**It did not learn where it floods.** After training 15.7% of its claims are right, and a blind guess at
the same claims would get 16.6%. It also makes many more claims, so the wrong ones go from 0.1 to 1.6
per draft. The checker is still needed after training.

Limerick, tested apart with fewer drafts, looks alike.

**The reward decides what gets learned.** Three designs were compared. With the two simple ones a model
can avoid checkable claims at little cost. The guarded one charges for that.

<p align="center"><img src="docs/figures/reward.png" width="100%" alt="Three reward designs with their rule, their gap and what the model learned. The average claim score leaves uncheckable claims free, and 97 percent of claims become uncheckable. Pay above the base rate makes no claim cheaper than a wrong one, and the claim lines become unreadable. The guarded reward charges for both, and drafts with nothing to check fall from 91 to 14 percent."></p>

The [report](docs/REPORT.pdf) has the full tables and the development councils.

## Quick start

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

Look at one claim on a map, or browse every drafted place:

```bash
python -m floodcheck.app check "Bandon" --area cork --hazard river --scenario current --band medium
python -m floodcheck.app explore --eval main
```

<details>
<summary><b>Run the whole pipeline</b></summary>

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

</details>

<details>
<summary><b>What each module does</b></summary>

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
| `floodcheck.labels` | A local page for labelling claims by hand, text first and map after, with hidden repeats and a scorer |
| `floodcheck.reward` | The checker as a training reward, from place tables that need no GIS software, with its probes and base rates |
| `floodcheck.rl_data`, `floodcheck.kaggle_rl`, `floodcheck.kaggle_tables` | Training prompts split by council, the GRPO job, and the place tables it is scored with |
| `floodcheck.figures` | Draws the result charts on this page from the run files |

</details>

## Limits

- The maps are taken as given. The checker tells you whether a claim agrees with them, not whether
  they are right.
- More than half of drafted claims cannot be checked, mostly because the place is outside the mapped
  areas or the claim is about surface water or groundwater.
- "At risk" means a mapped extent touches the place. It says nothing about depth, damage or defences.
- One country, two drafting models and a small hand-labelled sample.
- This is research code. Do not use it to decide whether a property or a site is safe.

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
Icons in the pictures by [Streamline](https://www.streamlinehq.com), CC BY 4.0.

## Licence

Code: [MIT](LICENSE). AI coding tools were used while writing the code.

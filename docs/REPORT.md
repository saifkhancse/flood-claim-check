# Checking place claims in model-written flood adaptation drafts against official flood maps

*December 2026. Code and prompts are in this repository. The training log, with every change and its
reason, is in [c2_plan.md](c2_plan.md).*

## Abstract

Language models can draft local flood adaptation actions from a council climate plan. Such drafts make
claims about places: that a town floods, from a river or the sea, now or in a future climate. We built a
checker that tests these claims against the Irish national flood extent maps and returns supported,
contradicted or unverifiable. Two open 8B models wrote 972 drafts for 54 places in Cork County and Dublin
City, which gave 3,740 claims. Between 13% and 17% of claims were contradicted by the maps when the models
worked from memory or from plan passages, and about 9% when map facts were in the prompt. Page citations
were almost always correct, so they did not signal which place claims were wrong. A model asked to verify
the same claims flagged almost none of the errors. In a hand check of 40 claims the map check agreed with
the labeller on 37, while the claim extraction step was exact on 23. Finally, we used the checker as a
training reward for a 4B model. Training cut most uncheckable drafts and nearly all invented places, but on two
development councils the trained models were right about as often as a blind guess.

## 1. Introduction

A climate plan is full of statements about places. When a model drafts text for one, a mistake about a
place is easy to miss: the sentence is fluent, the action is sensible and the page number is real. A
reader who does not know the town has no reason to doubt it.

Long text can be checked by splitting it into small claims and testing each against a source [1].
For flood claims a good source already exists, because the flood extents are published as maps. A map is
harder to use than a text. A claim has to name a kind of flooding, a time frame and a probability before
it points at one layer, and a blank area can mean "dry" or "never studied".

This report covers four questions.

1. How often do drafted place claims agree with the official maps?
2. Do plan passages or map facts in the prompt change that?
3. Can a model find these errors in its own output?
4. Can the map check work as a training signal?

## 2. Data

| Data | Used for |
|---|---|
| OPW CFRAM flood extents: river and coastal; current, mid-range future (MRFS) and high-end future (HEFS); three probability bands | evidence for every verdict |
| OPW Areas for Further Assessment | where the maps were actually drawn |
| Local authority boundaries, CSO urban areas, GeoNames | finding a place and its footprint |
| OpenStreetMap waterways, EPA river water bodies | checking named rivers |
| Climate action plans 2024 to 2029, Cork County and Dublin City | passages for the drafting prompts |

The probability bands are high (10% a year), medium (1% for rivers, 0.5% for the coast) and low (0.1%).
No source data or map image is stored in this repository. The licences are in the [README](../README.md#data-and-licences).

## 3. Method

### 3.1 What a claim is

A claim has five parts: `(place, relation, hazard, scenario, band)`. The relation is "at risk" or "not at
risk". A part that the text does not state is `any`, and `any` widens the evidence. "Bandon is at risk of
flooding" is supported if any river or coastal extent, in any scenario and band, meets the place.

### 3.2 The checker

The place name is matched to a footprint, or to a point where no footprint exists. The checker then looks
at the layers the claim asks for.

| Verdict on an "at risk" claim | When |
|---|---|
| supported | at least one matching layer overlaps the place (500 m² or more for footprints) |
| contradicted | no matching layer does, and the place is inside the mapped area |
| unverifiable | the place is outside the mapped area, the layer was never published for that town, or the hazard is not on these maps |

"Not at risk" claims use the same evidence with the first two verdicts swapped.

The last row matters. Some towns have a present-day extent and no future one in the published files. An
earlier version of the checker read those empty files as dry ground and called true claims wrong. The fix
moved 34 of 3,740 claims from contradicted to unverifiable and removed 63 of 1,035 benchmark items. All
numbers here are from after the fix, except that the training runs in Section 7 used the older tables.

Rivers named in a sentence are checked separately. A named river counts as far when it is more than 2 km
from the place.

### 3.3 Drafting and extraction

Qwen3-8B [2] and Granite-3.3-8B wrote three adaptation actions per place under three conditions.

| Condition | In the prompt |
|---|---|
| C0 | the place and the council only |
| C1 | plus passages from the council plan, with page numbers to cite |
| C2 | plus a map lookup for the place |

Each prompt was sampled with three seeds, giving 486 drafts per model. Qwen3-14B extracted the claims. A
check confirms that each extracted sentence occurs in the draft. Intervals are 95% bootstrap intervals
that resample whole drafts.

### 3.4 Benchmark

The benchmark has 972 claim sentences with labels taken from the maps. It starts from true claims and
changes one part at a time: the relation, place, scenario or hazard. It also has Irish names, "Co. Cork"
forms and unmapped places. The labels come from the maps the checker reads, so a perfect score only shows
that the checker is consistent. The benchmark is there to test language models and simpler checkers.

## 4. What the maps say about the drafts

![Verdicts on drafted claims](figures/verdicts.png)

*Figure 1. Verdicts on 3,740 drafted claims. "Backed" is the supported verdict.*

| | Qwen3 C0 | Qwen3 C1 | Qwen3 C2 | Granite C0 | Granite C1 | Granite C2 |
|---|---|---|---|---|---|---|
| supported | 0.297 | 0.228 | 0.279 | 0.229 | 0.220 | 0.388 |
| contradicted | 0.146 | 0.130 | 0.087 | 0.134 | 0.170 | 0.085 |
| 95% interval | 0.113 to 0.182 | 0.105 to 0.159 | 0.065 to 0.111 | 0.099 to 0.173 | 0.137 to 0.205 | 0.059 to 0.112 |
| unverifiable | 0.557 | 0.642 | 0.634 | 0.637 | 0.610 | 0.527 |

*Table 1. Share of claims by verdict.*

Plan passages alone did not lower the contradicted share clearly for either model, and for Granite the
estimate went up. Map facts gave the lowest share for both. They did not remove the errors: a model can
have the right facts in front of it and still write about sea defences in an inland town.

More than half of all claims could not be checked. This is a result about the maps as much as the models.
Drafts often talk about surface water, or about places that were never mapped.

**Citations.** Cited pages were right 98% to 100% of the time in C1 and C2. A correct page number shows
that the model read the plan. It does not show that the place claim is true.

**Named rivers.** Of the rivers named in claim sentences, 43% to 70% for Qwen3 and 35% to 48% for Granite
were more than 2 km from the place. OpenStreetMap and the EPA data agreed on 73% to 88% of names. In 128
claims the flood map supported the claim while the named river did not run there.

## 5. Can a model check itself?

Qwen3-8B was asked to label claims without the plan (S0) and with plan passages (S1).

| System | Benchmark accuracy (972) | Benchmark macro-F1 | Drafted claims accuracy (3,740) |
|---|---|---|---|
| map checker, footprints | 1.000 (by design) | 1.000 | reference |
| map checker, one point per place | 0.586 | 0.704 | 0.784 agreement |
| S0, model without the plan | 0.023 | 0.023 | 0.501 |
| S1, model with the plan | 0.500 | 0.226 | 0.284 |

*Table 2. Self-verification and a point-only checker.*

S0 calls nearly every benchmark item unverifiable, and S1 calls nearly everything supported. S0 looks
better on drafted claims because many of those really are unverifiable. Neither finds errors: the maps
contradict 469 drafted claims, S0 flags 2 claims in total and S1 flags 10. The plan made the model more
confident and not more correct.

The point-only row shows why footprints matter. A town can flood along its river while its centre point
stays dry.

## 6. Is the checker right?

**Labels from a vision language model.** Gemini labelled 450 cards, each with a sentence, the claim and a
drawn map. It could look but could not run code or GIS tools. It got 53 of 54 hidden known items right and
gave the same answer on all 36 repeated cards. It judged the extracted claim faithful to its sentence in
64% of drafted claims. On the 228 claims where it accepted both the extraction and the place, it agreed
with the checker on 97.4% (Cohen's kappa 0.96).

**Labels by hand.** One person labelled 40 claims, text first and map after, with the checker's answer
hidden. The sample was balanced over checker verdicts, so weighted figures are given as well.

| Check | Result | 95% interval | Weighted to all claims |
|---|---|---|---|
| map verdict agrees | 37 of 40 | 0.80 to 0.97 | 0.98 |
| extraction exact | 23 of 40 | 0.42 to 0.71 | 0.65 |
| extraction not wrong (exact or vaguer) | 33 of 40 | 0.68 to 0.91 | 0.88 |
| repeated cards the same | 4 of 4 | | |

*Table 3. Hand labels. Intervals are Wilson intervals on the unweighted counts.*

The three map disagreements are places only partly inside the mapped area. The seven wrong extractions
are erosion read as flooding (3), the wrong kind of flooding (3) and a frequency word read as a
probability band (1).

Three cautions apply. The labeller also built the project. The split between "vaguer" and "wrong" was
added after the misses were seen. The extraction rows are for a stricter extraction rule, written after
the first run, that drops any value the sentence has no words for. The original rule scored 0.42 weighted
on "exact". Tables 1 and 2 use the original rule and were not recomputed, so extraction error is part of
those numbers.

Both label sets point the same way. The geometry is reliable, and turning a sentence into a claim is the
weak step.

## 7. Training with the map as a reward

### 7.1 Setup

Qwen3-4B-Instruct was trained with GRPO [3] and LoRA [4] for 150 steps. It wrote a plan followed by a
short list of its claims, and the checker scored that list. No map facts were in the prompt. Councils
were kept apart: 426 training prompts, 140 development prompts (Meath and Kildare) and a held-back test
(Cork, Dublin and Limerick). **The test has not been scored, and nothing below uses it.**

Almost every mapped town touches some flood extent, so "at risk" would nearly always be right under the
rule in Section 3. For training, a place counts as at risk when at least 20% of its footprint is under the
layer. The value came from a rule written down beforehand and applied to the development councils only.
The reward also pays less for a claim that is common in that council, so guessing the usual answer earns
nothing.

### 7.2 The first round gamed the reward

| Reward | What it was meant to do | What the model learned |
|---|---|---|
| r1, average claim score | reward true claims | make 97% of its claims about surface water or groundwater, which the maps cannot check |
| r2, paid above the base rate | reward knowing more than the usual answer | write claim lines that cannot be read, because "no claim" cost less than a wrong claim |

This is a familiar failure of learned objectives [5]. The probes run before training had tried only
policies that wrote valid claims, so they missed both.

The third version, r3, makes an unreadable list the worst outcome, charges for uncheckable claims and
counts base rates over mapped places only. It was probed against both tricks before the second round, and
a run stops itself if it starts to dodge.

### 7.3 The second round

![Training results on the development councils](figures/training.png)

*Figure 2. Development councils, 420 drafts per model. Left: drafts with no checkable claim. Right: share
of right claims minus what a blind guess at the same claims would score, with 95% intervals.*

| | Before training | Seed 1 | Seed 2 | Seed 3 | Plain points |
|---|---|---|---|---|---|
| drafts with nothing to check | 0.802 | 0.057 | 0.064 | 0.031 | 0.052 |
| checkable claims | 137 | 1,160 | 761 | 1,031 | 940 |
| share right | 0.204 | 0.170 | 0.151 | 0.167 | 0.367 |
| blind guess at the same claims | 0.191 | 0.164 | 0.140 | 0.152 | 0.370 |
| difference | +0.013 | +0.006 | +0.011 | +0.015 | −0.003 |
| 95% interval | −0.079 to 0.127 | −0.051 to 0.073 | −0.046 to 0.078 | −0.053 to 0.090 | −0.047 to 0.043 |

*Table 4. "Plain points" is the same reward without the base-rate pay.*

The tricks did not come back. Claims about places that do not exist in the gazetteer fell from 27% to
0.3% or less. The share of right claims did not move away from a blind guess for any run.

Plain points looks best if only the share right is reported. It says "not at risk" more often, and that is
the common answer. Against a blind guess the gain is gone, so the base rate belongs next to any accuracy
number on this task.

Picking the best of eight drafts with the checker gave the untrained model 21% right against 20%.
Selection did not add local knowledge either.

### 7.4 Reading the null result

The reward changed what the model writes and not what it knows. One likely reason is that whether one town
floods says little about the next, so there is not much to carry over to an unseen council. The signal was
also thin: only 11% of training prompts had a target at risk from present-day river flooding. This is one
4B model, 150 steps and one method. It does not show that training on maps cannot work.

## 8. Limitations

- **The maps are the reference.** They are models of flooding with their own errors and dates. A
  contradicted claim disagrees with the map, which is not the same as being false.
- **Touching is a low bar.** In the first run a place is at risk if an extent overlaps it by 500 m². Under
  the 20% rule from Section 7, 654 of the 1,028 supported claims would be contradicted (counted before the
  fix in Section 3.2). The meaning of "at risk" has to be stated with every number.
- **Extraction adds error**, as Section 6 shows.
- **Small and local.** Two councils, 54 places, two drafting models and one country. The hand labels are
  few and come from one person.
- **Usefulness was not measured.** A draft with true place claims can still be a poor plan.

## 9. Reproducing the results

Setup and commands are in the [README](../README.md#quick-start). Inputs are downloaded from their
publishers and recorded with sha256 hashes. Prompts are frozen in `prompts/` and hashed into every
request. Generation used vLLM [6]. Drafts use fixed seeds, while extraction and self-checks are greedy.
`python -m floodcheck.report` builds the tables for Sections 4 and 5, and `python -m floodcheck.figures`
draws both figures. Model outputs are not stored here, so the figures need your own runs, and sampled
text can differ between GPU types and library versions.

AI coding tools were used while writing the code.

## References

1. S. Min et al. FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation. 2023. [arXiv:2305.14251](https://arxiv.org/abs/2305.14251)
2. A. Yang et al. Qwen3 Technical Report. 2025. [arXiv:2505.09388](https://arxiv.org/abs/2505.09388)
3. Z. Shao et al. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. 2024. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
4. E. J. Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. 2021. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
5. D. Amodei et al. Concrete Problems in AI Safety. 2016. [arXiv:1606.06565](https://arxiv.org/abs/1606.06565)
6. W. Kwon et al. Efficient Memory Management for Large Language Model Serving with PagedAttention. 2023. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)

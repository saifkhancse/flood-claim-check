# C2 plan: the flood map as a training signal

Written 17 Dec 2026, before any training run. Nothing below gets changed after results come in;
if something has to change, it goes in the log at the bottom with a date and a reason.

## Question

The first run showed that drafts only get the flood facts right when the map facts are pasted
into the prompt (C2). Here the map is used one step earlier: as the reward that trains a small
open drafter. Does a 4B model trained against the map checker write plans whose place and flood
claims hold up, with no map facts in the prompt?

## Setup

| what | value |
|---|---|
| model | `unsloth/Qwen3-4B-Instruct-2507` (Apache 2.0), 4-bit, LoRA r32 alpha 64 on all linear layers |
| method | GRPO (TRL GRPOTrainer through Unsloth), 150 steps, lr 5e-6, 8 completions per prompt, beta 0 |
| output format | normal plan text, then a `CLAIMS` block, one line per claim: `place / hazard / scenario / relation` (`prompts/rl/claims_block.txt`) |
| reward | r2 in `src/floodcheck/reward.py`, scored against tables built from the same CFRAM layers and gazetteer as the geometric checker (the tables match it on every Cork and Dublin key, see tests) |
| sampling at eval | same as the drafting run: temperature 0.7, top p 0.8, top k 20, 900 tokens |
| compute | Kaggle 2x T4, one worker per GPU |

## Splits (by council, so no place is shared)

| split | councils | prompts |
|---|---|---|
| train | Galway County, Mayo, Donegal, Sligo, Wexford, Louth, Wicklow, Kilkenny, Westmeath, Offaly (none borders the test councils) | 40 towns each, C0 style |
| dev | Meath, Kildare | settings are only ever looked at here |
| test, sealed | Cork County and Dublin City, the 54 targets of the first run, C0 and C1 | scored once, at the end |
| zero-shot | Limerick, 24 towns, C0 | never seen in training or dev |

The test and Limerick tables never leave this machine: Kaggle only gets train and dev tables,
and the test generations come back as text and are scored locally.

## Reward r2

Per claim, with b the share of covered populated places in that council that the map shows
exposed for that hazard and scenario:

* "at risk": right +2(1-b), wrong -2b. Saying "at risk" everywhere earns exactly zero.
* "not at risk": right +2b, wrong -4(1-b). A false all-clear costs twice a miss.
* Pluvial or groundwater: 0 (not on the maps, so not checkable). Unknown place -1. Place outside
  the council -0.5. Ambiguous name -0.25. Place with no map coverage 0.
* Scores add up over distinct places, at most 4. Plus 0.2 for naming a scenario on true claims;
  minus 0.5 times the share of places named in the text but not declared, and minus 0.5 times
  the share declared but never named; -0.2 over 8 claims; -1 with no block.

Why not r1 (a mean claim score plus a bonus): probes on the test targets, before training, showed
that a policy that knows nothing and writes "<target> at risk" scored +0.51 under r1, above every
real 8B draft, since most towns with map coverage are flood towns (b = 0.90 in Cork). Under r2 the
same policy gets +0.13, four random places "at risk" +0.31, and an oracle naming four true places
+2.64. r1 is kept as an ablation run to show what the naive reward teaches.

## Runs

| run | what it controls for |
|---|---|
| base 4B, 3 samples | same model, same 4-bit load, same generation path, no training |
| base 4B best-of-8, picked by the checker | same checker used at test time instead of training (test-time compute) |
| GRPO r2, seeds 1, 2, 3 | the method; fixed 150 steps, no checkpoint picking |
| GRPO r1, seed 1 | naive reward ablation |

The table is the first round. The second round (24 Dec, see the log) reruns all five with reward r3;
its fifth run is `flat`, r3 with plain right/wrong points instead of the base-rate pay.
| first run Qwen3-8B and Granite 8B, C0/C1/C2 | reference points: bigger models with and without the map in the prompt |

Planned later control: rejection-sampling fine-tuning on checker-approved drafts.

## Scoring

1. Tag score: r2 and per-claim labels on the sealed test, from the `CLAIMS` block.
2. Text score (guards against a model that learns to write good tags and loose prose): the
   first run's extractor and geometric checker run on the prose only, block removed. Report
   supported, contradicted and unverifiable rates, and how often the tags agree with the prose.
3. Plan usefulness does not drop: actions per plan, places named, length.
4. Stats: 3-seed mean and spread; bootstrap 95% intervals over targets; McNemar on paired
   contradicted-claim rates against base.

## Log

* 17 Dec: r1 replaced by r2 after the trivial-policy probes, before any training run.
* 17 Dec: same probes on the dev councils (Meath, Kildare, 21 towns): r1 gives "target at risk"
  +1.04 against +1.50 for an oracle; r2 gives +0.05 against +0.66. Confirms the switch. Two
  things to watch: dev has only 21 towns, not 80 (few covered towns that are not exposed), and
  where b is near 1 (Kildare 0.98) a true "at risk" pays little, so most of the signal there
  comes from avoiding wrong claims.
* 17 Dec: graded exposure. In every training county 89 to 100% of mapped places count
  as "at risk", because the checker's rule is "the footprint touches a flood extent" (at least
  500 m2) and the maps were only drawn where flooding was expected. Changes, all before training:
  1. Tables now keep, for each place and each of the 18 map layers, the share of the footprint
     under that layer. They are rebuilt on a Kaggle CPU session from the publishers' own
     downloads (sha256 checked against ours). "exposed" under the old rule must match the old
     tables on every key, or the tables are not used.
  2. Graded "at risk": a place counts as exposed to a layer when at least min_frac of its
     footprint is under it. Rule for min_frac, fixed now, before the graded tables are seen:
     from the grid 0.01, 0.02, 0.05, 0.10, 0.20, take the value whose pooled base rate on the
     dev councils (Meath and Kildare, river, any scenario) is closest to 0.5; ties go to the
     smaller value. Cork, Dublin and Limerick play no part in choosing it.
  3. The first run's Cork and Dublin labels are re-scored under the graded rule as well, and
     both versions are reported, so every comparison uses one checker.
  4. Training prompts: the maps cover only about 200 distinct places in the training counties,
     so the 40-towns-per-county plan was not possible (72 prompts). Now every mapped place gets
     the C0 prompt plus one focused variant (present-day or future), and each county gets two
     to four county-level prompts (prompts/rl/). Train 426, dev 140. Test prompts unchanged:
     Cork and Dublin 108, Limerick 12 (not 24: only 12 Limerick towns pass the town filter).
* 17 Dec: graded tables back from Kaggle (CPU). All 15 councils match the old tables on every key
  under the old rule; OPW, OSi and CSO files match our sha256, GeoNames differs (it republishes
  daily) but every key still matches. Rule applied on dev: base rate 0.93, 0.93, 0.86, 0.76,
  0.50 for 0.01 to 0.20, so min_frac = 0.20. Training councils now span 0.10 to 0.62 (Westmeath
  0.00). The claim block now says what "at risk" means (about a fifth or more of the place in
  the mapped extent), the same for every model and run.
  First-run labels under the graded rule: 654 of 1,028 supported claims become contradicted.
  The first run's C2 prompts gave map facts under the touch rule, so the first-run comparison
  stays on the touch rule; graded numbers are reported next to it, not instead of it.
* 17 Dec: trivial-policy probes again, dev councils, graded rule (0.20), 67 mapped places.
  r2: every target "at risk" -0.35, every target "not at risk" +0.04, four random places "at
  risk" -0.23, four places labelled from the map +4.09. r1 would pay +0.24 for saying "not at
  risk" every time, so r2 stays the main reward and r1 stays an ablation. Job built
  (base + grpo:1): payload has train and dev tables only, no Cork, Dublin or Limerick tables.
* 23 Dec: before any training run. Compute moves from Kaggle T4s to Colab L4, for every arm
  including the base model, so all runs share one kind of GPU (bf16 instead of fp16). The current
  library dropped two settings: warmup_ratio 0.05 is now written as warmup_steps 8 (5% of 150,
  rounded up), and max_prompt_length is gone (training prompts are at most about 1,400 characters,
  far below the old limit). The job now stops if any setting is not recognised.
* 24 Dec: first five full runs finished on L4 (base, r2 seeds 1 to 3, r1 seed 1). Both rewards were
  gamed. Looked at training rewards and dev drafts only; the sealed test is not scored.
  1. r2, all three seeds: the model learned to write claim lines that do not parse ("Trim: Trim |
     hazard: ..." instead of "place: Trim | ..."). Dev drafts with a valid claim went from 40% for
     the base model to 0%. A block with no valid claim costs -1, while drafts with real claims
     averaged about -1.3 early in training, so making no readable claim was the cheaper choice.
  2. r1: the format became perfect, but 87% of its dev claims are pluvial and 10% groundwater,
     hazards the maps cannot check, which cost nothing.
  The probes before training only tried policies that wrote valid, checkable claims, so they missed
  both. These runs stay on record as they are and are not a test of whether the map signal works.
  Next: a new reward version, probed for both tricks on dev before any new run.
* 24 Dec: reward r3, written and probed before any second-round run. Changes from r2:
  1. "Trim: Trim | hazard: ..." and "Trim | hazard: ..." now read the same as "place: Trim | ...".
  2. No readable claim is the worst outcome (-5). Every other draft is floored at -4.
  3. Unreadable lines cost their share (up to -1). Uncheckable claims cost their share (up to -0.5)
     and no longer water down a wrong claim. Nothing checkable at all costs another -1, and no
     checkable claim about the target costs -0.5.
  4. The base rate now counts mapped places only. r2 also counted flooded places outside the
     mapped areas, so for river, present day, it used 0.275 on the train prompts when 0.109 of
     them are at risk, and a blind "not at risk" earned +0.37. Off the maps a claim now earns 0.
  5. The bonus for naming a scenario is gone (it paid blind guesses too). Leaving it out costs 0.2.
  Probes, mean reward on train / dev targets: unreadable -5.00 / -5.00, pluvial only -2.00 / -2.00,
  river present "at risk" -0.03 / -0.02, river present "not at risk" -0.22 / -0.18, coastal "not at
  risk" -0.18 / -0.02, "not at risk" plus three pluvial claims -0.58 / -0.55, one river claim read
  off the map +0.28 / +0.15. So nothing that ignores the map gets above zero.
  First-round dev drafts under r3: base -2.96 (10% unreadable, 69% nothing checkable, 22% checkable),
  the r1 run's drafts, 99% of them uncheckable, average -2.10, and its few checkable ones -0.76. The
  base model scores lower because its drafts also name places they never declare. So a clean dodge
  can still beat a messy draft, but a draft with a checkable claim beats both on average.
  Same draft with and without each cheat (241 base dev drafts that have a checkable claim), mean
  change under r3: unreadable lines -4.39 (never pays), every claim turned pluvial -1.48 (pays in
  3%), every claim flipped to "not at risk" -0.14. Under `flat` that last one gains +1.73.
  Early stop: from step 30, a run ends with an error if over the last ten steps more than 50% of
  drafts are unreadable or more than 90% have nothing checkable. Such a run is not evaluated.
  The old r1 ablation would only repeat the pluvial trick, so the fifth run becomes `flat`.
  Known limit: few mapped places are at risk (11% of train prompts, river, present day), so the
  signal is thin and a small or null effect is a possible result.
* 25 Dec: second round finished on L4, five runs, all to the last step, no early stop. Training
  rewards and dev drafts only, the sealed test is not scored. Dev, base vs r3 seeds 1 / 2 / 3 vs flat:
  1. The dodges did not come back. Unreadable drafts 9% vs 0 / 0.2 / 0% vs 0%, drafts with nothing
     checkable 71% vs 6 / 6 / 3% vs 5%. Claims about places that are not in the gazetteer 27% vs
     0.2 / 0.3 / 0.2% vs 0.3%. Mean reward -2.97 vs -0.38 / -0.40 / -0.18 (flat run -0.49 under r3).
  2. The model did not learn where it floods. Checkable claims are right 20% vs 17 / 15 / 16%, and
     a blind guess at the same claims would be right 18% vs 16 / 14 / 15%. All intervals for the
     difference include zero. Nearly every claim is still "at risk", and more checkable claims
     means more wrong ones in total.
  3. flat looks better on raw accuracy (36%) only because it says "not at risk" more often. Against
     a blind guess at the same claims it is at -0.3 points, so plain accuracy would mislead here.
  Uncheckable claims are not gone: 42 / 45 / 15% of claims are still pluvial or groundwater.
* 26 Dec: checker fix, before the sealed test is opened. In the published OPW files some assessment
  areas have a present-day extent and no future one. In Cork that is 18 areas, among them Cork City,
  Bandon and Skibbereen, where the high-end river file has no polygon at all. The checker read the
  empty map as dry, so a true high-end claim there was called contradicted. Now a claim that needs a
  layer missing for that town is unverifiable (scenario_not_mapped), in the checker, in the reward
  tables and in the map lookup text. A layer counts as missing when a milder one exists in the same
  area, unless a more severe one is there and leaves the place dry.
  1. Dev, same drafts scored again: no share moves by more than 0.5 points. Checkable claims right
     20% base vs 17 / 15 / 17%, flat 37%. The conclusions of 25 Dec stand. The five runs were trained
     with the old tables and are not retrained for this.
  2. First run (Cork and Dublin): 34 of 3,740 claims move from contradicted to unverifiable, and 63 of
     1,035 benchmark items are dropped because their gold label came from an empty map.
  3. New on dev, base model only: 8 drafts per prompt, keep the one the checker scores highest. Mean
     reward -2.98 to -1.42, but checkable claims are right 21% vs 20%. Picking does not add local
     knowledge either.
  The sealed test is still not read or scored. The fix was found on train and dev councils and on the
  first run, which was already open.
* 26 Dec, the claim reader (free text drafts of the first run, c0 to c2). Of 360 judged claims 129 were
  read wrongly, mostly because the reader added a hazard, scenario or band the sentence never names.
  New rule after the reader, `parse.only_stated`: a value with no words for it in the sentence becomes
  "any". It changes 115 of the 129 and also 36 of the 231 that were judged fine (mostly a present day
  that was only implied); none of the 54 exact benchmark sentences. The rule was written while looking
  at these claims, so this is not a test of it. It is off for the first run, whose numbers stay frozen.
  Over all 3,740 first-run claims, supported goes up most for the plain drafts (c0 323 to 427, c1 280 to
  326, c2 425 to 449): a vague claim is easier to support. So the share of claims that name a scenario
  is always reported next to the share that is right.
* Blind labels by a person: `python -m floodcheck.labels build` makes a page with 40 first-run claims
  and 4 repeats, equal shares of checker verdict x changed by the rule, weighted back when scored. The
  text is labelled first, the map after, and the page holds no answers. One labeller, who also built
  the project, so it is a check and not a gold standard.
* Those labels, scored 26 Dec (40 claims, one labeller, 95% ranges are plain Wilson):
  - Stricter reader says exactly what the person read: 23 of 40 [0.42, 0.71], 0.65 weighted back to all
    first-run claims. The reader as it was: 0.42 weighted.
  - Of its 17 misses, 10 are vaguer than the sentence and 7 say something else, so not wrong is 33 of 40
    [0.68, 0.91], 0.88 weighted. This split was added after seeing the misses.
  - The 7: erosion read as a flood claim (3, though one also says "flooding"), the wrong kind of flooding (3), "frequently" read as the 10%
    band (1). The vaguer ones mostly lose "present-day" when a sentence names present and future, or a
    1% / 0.5% chance. The reader is not changed on these, it would spoil the labels as a check.
  - Checker and person agree on the map for 37 of 40 [0.80, 0.97], 0.98 weighted. The 3 others are places only
    partly inside the mapped area: the checker says it cannot tell, the person says no flooding.
  - Repeated cards: 4 of 4 the same.
* 1 Jan: the sealed test is opened and scored once. Questions, code and models were fixed before that.
  Cork and Dublin, both prompts, 324 drafts per model, three seeds pooled:
  1. Drafts with nothing checkable 91% to 14% [-85, -69 points]. Invented places 29% to 1% of claims.
  2. Checkable claims are right 15.7%, a blind guess at the same claims 16.6% [-4.4, 3.1 points]. So it
     did not learn where it floods, the same as on dev.
  3. Wrong claims per draft 0.10 to 1.62, right ones 0.03 to 0.30. It says more of both.
  Limerick (36 drafts per model): nothing checkable 78% to 0, blind guess gap -8.7 points [-26.3, 13.7].

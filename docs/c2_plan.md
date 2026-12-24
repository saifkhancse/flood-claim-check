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
  GPU runs wait for the Kaggle quota reset on 19 Dec.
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

# Labelling guideline: benefit terms in payer documents

This guideline is for people labelling benefit documents (summaries of benefits, schedules of benefits, benefit
summaries, riders and amendments) to train the entity recognition (NER) model in **7 · Clinical NLP → Train**.
The goal is to mark every benefit term the configuration depends on, the same way every time.

Starter files in this folder (52 labelled texts, 202 entities, all from made-up sample plans):

| File | Use it for |
|---|---|
| `payer_ner_starter.jsonl` | Upload in **7 · Clinical NLP → Train → Your files** (text plus character positions) |
| `payer_ner_starter.conll` | The same data, one word per line with B-/I-/O tags |
| `payer_ner_starter_labelstudio.json` | Import into Label Studio to review these and label more in the same project |
| `label_studio_config.xml` | The Label Studio labelling setup with these ten labels and their colours |

## The ten labels

| Label | Mark | Examples |
|---|---|---|
| `SERVICE` | The covered service or benefit category, as written | *Primary care visit*, *Advanced imaging (MRI, CT, PET)*, *Tier 1 generic prescription drugs*, *Facility fee (e.g., hospital room)* |
| `AMOUNT` | A money amount or percentage in the cost sharing | *$25*, *$1,500*, *20%*, *$0* |
| `COST_TYPE` | The kind of cost share for a service | *copay*, *copay/visit*, *coinsurance*, *No charge*, *not covered* |
| `ACCUMULATOR` | A yearly total the member builds up | *deductible*, *Calendar year deductible*, *Out-of-pocket maximum*, *out-of-pocket limit* |
| `DEDUCTIBLE_RULE` | Whether the deductible applies to a service | *after deductible*, *deductible does not apply*, *deductible waived*, *deductible applies*, *After the deductible* |
| `PRIOR_AUTH` | A prior authorisation requirement, or its waiver | *Prior authorization required*, *Preauthorization is required*, *Must be pre-certified*, *prior authorization is waived* |
| `LIMIT` | A visit or quantity limit, with its unit and period | *30 visits per year*, *20 visits per calendar year*, *12 visit annual maximum*, *40 visits* |
| `NETWORK` | Which network the value is for | *in-network*, *network providers*, *out-of-network*, *Out-of-network providers* |
| `COVERAGE_LEVEL` | Who the amount applies to | *individual*, *family*, *per person*, *per family* |
| `PLAN_TYPE` | The product type | *HMO*, *PPO*, *EPO*, *HDHP* |

## Rules

1. **Label what is written, not what it means.** Mark *Office visit, specialist* as written; don't rewrite it as
   "Specialist visit". The configuration step maps wording to fields.
2. **Mark the shortest span that is complete.** *$25* is the `AMOUNT`, without "per visit". A `LIMIT` keeps its
   number, unit and period together: *20 visits per calendar year*.
3. **No overlaps and no nesting.** Each word has at most one label. Inside *30 visits per year*, don't also mark
   *30* as an `AMOUNT`.
4. **Keep attached units with the word they are joined to.** *copay/visit* and *copay/fill* are written as one
   word, so label the whole word as `COST_TYPE`.
5. **Label every occurrence.** *$50 copay. ... $35 copay* means two `AMOUNT`s and two `COST_TYPE`s.
6. **Out-of-network values count too.** In *40% coinsurance* in the out-of-network column, still mark *40%* and
   *coinsurance*. The table position tells the configuration step which network it is; only mark `NETWORK` when
   the words say it.
7. **Riders follow the same rules.** In *the copay is $15 per visit (replaces $25)*, both *$15* and *$25* are
   `AMOUNT`s. Deciding which one wins is the configuration step's job.
8. **Leave boilerplate unlabelled.** Headings, legal wording, contact numbers, coverage dates and employer names
   get no label. Keep some of these sentences in the data so the model learns when not to fire.
9. **Words that are not benefit terms stay unlabelled**, even next to one: *the*, *for each*, *members pay*,
   *except emergencies*, *(embedded)*.
10. **When unsure, write it down.** Add the case to the "Open questions" list below and agree it as a team.
    Changing the guideline is better than labelling the same thing two ways.

## Hard cases, decided

| Text | Decision |
|---|---|
| *There is no deductible for network providers.* | `deductible` = ACCUMULATOR, `network providers` = NETWORK; "no" stays unlabelled |
| *This plan uses an aggregate (non-embedded) family deductible.* | `family` = COVERAGE_LEVEL, `deductible` = ACCUMULATOR |
| *Out-of-network services: not covered except emergencies.* | `Out-of-network` = NETWORK, `not covered` = COST_TYPE |
| *the annual visit limit is increased to 40 visits* | Only `40 visits` = LIMIT |
| *Must be pre-certified; benefits may be reduced without prior authorization.* | Only the requirement: `Must be pre-certified` = PRIOR_AUTH |
| *$0 copay* / *No charge* / *Covered in full* | `$0` = AMOUNT + `copay` = COST_TYPE; *No charge* and *Covered in full* = COST_TYPE |

## How much to label

The starter set shows the pattern; it is not enough to train a reliable model. Aim for:

- **500–1,000 texts** from the client's own documents, across all layouts they use (grids, schedules, narrative,
  riders, amendments).
- **At least 50 examples of every label.** In the starter set `LIMIT` (5), `PLAN_TYPE` (4), `PRIOR_AUTH` (8) and
  `ACCUMULATOR` (8) are the thinnest, so look for documents with visit limits, product types, prior-auth notes and
  deductible/out-of-pocket sections first.
- **About 10% of texts with nothing to label.**
- **Two people label the same 50 texts**, compare, and fix the guideline where they disagree.

Mask personal data before labelling (the masking in Benefit configuration does this on upload). The made-up
starter texts contain none.

## Open questions

- (Add cases the team needs to decide here.)

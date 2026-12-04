# DSL × MOTIF

DSL × MOTIF is an English-language benchmark for evaluating whether language models can define a concept, explain how it works, and recognize its conditions, boundaries, or exceptions. The grid benchmark covers 150 concepts across computer science, mathematics, and medicine, with 50 concepts per domain.

| Scope | What it tests |
| --- | --- |
| S1 | Definition and identifying characteristics |
| S2 | Mechanism or procedure |
| S3 | Conditions, boundaries, or exceptions |

| Mode | Answer format |
| --- | --- |
| M1 | Short open response |
| M2 | True/False or multiple choice |
| M3 | Scenario-based Yes/No |

## Dataset and sampling

The approved December 4, 2026 snapshot contains 1,132 items. [Private dataset on Hugging Face](https://huggingface.co/datasets/jae9393/dsl-motif). Items derive from textbook-grounded atomic claims, with one approved item per atom. Card and atom identifiers, source titles and PDF page numbers, questions, answer labels or rubrics, and atom statements are stored in the private Hugging Face dataset. The evaluated model receives the question and its embedded choices, where applicable. Judges also receive the atom and rubric.

Each run samples 6 items without replacement per concept, for 900 items total. Each S contributes 2 items in distinct M modes, and each M occurs twice across the 6 items. The sampler weights each compatible grid layout by the number of item sets it represents, so every valid six-item set for a concept is equally likely. Use the same dataset revision and seed to compare models on paired items. Use a new seed for a new draw. The manifest records the pool SHA-256, seed, and selected item IDs.

## Evaluate with Inspect AI

Use Python 3.11 or later. Use a Hugging Face account with dataset access and configure the provider credentials for the evaluated model. Set `LETSUR_API_KEY` and `LETSUR_BASE_URL` for the OPEN judges. The gateway base URL must start with HTTPS and end in `/v1`. Keep credentials in the environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
hf auth login
hf download jae9393/dsl-motif --repo-type dataset --revision f7015267cc23e69680a5a95dc1b4f2196cbeeb7f approved.jsonl --local-dir data

python sampling.py --pool data/approved.jsonl --seed 42 --out run-manifest.json
inspect eval motif.py@motif --model PROVIDER/MODEL \
  -T pool=data/approved.jsonl -T run_manifest=run-manifest.json --log-dir logs
python report.py logs/RUN.eval > report.json
```

The inspected log contains model responses, judge evidence, and reference data. Handle it under the same access rules as the dataset. The evaluation calls the selected model once per question and three judge models per OPEN response, so a full run incurs API costs.

## Scoring

- **TF, YN, and MCQ.** Parse one answer label and compare it exactly to the reference label. An unreadable or ambiguous label receives hold.
- **OPEN.** GPT 6.1 Terra, Claude Haiku 5.5, and Gemini 3.8 Flash each classify every key point as present, absent, or contradicted. Present and contradicted votes require a verbatim quote from the response. Invalid quotes invalidate the corresponding vote. Judge families remain fixed even when the evaluated model is from the same family.
- **OPEN aggregation.** Any majority contradiction yields 0. Otherwise an unresolved key point yields hold. When every key point has a majority, the score is the fraction marked present. API or schema failures are recorded as pending for reruns.
- **Reporting.** Reports give means over graded items and coverage for overall, S, M, S×M, domain, and answer format. Review holds and pending items in the Inspect logs before treating scores as final. Compare coverage alongside means.

This repository covers the structured grid evaluation. No baseline model scores are published with this snapshot. The judge panel requires calibration against the human pilot before the results are used as a leaderboard. Domain scores describe the tested questions and are subject to sampling and judge variation.

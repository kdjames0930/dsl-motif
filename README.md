# DSL × MOTIF

DSL × MOTIF evaluates language models on concept understanding across computer science, mathematics, and medicine. It covers **150 concepts** (50 per domain) and **1,132 approved questions**. Each evaluation run scores **900 questions** drawn from this pool.

[Dataset on Hugging Face (private)](https://huggingface.co/datasets/jae9393/dsl-motif) · [Run the evaluation](#evaluate-with-inspect-ai) · [Scoring](#scoring)

## Benchmark design

Each question pairs a knowledge scope (S) with a question mode (M).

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

### Example grid · Binary search

This illustrative grid uses one concept to show all nine S × M combinations. The example questions are outside the evaluation pool.

| Scope | M1 · Open response | M2 · True/False or multiple choice | M3 · Scenario-based Yes/No |
| --- | --- | --- | --- |
| **S1 · Definition** | What distinguishes binary search from a linear scan? | True or false. Binary search is a sorting algorithm. | A lookup checks the first entry of a directory, then checks entries one by one until it finds a match. Is this binary search? |
| **S2 · Mechanism** | When the target is smaller than the middle element of an ascending array, how does binary search update the search interval? | True or false. A midpoint equal to the target makes it necessary to continue into the right half to establish that the target is present. | A service searches the sorted IDs 12, 19, 34, 48, and 72 for 48. After comparing with 34, can it discard 12, 19, and 34? |
| **S3 · Boundaries** | What must the search do if the interval becomes empty before it finds the target? | True or false. A standard binary search that stops at the first match is guaranteed to return the leftmost occurrence when duplicates are present. | A library indexes book titles by shelf location. Titles appear in no consistent order. Can ordinary binary search reliably locate a title in that list? |

## Dataset and sampling

Questions are derived from textbook-grounded claims, with one approved question per claim. The dataset includes question text, reference answers or key points, concept and S/M labels, and source metadata. The evaluated model receives the question and any answer choices. For open-response scoring, judges also receive the underlying claim and key points.

Each run samples six questions without replacement per concept. It selects two distinct modes per scope and two questions per mode. All valid six-question sets for a concept are equally likely. Use the same dataset revision and seed for paired model comparisons. Each run manifest records the dataset SHA-256, seed, and selected question IDs.

## Evaluate with Inspect AI

Use Python 3.11 or later. Use a Hugging Face account with dataset access and configure the provider credentials for the evaluated model. Set `LETSUR_API_KEY` and `LETSUR_BASE_URL` for the OPEN judges. The gateway base URL must start with HTTPS and end in `/v1`. Keep credentials in the environment. Install the SDK required by the evaluated model provider. For OpenAI or an OpenAI-compatible endpoint such as Letsur, run `python -m pip install openai` after activating the virtual environment.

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

To evaluate a model served by Letsur, use `--model openai-api/letsur/MODEL_ID`. Both the evaluated model and the OPEN judges then use `LETSUR_API_KEY` and `LETSUR_BASE_URL` (normally `https://gw.letsur.ai/v1`). For a low-cost live check, add `--limit 6` to the evaluation command above. The first six questions form one balanced concept grid and exercise OPEN and closed-format scoring.

Inspect logs contain model responses, judge evidence, and reference data. Handle it under the same access rules as the dataset. The evaluation calls the selected model once per question and three judge models per OPEN response, so a full run incurs API costs.

## Scoring

- **TF, YN, and MCQ.** Parse one answer label and compare it exactly to the reference label. An unreadable or ambiguous label receives hold.
- **OPEN.** GPT 6.1 Terra, Claude Haiku 5.5, and Gemini 3.8 Flash each classify every key point as present, absent, or contradicted. Present and contradicted votes require a verbatim quote from the response. Invalid quotes invalidate the corresponding vote. Judge families remain fixed even when the evaluated model is from the same family.
- **OPEN aggregation.** Any majority contradiction yields 0. Otherwise an unresolved key point yields hold. When every key point has a majority, the score is the fraction marked present. API or schema failures are recorded as pending for reruns.
- **Reporting.** Reports give means over graded items and coverage for overall, S, M, S×M, domain, and answer format. Review holds and pending items in the Inspect logs before treating scores as final. Compare coverage alongside means.

Baseline results are pending. Interpret scores alongside coverage, especially when comparing domains or runs with different rates of held responses.

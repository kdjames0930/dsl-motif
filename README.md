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

Use Python 3.11 or later and a Hugging Face account with read access to the private dataset.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
hf auth login
hf download jae9393/dsl-motif --repo-type dataset --revision f7015267cc23e69680a5a95dc1b4f2196cbeeb7f approved.jsonl --local-dir data
python sampling.py --pool data/approved.jsonl --seed 42 --out run-manifest.json
```

### Quick test with one API key

Install the SDK for the provider you want to test. Set the corresponding API key in your environment and use a model ID available to your account.

| Provider | SDK | Environment variable | Inspect model |
| --- | --- | --- | --- |
| OpenAI | `openai` | `OPENAI_API_KEY` | `openai/<model-id>` |
| Google Gemini | `google-genai` | `GOOGLE_API_KEY` | `google/<model-id>` |
| Anthropic Claude | `anthropic` | `ANTHROPIC_API_KEY` | `anthropic/<model-id>` |

For example, to test an OpenAI model after setting `OPENAI_API_KEY`:

```bash
python -m pip install openai
inspect eval motif.py@motif --model openai/YOUR_MODEL_ID \
  -T pool=data/approved.jsonl -T run_manifest=run-manifest.json \
  -T closed_only=true --limit 6 --log-dir logs
```

This smoke test uses up to six closed-format questions and grades them by exact label comparison. The closed-only run has 600 eligible questions before applying the limit. Use a full run for the 900-question benchmark.

### Full evaluation with the three-provider judge panel

Install all three SDKs and set `OPENAI_API_KEY`, `GOOGLE_API_KEY`, and `ANTHROPIC_API_KEY`. Choose official model IDs available to your accounts. Pin the same judge models across runs you plan to compare.

```bash
python -m pip install openai google-genai anthropic
inspect eval motif.py@motif --model openai/YOUR_MODEL_ID \
  -T pool=data/approved.jsonl -T run_manifest=run-manifest.json \
  -T openai_judge=openai/YOUR_OPENAI_JUDGE_ID \
  -T google_judge=google/YOUR_GOOGLE_JUDGE_ID \
  -T anthropic_judge=anthropic/YOUR_ANTHROPIC_JUDGE_ID \
  --log-dir logs
```

Add `--limit 6` to test one concept, including two open responses, before launching the full run. Use the log path printed by Inspect to build the report.

```bash
python report.py logs/YOUR_RUN.eval > report.json
```

Inspect logs contain model responses, judge evidence, and reference data. Handle logs under the dataset's access rules. A full run makes 900 evaluated-model calls and 900 judge calls. Keep API keys out of source control and logs.

## Scoring

- **TF, YN, and MCQ.** Parse one answer label and compare it exactly to the reference label. An unreadable or ambiguous label receives hold.
- **OPEN.** One configured model from each of OpenAI, Google, and Anthropic classifies every key point as present, absent, or contradicted. Present and contradicted votes require a verbatim quote from the response. Invalid quotes invalidate the corresponding vote. Judge families remain fixed even when the evaluated model is from the same family.
- **OPEN aggregation.** Any majority contradiction yields 0. Otherwise an unresolved key point yields hold. When every key point has a majority, the score is the fraction marked present. API or schema failures are recorded as pending for reruns.
- **Reporting.** Reports give means over graded items and coverage for overall, S, M, S×M, domain, and answer format. Review holds and pending items in the Inspect logs before treating scores as final. Compare coverage alongside means.

Baseline results are pending. Interpret scores alongside coverage, especially when comparing domains or runs with different rates of held responses.

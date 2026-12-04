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

Use Python 3.11 or later. Download the pinned dataset revision with a Hugging Face account that has read access. Model API credentials are configured separately.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
hf auth login
hf download jae9393/dsl-motif --repo-type dataset --revision f7015267cc23e69680a5a95dc1b4f2196cbeeb7f approved.jsonl --local-dir data
python sampling.py --pool data/approved.jsonl --seed 42 --out run-manifest.json
```

### Quickstart

For a hosted model, install its SDK, set the API key in your shell, and pass its model ID to Inspect. See the [Inspect model provider guide](https://inspect.aisi.org.uk/providers.html) for authentication and provider-specific settings.

| Provider | SDK | Environment variable | Inspect model |
| --- | --- | --- | --- |
| OpenAI | `openai` | `OPENAI_API_KEY` | `openai/<model-id>` |
| Google Gemini | `google-genai` | `GOOGLE_API_KEY` | `google/<model-id>` |
| Anthropic Claude | `anthropic` | `ANTHROPIC_API_KEY` | `anthropic/<model-id>` |

For a six-question connection and scoring test with OpenAI, replace the key and model ID with values from your API account.

```bash
python -m pip install openai
export OPENAI_API_KEY='YOUR_API_KEY'
inspect eval motif.py@motif --model openai/YOUR_MODEL_ID \
  -T pool=data/approved.jsonl -T run_manifest=run-manifest.json \
  -T closed_only=true --limit 6 --log-dir logs
```

The quickstart exercises model generation and exact-label scoring. It uses closed-format questions and serves as a connection check. The full evaluation below includes open responses and produces comparable benchmark results when run with the same settings.

### Full evaluation with the three-provider judge panel

Install all three SDKs and set `OPENAI_API_KEY`, `GOOGLE_API_KEY`, and `ANTHROPIC_API_KEY`. Choose model IDs available to your accounts. When reporting results, include the evaluated model ID, all three judge model IDs, the dataset revision, the sampling seed, and scoring coverage. Use identical judge models, dataset revision, and seed for paired comparisons.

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

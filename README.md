<div align="center">

# DSL × MOTIF

**How much textbook-grounded concept knowledge does a language model actually have?**

[![Dataset](https://img.shields.io/badge/🤗%20Dataset-jae9393%2Fdsl--motif-yellow)](https://huggingface.co/datasets/jae9393/dsl-motif)
[![Inspect AI](https://img.shields.io/badge/harness-Inspect%20AI%200.3.294-2563eb)](https://inspect.aisi.org.uk/)
[![Python](https://img.shields.io/badge/python-3.11%2B-3776ab)](https://www.python.org/)
![Version](https://img.shields.io/badge/release-v2%20(2026--12--22)-16a34a)

[Overview](#overview) | [Benchmark design](#benchmark-design) | [Scoring](#scoring) | [Results](#results) | [Quickstart](#quickstart) | [Repository layout](#repository-layout)

<img src="assets/overview.svg" alt="DSL × MOTIF pipeline: 15 source texts, 150 knowledge cards with 1,132 atoms, then a fixed QA track and a concept-card elicitation track" width="900">

</div>

## News

- **2026-12-22: v2 released.** 900 reviewed items, 276 of them revised after a repeat evaluation of four models. True/False and Yes/No items are now scored as opposite-label pairs, and 22 ambiguous open questions get a two-turn follow-up. Track B uses the same revised atoms. See [what changed](https://huggingface.co/datasets/jae9393/dsl-motif#what-changed-in-v2-2026-12-22).
- **2026-12-04: v1 released.** 1,132 questions, six sampled per concept per run. Still available at dataset revision [`f701526`](https://huggingface.co/datasets/jae9393/dsl-motif/tree/f7015267cc23e69680a5a95dc1b4f2196cbeeb7f).

## Overview

DSL × MOTIF measures whether a model knows specialized, graduate-level concepts the way a textbook states them. It covers **150 concepts** from **15 source texts** in computer science, mathematics, and medicine (5 texts and 50 concepts per domain).

Every concept has a **knowledge card**: a short list of **atoms**, which are single claims taken from the source text. Each atom belongs to a knowledge **scope**: what the concept is (S1), how it works (S2), or when it holds and where it breaks (S3). Both evaluation tracks are built on these atoms.

| | Track A: Fixed QA set | Track B: Concept-card elicitation |
| --- | --- | --- |
| Question | One targeted question per atom | "What do you know about *X*?", then four follow-up probes |
| Unit | 900 items (one per sampled atom) | 150 cards (1,132 atoms) |
| Formats | Open answer, True/False, multiple choice, scenario Yes/No | Free-form bullet lists |
| Grading | Exact label match, or key points judged by a 3-model panel | Each atom judged present, partial, absent, or contradicted by a 3-model panel |
| Main output | Mean score with coverage, by domain, scope, mode, and format | Atom coverage, depth profile, breadth, accuracy, and a per-card verdict |
| Code | [`track_a/`](track_a) | [`track_b/`](track_b) |

**Why two tracks?** A targeted question tells you whether a model can retrieve one fact when asked directly. Open elicitation tells you what the model brings up on its own and how deep it goes. Track A gives a stable, comparable score. Track B shows the shape of a model's knowledge.

### At a glance

| | |
| --- | --- |
| Domains | Computer science, mathematics, medicine |
| Source texts | 15 graduate textbooks, lecture notes, and monographs |
| Concepts / atoms | 150 / 1,132 (S1 398, S2 389, S3 345) |
| Track A items | 900 main items, 517 opposite-label twins, 22 two-turn follow-ups |
| Requests per Track A run | 1,439 (900 + 517 + 22 two-turn conversations) |
| Judge panel | One model each from OpenAI, Google, and Anthropic, fixed across evaluated models |
| Harness | [Inspect AI](https://inspect.aisi.org.uk/), every answer and judge vote kept in the log |

## Benchmark design

### The 3 × 3 grid (Track A)

Every item pairs a knowledge scope (S) with a question mode (M).

| Scope | What it tests |
| --- | --- |
| **S1** | Definition and identifying characteristics |
| **S2** | Mechanism or procedure |
| **S3** | Conditions, boundaries, or exceptions |

| Mode | Answer format |
| --- | --- |
| **M1** | Short open answer, graded against 1 to 4 key points |
| **M2** | True/False or four-option multiple choice |
| **M3** | Scenario-based Yes/No |

Item counts in the v2 set (each domain has 300 items, 100 per mode):

| | M1: Open | M2: TF / MCQ | M3: Yes/No | Total |
| --- | ---: | ---: | ---: | ---: |
| **S1** | 100 | 103 | 97 | 300 |
| **S2** | 93 | 97 | 110 | 300 |
| **S3** | 107 | 100 | 93 | 300 |
| **Total** | 300 | 300 (217 TF, 83 MCQ) | 300 | **900** |

### Example grid: Binary search

To keep benchmark items off this page, the grid uses a concept that is **not** in the benchmark, with the reference answer under each question. Real items are graduate-level and usually longer; browse them in the [dataset viewer](https://huggingface.co/datasets/jae9393/dsl-motif/viewer).

| Scope | M1: Open answer | M2: True/False or multiple choice | M3: Scenario-based Yes/No |
| --- | --- | --- | --- |
| **S1: Definition** | What is binary search, and what must hold for its input?<br>*Key points:* (1) it finds a target by comparing it with the middle element and keeping only the half that can contain it; (2) the input must be sorted. | True or False? "Binary search compares the target with the middle element of the interval that can still contain it."<br>→ **True** *(twin: "Binary search does not compare the target with the middle element…" → False)* | A routine on a sorted array compares the target with the middle element, then keeps searching **both** halves until it finds a match. Is this binary search?<br>→ **No** |
| **S2: Mechanism** | In an ascending array the target is smaller than the middle element `a[mid]`. How does binary search update the interval `[lo, hi]`?<br>*Key point:* `hi` becomes `mid - 1` and `lo` stays. *Accepted:* "keep only the elements left of the middle". | The target is larger than the middle element. Which part does binary search keep?<br>A) The left half, middle included<br>B) The right half, middle excluded<br>C) Both halves<br>D) The right half, middle included<br>→ **B** | A service searches the sorted IDs 12, 19, 34, 48, 72 for 48. After comparing 48 with 34, can it discard 12, 19, and 34?<br>→ **Yes** |
| **S3: Conditions** | Why does binary search lose its advantage on a singly linked list?<br>*Key points:* (1) reaching the middle element takes linear time without random access; (2) so the search is no faster than a linear scan. | True or False? "When the array has duplicates, a binary search that stops at the first match always returns the leftmost occurrence."<br>→ **False** | A library catalog is sorted by shelf location, not by title. Can ordinary binary search over this list reliably find a book by its title?<br>→ **No** |

### Opposite-label twins

A True/False or Yes/No item can be answered right by guessing half the time, and in our v1 runs some models clearly leaned toward "True" or "Yes". In v2 every such item has a **twin** built from the same atom, with the opposite correct label:

- **True/False.** The twin states the opposite of the original statement, nearly always by negating it.
- **Yes/No.** The twin keeps the scenario word for word and reverses only the question ("Is it defined?" becomes "Is it undefined?").

The two are asked in **separate requests**, and the pair counts as **one item** that scores 1 only if both are right in the same run. A model that always gives the same label scores 0, and two independent guesses succeed 25% of the time instead of 50%. Because the twin is a negation, a model that guesses but stays consistent across the two still succeeds half the time.

> **Original.** True or false. Binary search requires the array to be sorted. → *True*
>
> **Twin.** True or false. Binary search does not require the array to be sorted. → *False*

### Two-turn follow-ups for ambiguous questions

Some open questions have more than one answer that is correct in the wider literature, not only the textbook's. These questions are kept rather than dropped. The first turn asks the original question and accepts **any listed legitimate interpretation**. The second turn, in the same conversation, adds the textbook's criterion and expects the textbook answer.

> **Turn 1.** Into which two groups are sorting algorithms usually divided? *(textbook: comparison and non-comparison sorts; also legitimate: stable and unstable, or internal and external)*
>
> **Turn 2.** Divide them by whether they order elements only by comparing pairs. What are the two groups?

The two answers also tell you *why* a model missed: it may know only a different convention, or recognize the textbook's answer once the criterion is stated.

### Track B: Concept-card elicitation

The evaluated model sees only the concept name and a one-line field description, never the atoms.

1. **Q0.** List what you know about the concept, one checkable fact per bullet.
2. **Q1 to Q4.** Four independent follow-ups, each shown the Q0 bullets: components, mechanism, conditions and variants, and relations to neighboring concepts.
3. Bullets are deduplicated (embedding cosine ≥ 0.92 merges, 0.80 to 0.92 goes to an LLM check).
4. Three judges mark every card atom as **present**, **partial**, **absent**, or **contradicted**, once for the Q0 answer alone and once for all five answers together. Bullets not credited to an atom are judged for correctness against the source sentences, then against the judge's own knowledge.

## Scoring

### Track A

| Format | Rule |
| --- | --- |
| **MCQ** | One letter is parsed and compared exactly. An unreadable answer is a hold. An empty answer, or one that names no option (for example "None of them"), is wrong. |
| **True/False, Yes/No** | The original and its twin must both be correct in the same run: 1, otherwise 0. If one side is unreadable and the other is right, the pair is a hold. An empty answer is wrong, for example when a model's reasoning uses up the length limit. |
| **Open (M1)** | Each of the three judges labels every key point present, absent, or contradicted. Present and contradicted labels need a quote from the answer. A shortened quote counts when every piece of it is in the answer. A quote that is not in the answer voids that label. Each key point takes the majority of the three judges. |
| **Two-turn** | 0.5 × first-answer score + 0.5 × second-answer score. The two-turn score replaces that item's main score. |

Rules for open answers:

- **Any contradicted key point makes the item 0.** This also applies to two-turn items: a contradiction in either answer gives 0.
- **Otherwise the score is the share of key points marked present.**
- **A three-way split** (present, absent, contradicted) counts as absent. If the split involves a voided quote, the key point stays undecided and the item is a **hold**.
- **Accepted expressions** (equivalent names, notations, or normalizations) are shown to the judges when an item has them. Items without them use the original judge prompt unchanged, so scores stay comparable.
- **Judge failures** (API errors, bad JSON) are marked `pending`, and `track_a/rejudge.py` re-scores only those.

The report gives the mean over graded items together with **coverage** (graded / total). Holds are excluded from the mean and reported separately. It also breaks scores down by domain, scope, mode, format, and S × M cell. For pairs it adds the single-statement accuracy and the share of "True" and "Yes" answers, which shows label bias.

### Track B

Atom values: present 1, partial 0.5, absent 0, contradicted 0.

| Metric | Definition |
| --- | --- |
| **Coverage** | Mean atom value per scope, averaged over S1 to S3. Strict (partial = 0) and lenient (partial = 1) variants are reported too. |
| **Depth** | D0 to D3: the number of consecutive scopes, starting at S1, where at least half of the atom value is present. |
| **Breadth** | How many of the four subareas (components, mechanism, conditions, relations) the Q0 answer covers with a correct fact. |
| **Accuracy** | Correct facts / (correct + wrong facts), counting matched atoms and on-topic extra bullets. Needs at least 5 facts. |
| **Verdict** | *know* if coverage ≥ 0.7, depth ≥ D2, and no unresolved contradiction. *unknown* if coverage < 0.3 and depth is D0. *partial* otherwise. These thresholds are provisional. |

A contradicted atom blocks the *know* verdict until it is reviewed.

**Track B score (0 to 100).** Each card gets

```
score = 100 × (0.50 × coverage + 0.10 × depth / 3 + 0.10 × breadth / 4 + 0.30 × accuracy)
```

with coverage, depth, and accuracy from all turns and breadth from the Q0 answer. Coverage gets the largest weight because it is the atom-level measure that matches Track A. Accuracy comes second, so that wrong claims cost a model clearly. Depth is largely implied by coverage (card-level r = 0.84 in our runs) and breadth looks at the first answer only, so each adds a small bonus. When a card has too few facts for accuracy, the other three weights are rescaled to sum to 1. The model score is the mean over cards, and a card with undecided coverage is a hold. These weights were set on 2026-12-31, after the first nine models had been scored; scores published before that used 0.50, 0.20, 0.15, and 0.15 for coverage, depth, breadth, and accuracy.

### Overall

**Overall = (Track A overall + Track B score) / 2**, for models evaluated on both tracks. Track A, Track B, and Overall are ranked separately.

## Results

> [!NOTE]
> v2 results are being collected, one run per model. The tables below are filled from the report files (see [Reporting results](#reporting-results)). Track B and Overall list only the models that have been run on the v2 cards so far.

**Track A, v2 set.** Mean score over graded items. True/False and Yes/No columns are pair scores, and open answers include the two-turn replacement.

<!-- RESULTS:START -->
| Evaluated model | Overall | Open | TF pairs | YN pairs | MCQ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Claude Sonnet 5.5 | **94.6** | 93.3 | 92.6 | 96.0 | 98.8 |
| DeepSeek V4.1 Flash | 90.4 | 88.3 | 87.6 | 93.0 | 96.4 |
| Muse Glimmer 1.5 30B | 86.9 | 86.1 | 82.5 | 87.7 | 98.8 |
| Claude Haiku 5.5 | 85.3 | 87.4 | 79.3 | 85.0 | 94.0 |
| Qwen4 35B A3B (FP8) | 83.2 | 80.3 | 78.3 | 86.0 | 97.4 |
| Nemotron 3.5 Lightning 30B A3B | 77.1 | 70.4 | 76.0 | 81.3 | 89.2 |
| Gemma 4 31B | 75.5 | 71.2 | 69.1 | 79.3 | 94.0 |
| GPT-6 Luna | 74.7 | 76.7 | 67.7 | 73.0 | 91.6 |
| Gemma 4 E4B | 48.8 | 42.8 | 37.3 | 51.3 | 91.6 |
| Gemini 2.5 Flash Lite | 44.7 | 51.5 | 28.6 | 37.7 | 88.0 |
| Llama 3.1 8B Instruct | 39.0 | 36.6 | 33.6 | 35.3 | 74.7 |
<!-- RESULTS:END -->

**Track B, v2 cards.** Overall is the [Track B score](#track-b). The four metrics behind it are also shown from 0 to 100: depth as a share of D3, breadth as a share of the four subareas. The last column counts cards per verdict.

<!-- RESULTS-B:START -->
| Evaluated model | Overall | Coverage | Depth | Breadth | Accuracy | know / partial / unknown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Claude Haiku 5.5 | **61.4** | 42.8 | 45.3 | 73.5 | 94.2 | 16 / 102 / 32 |
| Muse Glimmer 1.5 30B | 61.1 | 41.3 | 44.2 | 82.3 | 94.5 | 17 / 95 / 38 |
| Qwen4 35B A3B (FP8) | 60.9 | 43.8 | 44.0 | 83.7 | 88.0 | 21 / 88 / 41 |
| GPT-6 Luna | 57.2 | 35.2 | 35.6 | 73.7 | 96.1 | 8 / 94 / 48 |
| Gemma 4 31B | 47.8 | 30.5 | 28.9 | 62.3 | 81.8 | 8 / 84 / 58 |
| Gemini 2.5 Flash Lite | 38.3 | 18.7 | 16.7 | 63.5 | 75.9 | 2 / 58 / 90 |
| Nemotron 3.5 Lightning 30B A3B | 31.1 | 23.2 | 18.4 | 41.2 | 46.9 | 4 / 61 / 85 |
| Gemma 4 E4B | 30.6 | 12.5 | 8.4 | 45.8 | 68.6 | 1 / 34 / 115 |
| Llama 3.1 8B Instruct | 24.9 | 9.2 | 5.3 | 38.0 | 54.8 | 0 / 23 / 127 |
<!-- RESULTS-B:END -->

**Overall.** Mean of the Track A and Track B scores, for models run on both tracks.

<!-- RESULTS-OVERALL:START -->
| Evaluated model | Overall | Track A | Track B |
| --- | ---: | ---: | ---: |
| Muse Glimmer 1.5 30B | **74.0** | 86.9 | 61.1 |
| Claude Haiku 5.5 | 73.3 | 85.3 | 61.4 |
| Qwen4 35B A3B (FP8) | 72.0 | 83.2 | 60.9 |
| GPT-6 Luna | 65.9 | 74.7 | 57.2 |
| Gemma 4 31B | 61.6 | 75.5 | 47.8 |
| Nemotron 3.5 Lightning 30B A3B | 54.1 | 77.1 | 31.1 |
| Gemini 2.5 Flash Lite | 41.5 | 44.7 | 38.3 |
| Gemma 4 E4B | 39.7 | 48.8 | 30.6 |
| Llama 3.1 8B Instruct | 32.0 | 39.0 | 24.9 |
<!-- RESULTS-OVERALL:END -->

Every model runs with its own default sampling and reasoning settings. Open-weight models are served with vLLM on four RTX A5000 GPUs (two for Gemma 4 E4B and Llama 3.1 8B). Gemma 4 31B, Gemma 4 E4B, and Llama 3.1 8B answer without a thinking phase by default. Muse Glimmer 1.5 30B, Nemotron 3.5 Lightning 30B A3B, and Qwen4 35B A3B (FP8) think by default, with a 65,536-token limit on prompt and output. Of 1,417 main answers, 28 from Qwen4, 5 from Muse Glimmer, and none from Nemotron used up the limit; these came back empty and count as wrong. Six multiple-choice answers from Qwen4 could not be read automatically and are left out of its Track A score. In Track B, 20 of Qwen4's 750 answers and 2 of Nemotron's were empty and add nothing to the card's score.

## Quickstart

### 1. Install

Use Python 3.11 or later.

```bash
git clone https://github.com/kdjames0930/dsl-motif.git
cd dsl-motif
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -I tests/test_track_a.py     # scoring rule tests, no model calls
python -I tests/test_track_b.py     # Track B re-judging test, no model calls
```

### 2. Get the data

The dataset is public on Hugging Face:

```bash
hf download jae9393/dsl-motif --repo-type dataset --local-dir data
```

This puts `track_a.jsonl`, `track_a.manifest.json`, and `track_b_cards.jsonl` in `data/`, where both tasks look by default. Track A checks the set file against the SHA-256 in its manifest and refuses to run on a modified copy. To check the whole pipeline with a fake model (no API calls), run `python -I tests/test_track_a.py --e2e`.

### 3. Choose judges

Judges are passed as Inspect model IDs. Keep the same three judges for every model you compare, and report them with your results.

| Judge ID | Route | Credentials |
| --- | --- | --- |
| `openai/<model>`, `anthropic/<model>`, other Inspect providers | [Inspect model provider](https://inspect.aisi.org.uk/providers.html) | that provider's API key |
| `google/<model>` or a bare OpenRouter ID | OpenRouter chat completions | `OPENROUTER_API_KEY` |
| `codexcli/<model>`, `claudecli/<model>` | Local Codex or Claude Code CLI login ([`common/providers.py`](common/providers.py)) | the CLI's own login |

Both tasks default to the panel we use for our own results: `codexcli/gpt-6.1-terra`, `google/gemini-3.8-flash` (`openrouter/google/gemini-3.8-flash` in Track B), `claudecli/claude-haiku-5-5`.

### 4. Run Track A

`common/inspect_cli.py` is the `inspect` command with the CLI providers registered.

```bash
export OPENAI_API_KEY=...  ANTHROPIC_API_KEY=...  OPENROUTER_API_KEY=...

# main set: 900 items + 517 twins
python common/inspect_cli.py eval track_a/task.py@track_a --model openai/YOUR_MODEL \
  -T part=main \
  -T openai_judge=openai/JUDGE_A -T google_judge=google/JUDGE_B -T anthropic_judge=anthropic/JUDGE_C \
  --log-dir logs

# two-turn follow-ups: 22 conversations
python common/inspect_cli.py eval track_a/task.py@track_a --model openai/YOUR_MODEL \
  -T part=two_turn \
  -T openai_judge=openai/JUDGE_A -T google_judge=google/JUDGE_B -T anthropic_judge=anthropic/JUDGE_C \
  --log-dir logs
```

Add `-T closed_only=true --limit 20` for a quick connection check without judges. If you evaluate a model through `claudecli/` or `codexcli/`, the second turn resumes the CLI session of the first; `agycli/` cannot do this and stops with an error.

```bash
python track_a/rejudge.py logs/MAIN.eval logs/MAIN.fixed.eval     # retry failed judge calls only
python track_a/report.py logs/MAIN.fixed.eval logs/TWO_TURN.eval --json report.json
```

Pass the main log and the two-turn log of the same run together, so the two-turn scores replace the matching items.

### Reporting results

Write one `track_a/report.py` JSON per run, then build the results table. Runs of the same model are averaged.

```bash
python track_a/results_table.py reports/*.json                    # print the Markdown table
python track_a/results_table.py reports/*.json --readme README.md  # replace the table in this README
```

`track_b/results_table.py TRACK_B.json --track-a TRACK_A.json` builds the Track B and Overall tables in the same way.

When you report results, include the evaluated model ID, the three judge IDs, the dataset revision, and the number of items on hold, if any.

### 5. Run Track B

```bash
pip install sentence-transformers          # local embeddings for dedup (BAAI/bge-base-en-v1.5)
python common/inspect_cli.py eval track_b/task.py@track_b --model openai/YOUR_MODEL \
  -T openai_judge=openai/JUDGE_A -T google_judge=openrouter/google/JUDGE_B -T anthropic_judge=anthropic/JUDGE_C \
  --log-dir logs/track_b
python track_b/report.py logs/track_b/RUN.eval --json > track_b_report.json
```

Use `-T card_ids=CARD_ID` to try one card first. `track_b/rejudge.py IN.eval OUT.eval --pending-only` re-judges only incomplete cards with the judges of that log and reuses every successful judge call. To compare an older log with new runs, move it to the same panel first, for example with `--pending-only --google-judge openrouter/google/gemini-3.8-flash`.

> [!IMPORTANT]
> Inspect logs contain the questions, reference answers, and model responses. Please do not post them where web crawlers can pick them up, and keep API keys out of logs and source control.

## Repository layout

```
dsl-motif/
├── track_a/                  Track A: fixed QA set
│   ├── task.py               Inspect task: main set and two-turn part
│   ├── scoring.py            label parsing, key-point majority, pair, interpretation, and two-turn scoring
│   ├── judge_client.py       OpenRouter judge calls with one retry
│   ├── report.py             summary tables and JSON export
│   ├── results_table.py      results table for this README from report JSON
│   ├── rejudge.py            re-score only failed judge calls
│   └── prompts/              answer and interpretation judge prompts
├── track_b/                  Track B: concept-card elicitation
│   ├── task.py               Inspect task: elicitation, dedup, judging, metrics
│   ├── judging.py            vote parsing, majority, card metrics
│   ├── dedup.py              embedding + LLM deduplication
│   ├── embed_local.py        local sentence-transformers embeddings
│   ├── report.py             per-card table and JSON export
│   ├── merge_logs.py         merge partial logs of one model
│   ├── rejudge.py            re-judge saved logs
│   └── prompts/              elicitation and judge prompts
├── common/
│   ├── providers.py          claudecli/, codexcli/, agycli/ Inspect providers (subscription CLIs)
│   └── inspect_cli.py        `inspect` entry point with those providers
├── tests/
│   ├── test_track_a.py       scoring rule and CLI session tests, and a fake-model end-to-end run
│   └── test_track_b.py       re-judging test with fake judges
├── assets/overview.svg
└── LICENSE                   MIT
```

## Design notes and related work

- **Atom coverage** follows the must-have statement idea of K-QA (Manes et al., 2024): judge whether the answer entails each reference claim, and count contradictions separately.
- **Scopes and depth** are informed by DepthQA (Ko et al., 2024) and the knowledge dimension of the revised Bloom taxonomy (Krathwohl, 2002). The S1 → S2 → S3 ordering and the 50% depth rule are our own choices.
- **Breadth** counts subareas once each, as subtopic recall does (Zhai et al., 2003). The follow-up probes are a light version of the taxonomy probing in *Probing the Knowledge Boundary* (Yang et al., 2026).
- **Accuracy** decomposes answers into checkable facts, as FActScore does (Min et al., 2023). The decomposition rules are fixed and versioned (Wanner et al., 2024).
- **The judge panel** mixes three model families and takes a majority vote, following PoLL (Verga et al., 2024), which also reduces a judge favoring its own family.

## Limitations

- Scores depend on LLM judges. The panel is fixed and every vote is logged, but open-answer scores are not human-graded.
- Atoms state the **source text's** definitions and conventions. Where fields disagree, v2 adds accepted expressions, conventions written into the question, or two-turn items, but some textbook-specific framing remains.
- Track B thresholds (0.7, 0.3, D2) and score weights are our own choices and have not been calibrated against Track A.
- The items are public, so future models may see them during training. Treat a sudden jump on this benchmark with care, and please do not train on it.

## License

The code in this repository is released under the [MIT License](LICENSE). The dataset on Hugging Face has its own terms, and the source texts belong to their authors and publishers.

## Citation

```bibtex
@misc{dslmotif2026,
  title        = {{DSL} {\times} {MOTIF}: Measuring Textbook-Grounded Concept Knowledge in Language Models},
  author       = {{DSL} {\times} {MOTIF} team},
  year         = {2026},
  howpublished = {\url{https://github.com/kdjames0930/dsl-motif}}
}
```

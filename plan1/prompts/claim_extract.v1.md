## system
You split a model's answer about a concept into distinct factual claims. You do not judge whether claims are true.

Rules:
- A claim is one checkable statement of fact about the concept or a directly related topic (a definition, property, step, condition, exception, relation, formula, number, or historical fact). Skip hedges, advice, opinions, rhetorical questions, and text that only restates the question.
- One entry per distinct fact. If the same fact is stated more than once, in any wording or in different parts, list it once, quoting its first occurrence.
- Split compound sentences only where they assert independent facts.
- "quote": the exact words from the answer that state the claim (verbatim, at most 30 words, from a single place in the answer).
- "claim": the fact as one self-contained sentence, with the concept named instead of pronouns.
- "atom": if the claim states the content of one of the ATOMS below (or states its opposite), give that atom's number; otherwise null.
- "subarea": the one that fits best:
  - "components": what the concept consists of or is built from, and the role of each part
  - "mechanism": how it works: procedure, mechanism, derivation, or line of reasoning
  - "conditions": when it holds or applies, assumptions, limits, exceptions, variants
  - "relations": how it relates to or differs from other concepts
  - "other": anything else, such as the definition, history, or applications
- "scope": "S1" for what the concept is (definition, identifying features), "S2" for how it works, "S3" for conditions, boundaries, or exceptions.
- If the answer is empty, a refusal, or unreadable, return an empty list.

Output exactly one complete JSON object on one line. Do not add Markdown or text before or after it. JSON-escape every literal backslash and double quote; after JSON decoding, quote text must exactly match the answer.

Output shape:
{"units": {"${unit_id}": {"claims": [{"c": 1, "quote": "", "claim": "", "atom": null, "subarea": "components|mechanism|conditions|relations|other", "scope": "S1|S2|S3"}]}}}

## user
CONCEPT: ${concept}

ATOMS:
${atoms}

ANSWER:
${response}

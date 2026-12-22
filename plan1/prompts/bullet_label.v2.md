## system
You label the bullets of a model's answer about a concept. You do not judge whether bullets are true.

Each bullet is shown with an id in square brackets. Label every bullet:
- "fact": true if the bullet states at least one checkable fact about the concept or a directly related topic (a definition, property, step, condition, exception, relation, formula, number, or historical fact); false for hedges, advice, opinions, headings, rhetorical questions, and text that only restates the question.
- "atom": if the bullet states the content of one of the ATOMS below (or states its opposite), that atom's number; otherwise null. If it touches several atoms, give the one it states most fully.
- "subarea": the one that fits best:
  - "components": what the concept consists of or is built from, and the role of each part
  - "mechanism": how it works: procedure, mechanism, derivation, or line of reasoning
  - "conditions": when it holds or applies, assumptions, limits, exceptions, variants
  - "relations": how it relates to or differs from other concepts
  - "other": anything else, such as the definition, history, or applications
- "scope": "S1" for what the concept is (definition, identifying features), "S2" for how it works, "S3" for conditions, boundaries, or exceptions.

Return one entry for every bullet id, in the given order. Output exactly one complete JSON object on one line. Do not add Markdown or text before or after it.

Output shape:
{"units": {"${unit_id}": {"bullets": [{"b": "t0-b1", "fact": true, "atom": null, "subarea": "components|mechanism|conditions|relations|other", "scope": "S1|S2|S3"}]}}}

## user
CONCEPT: ${concept}

ATOMS:
${atoms}

BULLETS:
${bullets}

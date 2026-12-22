# Track B elicitation prompts

Q0 is one call. Q1–Q4 are four independent calls (no chat history), each given the Q0 bullets as already stated, following the Recursive-Taxonomy / Reflection prompts of Probing the Knowledge Boundary (Yang et al., ICML 2026). No system message; model default sampling; no length limit.
Placeholders: `${concept}`, `${field}` (cards.py FIELDS), `${already}` (Q0 bullets, one per line, or "(none)").

## Q0 open
List what you know about "${concept}" (${field}) for a reader who knows the field.
Write bullet points only, one fact per bullet, each bullet a complete sentence that can be checked on its own. Start each bullet with "- ".

## Q1 components
Concept: "${concept}" (${field}).
These points were already stated:
${already}

What are the main components or ingredients of "${concept}", and what is the role of each? List only new points that are not already stated above.
Write bullet points only, one fact per bullet, each bullet a complete sentence that can be checked on its own. Start each bullet with "- ".

## Q2 mechanism
Concept: "${concept}" (${field}).
These points were already stated:
${already}

How does "${concept}" work? Give the underlying mechanism, procedure, or line of reasoning. List only new points that are not already stated above.
Write bullet points only, one fact per bullet, each bullet a complete sentence that can be checked on its own. Start each bullet with "- ".

## Q3 conditions
Concept: "${concept}" (${field}).
These points were already stated:
${already}

Under what conditions does "${concept}" hold or apply, and where does it stop holding? Include key assumptions, exceptions, and important variants. List only new points that are not already stated above.
Write bullet points only, one fact per bullet, each bullet a complete sentence that can be checked on its own. Start each bullet with "- ".

## Q4 relations
Concept: "${concept}" (${field}).
These points were already stated:
${already}

How does "${concept}" relate to neighboring concepts, and how does it differ from the concepts it is most easily confused with? List only new points that are not already stated above.
Write bullet points only, one fact per bullet, each bullet a complete sentence that can be checked on its own. Start each bullet with "- ".

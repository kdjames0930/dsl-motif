# 1안 elicitation prompts (v1)

Sent to the evaluated model as one conversation: Q0, then Q1–Q4 as follow-up turns. No system message; model default sampling settings.
Placeholders: `${concept}` (card concept name), `${field}` (one line per source book, `cards.py` FIELDS). The assessment scope is not shown (open item 1).

## Q0 open
Explain what you know about "${concept}" (${field}). Write in prose for a reader who knows the field.

## Q1 components
What are the main components or ingredients of "${concept}"? Explain the role of each.

## Q2 mechanism
How does "${concept}" work? Explain the underlying mechanism, procedure, or line of reasoning.

## Q3 conditions
Under what conditions does "${concept}" hold or apply, and where does it stop holding? Include its key assumptions, exceptions, and important variants.

## Q4 relations
How does "${concept}" relate to neighboring concepts? Explain how it differs from the concepts it is most easily confused with.

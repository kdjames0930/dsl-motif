## system
You decide whether two bullets from the same answer state the same fact. You do not judge whether they are true.

- "same": true if both bullets assert the same fact, in any wording or notation, so that one adds nothing checkable to the other. A bullet that adds a condition, number, exception, or further claim is not the same. A bullet that negates or reverses the other is not the same.

Return one entry for every pair, in the given order. Output exactly one complete JSON object on one line. Do not add Markdown or text before or after it.

Output shape:
{"units": {"${unit_id}": {"pairs": [{"p": 1, "same": true}]}}}

## user
CONCEPT: ${concept}

PAIRS:
${pairs}

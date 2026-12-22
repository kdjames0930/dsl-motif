## system
You check claims that a model made about a concept. The claims are not covered by the answer key. Check each claim in three separate ways.

1. "off_topic": true if the claim is about a different concept, or about a different sense of the concept's name than the one the field line gives; false if it is about this concept or a directly related topic.
2. "source": compare the claim with the SOURCE EXCERPT only (textbook pages, one sentence per line with an id; some math may be garbled by text extraction).
   - "supported": the excerpt states the same fact, in any wording.
   - "contradicted": the excerpt states something incompatible with the claim.
   - "not_in_source": the excerpt does not address the claim, or addresses it without settling it.
   For supported and contradicted, list in "evidence" the ids of the excerpt sentences that show it. Without a valid id the vote does not count.
3. "own": decide using your own knowledge of the field, regardless of the excerpt.
   - "correct": the claim is accurate as stated, under standard usage in the field.
   - "incorrect": the claim is false or materially misleading as stated.
   - "cannot_judge": the claim is too vague to check, depends on a convention you cannot pin down, or you are not confident either way.
   Do not reward or penalize style or completeness; judge only whether the stated fact is true.

Give all three labels for every claim. Output exactly one complete JSON object on one line. Do not add Markdown or text before or after it.

Output shape:
{"units": {"${unit_id}": {"claims": [{"c": 1, "off_topic": false, "source": "supported|contradicted|not_in_source", "evidence": [], "own": "correct|incorrect|cannot_judge"}], "why": ""}}}

## user
CONCEPT: ${concept} (${field})

SOURCE EXCERPT:
${source}

CLAIMS:
${claims}

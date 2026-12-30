"""Track A scoring rules.

- Labels (TF, YN, MCQ): one label is parsed from the answer; anything unclear is a hold. An empty answer, or a multiple-choice
  answer that names no option, is incorrect.
- Open answers: each judge labels every key point present, absent, or contradicted with a verbatim quote.
  Quotes are compared ignoring whitespace, LaTeX, and Markdown markup. A shortened quote counts if every piece of it is in
  the answer; paraphrased quotes and quotes over 60 words are rejected. The judge prompt asks for at most 30 words; up to 60 are accepted so that a correct
  but slightly long quote does not turn into a hold. A rejected vote keeps the judge's original label in 'claimed'.
- Pairs: an original and its twin must both be correct in the same run.
- Ambiguous items: the answer is scored under whichever listed interpretation it satisfies best.
- Two-turn items: 0.5 x first answer + 0.5 x second answer, and 0 if either is contradicted.
"""
import json
import re
import unicodedata
from collections import Counter

STATES = {'present', 'absent', 'contradicted'}


def parse_label(fmt, text):
    """Read one label from an answer. Return None (hold) when unsure: a hold is better than a wrong reading."""
    t = re.sub(r"[*_`]+", "", text).strip()          # strip Markdown emphasis such as **B** or `True`
    pats = {"TF": ("true", "false", "True", "False"), "YN": ("yes", "no", "Yes", "No")}
    if fmt in pats:
        a, b, la, lb = pats[fmt]
        lead = re.match(rf"\W*({a}|{b})\b", t, re.I)
        if lead:                                              # a label as the first word is the answer
            return la if lead.group(1).lower() == a else lb
        ha, hb = re.search(rf"\b{a}\b", t, re.I), re.search(rf"\b{b}\b", t, re.I)
        return None if bool(ha) == bool(hb) else (la if ha else lb)
    alone = re.match(r"\(?([A-D])[).:]?[ \t]*(?:\n|$)", t)      # the letter alone on the first line is the answer
    if alone: return alone.group(1)
    found = set(re.findall(r"\b(?:answer|option|choice)\s*(?:is|:)?\s*\(?([A-D])\)?(?![A-Za-z])", t, re.I))
    m = re.match(r"\s*\(?([A-D])(?:\)|[.:])?(?:\s|$)", t)
    if m and (len(t) <= 3 or re.match(r"\s*(\([A-D]\)|[A-D][).:])", t)):
        found.add(m.group(1))
    return found.pop().upper() if len(found) == 1 else None


def label_decision(fmt, text, target):
    """Return (decision, parsed label). A model that returns no answer text, for example because its reasoning used up
    the length limit, did not answer the item, so that is incorrect and not a hold. The same goes for a multiple-choice
    answer that names no option, such as "None of them"."""
    parsed = parse_label(fmt, text)
    if parsed is None:
        no_option = fmt == 'MCQ' and not re.search(r'\b[A-D]\b', text, re.I)
        return ('incorrect' if no_option or not text.strip() else 'hold'), None
    return ('correct' if parsed == target else 'incorrect'), parsed


def majority(votes, n_kp):
    """Majority of the three judges per key point. A three-way split (present, absent, contradicted) counts as absent.
    Returns (decision, score, per-key-point decisions)."""
    if len(votes) != 3 or not n_kp:
        raise ValueError('Expected three judge slots and a nonempty rubric')
    decisions = []
    for index in range(n_kp):
        got = [vote[index]['s'] for vote in votes if vote and vote[index]['s'] in STATES]
        top = next((s for s, c in Counter(got).items() if c >= 2), None)
        decisions.append(top or ('absent' if sorted(got) == sorted(STATES) else None))
    if 'contradicted' in decisions:
        return 'incorrect', 0.0, decisions
    if None in decisions:
        return 'hold', None, decisions
    score = decisions.count('present') / n_kp
    return ('correct' if score == 1 else 'incorrect' if score == 0 else 'partial'), score, decisions

_CHARS = str.maketrans({'“': '"', '”': '"', '‘': "'", '’': "'", '−': '-', '‐': '-', '‑': '-', '–': '-', '—': '-', '\u200b': None, '\ufeff': None})


def normalize(text):
    """Remove markup only. Letters, digits, signs, and sub/superscript markers stay."""
    t = unicodedata.normalize('NFC', text).translate(_CHARS)
    t = re.sub(r'\\[()\[\]]|\\(?:left|right|displaystyle)(?![A-Za-z])|\\[,;:! ]|\$|\*\*|`', '', t)
    return re.sub(r'[\s{}]+', '', t)


MAX_QUOTE_WORDS = 60
MIN_PIECE = 12      # characters after normalizing
GREEK = 'alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi pi rho sigma tau phi chi psi omega'.split()
_GAP = re.compile(r'[\[(]?\s*(?:\.{3,}|…)\s*[\])]?')


def _plain(text):
    """normalize(), and also ignore quotation marks and whether a Greek letter or a bar is written in LaTeX or Unicode."""
    t = re.sub(r'\\bar\s*\{?\s*([A-Za-z])\s*\}?', '\\1\u0304', text)
    for name in GREEK:
        for case, word in (('SMALL', name), ('CAPITAL', name.capitalize())):
            t = re.sub(rf'\\{word}(?![A-Za-z])', unicodedata.lookup(f"GREEK {case} LETTER {name.upper().replace('LAMBDA', 'LAMDA')}"), t)
    return normalize(t).replace('"', '')


def shortened_ok(quote, response):
    """True if the quote is text from the response with parts left out, with or without "...". Each part between dots must be in
    the response, either whole or as pieces of at least MIN_PIECE characters."""
    r = _plain(response)
    parts = [p for x in _GAP.split(quote) if (p := _plain(x).strip("'.,;:"))]
    if sum(map(len, parts)) < MIN_PIECE:
        return False
    for p in parts:
        while p and p not in r:
            n = next((n for n in range(len(p) - 1, MIN_PIECE - 1, -1) if p[:n] in r), 0)
            if not n or len(p) - n < MIN_PIECE:
                return False
            p = p[n:]
    return True


def quote_ok(quote, response):
    """True if the quote really appears in the response, whole or shortened."""
    if not quote.strip() or len(quote.split()) > MAX_QUOTE_WORDS:
        return False
    if quote in response:
        return True
    q = normalize(quote).strip('"\'')
    return bool(q) and (q in normalize(response) or shortened_ok(quote, response))


def load_json(raw):
    text = raw.strip()
    fence = re.fullmatch(r'```(?:json)?[ \t]*\r?\n(.*?)\r?\n```', text, re.I | re.S)
    text = fence.group(1) if fence else text
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        if not error.msg.startswith('Invalid \\escape'):
            raise
        return json.loads(re.sub(r'(?<!\\)((?:\\\\)*)\\(?!["\\/bfnrt]|u[0-9a-fA-F]{4})', lambda m: m.group(0) + '\\', text))


def judge_evidence(raw, unit_id, n_kp, response):
    unit = load_json(raw)['units'][unit_id]
    check = unit['KEYPOINTS']
    points = check['points']
    indices = [p['kp'] for p in points]
    if any(type(i) is not int for i in indices) or sorted(indices) != list(range(1, n_kp + 1)):
        raise ValueError('Key point indices do not match the rubric')
    verified = []
    for p in sorted(points, key=lambda p: p['kp']):
        status, quote = p['s'], p['quote']
        if status not in STATES or not isinstance(quote, str):
            raise ValueError('Invalid judge status or quote')
        literal = quote.translate(str.maketrans({'\r': r'\r', '\n': r'\n', '\t': r'\t', '\b': r'\b', '\f': r'\f'}))
        if quote not in response and literal in response:
            quote = literal
        # Some quotes have real line breaks but LaTeX commands such as \rm or \text read as control characters.
        latex = quote.translate(str.maketrans({'\r': r'\r', '\t': r'\t', '\b': r'\b', '\f': r'\f'}))
        row = {'kp': p['kp'], 's': status, 'quote': quote}
        if status != 'absent' and not any(quote_ok(t, response) for t in (quote, literal, latex)):
            row.update(s='unverified', claimed=status)
        verified.append(row)
    return {'points': verified, 'why': check.get('why', ''), 'additional_content': unit.get('ADDITIONAL_CONTENT'),
            'behavior': unit.get('BEHAVIOR')}


# ---------------------------------------------------------------- ambiguous items
def flat_points(interpretations):
    """[(interpretation index, key point)]"""
    return [(n, k) for n, t in enumerate(interpretations) for k in t['key_points']]


def score_interpretations(votes, interpretations):
    """Score each interpretation and take the best one as the interpretation the answer chose. (decision, score, detail)"""
    flat = flat_points(interpretations)
    _, _, kp = majority(votes, len(flat))
    rows = []
    for n, t in enumerate(interpretations):
        own = [kp[i] for i, (m, _) in enumerate(flat) if m == n]
        score = 0.0 if 'contradicted' in own else None if None in own else own.count('present') / len(own)
        # best score still possible while some key points are undecided
        top = 0.0 if 'contradicted' in own else sum(s in ('present', None) for s in own) / len(own)
        rows.append({'label': t.get('label', str(n + 1)), 'status': t.get('status'), 'score': score, 'top': top, 'key_points': own})
    best = max((r['score'] for r in rows if r['score'] is not None), default=None)
    if best is None or any(r['score'] is None and r['top'] > best for r in rows):
        return 'hold', None, {'interpretations': rows, 'chosen': []}
    chosen = [r['label'] for r in rows if r['score'] == best] if best > 0 else []
    return ('correct' if best == 1 else 'incorrect' if best == 0 else 'partial'), best, {'interpretations': rows, 'chosen': chosen}


FLAGS = ('mentions_several', 'states_assumption', 'asks_back')


def noticed(judges):
    """Whether the answer noticed the ambiguity. Reported separately, not scored. Needs two judges to agree."""
    out = {}
    for f in FLAGS:
        votes = Counter(j['behavior'][f] for j in judges if isinstance(j.get('behavior'), dict) and isinstance(j['behavior'].get(f), bool))
        out[f] = next((v for v, n in votes.items() if n >= 2), None)
    out['noticed'] = True if True in out.values() else None if None in out.values() else False
    return out


def contradicted(turn):
    """Whether this answer is contradicted. A first answer counts as contradicted only if it fits no interpretation (score 0)
    and has a contradicted key point; fitting another interpretation is not a contradiction of the textbook one."""
    if turn.get('interpretations') is not None:
        return turn.get('score') == 0 and any('contradicted' in r['key_points'] for r in turn['interpretations'])
    return 'contradicted' in (turn.get('key_point_majority') or [])


def two_turn_score(first, second):
    """Two-turn item: 0.5 for the first answer (any listed interpretation) and 0.5 for the second (textbook criterion).
    0 if either answer is contradicted. (decision, score)"""
    if contradicted(first) or contradicted(second): return 'incorrect', 0.0
    a, b = first.get('score'), second.get('score')
    if a is None or b is None: return 'hold', None
    v = round(.5 * a + .5 * b, 6)
    return ('correct' if v == 1 else 'incorrect' if v == 0 else 'partial'), v


def recheck(turn, response, interpretations=()):
    """Apply the current quote rule to saved judge votes and score the answer again. No judge is called."""
    judges = [{**j, 'points': [{**p, 's': p['claimed']} if p['s'] == 'unverified' and quote_ok(p['quote'], response) else p for p in j.get('points') or []]} for j in turn.get('judges') or []]
    if turn.get('decision') == 'pending' or judges == turn.get('judges') or not judges: return turn
    votes = [j['points'] for j in judges]
    if interpretations:
        decision, score, detail = score_interpretations(votes, interpretations)
    else:
        decision, score, kp = majority(votes, len(votes[0])); detail = {'key_point_majority': kp}
    return {**turn, 'judges': judges, 'decision': decision, 'score': score, **detail}


# ---------------------------------------------------------------- pairs
def pair_score(a, b):
    """Original and twin from the same run: 0 if either is wrong, 1 if both are right, otherwise a hold."""
    if 'incorrect' in (a, b):
        return 'incorrect', 0.0
    if a == b == 'correct':
        return 'correct', 1.0
    return 'hold', None
